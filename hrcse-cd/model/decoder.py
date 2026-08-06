import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np
import math


# =============================================================================
# HRCSE-CD fixed config (corresponding to original args --rank 2 --norm_type rms_share
# --updater_type gate --enc_type ddsc --num_classes 1):
#   - Normalization: RMSNorm_share_1d (shared RMS statistics)
#   - Updater:       Updater (gate gating)
#   - Encoder unit:  DDSC_K (low-rank dynamic depthwise conv, rank=2)
#   - Output:        binary sigmoid (1 channel)
# Other variants (rnn/gru/lstm, rms_dual/ln_dual/identity, conv/dsc/deform/mha, 3-class) are removed.
# =============================================================================


class RMSNorm_share_1d(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps

    def rms(self, x, y):
        z = (x + y) / 2.0  # [B, N, C]
        rms = torch.rsqrt(torch.mean(z.pow(2), dim=-1, keepdim=True) + self.eps)
        return rms

    def forward(self, x, y):
        # [B, N, C]
        rms = self.rms(x, y)
        x_norm = x * rms
        y_norm = y * rms
        return x_norm, y_norm


class Calculator(nn.Module):
    def __init__(self, ch, rank):
        super().__init__()
        self.norm = RMSNorm_share_1d(ch)

        self.proj_x = nn.Linear(ch, rank*3, bias=False)
        self.proj_y = nn.Linear(ch, rank*3, bias=False)
        self.gate_mlp = nn.Sequential(
            nn.Linear(rank * 3, ch),
            nn.GELU(),
            nn.Linear(ch, ch),
            nn.Tanh()
        )

    def forward(self, x, y):
        x_n, y_n = self.norm(x, y)
        fx = self.proj_x(x_n)
        fy = self.proj_y(y_n)
        fx1, fx2, fx3 = fx.chunk(3, dim=-1)
        fy1, fy2, fy3 = fy.chunk(3, dim=-1)
        SUM = (fy1 + fx1)
        SUB = (fy2 - fx2).abs()
        MUL = (fy3 * fx3)
        inter = torch.cat([SUM, SUB, MUL], dim=-1)  # [B, N, 3*R]
        g = self.gate_mlp(inter)  # [B, N, D]
        dx = x * g
        dy = y * g
        return dx, dy


class Gate(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Linear(ch, ch)
        self.sigmoid = nn.Sigmoid()

    def forward(self, a, b):
        z = torch.stack([a, -b], dim=1)
        g = self.fc(z).sum(dim=1)  # [B, N, D]
        g = self.sigmoid(g)
        return g


class Updater(nn.Module):
    def __init__(self, ch, dropout=0.):
        super().__init__()
        self.gate = Gate(ch)
        self.proj = nn.Sequential(nn.Linear(ch, ch))
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

    def forward(self, d, prev_d):
        g = self.gate(d, prev_d)
        d = (1. - g) * prev_d + g * self.proj(d)
        d = self.dropout(d)
        return d


class RankRDynamicKernel(nn.Module):
    def __init__(self, ch, kernel_size, rank):
        super().__init__()
        self.kernel_size = kernel_size
        self.rank = rank
        self.k2 = kernel_size * kernel_size

        self.adapter = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, ch),
            nn.GELU(),
            nn.Linear(ch, rank * (ch + self.k2), bias=False),
        )

    def forward(self, g):
        B, D, H, W = g.shape
        out = self.adapter(g)  # [B, rank*(D + K*K)]
        size_beta1 = self.rank * D
        size_beta2 = self.rank * self.k2
        beta_1, beta_2 = out.split([size_beta1, size_beta2], dim=-1)
        beta_1 = beta_1.view(B, self.rank, D)
        beta_2 = beta_2.view(B, self.rank, self.k2)
        beta = torch.einsum("brd,brk->bdk", beta_1, beta_2)
        beta = beta.view(B * D, 1, self.kernel_size, self.kernel_size)  # [B, D, 1, K, K]
        return beta


class DDSC_K(nn.Module):
    """Low-rank dynamic depthwise convolution (Dynamic Depthwise Conv with Rank-R kernel)."""

    def __init__(self, ch, kernel_size, rank):
        super().__init__()
        self.padding = kernel_size // 2
        self.static_conv = nn.Conv2d(
            ch, ch,
            kernel_size=kernel_size,
            padding=self.padding,
            groups=ch,
            bias=False
        )
        self.dynamic_kernel_generator = RankRDynamicKernel(
            ch=ch,
            kernel_size=kernel_size,
            rank=rank,
        )
        self.pwc = nn.Conv2d(ch, ch, 1, bias=False)
        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x, g):
        B, N, D = x.shape
        H = W = math.isqrt(N)
        x_2d = rearrange(x, 'b (h w) d -> b d h w', b=B, h=H, w=W, d=D).contiguous()
        g_2d = rearrange(g, 'b (h w) d -> b d h w', b=B, h=H, w=W, d=D).contiguous()
        dynamic_kernel = self.dynamic_kernel_generator(g_2d)  # [B*D, 1, K, K]
        x_reshaped = x_2d.reshape(1, -1, H, W)
        dynamic_out = F.conv2d(
            x_reshaped,
            weight=dynamic_kernel,
            padding=1,
            groups=B * D).reshape(B, D, H, W)
        static_out = self.static_conv(x_2d)
        static_out = self.dropout(static_out)
        output = dynamic_out + static_out
        output = self.pwc(output)
        output = rearrange(output, 'b d h w -> b (h w) d', b=B, h=H, w=W, d=D)
        return output


class EncoderLayer(nn.Module):
    def __init__(self, ch, kernel_size, rank=2):
        super().__init__()
        self.unit = DDSC_K(ch=ch, kernel_size=kernel_size, rank=rank)
        self.norm = RMSNorm_share_1d(ch)

    def forward(self, x, y):
        x = self.unit(x, x) + x
        y = self.unit(y, y) + y
        x, y = self.norm(x, y)
        return x, y


class Block(nn.Module):
    def __init__(self, ch, kernel_size, dropout, rank=2):
        super().__init__()
        self.c = Calculator(ch, rank=ch // 4)
        self.u1 = Updater(ch, dropout)
        self.u2 = Updater(ch, dropout)
        self.e = EncoderLayer(ch, kernel_size, rank=rank)

    def forward(self, prev_dx, prev_dy, x, y):
        ### Calculate
        dx, dy = self.c(x, y)

        ### Update
        dx = self.u1(dx, prev_dx)
        dy = self.u2(dy, prev_dy)

        ### Encode
        dx, dy = self.e(dx, dy)
        return dx, dy


class UpSamplingBlock3(nn.Module):
    def __init__(self, in_ch, out_ch, scale_factor=2, ratio=1):
        super().__init__()

        self.conv = nn.Conv2d(
            in_ch,
            out_ch * scale_factor * scale_factor // ratio,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )

        self.act_block = nn.Sequential(
            nn.PixelShuffle(scale_factor),
            nn.Conv2d(
                out_ch // ratio,
                out_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

        self._icnr_init(self.conv, upscale_factor=scale_factor)

    def _icnr_init(self, tensor, upscale_factor, init=nn.init.kaiming_normal_):
        out_channels, in_channels, height, width = tensor.weight.shape
        out_channels_sub = out_channels // (upscale_factor ** 2)
        kernel = torch.zeros(out_channels_sub, in_channels, height, width)
        kernel = init(kernel)
        kernel = kernel.repeat(upscale_factor ** 2, 1, 1, 1)
        tensor.weight.data.copy_(kernel)

    def forward(self, x):
        x = self.conv(x)
        x = self.act_block(x)
        return x


class Projector_UpSampleing(nn.Module):
    def __init__(self, in_ch, out_ch, scale_factor):
        super().__init__()
        self.out_ch = out_ch
        self.block = UpSamplingBlock3(in_ch, out_ch, scale_factor, ratio=2)

    def forward(self, x):
        B, N, D = x.shape
        HW = math.isqrt(N)
        x = x.permute(0, 2, 1).reshape(B, D, HW, HW).contiguous()
        x = self.block(x)
        x = x.reshape(B, self.out_ch, -1).permute(0, 2, 1).contiguous()
        return x


# CUE
class ChangeEncoder_CUE(nn.Module):
    """Change Encoder with Calculator-Updater-Encoder blocks (fixed gate/rms_share/ddsc)."""

    def __init__(self, depth, in_ch, out_ch, dropout=0., rank=2):
        super().__init__()
        self.depth = depth

        self.projs = nn.ModuleList([
            Projector_UpSampleing(in_ch, out_ch, scale_factor=2)  # token 16x16 -> 32x32
            for _ in range(depth)
        ])

        self.blocks = nn.ModuleList([
            Block(ch=out_ch, kernel_size=3, dropout=dropout, rank=rank)
            for _ in range(depth)
        ])

    def forward(self, xc, yc, xts, yts):
        # xc [B, N, D]
        # yc [B, N, D]
        # xts [L, B, N, D]
        # yts [L, B, N, D]

        dx, dy = xc, yc  # [B, N, D]
        for i in range(self.depth):
            z = torch.cat([xts[i], yts[i]], dim=0)
            z = self.projs[i](z)
            x, y = torch.chunk(z, 2, dim=0)
            dx, dy = self.blocks[i](dx, dy, x, y)

        return dx, dy


class ViTDecoderx3(nn.Module):
    def __init__(self, ch, depth, rank=2):
        super().__init__()
        out_ch = max(ch // 2, 384)  # 384

        self.change_encoder = ChangeEncoder_CUE(
            depth=depth,
            in_ch=ch,
            out_ch=out_ch,
            dropout=0.1,
            rank=rank,
        )

        chs = np.linspace(out_ch, out_ch // 4, 4, dtype=int).tolist()  # [384, 288, 192, 96]

        self.up0 = UpSamplingBlock3(chs[0], chs[1], ratio=1)
        self.up1 = UpSamplingBlock3(chs[1], chs[2], ratio=1)
        self.up2 = UpSamplingBlock3(chs[2], chs[3], ratio=1)

        # binary sigmoid head (1 channel)
        self.head = nn.Sequential(
            nn.Conv2d(chs[3], chs[3], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(chs[3]),
            nn.GELU(),
            nn.Conv2d(chs[3], 1, kernel_size=1, stride=1, padding=0, bias=True)
        )

    def forward(self, *args):
        dx, dy = self.change_encoder(*args)  # [B*2, N, D]
        out = torch.cat([dx, dy], dim=0)

        B, N, D = out.shape
        H = W = math.isqrt(N)
        out = out.permute(0, 2, 1).reshape(B, D, H, W).contiguous()

        out = self.up0(out)  # x2
        out = F.dropout2d(out, p=0.1, training=self.training)
        out = self.up1(out)  # x2
        out = F.dropout2d(out, p=0.1, training=self.training)
        out = self.up2(out)  # x2
        out = F.dropout2d(out, p=0.1, training=self.training)

        x, y = torch.chunk(out, 2, dim=0)
        out = x + y  # binary: fuse the two branches by summation
        out = self.head(out)
        return out


class Stem(nn.Module):
    """High-resolution shallow feature extractor, fixed output resolution 1/8 (256 -> 32)."""

    def __init__(self, out_ch):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(3, out_ch // 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch // 4),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(out_ch // 4, out_ch // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch // 2),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(out_ch // 2, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        # proj is identity at res='1/8'
        self.proj = nn.Identity()

    def forward(self, x, y):
        h = torch.cat([x, y], dim=0)

        h = self.stage1(h)  # [2B, C/4, H/2, W/2]
        h = self.stage2(h)  # [2B, C/2, H/4, W/4]
        h = self.stage3(h)  # [2B, C,   H/8, W/8]

        h = self.proj(h)

        h = h.flatten(2).transpose(1, 2)
        x, y = torch.chunk(h, 2, dim=0)
        return x, y
