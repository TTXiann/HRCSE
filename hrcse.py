"""
HRCSE: High-Resolution Change Saliency Encoder
==============================================
Self-contained standalone model file for remote sensing image change detection.
Architecture: DINOv3_Transformer encoder + Stem + ViTDecoderx3 (CUE) decoder.

Usage:
    model = HRCSE(model_name='base', depth=4, ft=False)
    model.load_state_dict(torch.load('your_checkpoint.pth'))
    model.eval()
    x = torch.randn(1, 3, 256, 256)  # pre-change image
    y = torch.randn(1, 3, 256, 256)  # post-change image
    pred = model(x, y)               # [1, 1, 256, 256] change map
"""

import logging
import math
from functools import partial
from typing import Any, Callable, List, Optional, Tuple, Union, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init
from einops import rearrange
from torch import Tensor

# =============================================================================
# Section 0: torch._dynamo config (from dinov3/layers/block.py)
# =============================================================================
try:
    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.accumulated_cache_size_limit = 1024
except Exception:
    pass

# =============================================================================
# Section 1: DINOv3 utils (from model/dinov3/utils/utils.py)
# =============================================================================

def cat_keep_shapes(x_list: List[Tensor]) -> Tuple[Tensor, List[Tuple[int]], List[int]]:
    shapes = [x.shape for x in x_list]
    num_tokens = [x.select(dim=-1, index=0).numel() for x in x_list]
    flattened = torch.cat([x.flatten(0, -2) for x in x_list])
    return flattened, shapes, num_tokens


def uncat_with_shapes(flattened: Tensor, shapes: List[Tuple[int]], num_tokens: List[int]) -> List[Tensor]:
    outputs_splitted = torch.split_with_sizes(flattened, num_tokens, dim=0)
    shapes_adjusted = [shape[:-1] + torch.Size([flattened.shape[-1]]) for shape in shapes]
    outputs_reshaped = [o.reshape(shape) for o, shape in zip(outputs_splitted, shapes_adjusted)]
    return outputs_reshaped


def named_apply(
    fn: Callable,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = ".".join((name, child_name)) if name else child_name
        named_apply(fn=fn, module=child_module, name=child_name, depth_first=depth_first, include_root=True)
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


# =============================================================================
# Section 2: DINOv3 layers
# =============================================================================

# --- rope_position_encoding.py ---

class RopePositionEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: float | None = None,
        jitter_coords: float | None = None,
        rescale_coords: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        assert embed_dim % (4 * num_heads) == 0
        both_periods = min_period is not None and max_period is not None
        if (base is None and not both_periods) or (base is not None and both_periods):
            raise ValueError("Either `base` or `min_period`+`max_period` must be provided.")

        D_head = embed_dim // num_heads
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = D_head
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords
        self.dtype = dtype
        self.register_buffer(
            "periods",
            torch.empty(D_head // 4, device=device, dtype=dtype),
            persistent=True,
        )
        self._init_weights()

    def forward(self, *, H: int, W: int) -> tuple[Tensor, Tensor]:
        device = self.periods.device
        dtype = self.dtype
        dd = {"device": device, "dtype": dtype}

        if self.normalize_coords == "max":
            max_HW = max(H, W)
            coords_h = torch.arange(0.5, H, **dd) / max_HW
            coords_w = torch.arange(0.5, W, **dd) / max_HW
        elif self.normalize_coords == "min":
            min_HW = min(H, W)
            coords_h = torch.arange(0.5, H, **dd) / min_HW
            coords_w = torch.arange(0.5, W, **dd) / min_HW
        elif self.normalize_coords == "separate":
            coords_h = torch.arange(0.5, H, **dd) / H
            coords_w = torch.arange(0.5, W, **dd) / W
        else:
            raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
        coords = coords.flatten(0, 1)
        coords = 2.0 * coords - 1.0

        if self.training and self.shift_coords is not None:
            shift_hw = torch.empty(2, **dd).uniform_(-self.shift_coords, self.shift_coords)
            coords += shift_hw[None, :]

        if self.training and self.jitter_coords is not None:
            jitter_max = np.log(self.jitter_coords)
            jitter_min = -jitter_max
            jitter_hw = torch.empty(2, **dd).uniform_(jitter_min, jitter_max).exp()
            coords *= jitter_hw[None, :]

        if self.training and self.rescale_coords is not None:
            rescale_max = np.log(self.rescale_coords)
            rescale_min = -rescale_max
            rescale_hw = torch.empty(1, **dd).uniform_(rescale_min, rescale_max).exp()
            coords *= rescale_hw

        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2)
        angles = angles.tile(2)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        return (sin, cos)

    def _init_weights(self):
        device = self.periods.device
        dtype = self.dtype
        if self.base is not None:
            periods = self.base ** (
                2 * torch.arange(self.D_head // 4, device=device, dtype=dtype) / (self.D_head // 2)
            )
        else:
            base = self.max_period / self.min_period
            exponents = torch.linspace(0, 1, self.D_head // 4, device=device, dtype=dtype)
            periods = base**exponents
            periods = periods / base
            periods = periods * self.max_period
        self.periods.data = periods


# --- rms_norm.py ---

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        nn.init.constant_(self.weight, 1)

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


# --- layer_scale.py ---

class LayerScale(nn.Module):
    def __init__(
        self,
        dim: int,
        init_values: Union[float, Tensor] = 1e-5,
        inplace: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.empty(dim, device=device))
        self.init_values = init_values

    def reset_parameters(self):
        nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


# --- patch_embed.py ---

def make_2tuple(x):
    if isinstance(x, tuple):
        assert len(x) == 2
        return x
    assert isinstance(x, int)
    return (x, x)


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Callable | None = None,
        flatten_embedding: bool = True,
    ) -> None:
        super().__init__()
        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)
        patch_grid_size = (image_HW[0] // patch_HW[0], image_HW[1] // patch_HW[1])

        self.img_size = image_HW
        self.patch_size = patch_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.flatten_embedding = flatten_embedding

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        _, _, H, W = x.shape
        x = self.proj(x)
        H, W = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)
        return x

    def reset_parameters(self):
        k = 1 / (self.in_chans * (self.patch_size[0] ** 2))
        nn.init.uniform_(self.proj.weight, -math.sqrt(k), math.sqrt(k))
        if self.proj.bias is not None:
            nn.init.uniform_(self.proj.bias, -math.sqrt(k), math.sqrt(k))


# --- attention.py ---

def rope_rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    return (x * cos) + (rope_rotate_half(x) * sin)


class LinearKMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer("bias_mask", torch.full_like(self.bias, fill_value=math.nan))

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = self.bias * self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        return F.linear(input, self.weight, masked_bias)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(self, q: Tensor, k: Tensor, rope: Tensor | Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        rope_dtype = sin.dtype
        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)
        N = q.shape[-2]
        prefix = N - sin.shape[-2]
        assert prefix >= 0
        q_prefix = q[:, :, :prefix, :]
        q = rope_apply(q[:, :, prefix:, :], sin, cos)
        q = torch.cat((q_prefix, q), dim=-2)
        k_prefix = k[:, :, :prefix, :]
        k = rope_apply(k[:, :, prefix:, :], sin, cos)
        k = torch.cat((k_prefix, k), dim=-2)
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)
        return q, k

    def forward(self, x: Tensor, attn_bias=None, rope: Tensor = None) -> Tensor:
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_list(self, x_list, attn_bias=None, rope_list=None) -> List[Tensor]:
        assert len(x_list) == len(rope_list)
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        qkv_flat = self.qkv(x_flat)
        qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
        att_out = []
        for _, (qkv, _, rope) in enumerate(zip(qkv_list, shapes, rope_list)):
            att_out.append(self.compute_attention(qkv, attn_bias=attn_bias, rope=rope))
        x_flat, shapes, num_tokens = cat_keep_shapes(att_out)
        x_flat = self.proj(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope=None) -> Tensor:
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features

        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2)
        return x.reshape([B, N, C])


# --- ffn_layers.py ---

class ListForwardMixin(object):
    def forward(self, x: Tensor):
        raise NotImplementedError

    def forward_list(self, x_list: List[Tensor]) -> List[Tensor]:
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        x_flat = self.forward(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)


class Mlp(nn.Module, ListForwardMixin):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias, device=device)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias, device=device)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwiGLUFFN(nn.Module, ListForwardMixin):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Optional[Callable[..., nn.Module]] = None,
        drop: float = 0.0,
        bias: bool = True,
        align_to: int = 8,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        d = int(hidden_features * 2 / 3)
        swiglu_hidden_features = d + (-d % align_to)
        self.w1 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w2 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w3 = nn.Linear(swiglu_hidden_features, out_features, bias=bias, device=device)

    def forward(self, x: Tensor) -> Tensor:
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)


# --- block.py ---

class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values=None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = SelfAttention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias,
            attn_drop=attn_drop, proj_drop=drop, mask_k_bias=mask_k_bias, device=device,
        )
        self.ls1 = LayerScale(dim, init_values=init_values, device=device) if init_values else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * ffn_ratio)
        self.mlp = ffn_layer(
            in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer,
            drop=drop, bias=ffn_bias, device=device,
        )
        self.ls2 = LayerScale(dim, init_values=init_values, device=device) if init_values else nn.Identity()
        self.sample_drop_ratio = drop_path

    @staticmethod
    def _maybe_index_rope(rope: tuple[Tensor, Tensor] | None, indices: Tensor) -> tuple[Tensor, Tensor] | None:
        if rope is None:
            return None
        sin, cos = rope
        assert sin.ndim == cos.ndim
        if sin.ndim == 4:
            return sin[indices], cos[indices]
        else:
            return sin, cos

    def _forward_list(self, x_list: List[Tensor], rope_list=None) -> List[Tensor]:
        b_list = [x.shape[0] for x in x_list]
        sample_subset_sizes = [max(int(b * (1 - self.sample_drop_ratio)), 1) for b in b_list]
        residual_scale_factors = [b / sample_subset_size for b, sample_subset_size in zip(b_list, sample_subset_sizes)]

        if self.training and self.sample_drop_ratio > 0.0:
            indices_1_list = [
                (torch.randperm(b, device=x.device))[:sample_subset_size]
                for x, b, sample_subset_size in zip(x_list, b_list, sample_subset_sizes)
            ]
            x_subset_1_list = [x[indices_1] for x, indices_1 in zip(x_list, indices_1_list)]
            if rope_list is not None:
                rope_subset_list = [
                    self._maybe_index_rope(rope, indices_1) for rope, indices_1 in zip(rope_list, indices_1_list)
                ]
            else:
                rope_subset_list = rope_list

            flattened, shapes, num_tokens = cat_keep_shapes(x_subset_1_list)
            norm1 = uncat_with_shapes(self.norm1(flattened), shapes, num_tokens)
            residual_1_list = self.attn.forward_list(norm1, rope_list=rope_subset_list)

            x_attn_list = [
                torch.index_add(x, dim=0, source=self.ls1(residual_1), index=indices_1, alpha=residual_scale_factor)
                for x, residual_1, indices_1, residual_scale_factor in zip(
                    x_list, residual_1_list, indices_1_list, residual_scale_factors
                )
            ]

            indices_2_list = [
                (torch.randperm(b, device=x.device))[:sample_subset_size]
                for x, b, sample_subset_size in zip(x_list, b_list, sample_subset_sizes)
            ]
            x_subset_2_list = [x[indices_2] for x, indices_2 in zip(x_attn_list, indices_2_list)]
            flattened, shapes, num_tokens = cat_keep_shapes(x_subset_2_list)
            norm2_flat = self.norm2(flattened)
            norm2_list = uncat_with_shapes(norm2_flat, shapes, num_tokens)
            residual_2_list = self.mlp.forward_list(norm2_list)

            x_ffn = [
                torch.index_add(x_attn, dim=0, source=self.ls2(residual_2), index=indices_2, alpha=residual_scale_factor)
                for x_attn, residual_2, indices_2, residual_scale_factor in zip(
                    x_attn_list, residual_2_list, indices_2_list, residual_scale_factors
                )
            ]
        else:
            x_out = []
            for x, rope in zip(x_list, rope_list):
                x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
                x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))
                x_out.append(x_ffn)
            x_ffn = x_out

        return x_ffn

    def forward(self, x_or_x_list, rope_or_rope_list=None) -> List[Tensor]:
        if isinstance(x_or_x_list, Tensor):
            return self._forward_list([x_or_x_list], rope_list=[rope_or_rope_list])[0]
        elif isinstance(x_or_x_list, list):
            if rope_or_rope_list is None:
                rope_or_rope_list = [None for x in x_or_x_list]
            return self._forward_list(x_or_x_list, rope_list=rope_or_rope_list)
        else:
            raise AssertionError


# =============================================================================
# Section 3: DINOv3 VisionTransformer (from vision_transformer.py)
# =============================================================================

logger = logging.getLogger("dinov3")

ffn_layer_dict = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": partial(SwiGLUFFN, align_to=32),
    "swiglu64": partial(SwiGLUFFN, align_to=64),
    "swiglu128": partial(SwiGLUFFN, align_to=128),
}

norm_layer_dict = {
    "layernorm": partial(nn.LayerNorm, eps=1e-6),
    "layernormbf16": partial(nn.LayerNorm, eps=1e-5),
    "rmsnorm": RMSNorm,
}

dtype_dict = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def init_weights_vit(module: nn.Module, name: str = ""):
    if isinstance(module, nn.Linear):
        torch.nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        if hasattr(module, "bias_mask") and module.bias_mask is not None:
            o = module.out_features
            module.bias_mask.fill_(1)
            module.bias_mask[o // 3 : 2 * o // 3].fill_(0)
    if isinstance(module, nn.LayerNorm):
        module.reset_parameters()
    if isinstance(module, LayerScale):
        module.reset_parameters()
    if isinstance(module, PatchEmbed):
        module.reset_parameters()
    if isinstance(module, RMSNorm):
        module.reset_parameters()


class DinoVisionTransformer(nn.Module):
    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        pos_embed_rope_base: float = 100.0,
        pos_embed_rope_min_period: float | None = None,
        pos_embed_rope_max_period: float | None = None,
        pos_embed_rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        pos_embed_rope_shift_coords: float | None = None,
        pos_embed_rope_jitter_coords: float | None = None,
        pos_embed_rope_rescale_coords: float | None = None,
        pos_embed_rope_dtype: str = "bf16",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        layerscale_init: float | None = None,
        norm_layer: str = "layernorm",
        ffn_layer: str = "mlp",
        ffn_bias: bool = True,
        proj_bias: bool = True,
        n_storage_tokens: int = 0,
        mask_k_bias: bool = False,
        untie_cls_and_patch_norms: bool = False,
        untie_global_and_local_cls_norm: bool = False,
        device: Any | None = None,
        **ignored_kwargs,
    ):
        super().__init__()
        if len(ignored_kwargs) > 0:
            logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs

        norm_layer_cls = norm_layer_dict[norm_layer]

        self.num_features = self.embed_dim = embed_dim
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim, flatten_embedding=False,
        )

        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))
        self.n_storage_tokens = n_storage_tokens
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(torch.empty(1, n_storage_tokens, embed_dim, device=device))

        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim, num_heads=num_heads, base=pos_embed_rope_base,
            min_period=pos_embed_rope_min_period, max_period=pos_embed_rope_max_period,
            normalize_coords=pos_embed_rope_normalize_coords,
            shift_coords=pos_embed_rope_shift_coords,
            jitter_coords=pos_embed_rope_jitter_coords,
            rescale_coords=pos_embed_rope_rescale_coords,
            dtype=dtype_dict[pos_embed_rope_dtype], device=device,
        )

        ffn_layer_cls = ffn_layer_dict[ffn_layer]
        ffn_ratio_sequence = [ffn_ratio] * depth
        blocks_list = [
            SelfAttentionBlock(
                dim=embed_dim, num_heads=num_heads, ffn_ratio=ffn_ratio_sequence[i],
                qkv_bias=qkv_bias, proj_bias=proj_bias, ffn_bias=ffn_bias,
                drop_path=drop_path_rate, norm_layer=norm_layer_cls,
                act_layer=nn.GELU, ffn_layer=ffn_layer_cls,
                init_values=layerscale_init, mask_k_bias=mask_k_bias, device=device,
            )
            for i in range(depth)
        ]

        self.chunked_blocks = False
        self.blocks = nn.ModuleList(blocks_list)
        self.norm = norm_layer_cls(embed_dim)

        self.untie_cls_and_patch_norms = untie_cls_and_patch_norms
        if untie_cls_and_patch_norms:
            self.cls_norm = norm_layer_cls(embed_dim)
        else:
            self.cls_norm = None

        self.untie_global_and_local_cls_norm = untie_global_and_local_cls_norm
        if untie_global_and_local_cls_norm:
            self.local_cls_norm = norm_layer_cls(embed_dim)
        else:
            self.local_cls_norm = None
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim, device=device))

    def init_weights(self):
        self.rope_embed._init_weights()
        nn.init.normal_(self.cls_token, std=0.02)
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        named_apply(init_weights_vit, self)

    def prepare_tokens_with_masks(self, x: Tensor, masks=None) -> Tuple[Tensor, Tuple[int]]:
        x = self.patch_embed(x)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)

        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
            cls_token = self.cls_token
        else:
            cls_token = self.cls_token + 0 * self.mask_token
        if self.n_storage_tokens > 0:
            storage_tokens = self.storage_tokens
        else:
            storage_tokens = torch.empty(1, 0, cls_token.shape[-1], dtype=cls_token.dtype, device=cls_token.device)

        x = torch.cat([cls_token.expand(B, -1, -1), storage_tokens.expand(B, -1, -1), x], dim=1)
        return x, (H, W)


def vit_small(patch_size=16, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size, embed_dim=384, depth=12, num_heads=6, **kwargs,
    )
    return model


def vit_base(patch_size=16, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size, embed_dim=768, depth=12, num_heads=12, **kwargs,
    )
    return model


def vit_large(patch_size=16, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size, embed_dim=1024, depth=24, num_heads=16, ffn_ratio=4, **kwargs,
    )
    return model


# =============================================================================
# Section 4: Adapter + DINOv3_Transformer (from model/encoder.py)
# =============================================================================

class Adapter(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.down = nn.Linear(dim, hidden_dim, bias=False)
        self.act = nn.GELU()
        self.up = nn.Linear(hidden_dim, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        residual = x
        x = self.down(x)
        x = self.act(x)
        x = self.up(x)
        return residual + x


class DINOv3_Transformer(nn.Module):
    def __init__(self, model_name, depth=4, ft=False):
        super().__init__()
        self.ft = ft

        if model_name == 'small':
            self.model = vit_small(
                drop_path_rate=0.0, layerscale_init=1.0e-5, ffn_layer='mlp',
                mask_k_bias=True, n_storage_tokens=4, pos_embed_rope_base=100.0,
                pos_embed_rope_normalize_coords='separate')
            ckpt = ''
            self.dims = 384
            self.adapter_layers = np.arange(12)
            if depth == 4:
                self.hook_layers = [2, 5, 8, 11]
            elif depth == 3:
                self.hook_layers = [3, 7, 11]
            elif depth == 2:
                self.hook_layers = [5, 11]
            elif depth == 1:
                self.hook_layers = [11]
            elif depth == 6:
                self.hook_layers = [1, 3, 5, 7, 9, 11]
            else:
                raise ValueError(f'Unsupported depth: {depth}')

        elif model_name == 'base':
            self.model = vit_base(
                drop_path_rate=0.0, layerscale_init=1.0e-5, ffn_layer='mlp',
                mask_k_bias=True, n_storage_tokens=4, pos_embed_rope_base=100.0,
                pos_embed_rope_normalize_coords='separate')
            ckpt = ''
            self.dims = 768
            if depth == 4:
                self.hook_layers = [2, 5, 8, 11]
            elif depth == 3:
                self.hook_layers = [3, 7, 11]
            elif depth == 2:
                self.hook_layers = [5, 11]
            elif depth == 1:
                self.hook_layers = [11]
            else:
                self.hook_layers = [3, 7, 11]
            self.adapter_layers = np.arange(12)

        elif model_name == 'large':
            self.model = vit_large(
                drop_path_rate=0.0, layerscale_init=1.0e-5, ffn_layer='mlp',
                mask_k_bias=True, n_storage_tokens=4, pos_embed_rope_base=100.0,
                pos_embed_rope_normalize_coords='separate')
            ckpt = ''
            self.dims = 1024
            if depth == 4:
                self.hook_layers = [5, 11, 17, 23]
            elif depth == 3:
                self.hook_layers = [7, 15, 23]
            elif depth == 2:
                self.hook_layers = [11, 23]
            elif depth == 1:
                self.hook_layers = [23]
            else:
                self.hook_layers = [7, 15, 23]
            self.adapter_layers = np.arange(24)

        else:
            raise ValueError(f'Unsupported DINOv3 model_name: {model_name}')

        if ckpt:
            msg = self.model.load_state_dict(torch.load(ckpt, map_location='cpu'), strict=True)
            print('backbone load', msg)
        else:
            print('backbone: no pretrained checkpoint provided, using random init')
        print('DINOv3 backbone:', model_name)
        print('hook_layers:', self.hook_layers)

        self.num_prefix_tokens = 5

        # -------- Adapter --------
        if ft:
            self.trainable_adapters = nn.ModuleList()
            for _ in self.adapter_layers:
                self.trainable_adapters.append(Adapter(dim=self.dims, hidden_dim=self.dims // 16))

    def forward(self, x, y, multi_layer=True):
        imgs = torch.cat([x, y], dim=0)  # [2B, 3, H, W]
        tokens, rope = self.model.prepare_tokens_with_masks(imgs, None)
        rope_sincos = self.model.rope_embed(H=rope[0], W=rope[1])

        if multi_layer:
            outs = []

        for i, layer in enumerate(self.model.blocks):
            tokens = layer(tokens, rope_sincos)  # [2B, N_total, D]

            # -------- Adapter --------
            if self.ft and i in self.adapter_layers:
                prefix = tokens[:, :self.num_prefix_tokens]
                non_prefix = tokens[:, self.num_prefix_tokens:]
                non_prefix = self.trainable_adapters[i](non_prefix)
                tokens = torch.cat([prefix, non_prefix], dim=1)

            if multi_layer and i in self.hook_layers:
                outs.append(tokens)

        if multi_layer:
            outs = torch.stack(outs, dim=0)[:, :, self.num_prefix_tokens:]
            outs_x, outs_y = torch.chunk(outs, 2, dim=1)  # [L, B, N, D]
            return outs_x, outs_y
        else:
            x_last, y_last = torch.chunk(tokens[:, self.num_prefix_tokens:], 2, dim=0)
            return x_last, y_last


# =============================================================================
# Section 5: Decoder components (from model/decoder.py)
# =============================================================================

# --- Normalization ---

class RMSNorm_share_1d(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps

    def rms(self, x, y):
        z = (x + y) / 2.0
        rms = torch.rsqrt(torch.mean(z.pow(2), dim=-1, keepdim=True) + self.eps)
        return rms

    def forward(self, x, y):
        rms = self.rms(x, y)
        x_norm = x * rms
        y_norm = y * rms
        return x_norm, y_norm


# --- Updater ---

class Gate(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Linear(ch, ch)
        self.sigmoid = nn.Sigmoid()

    def forward(self, a, b):
        z = torch.stack([a, -b], dim=1)
        g = self.fc(z).sum(dim=1)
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


# --- UpSampling ---

class UpSamplingBlock(nn.Module):
    def __init__(self, in_ch, out_ch, scale_factor=2, ratio=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch * scale_factor * scale_factor // ratio,
            kernel_size=1, stride=1, padding=0, bias=False)
        self.act_block = nn.Sequential(
            nn.PixelShuffle(scale_factor),
            nn.Conv2d(out_ch // ratio, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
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


# --- Calculator, DDSC_K, EncoderLayer, Block ---

class Calculator(nn.Module):
    def __init__(self, ch, rank):
        super().__init__()
        self.norm = RMSNorm_share_1d(ch)
        self.proj_x = nn.Linear(ch, rank * 3, bias=False)
        self.proj_y = nn.Linear(ch, rank * 3, bias=False)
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
        inter = torch.cat([SUM, SUB, MUL], dim=-1)
        g = self.gate_mlp(inter)
        dx = x * g
        dy = y * g
        return dx, dy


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
        self._init_weights()

    def forward(self, g):
        B, D, H, W = g.shape
        out = self.adapter(g)
        size_beta1 = self.rank * D
        size_beta2 = self.rank * self.k2
        beta_1, beta_2 = out.split([size_beta1, size_beta2], dim=-1)
        beta_1 = beta_1.view(B, self.rank, D)
        beta_2 = beta_2.view(B, self.rank, self.k2)
        beta = torch.einsum("brd,brk->bdk", beta_1, beta_2)
        beta = beta.view(B * D, 1, self.kernel_size, self.kernel_size)
        return beta

    def _init_weights(self):
        with torch.no_grad():
            last_linear = self.adapter[-1]
            gain = 1.0 / (self.rank ** 0.25)
            nn.init.xavier_uniform_(last_linear.weight, gain=gain)


class DDSC_K(nn.Module):
    def __init__(self, ch, kernel_size, rank=2):
        super().__init__()
        self.padding = kernel_size // 2
        self.static_conv = nn.Conv2d(
            ch, ch, kernel_size=kernel_size, padding=self.padding, groups=ch, bias=False)
        self.dynamic_kernel_generator = RankRDynamicKernel(
            ch=ch, kernel_size=kernel_size, rank=rank)
        self.pwc = nn.Conv2d(ch, ch, 1, bias=False)
        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x, g):
        B, N, D = x.shape
        H = W = math.isqrt(N)
        x_2d = rearrange(x, 'b (h w) d -> b d h w', b=B, h=H, w=W, d=D).contiguous()
        g_2d = rearrange(g, 'b (h w) d -> b d h w', b=B, h=H, w=W, d=D).contiguous()
        dynamic_kernel = self.dynamic_kernel_generator(g_2d)
        x_reshaped = x_2d.reshape(1, -1, H, W)
        dynamic_out = F.conv2d(
            x_reshaped, weight=dynamic_kernel, padding=1, groups=B * D).reshape(B, D, H, W)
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
        self.u1 = Updater(ch, dropout=dropout)
        self.u2 = Updater(ch, dropout=dropout)
        self.e = EncoderLayer(ch, kernel_size, rank=rank)

    def forward(self, prev_dx, prev_dy, x, y):
        dx, dy = self.c(x, y)
        dx = self.u1(dx, prev_dx)
        dy = self.u2(dy, prev_dy)
        dx, dy = self.e(dx, dy)
        return dx, dy


# --- Projector, ChangeEncoder_CUE, ViTDecoderx3, Stem ---

class Projector_UpSampleing(nn.Module):
    def __init__(self, in_ch, out_ch, scale_factor=2):
        super().__init__()
        self.out_ch = out_ch
        self.block = UpSamplingBlock(in_ch, out_ch, scale_factor, ratio=2)

    def forward(self, x):
        B, N, D = x.shape
        HW = math.isqrt(N)
        x = x.permute(0, 2, 1).reshape(B, D, HW, HW).contiguous()
        x = self.block(x)
        x = x.reshape(B, self.out_ch, -1).permute(0, 2, 1).contiguous()
        return x


class ChangeEncoder_CUE(nn.Module):
    def __init__(self, depth, in_ch, out_ch, dropout, proj_up=True, rank=2):
        super().__init__()
        self.depth = depth

        self.projs = nn.ModuleList([
            Projector_UpSampleing(in_ch, out_ch) if proj_up else nn.Linear(in_ch, out_ch)
            for i in range(depth)
        ])

        self.blocks = nn.ModuleList()
        for i in range(depth):
            layer = Block(
                ch=out_ch, kernel_size=3, dropout=dropout, rank=rank,
            )
            self.blocks.append(layer)

    def forward(self, xc, yc, xts, yts):
        dx, dy = xc, yc
        for i in range(self.depth):
            z = torch.cat([xts[i], yts[i]], dim=0)
            z = self.projs[i](z)
            x, y = torch.chunk(z, 2, dim=0)
            dx, dy = self.blocks[i](dx, dy, x, y)
        return dx, dy


class ViTDecoderx3(nn.Module):
    def __init__(self, ch, depth, num_class=1, rank=2):
        super().__init__()

        out_ch = max(ch // 2, 384)

        self.change_encoder = ChangeEncoder_CUE(
            depth=depth, in_ch=ch, out_ch=out_ch, dropout=0.1,
            proj_up=True, rank=rank,
        )

        chs = np.linspace(out_ch, out_ch // 4, 4, dtype=int).tolist()
        print(chs)

        self.up0 = UpSamplingBlock(chs[0], chs[1], ratio=1)
        self.up1 = UpSamplingBlock(chs[1], chs[2], ratio=1)
        self.up2 = UpSamplingBlock(chs[2], chs[3], ratio=1)

        self.head = nn.Sequential(
            nn.Conv2d(chs[3], chs[3], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(chs[3]),
            nn.GELU(),
            nn.Conv2d(chs[3], num_class, kernel_size=1, stride=1, padding=0, bias=True)
        )

    def forward(self, *args):
        dx, dy = self.change_encoder(*args)

        out = torch.cat([dx, dy], dim=0)

        B, N, D = out.shape
        H = W = math.isqrt(N)
        out = out.permute(0, 2, 1).reshape(B, D, H, W).contiguous()

        out = self.up0(out)
        out = F.dropout2d(out, p=0.1, training=self.training)
        out = self.up1(out)
        out = F.dropout2d(out, p=0.1, training=self.training)
        out = self.up2(out)
        out = F.dropout2d(out, p=0.1, training=self.training)

        x, y = torch.chunk(out, 2, dim=0)
        out = x + y
        out = self.head(out)

        if out.shape[-2:] != (256, 256):
            out = F.interpolate(out, size=(256, 256), mode='bilinear', align_corners=False)

        return out


class Stem(nn.Module):
    def __init__(self, in_ch, out_ch, pool=False):
        super().__init__()
        self.pool = pool
        self.dim = out_ch
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 4, kernel_size=4, stride=2, padding=1, bias=False),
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

    def forward(self, x, y):
        h = torch.cat([x, y], dim=0)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        if self.pool:
            h = F.avg_pool2d(h, kernel_size=2, stride=2)
        h = h.flatten(2).transpose(1, 2)
        x, y = torch.chunk(h, 2, dim=0)
        return x, y


# =============================================================================
# Section 6: weight_init (from model/utils.py)
# =============================================================================

def weight_init(m):
    if isinstance(m, (nn.ConvTranspose2d, nn.Conv2d, nn.Linear)):
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
        if hasattr(m, 'weight') and m.weight is not None:
            nn.init.ones_(m.weight)
        if hasattr(m, 'bias') and m.bias is not None:
            nn.init.zeros_(m.bias)


# =============================================================================
# Section 7: HRCSE — top-level wrapper
# =============================================================================

class HRCSE(nn.Module):
    """
    HRCSE: High-Resolution Change Saliency Encoder.

    Args:
        model_name: 'small' | 'base' | 'large'
        depth: number of encoder hook layers (default 4)
        ft: whether to add trainable adapters in the backbone (default False)
        rank: DDSC_K rank for decoder (default 2)

    Forward:
        x: [B, 3, H, W]  pre-change image
        y: [B, 3, H, W]  post-change image
        returns: [B, 1, 256, 256] change probability map
    """

    def __init__(self, model_name='base', depth=4, ft=False, rank=2):
        super().__init__()

        self.encoder = DINOv3_Transformer(model_name, depth=depth, ft=ft)
        backbone_dim = self.encoder.dims
        self.stem = Stem(3, max(backbone_dim // 2, 384))
        self.decoder = ViTDecoderx3(
            backbone_dim, depth, num_class=1, rank=rank,
        )
        self.decoder.apply(weight_init)

    def forward(self, x, y):
        xc, yc = self.stem(x, y)
        xs, ys = self.encoder(x, y)
        pred = self.decoder(xc, yc, xs, ys)
        return pred

    def set_finetune(self):
        """Freeze backbone, keep adapter + stem + decoder trainable."""
        for n, p in self.encoder.named_parameters():
            if 'trainable' in n:
                p.requires_grad = True
            else:
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        for name, module in self.encoder.named_modules():
            if "trainable" in name:
                module.train(mode)
            else:
                module.eval()
        return self


# =============================================================================
# Quick test
# =============================================================================

if __name__ == '__main__':
    import sys

    model_name = sys.argv[1] if len(sys.argv) > 1 else 'base'
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    print(f"Creating HRCSE(model_name='{model_name}', depth={depth})...")
    model = HRCSE(model_name=model_name, depth=depth, ft=False)
    model.eval()

    x = torch.randn(1, 3, 256, 256)
    y = torch.randn(1, 3, 256, 256)

    with torch.no_grad():
        pred = model(x, y)

    print(f"Input:  x={x.shape}, y={y.shape}")
    print(f"Output: pred={pred.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {total_params/1e6:.1f}M total, {trainable_params/1e6:.1f}M trainable")
    print("Done!")