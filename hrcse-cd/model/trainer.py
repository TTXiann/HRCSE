import torch.nn as nn

from model.encoder import DINOv3_Transformer
from model.decoder import Stem, ViTDecoderx3
from model.utils import weight_init


class CDModel(nn.Module):
    """HRCSE-CD (Difference-Centric Network, t2 variant): frozen DINOv3 backbone + Adapter + Stem + ViTDecoderx3.

    Fixed structure:
      - DINOv3_Transformer(version, n_enc, ft)  frozen backbone with trainable adapters inserted
      - Stem(out_ch=max(dim//2, 384))           high-resolution shallow features (1/8)
      - ViTDecoderx3 containing ChangeEncoder_CUE(depth=n_enc, rank=RANK)
        (fixed gate updater / rms_share normalization / DDSC_K encoder unit, see model/decoder.py)
      - binary sigmoid head (1 channel)
    """

    def __init__(self, version='small', n_enc=4, ft=True, rank=2):
        super().__init__()
        self.encoder = DINOv3_Transformer(version, n_enc, ft)
        backbone_dim = self.encoder.dim

        self.stem = Stem(max(backbone_dim // 2, 384))
        self.decoder = ViTDecoderx3(backbone_dim, n_enc, rank=rank)

        self.decoder.apply(weight_init)

    def forward(self, x, y):
        xc, yc = self.stem(x, y)
        xs, ys = self.encoder(x, y)
        pred = self.decoder(xc, yc, xs, ys)
        return pred

    def set_finetune(self, finetune: bool = False):
        for n, p in self.encoder.named_parameters():
            if 'caa' in n or 'trainable' in n:
                p.requires_grad = True
            else:
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        for name, module in self.encoder.named_modules():
            if "caa" in name or 'trainable' in name:
                module.train(mode)
            else:
                module.eval()
        return self
