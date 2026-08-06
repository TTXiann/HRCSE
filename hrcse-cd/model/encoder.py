import torch
import torch.nn as nn
import torch.nn.init as init
import numpy as np


class Adapter(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.down = nn.Linear(dim, hidden_dim, bias=False)
        self.act = nn.GELU()
        self.up = nn.Linear(hidden_dim, dim, bias=False)
        self._reset_parameters()

    def _reset_parameters(self):
        init.zeros_(self.up.weight)
        
    def forward(self, x):
        residual = x
        x = self.down(x)
        x = self.act(x)
        x = self.up(x)
        return residual + x


class DINOv3_Transformer(nn.Module):
    def __init__(self, model_name, depth=4, ft=False):
        super().__init__() 
        from model.dinov3.vision_transformer import vit_base, vit_small
        self.ft = ft

        if model_name == 'small':
            self.model = vit_small(
                drop_path_rate=0.0,
                layerscale_init=1.0e-5,
                ffn_layer='mlp',
                mask_k_bias=True,
                n_storage_tokens=4,
                pos_embed_rope_base=100.0,
                pos_embed_rope_normalize_coords='separate')
            ckpt = '/project/datasets/model_cache/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
            self.dim = 384
            self.adapter_layers = np.arange(12)
            if depth == 4:
                self.hook_layers = [2,5,8,11]
            elif depth == 3:
                self.hook_layers = [3,7,11]
            elif depth == 2:
                self.hook_layers = [5,11]            
            elif depth == 1:
                self.hook_layers = [11]       
            elif depth == 6:
                self.hook_layers = [1,3,5,7,9,11]       
            else:
                raise ValueError(f'Unsupported depth: {depth}')

        elif model_name == 'base':
            self.model = vit_base(
                drop_path_rate=0.0,
                layerscale_init=1.0e-5,
                ffn_layer='mlp',
                mask_k_bias=True,
                n_storage_tokens=4,
                pos_embed_rope_base=100.0,
                pos_embed_rope_normalize_coords='separate')
            ckpt = '/project/datasets/model_cache/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
            self.dim = 768
            if depth == 4:
                self.hook_layers = [2,5,8,11]
            elif depth == 3:
                self.hook_layers = [3,7,11]
            elif depth == 2:
                self.hook_layers = [5,11]
            elif depth == 1:
                self.hook_layers = [11]
            else:
                self.hook_layers = [3,7,11]
            self.adapter_layers = np.arange(12)

        else:
            raise ValueError(f'Unsupported DINOv3 model_name: {model_name}')

        msg = self.model.load_state_dict(torch.load(ckpt, map_location='cpu'), strict=True)
        print('backbone load', msg)
        print('DINOv3 backbone:', model_name)
        print('hook_layers:', self.hook_layers)

        self.num_prefix_tokens = 5

        # -------- Adapter --------
        if ft:
            self.trainable_adapters = nn.ModuleList()
            for _ in self.adapter_layers:
                self.trainable_adapters.append(
                    Adapter(
                        dim=self.dim,
                        hidden_dim=self.dim // 16
                    )
                )
        # -----------------------------------

    def forward(self, x, y):
        imgs = torch.cat([x, y], dim=0)  # [2B, 3, H, W]
        tokens, rope = self.model.prepare_tokens_with_masks(imgs, None)
        rope_sincos = self.model.rope_embed(H=rope[0], W=rope[1])

        outs = []

        for i, layer in enumerate(self.model.blocks):

            tokens = layer(tokens, rope_sincos)  # [2B, N_total, D]

            # -------- Adapter --------
            if self.ft and i in self.adapter_layers:
                prefix = tokens[:, :self.num_prefix_tokens]          # [2B, P, D]
                non_prefix = tokens[:, self.num_prefix_tokens:]      # [2B, N, D]
                non_prefix = self.trainable_adapters[i](non_prefix)       # adapter
                tokens = torch.cat([prefix, non_prefix], dim=1)
            # -----------------------------------------

            if i in self.hook_layers:
                outs.append(tokens) # [2B, N, D]

        outs = torch.stack(outs, dim=0)[:, :, self.num_prefix_tokens:]
        outs_x, outs_y = torch.chunk(outs, 2, dim=1) # [L, B, N, D]
        return outs_x, outs_y
