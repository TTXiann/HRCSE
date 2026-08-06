# HRCSE-CD

## Repository Structure

```
hrcse-cd/
├── config.py            # hardcoded model-structure constants
├── train.py             # training (single GPU or multi-GPU DDP)
├── eval.py              # evaluation on the test split
├── requirements.txt
├── model/
│   ├── trainer.py       # CDModel (DINOv3 + Stem + ViTDecoderx3)
│   ├── encoder.py       # DINOv3_Transformer + Adapter
│   ├── decoder.py       # Stem, ViTDecoderx3, ChangeEncoder_CUE and its CUE units
│   ├── utils.py         # weight_init, BCEDiceLoss
│   ├── metric_tool.py   # confusion-matrix metrics
│   └── dinov3/          # DINOv3 ViT implementation, pruned to the files used
│                        # here (Meta, see its license headers)
└── dataset/
    ├── dataset.py       # bi-temporal image pair dataset
    └── transforms.py    # DINOv3 joint transforms + label mapping
```

## Installation

```bash
pip install -r requirements.txt
```

Requires a CUDA-enabled GPU and PyTorch built for your GPU architecture.
Tested with PyTorch 2.8.0 (CUDA 12.9) / Python 3.12.

## Dataset Preparation

Expects the standard structure under `/project/datasets/RSICD/` (adjust the root in
[dataset/dataset.py](dataset/dataset.py)):

```
/project/datasets/RSICD/
└── <Dataset>/
    ├── A/          # pre-change images
    ├── B/          # post-change images
    ├── label/      # binary change masks (0 / 255)
    └── list/
        ├── train.txt
        ├── val.txt
        └── test.txt
```

Supported dataset aliases: `levir`, `levir+`, `whu`, `sysu`, `dsifn`, `clcd`.

### Pretrained DINOv3 Weights

The DINOv3 backbone weights are loaded from `/project/datasets/model_cache/`
(hardcoded in [model/encoder.py](model/encoder.py)):
`dinov3_vits16_pretrain_lvd1689m-08c60483.pth` (small) / `..._vitb16_...` (base).
Download them from the official
[DINOv3 repository](https://github.com/facebookresearch/dinov3) and place them there,
or edit the checkpoint path.

### Pretrained HRSCE-CD Weight
https://pan.baidu.com/s/1pCgbB9ziAUvukvnXjAJbVQ?pwd=veee code: veee

## Training

Single GPU:

```bash
python train.py \
  --exp_dir 'dcnet' --dataset 'levir' --exp_name 'small' \
  --batch_size 16 --lr 2e-4 --epoch 100
```

Multi-GPU DDP (per-GPU batch size; each rank sees exactly one GPU via `LOCAL_RANK`):

```bash
CUDA_VISIBLE_DEVICES='0,1' torchrun --nproc_per_node=2 \
  train.py \
  --exp_dir 'dcnet' --dataset 'levir' --exp_name 'small' \
  --batch_size 16 --lr 2e-4 --epoch 100
```

`--batch_size` is per GPU. Training logs are written as pretty-printed JSONL records
(`testLog.jsonl`, one record per epoch) together with `config.json` and
`model_print.txt` into:

```
{--save_dir}/{--exp_dir}/exps_{dataset_folder}/bs{batch_size}_{exp_name}/
```

where `dataset_folder` is the mapped folder name (e.g. `levir` → `levir-cd256`),
and `--save_dir` defaults to `/project/datasets/Exps/RSICD/`.

The best checkpoint (best change-class F1) is saved as `best_model.pth`,
the last one as `last_model.pth`.

## Evaluation

```bash
python eval.py \
  --exp_dir 'dcnet' --batch_size 100 --dataset 'levir' \
  --exp_name 'bs16_small'
```

Notes on evaluation:

- `--exp_name` must be the **training** experiment name *including* the
  `bs{batch_size}` prefix — evaluation looks for
  `{--save_dir}/{--exp_dir}/exps_{dataset_folder}/{--exp_name}/best_model.pth`
  (it does **not** insert the `bs` prefix itself). With the training command above,
  use `--exp_name 'bs16_small'`.
- For DSIFN use the **uppercase** alias `DSIFN` (the alias table differs from training).
- Results (per-class Precision/Recall/F1/IoU, OA, Kappa) are printed and appended to
  `testLog.txt` in the experiment folder.

## License

The model code in this repository is released under the license of your paper
(see the LICENSE file if you add one). The bundled `model/dinov3/` implementation is
the official DINOv3 ViT code — copyright (c) Meta Platforms, Inc., and distributed
under the DINOv3 License Agreement; see the headers of the files in
[model/dinov3/](model/dinov3/).
