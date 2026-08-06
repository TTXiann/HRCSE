import os
import time
import sys
from argparse import ArgumentParser

# Set CUDA device before model imports to avoid context init on wrong GPU
import torch
torch.cuda.set_device(0)

from model.trainer import CDModel
from model.metric_tool import MultiClassConfuseMatrixMeter
from dataset.dataset import Dataset
from dataset import transforms

from config import MODEL_VERSION, N_ENC, FT, RANK


def ValidateSegmentation(args):

    if args.dataset == 'levir':
        args.dataset = 'LEVIR-CD256'
    elif args.dataset == 'levir+':
        args.dataset = 'LEVIR-CD+256'
    elif args.dataset == 'whu':
        args.dataset = 'WHU-CD256'
    elif args.dataset == 'sysu':
        args.dataset = 'SYSU-CD256'
    elif args.dataset == 'DSIFN':
        args.dataset = 'DSIFN'
    elif args.dataset == 'clcd':
        args.dataset = 'CLCD'
    else:
        raise ValueError('Dataset not supported')

    args.save_dir = f'{args.save_dir}/{args.exp_dir}/exps_{args.dataset.lower()}/{args.exp_name}/'

    test_dataset = Dataset(
        dataset=args.dataset,
        mode="test",
        transform=transforms.JointTransformEval(args.resize)
    )

    print(f"Test dataset size: {len(test_dataset)}")

    testLoader = torch.utils.data.DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False)

    model = CDModel(
        version=MODEL_VERSION,
        n_enc=N_ENC,
        ft=FT,
        rank=RANK,
    ).to("cuda")
    model.set_finetune(False)
    model.eval()
    print(model)

    if not os.path.exists(args.save_dir):
        raise ValueError(f'{args.save_dir} not exists')

    logFileLoc = args.save_dir + args.logFile

    model_file_name = args.save_dir + 'best_model.pth'
    print(model_file_name)
    state_dict = torch.load(model_file_name)
    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)

    # binary (sigmoid) confusion matrix 2x2 (classes 0/1)
    metric = MultiClassConfuseMatrixMeter(n_class=2)

    total_batches = len(testLoader)
    start_time = time.time()

    with torch.inference_mode():
        for iter, batch_data in enumerate(testLoader):
            image1, image2, label, _ = batch_data
            image1 = image1.cuda().float()
            image2 = image2.cuda().float()
            label = label.cuda().float()  # [bs, 256, 256]

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                output = model(image1, image2)  # [b, 1, 256, 256]

            # binary: 1-channel sigmoid head
            output = torch.sigmoid(output)
            pred = (output > 0.5).long()

            metric.update_cm(pred.cpu().numpy(), label.cpu().numpy())

            print('\r[%d/%d]' % (iter, total_batches), end='', flush=True)

    end_time = time.time()
    use_time = end_time - start_time
    print(f"\n\nUse time: {use_time:.4f}s")

    scores = metric.get_scores()

    lines = []
    for k, v in scores.items():
        if isinstance(v, dict):
            metrics_str = " ".join(
                f"{metric_name}: {metric_value:.4f}"
                for metric_name, metric_value in v.items()
            )
            lines.append(f"{k} -> {metrics_str}")
        else:
            lines.append(f"{k}: {v:.4f}")

    message = "\n".join(lines)
    print(message)
    with open(logFileLoc, "a+", encoding="utf-8") as logger:
        logger.write(message + "\n")


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, help='dataset alias: levir / levir+ / whu / sysu / DSIFN / clcd')
    parser.add_argument('--save_dir', type=str, default='/project/datasets/Exps/RSICD/')
    parser.add_argument('--exp_dir', type=str, required=True, help='experiment family folder (must match training, e.g. dcnet)')
    parser.add_argument('--exp_name', type=str, required=True, help='experiment name (must match training, including the bs{batch_size} prefix)')
    parser.add_argument('--logFile', default='testLog.txt')

    parser.add_argument('--num_workers', type=int, default=12)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--resize', type=int, default=256)

    args = parser.parse_args()
    print('Called with args:')
    print(args)

    ValidateSegmentation(args)
