import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Each process only sees the GPU assigned to it (determined by LOCAL_RANK in DDP)
_local_rank = int(os.environ.get("LOCAL_RANK", 0))
_orig_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if _orig_visible:
    _devices = [d.strip() for d in _orig_visible.split(",")]
    if _local_rank < len(_devices):
        os.environ["CUDA_VISIBLE_DEVICES"] = _devices[_local_rank]

import sys
import time
import json
import random
from argparse import ArgumentParser

import numpy as np
import torch
import torch.distributed as dist
import torch.optim.lr_scheduler
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast

from config import MODEL_VERSION, N_ENC, FT, RANK
from model.trainer import CDModel
from model.metric_tool import MultiClassConfuseMatrixMeter, cm2score_multiclass
from model.utils import BCEDiceLoss
from dataset.dataset import Dataset
from dataset import transforms


def init_seed(seed, rank):
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def is_dist_env():
    return dist.is_available() and dist.is_initialized()


@torch.no_grad()
def val(loader, model, distributed):
    metric = MultiClassConfuseMatrixMeter(n_class=2)

    total_batches = len(loader)
    for it, batch_data in enumerate(loader):
        start_time = time.time()
        image1, image2, target, _ = batch_data
        image1 = image1.cuda().float()
        image2 = image2.cuda().float()
        target = target.cuda().float()

        with autocast('cuda', dtype=torch.bfloat16):
            output = model(image1, image2)  # [B, 1, 256, 256]

        # binary: 1-channel sigmoid head
        pred = (torch.sigmoid(output) > 0.5).long()

        metric.update_cm(pr=pred.cpu().numpy(), gt=target.cpu().numpy())
        time_taken = time.time() - start_time

        if not distributed or (is_dist_env() and dist.get_rank() == 0):
            print('\r[%d/%d] time: %.3f' % (it, total_batches, time_taken), end='')

    local_cm = metric.sum

    if is_dist_env():
        local_cm_tensor = torch.tensor(local_cm, dtype=torch.float32, device="cuda")
        dist.all_reduce(local_cm_tensor, op=dist.ReduceOp.SUM)
        global_cm = local_cm_tensor.cpu().numpy()
        scores = cm2score_multiclass(global_cm)
    else:
        scores = metric.get_scores()

    return scores


def train(args, train_loader, model, optimizer, lr_scheduler, epoch, batch_per_epoch, cur_iter=0):
    for it, batch_data in enumerate(train_loader):
        start_time = time.time()

        image1, image2, target, _ = batch_data
        image1 = image1.cuda().float()
        image2 = image2.cuda().float()
        target = target.cuda().float()  # [B, 1, H, W]

        with autocast('cuda', dtype=torch.bfloat16):
            output = model(image1, image2)  # [B, 1, H, W]
            loss = BCEDiceLoss(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()

        if not args.distributed or (is_dist_env() and dist.get_rank() == 0):
            time_taken = time.time() - start_time
            res_time = (batch_per_epoch * args.epoch - it - cur_iter) * time_taken / 3600.0
            try:
                lr_val = lr_scheduler.get_last_lr()[0]
            except Exception:
                lr_val = optimizer.param_groups[0]["lr"]
            print('\repoch: %d iter: [%d/%d] lr: %.8f loss: %.3f time:%.3f h' % (
                epoch, it + cur_iter, batch_per_epoch * args.epoch, lr_val, loss.item(), res_time), end='')


def main(args):

    os.environ['PYTHONHASHSEED'] = str(args.seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    args.distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1

    if args.distributed:
        torch.cuda.set_device(0)  # each process sees only its own GPU
        dist.init_process_group(backend="nccl", init_method="env://", device_id=torch.device("cuda:0"))

    init_seed(args.seed, rank=(args.local_rank if args.distributed else 0))

    dataset_alias = args.dataset  # keep the original alias (args.dataset is rewritten to the folder name below)
    if args.dataset == 'levir':
        args.dataset = 'LEVIR-CD256'
    elif args.dataset == 'levir+':
        args.dataset = 'LEVIR-CD+256'
    elif args.dataset == 'whu':
        args.dataset = 'WHU-CD256'
    elif args.dataset == 'sysu':
        args.dataset = 'SYSU-CD256'
    elif args.dataset == 'dsifn':  # 512x512
        args.dataset = 'DSIFN'
    elif args.dataset == 'clcd':  # 512x512
        args.dataset = 'CLCD'
    else:
        raise ValueError(f'{args.dataset} Dataset not supported')

    args.save_dir = f'{args.save_dir}/{args.exp_dir}/exps_{args.dataset.lower()}/bs{args.batch_size}_{args.exp_name}/'

    # build model (structure hyper-parameters come from config.py, hardcoded)
    model = CDModel(
        version=MODEL_VERSION,
        n_enc=N_ENC,
        ft=FT,
        rank=RANK,
    )
    model.set_finetune()
    model = model.cuda()

    if args.distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[0],
            output_device=0,
            broadcast_buffers=True,
            find_unused_parameters=False
        )

    if not args.distributed or (is_dist_env() and dist.get_rank() == 0):
        print(model)

        if not os.path.exists(args.save_dir):
            os.makedirs(args.save_dir, exist_ok=True)

        # save the full config before training starts, for reproducibility
        config = vars(args).copy()
        config['dataset_alias'] = dataset_alias
        config.update(dict(version=MODEL_VERSION, n_enc=N_ENC, ft=FT, rank=RANK))
        with open(os.path.join(args.save_dir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        with open(os.path.join(args.save_dir, 'model_print.txt'), 'w') as f:
            print(model, file=f)

    train_dataset = Dataset(
        dataset=args.dataset,
        mode="train",
        transform=transforms.JointTransformTrain(args.resize))
    test_dataset = Dataset(
        dataset=args.dataset,
        mode="test",
        transform=transforms.JointTransformEval(args.resize))

    if not args.distributed or (is_dist_env() and dist.get_rank() == 0):
        print(f"Train dataset size: {len(train_dataset)}, Test dataset size: {len(test_dataset)}")

    def seed_worker(id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    g = torch.Generator()
    if args.distributed and is_dist_env():
        g.manual_seed(args.seed + dist.get_rank())
    else:
        g.manual_seed(args.seed)

    # -------- Train --------
    if args.distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            shuffle=True,
            drop_last=True,
            seed=args.seed
        )
    else:
        train_sampler = None

    trainLoader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=(args.num_workers > 0)
    )

    # -------- Test / Eval --------
    if args.distributed:
        test_sampler = DistributedSampler(
            test_dataset,
            shuffle=False,
            drop_last=False
        )
    else:
        test_sampler = None

    testLoader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        num_workers=4,
        pin_memory=True,
        drop_last=False,
        shuffle=(test_sampler is None),
        sampler=test_sampler,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=(args.num_workers > 0)
    )

    batch_per_epoch = len(trainLoader)
    print('For each epoch, we have {} batches'.format(batch_per_epoch))

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), args.lr)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=batch_per_epoch * args.epoch,
        eta_min=args.lr * 0.01)

    if not args.distributed or (is_dist_env() and dist.get_rank() == 0):
        logFileLoc = args.save_dir + args.logFile
        # backward compatible with the old CLI: auto-switch .txt to .jsonl
        if logFileLoc.endswith('.txt'):
            logFileLoc = logFileLoc[:-4] + '.jsonl'

    cur_iter = 0
    max_F1_val = 0
    patience_counter = 0

    for epoch in range(1, args.epoch + 1):
        if args.distributed:
            trainLoader.sampler.set_epoch(epoch)

        # Training
        model.train()
        train(args, trainLoader, model, optimizer, lr_scheduler, epoch, batch_per_epoch, cur_iter)

        if args.distributed and is_dist_env():
            dist.barrier()

        cur_iter += len(trainLoader)

        # Evaluation
        model.eval()
        scores = val(testLoader, model if not args.distributed else model.module, args.distributed)

        # only the main process logs and saves models
        if not args.distributed or (is_dist_env() and dist.get_rank() == 0):
            print('\n')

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

            epoch_lines = [f"Epoch {epoch} | {line}" for line in lines]
            message = "\n".join(epoch_lines)
            print(message)

            # binary: only look at the change-class F1
            current_F1 = scores['class_1'].get('F1', 0.0)

            is_best = False
            if max_F1_val < current_F1:
                max_F1_val = current_F1
                patience_counter = 0
                is_best = True

                # save the best model
                state_dict = model.state_dict() if not args.distributed else model.module.state_dict()
                torch.save(state_dict, os.path.join(args.save_dir, 'best_model.pth'))
                print(f"New best F1 score: {max_F1_val:.4f}")
            else:
                patience_counter += 1
                print(f"No improvement for {patience_counter} epochs. Best F1: {max_F1_val:.4f}")

            # write the log in jsonl format: indent=2 for readability,
            # records separated by blank lines (parse with json.JSONDecoder().raw_decode())
            log_record = {"epoch": epoch}
            for k, v in scores.items():
                if isinstance(v, dict):
                    log_record[k] = {mk: round(float(mv), 4) for mk, mv in v.items()}
                else:
                    log_record[k] = round(float(v), 4)
            log_record["best_F1"] = is_best
            log_record["patience_counter"] = patience_counter

            with open(logFileLoc, "a", encoding="utf-8") as logger:
                logger.write(json.dumps(log_record, ensure_ascii=False, indent=2) + "\n\n")

        # synchronize max_F1_val and patience_counter in distributed training
        if args.distributed and is_dist_env():
            if dist.get_rank() == 0:
                max_F1_val_tensor = torch.tensor(max_F1_val, dtype=torch.float32, device="cuda")
                patience_counter_tensor = torch.tensor(patience_counter, dtype=torch.int, device="cuda")
            else:
                max_F1_val_tensor = torch.tensor(0.0, dtype=torch.float32, device="cuda")
                patience_counter_tensor = torch.tensor(0, dtype=torch.int, device="cuda")

            dist.broadcast(max_F1_val_tensor, src=0)
            dist.broadcast(patience_counter_tensor, src=0)

            max_F1_val = float(max_F1_val_tensor.item())
            patience_counter = int(patience_counter_tensor.item())
            dist.barrier()

        if patience_counter >= 20 and epoch > 60:
            if not args.distributed or (is_dist_env() and dist.get_rank() == 0):
                print(f"Early stopping triggered after {epoch} epochs. Best F1 score: {max_F1_val:.4f}")

            # all processes print the exit message and leave the training loop
            rank_safe = (dist.get_rank() if is_dist_env() else 0)
            print(f"Process {rank_safe}: Exiting training due to early stopping")
            break

    # save the final model
    if not args.distributed or (is_dist_env() and dist.get_rank() == 0):
        state_dict = model.state_dict() if not args.distributed else model.module.state_dict()
        torch.save(state_dict, os.path.join(args.save_dir, 'last_model.pth'))

    if args.distributed and is_dist_env():
        dist.barrier()
        dist.destroy_process_group()

    sys.exit(0)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument("--local-rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))

    parser.add_argument('--dataset', type=str, required=True, help='dataset alias: levir / levir+ / whu / sysu / dsifn / clcd')
    parser.add_argument('--save_dir', type=str, default='/project/datasets/Exps/RSICD/')
    parser.add_argument('--exp_dir', type=str, required=True, help='experiment family folder (must match training, e.g. dcnet)')
    parser.add_argument('--exp_name', type=str, required=True, help='experiment name')
    parser.add_argument('--logFile', default='testLog.txt')

    # train
    parser.add_argument('--resize', type=int, default=256)
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--eval_batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=2e-4)

    args = parser.parse_args()
    print('Called with args:')
    print(args)

    main(args)
