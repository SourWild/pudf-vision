"""
Phase 3 – Test-set Evaluation.

Loads a checkpoint and evaluates it on the ImageNet validation set
(used as the held-out test set in standard ImageNet benchmarks).

Reports Top-1 and Top-5 accuracy and saves a JSON summary.

Usage:
  cd /home/students/code/pudf_vision
  # Evaluate one checkpoint
  python phase3_eval/evaluate.py --config config.yaml \
      --checkpoint /home/students/checkpoints/pudf_vision/train_theta/best_model.pth

  # Evaluate all three strategies at once
  python phase3_eval/evaluate.py --config config.yaml --all
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import (
    AverageMeter, accuracy, get_device, get_logger,
    load_checkpoint, load_config, save_json,
    IMAGENET_MEAN, IMAGENET_STD,
)
from phase2_pudf_train.models import build_model

logger = get_logger("evaluate")


# ── Val DataLoader ────────────────────────────────────────────────────────────

def make_val_loader(imagenet_dir: str, batch_size: int,
                    num_workers: int) -> DataLoader:
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ds = datasets.ImageFolder(os.path.join(imagenet_dir, "val"), transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str,
    imagenet_dir: str,
    batch_size: int = 256,
    num_workers: int = 8,
) -> Dict:
    device = get_device()
    ckpt   = load_checkpoint(ckpt_path, map_location="cpu")

    arch        = ckpt.get("arch", "resnet18")
    strategy    = ckpt.get("strategy", "unknown")
    saved_epoch = ckpt.get("epoch", -1)

    model = build_model(arch, pretrained=False, num_classes=1000)
    state = ckpt.get("state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    loader = make_val_loader(imagenet_dir, batch_size, num_workers)
    top1_m = AverageMeter("top1")
    top5_m = AverageMeter("top5")

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), \
                         labels.to(device, non_blocking=True)
        out = model(images)
        acc1, acc5 = accuracy(out, labels, topk=(1, 5))
        top1_m.update(acc1, images.size(0))
        top5_m.update(acc5, images.size(0))

    result = {
        "checkpoint": ckpt_path,
        "arch":       arch,
        "strategy":   strategy,
        "epoch":      saved_epoch,
        "top1_acc":   round(top1_m.avg, 4),
        "top5_acc":   round(top5_m.avg, 4),
        "n_val":      top1_m.count,
    }
    logger.info(
        f"[{strategy}]  top1={top1_m.avg:.2f}%  top5={top5_m.avg:.2f}%  "
        f"(checkpoint: {Path(ckpt_path).name})"
    )
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate model checkpoint(s)")
    parser.add_argument("--config",     default="config.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to a single checkpoint .pth file")
    parser.add_argument("--all",        action="store_true",
                        help="Evaluate best_model.pth for all three strategies")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    cfg         = load_config(args.config)
    imagenet_dir = cfg["imagenet_dir"]
    base_dir    = Path(args.output_dir or cfg["output_dir"])
    batch_size  = args.batch_size  or cfg["eval"]["batch_size"]
    num_workers = args.num_workers or cfg["eval"]["num_workers"]

    eval_dir = base_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    log_file = str(eval_dir / "evaluate.log")
    global logger
    logger = get_logger("evaluate", log_file=log_file)

    results = []

    if args.all:
        for strategy in ["theta", "naive_cl", "baseline"]:
            ckpt = base_dir / f"train_{strategy}" / "best_model.pth"
            if not ckpt.exists():
                logger.warning(f"Checkpoint not found: {ckpt}")
                continue
            r = evaluate_checkpoint(str(ckpt), imagenet_dir, batch_size, num_workers)
            results.append(r)
    elif args.checkpoint:
        r = evaluate_checkpoint(args.checkpoint, imagenet_dir, batch_size, num_workers)
        results.append(r)
    else:
        parser.error("Provide --checkpoint <path> or --all")

    # Print comparison table
    if results:
        print("\n" + "=" * 60)
        print(f"{'Strategy':<12}  {'Epoch':>5}  {'Top-1':>6}  {'Top-5':>6}")
        print("-" * 60)
        for r in results:
            print(
                f"{r['strategy']:<12}  {r['epoch']:>5}  "
                f"{r['top1_acc']:>6.2f}%  {r['top5_acc']:>6.2f}%"
            )
        print("=" * 60)

    summary_path = str(eval_dir / "eval_results.json")
    save_json(results, summary_path)
    logger.info(f"Results saved → {summary_path}")


if __name__ == "__main__":
    main()
