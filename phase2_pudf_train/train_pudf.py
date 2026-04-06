"""
Phase 2 – PUDF / DDS-MAE Training Loop.

Trains a ResNet-18 (or other arch) on ImageNet using the DDS-MAE curriculum:
  • At the start of each epoch, estimate the model's current ability θ on a
    fixed calibration subset.
  • The DDSSampler uses θ to select only training samples within the
    difficulty window [θ + lower_bound, θ + upper_bound].
  • The model is trained on that filtered mini-dataset.

Also supports "naive_cl" (static curriculum) via --strategy naive_cl so this
script is a single entry-point for all curriculum variants.

Usage:
  cd /home/students/code/pudf_vision
  python phase2_pudf_train/train_pudf.py --config config.yaml --strategy theta
  python phase2_pudf_train/train_pudf.py --config config.yaml --strategy naive_cl
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import (
    AverageMeter, accuracy, get_device, get_logger,
    load_config, load_difficulty_map, save_checkpoint, save_json, set_seed,
)
from phase2_pudf_train.models   import build_model
from phase2_pudf_train.dataset  import (
    CalibrationSubset, make_train_dataset, make_val_dataset,
    eval_transform,
)
from phase2_pudf_train.irt_ability import (
    estimate_ability, MonotonicThetaTracker,
)
from phase2_pudf_train.dds_sampler import make_sampler


# ── LR Schedule ───────────────────────────────────────────────────────────────

def make_scheduler(optimizer, cfg: dict, num_epochs: int):
    schedule = cfg.get("lr_schedule", "cosine")
    if schedule == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif schedule == "step":
        milestones = cfg.get("lr_decay_epochs", [30, 60, 80])
        gamma      = cfg.get("lr_decay_factor", 0.1)
        return optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
    else:
        raise ValueError(f"Unknown lr_schedule '{schedule}'")


# ── Single training epoch ─────────────────────────────────────────────────────

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    epoch: int,
    log_interval: int,
    logger,
) -> float:
    model.train()
    losses = AverageMeter("loss")
    top1   = AverageMeter("top1")
    use_amp = scaler is not None

    for step, batch in enumerate(loader):
        # batch = (image, label, sample_id, difficulty)
        images, labels = batch[0].to(device, non_blocking=True), \
                         batch[1].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out  = model(images)
            loss = criterion(out, labels)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        acc1, = accuracy(out.detach(), labels, topk=(1,))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1, images.size(0))

        if (step + 1) % log_interval == 0:
            logger.info(
                f"  Epoch {epoch} [{step+1}/{len(loader)}]  "
                f"loss={losses.avg:.4f}  acc1={top1.avg:.2f}%"
            )

    return losses.avg


# ── Validation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader,
             criterion: nn.Module, device: torch.device):
    model.eval()
    losses = AverageMeter("val_loss")
    top1   = AverageMeter("val_top1")

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), \
                         labels.to(device, non_blocking=True)
        out  = model(images)
        loss = criterion(out, labels)
        acc1, = accuracy(out, labels, topk=(1,))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1, images.size(0))

    return top1.avg, losses.avg


# ── Main training loop ────────────────────────────────────────────────────────

def train(cfg: dict, strategy: str, output_dir: Path, logger):
    tcfg        = cfg["training"]
    arch        = tcfg.get("arch", "resnet18")
    pretrained  = tcfg.get("pretrained", False)
    num_classes = tcfg.get("num_classes", 1000)
    num_epochs  = tcfg.get("num_epochs", 90)
    batch_size  = tcfg.get("batch_size", 256)
    num_workers = tcfg.get("num_workers", 8)
    lr          = tcfg.get("learning_rate", 0.1)
    momentum    = tcfg.get("momentum", 0.9)
    weight_decay = tcfg.get("weight_decay", 1e-4)
    log_interval = tcfg.get("log_interval", 50)
    ckpt_interval = tcfg.get("checkpoint_interval", 5)
    ability_update_interval = tcfg.get("ability_update_interval", 1)
    num_obs_theta = tcfg.get("num_obs_theta", -1)
    seed          = tcfg.get("seed", 42)
    calib_size    = tcfg.get("calibration_size", 5000)
    calib_seed    = tcfg.get("calibration_seed", 99)

    set_seed(seed)
    device  = get_device()
    use_amp = device.type == "cuda"
    logger.info(f"Device: {device}  AMP: {use_amp}")

    # ── Difficulty map ───────────────────────────────────────────────────────
    diff_map_path = Path(cfg["output_dir"]) / "difficulty_map.json"
    if not diff_map_path.exists():
        raise FileNotFoundError(
            f"difficulty_map.json not found at {diff_map_path}. Run Phase 1 first."
        )
    difficulty_map = load_difficulty_map(str(diff_map_path))
    logger.info(f"Loaded {len(difficulty_map)} difficulty entries")

    # ── Datasets ─────────────────────────────────────────────────────────────
    imagenet_dir = cfg["imagenet_dir"]
    train_ds     = make_train_dataset(imagenet_dir, difficulty_map, augment=True)
    val_ds       = make_val_dataset(imagenet_dir)
    calib_ds     = CalibrationSubset(
        train_ds, size=calib_size, seed=calib_seed, transform=eval_transform()
    )

    logger.info(f"Train: {len(train_ds)}  Val: {len(val_ds)}  "
                f"Calibration: {len(calib_ds)}")

    # ── Sampler ──────────────────────────────────────────────────────────────
    diffs_array = train_ds.difficulty_array
    sampler     = make_sampler(strategy, diffs_array, num_epochs, tcfg, seed)

    # Initialise sampler at epoch 0 with theta=0 so first epoch isn't empty
    sampler.update(epoch=0, theta=0.0)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    calib_loader = DataLoader(
        calib_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    # ── Model / optimiser ────────────────────────────────────────────────────
    model = build_model(arch, pretrained, num_classes).to(device)
    logger.info(f"Model: {arch}  pretrained={pretrained}")

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(
        model.parameters(), lr=lr, momentum=momentum,
        weight_decay=weight_decay, nesterov=True,
    )
    scheduler = make_scheduler(optimizer, tcfg, num_epochs)
    scaler    = torch.amp.GradScaler(enabled=use_amp)

    theta_tracker = MonotonicThetaTracker(init_theta=-5.0, min_increment=0.1)

    best_val_acc = 0.0
    stats: list  = []

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.perf_counter()
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch}/{num_epochs}  strategy={strategy}")

        # ── Step 1: Estimate ability θ ───────────────────────────────────
        theta_raw  = None
        theta_used = theta_tracker.theta  # use previous epoch's value

        if strategy == "theta" and (epoch % ability_update_interval == 1 or epoch == 1):
            logger.info("Estimating model ability (θ) on calibration set …")
            theta_raw, theta_time = estimate_ability(
                model, calib_loader, device, num_obs=num_obs_theta
            )
            theta_used = theta_tracker.update(theta_raw)
            logger.info(
                f"  θ_raw={theta_raw:.4f}  θ_used={theta_used:.4f}  "
                f"({theta_time:.2f}s)"
            )

        # ── Step 2: Update sampler with current θ ────────────────────────
        sampler.update(epoch=epoch, theta=theta_used)
        logger.info(f"  Training on {len(sampler)} / {len(train_ds)} samples")

        # ── Step 3: Train for one epoch ──────────────────────────────────
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, epoch, log_interval, logger,
        )

        # ── Step 4: Validate ─────────────────────────────────────────────
        val_acc, val_loss = validate(model, val_loader, criterion, device)
        scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        logger.info(
            f"Epoch {epoch}  train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.2f}%  "
            f"({epoch_time:.1f}s)"
        )

        # ── Step 5: Checkpoint ───────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                {"epoch": epoch, "arch": arch, "strategy": strategy,
                 "state_dict": model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "val_acc": val_acc},
                str(output_dir / "best_model.pth"),
            )
            logger.info(f"  ★ Best model saved (val_acc={best_val_acc:.2f}%)")

        if epoch % ckpt_interval == 0:
            save_checkpoint(
                {"epoch": epoch, "arch": arch, "strategy": strategy,
                 "state_dict": model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "val_acc": val_acc},
                str(output_dir / f"ckpt_epoch{epoch:03d}.pth"),
            )

        # ── Step 6: Log stats ────────────────────────────────────────────
        row = {
            "epoch":            epoch,
            "train_loss":       round(train_loss, 5),
            "val_loss":         round(val_loss, 5),
            "val_acc":          round(val_acc, 4),
            "n_train_samples":  len(sampler),
            "theta_raw":        round(theta_raw, 4) if theta_raw is not None else None,
            "theta_used":       round(theta_used, 4),
            "epoch_time_s":     round(epoch_time, 2),
        }
        stats.append(row)
        save_json(stats, str(output_dir / "training_stats.json"))

    logger.info(f"\nTraining complete. Best val_acc={best_val_acc:.2f}%")
    save_json(stats, str(output_dir / "training_stats.json"))
    return best_val_acc


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PUDF / DDS-MAE Vision Training")
    parser.add_argument("--config",    default="config.yaml")
    parser.add_argument("--strategy",  default=None,
                        choices=["theta", "naive_cl", "baseline"],
                        help="Override the strategy in config.yaml")
    parser.add_argument("--output-dir", default=None,
                        help="Override base output directory")
    parser.add_argument("--epochs",    type=int, default=None,
                        help="Override number of epochs")
    args = parser.parse_args()

    cfg = load_config(args.config)

    strategy = args.strategy or cfg["training"].get("strategy", "theta")
    if args.epochs:
        cfg["training"]["num_epochs"] = args.epochs

    base_dir   = Path(args.output_dir or cfg["output_dir"])
    output_dir = base_dir / f"train_{strategy}"
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = str(output_dir / "train.log")
    logger   = get_logger(f"train_{strategy}", log_file=log_file)
    logger.info(f"Strategy: {strategy}  Output: {output_dir}")

    train(cfg, strategy, output_dir, logger)


if __name__ == "__main__":
    main()
