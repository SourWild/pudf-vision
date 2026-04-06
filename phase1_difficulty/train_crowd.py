"""
Phase 1 – Step 1: Train the Artificial Crowd models.

Each "crowd member" is a vision model that will later be used to generate
response patterns (correct / incorrect) for IRT difficulty estimation.

Three flavours of crowd member are supported:
  1. pretrained, train_epochs=0  → torchvision pretrained weights, used as-is
  2. pretrained=True, finetune_last=True, train_epochs>0
                                 → freeze backbone, fine-tune FC head only
  3. pretrained=False, train_epochs>0
                                 → train from random init for N epochs

Usage:
  cd /home/students/code/pudf_vision
  python phase1_difficulty/train_crowd.py --config config.yaml [--dry-run]
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import (
    AverageMeter, accuracy, get_device, get_logger,
    load_config, save_checkpoint, save_json, set_seed,
    IMAGENET_MEAN, IMAGENET_STD,
)

logger = get_logger("train_crowd")


# ── Model factory ─────────────────────────────────────────────────────────────

ARCH_MAP = {
    "resnet18":       models.resnet18,
    "resnet50":       models.resnet50,
    "vgg16":          models.vgg16,
    "mobilenet_v2":   models.mobilenet_v2,
    "efficientnet_b0": models.efficientnet_b0,
}


def build_model(arch: str, pretrained: bool, num_classes: int = 1000,
                finetune_last: bool = False) -> nn.Module:
    if arch not in ARCH_MAP:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from {list(ARCH_MAP)}")

    weights = "IMAGENET1K_V1" if pretrained else None
    model = ARCH_MAP[arch](weights=weights)

    if finetune_last:
        # Freeze all parameters, then un-freeze the final classifier layer.
        for param in model.parameters():
            param.requires_grad_(False)
        # Identify and re-initialise the head
        if hasattr(model, "fc"):          # ResNet
            in_f = model.fc.in_features
            model.fc = nn.Linear(in_f, num_classes)
        elif hasattr(model, "classifier"):
            # VGG / MobileNetV2 / EfficientNet
            if isinstance(model.classifier, nn.Sequential):
                last = model.classifier[-1]
                in_f = last.in_features
                model.classifier[-1] = nn.Linear(in_f, num_classes)
            else:
                in_f = model.classifier.in_features
                model.classifier = nn.Linear(in_f, num_classes)

    return model


# ── Data loaders ──────────────────────────────────────────────────────────────

def make_train_loader(imagenet_dir: str, batch_size: int,
                      num_workers: int) -> DataLoader:
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ds = datasets.ImageFolder(os.path.join(imagenet_dir, "train"), transform=train_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, pin_memory=True)


def make_val_loader(imagenet_dir: str, batch_size: int,
                    num_workers: int) -> DataLoader:
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ds = datasets.ImageFolder(os.path.join(imagenet_dir, "val"), transform=val_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


# ── Evaluation helper ─────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             device: torch.device) -> float:
    model.eval()
    top1 = AverageMeter("top1")
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        out = model(images)
        acc1, = accuracy(out, labels, topk=(1,))
        top1.update(acc1, images.size(0))
    return top1.avg


# ── One training epoch ────────────────────────────────────────────────────────

def train_one_epoch(model: nn.Module, loader: DataLoader,
                    criterion: nn.Module, optimizer: optim.Optimizer,
                    device: torch.device, epoch: int,
                    log_interval: int = 100) -> float:
    model.train()
    losses = AverageMeter("loss")
    top1   = AverageMeter("top1")

    for step, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        out  = model(images)
        loss = criterion(out, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        acc1, = accuracy(out.detach(), labels, topk=(1,))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1, images.size(0))

        if (step + 1) % log_interval == 0:
            logger.info(f"  epoch {epoch} step {step+1}/{len(loader)} "
                        f"loss={losses.avg:.4f} acc={top1.avg:.2f}%")

    return losses.avg


# ── Train one crowd member ────────────────────────────────────────────────────

def train_member(cfg: dict, member: dict, seed: int,
                 output_dir: Path, dry_run: bool = False):
    """Train (or just save) one crowd model checkpoint."""
    arch          = member["name"]
    pretrained    = member.get("pretrained", True)
    train_epochs  = member.get("train_epochs", 0)
    finetune_last = member.get("finetune_last", False)
    num_classes   = 1000

    subject_id = f"{arch}_seed{seed}_ep{train_epochs}"
    if finetune_last:
        subject_id += "_ftlast"
    ckpt_path = output_dir / f"{subject_id}.pth"

    if ckpt_path.exists():
        logger.info(f"[SKIP] Checkpoint already exists: {ckpt_path}")
        return subject_id, str(ckpt_path)

    logger.info(f"=== Member: {subject_id} "
                f"(pretrained={pretrained}, epochs={train_epochs}, "
                f"finetune_last={finetune_last}) ===")

    set_seed(seed)
    device = get_device()
    model  = build_model(arch, pretrained, num_classes, finetune_last).to(device)

    if train_epochs == 0 or dry_run:
        # No training needed – just save the pretrained weights.
        save_checkpoint(
            {"arch": arch, "state_dict": model.state_dict(),
             "subject_id": subject_id, "epoch": 0},
            str(ckpt_path),
        )
        logger.info(f"Saved (no training): {ckpt_path}")
        return subject_id, str(ckpt_path)

    # ── Actual training ──────────────────────────────────────────────────────
    imagenet_dir  = cfg["imagenet_dir"]
    batch_size    = cfg["crowd"]["train_batch_size"]
    lr            = cfg["crowd"]["train_lr"]
    momentum      = cfg["crowd"]["train_momentum"]
    weight_decay  = cfg["crowd"]["train_weight_decay"]
    num_workers   = cfg["crowd"]["train_num_workers"]

    train_loader = make_train_loader(imagenet_dir, batch_size, num_workers)
    val_loader   = make_val_loader(imagenet_dir, batch_size, num_workers)
    criterion    = nn.CrossEntropyLoss().to(device)

    # Only optimise parameters that require gradients
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=lr, momentum=momentum,
                          weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_epochs)

    best_acc = 0.0
    for epoch in range(1, train_epochs + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_acc = evaluate(model, val_loader, device)
        scheduler.step()
        logger.info(f"  → Epoch {epoch}/{train_epochs}  val_top1={val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(
                {"arch": arch, "state_dict": model.state_dict(),
                 "subject_id": subject_id, "epoch": epoch,
                 "val_acc": val_acc},
                str(ckpt_path),
            )

    logger.info(f"Saved best (acc={best_acc:.2f}%): {ckpt_path}")
    return subject_id, str(ckpt_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train artificial crowd models")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default=None,
                        help="Override output directory for crowd checkpoints")
    parser.add_argument("--dry-run", action="store_true",
                        help="Save pretrained weights without any training")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(args.output_dir or cfg["output_dir"]) / "crowd_models"
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = str(output_dir / "train_crowd.log")
    global logger
    logger = get_logger("train_crowd", log_file=log_file)
    logger.info(f"Output directory: {output_dir}")

    manifest = {}  # subject_id → ckpt_path

    for member in cfg["crowd"]["models"]:
        for seed in member.get("seeds", [42]):
            subject_id, ckpt_path = train_member(
                cfg, member, seed, output_dir, dry_run=args.dry_run
            )
            manifest[subject_id] = ckpt_path

    manifest_path = output_dir / "crowd_manifest.json"
    save_json(manifest, str(manifest_path))
    logger.info(f"Manifest saved to {manifest_path}  "
                f"({len(manifest)} crowd members)")


if __name__ == "__main__":
    main()
