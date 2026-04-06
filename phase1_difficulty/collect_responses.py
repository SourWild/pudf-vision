"""
Phase 1 – Step 2: Collect response patterns from the artificial crowd.

For each crowd model checkpoint, run inference over the (subset of) ImageNet
training images and record per-image correct/incorrect (1/0).

Output per model:  <output_dir>/responses/<subject_id>.json
  {
    "subject_id": "resnet18_seed42_ep0",
    "responses": {"n01440764/n01440764_10026": 1, "n01443537/n01443537_10013": 0, ...}
  }

These per-model files are later merged by fit_irt.py into a single .jsonlines
file suitable for py-irt.

Usage:
  cd /home/students/code/pudf_vision
  python phase1_difficulty/collect_responses.py --config config.yaml
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import (
    IMAGENET_MEAN, IMAGENET_STD,
    get_device, get_logger, load_checkpoint, load_config, load_json,
    save_json, set_seed,
)

logger = get_logger("collect_responses")


# ── Dataset with sample-level IDs ─────────────────────────────────────────────

class ImageFolderWithIDs(datasets.ImageFolder):
    """Returns (image, label, sample_id) where sample_id is 'class/filename'."""

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        # Produce a stable relative ID: "n01440764/n01440764_10026"
        parts   = Path(path).parts
        cls_dir = parts[-2]
        stem    = Path(path).stem
        sid     = f"{cls_dir}/{stem}"
        return sample, label, sid


# ── Build a subset index list ─────────────────────────────────────────────────

def make_subset_indices(dataset: datasets.ImageFolder,
                        subset_size: int, seed: int) -> List[int]:
    """Randomly sample *subset_size* indices from the dataset."""
    rng = np.random.default_rng(seed)
    total = len(dataset)
    if subset_size >= total:
        return list(range(total))
    return rng.choice(total, subset_size, replace=False).tolist()


# ── Model loader ──────────────────────────────────────────────────────────────

ARCH_MAP = {
    "resnet18":        models.resnet18,
    "resnet50":        models.resnet50,
    "vgg16":           models.vgg16,
    "mobilenet_v2":    models.mobilenet_v2,
    "efficientnet_b0": models.efficientnet_b0,
}


def load_model(ckpt_path: str, arch: str, num_classes: int,
               device: torch.device) -> nn.Module:
    ckpt  = load_checkpoint(ckpt_path, map_location="cpu")
    model = ARCH_MAP[arch](weights=None, num_classes=num_classes)
    state = ckpt.get("state_dict", ckpt)
    # Handle DataParallel prefixes
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


# ── Inference loop ────────────────────────────────────────────────────────────

@torch.no_grad()
def collect_responses_for_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, int]:
    """Return {sample_id: 0/1} for every batch in *loader*."""
    responses: Dict[str, int] = {}
    total_correct = 0
    total = 0

    for images, labels, sids in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        preds  = logits.argmax(dim=1)
        correct = (preds == labels).cpu().numpy().astype(int)

        for sid, c in zip(sids, correct):
            responses[sid] = int(c)

        total_correct += int(correct.sum())
        total         += len(sids)

    acc = 100.0 * total_correct / total if total else 0.0
    logger.info(f"    Accuracy on subset: {total_correct}/{total} ({acc:.2f}%)")
    return responses


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Collect crowd response patterns")
    parser.add_argument("--config",      default="config.yaml")
    parser.add_argument("--output-dir",  default=None)
    parser.add_argument("--manifest",    default=None,
                        help="Path to crowd_manifest.json (auto-detected if omitted)")
    parser.add_argument("--force",       action="store_true",
                        help="Re-run inference even if response file already exists")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_dir   = Path(args.output_dir or cfg["output_dir"])
    crowd_dir  = base_dir / "crowd_models"
    resp_dir   = base_dir / "responses"
    resp_dir.mkdir(parents=True, exist_ok=True)

    log_file = str(resp_dir / "collect_responses.log")
    global logger
    logger = get_logger("collect_responses", log_file=log_file)

    # Load manifest produced by train_crowd.py
    manifest_path = args.manifest or str(crowd_dir / "crowd_manifest.json")
    manifest: Dict[str, str] = load_json(manifest_path)
    logger.info(f"Loaded manifest with {len(manifest)} crowd members from {manifest_path}")

    # ── Build the inference dataset once ────────────────────────────────────
    imagenet_dir  = cfg["imagenet_dir"]
    subset_size   = cfg["crowd"].get("response_subset_size") or 0
    subset_seed   = cfg["crowd"].get("subset_seed", 0)
    batch_size    = cfg["crowd"]["infer_batch_size"]
    num_workers   = cfg["crowd"]["infer_num_workers"]

    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    full_ds = ImageFolderWithIDs(
        os.path.join(imagenet_dir, "train"), transform=val_tf
    )
    logger.info(f"Full training set: {len(full_ds)} images")

    if subset_size and subset_size < len(full_ds):
        set_seed(subset_seed)
        indices = make_subset_indices(full_ds, subset_size, subset_seed)
        ds      = Subset(full_ds, indices)
        logger.info(f"Using subset of {len(ds)} images (seed={subset_seed})")
    else:
        ds = full_ds
        logger.info("Using full training set for response collection")

    # Save the subset index list so Phase 2 can reuse the same sample IDs
    subset_index_path = str(base_dir / "response_subset_indices.json")
    if not os.path.exists(subset_index_path):
        save_json(
            list(indices) if (subset_size and subset_size < len(full_ds))
            else list(range(len(full_ds))),
            subset_index_path,
        )
        logger.info(f"Saved subset indices → {subset_index_path}")

    device = get_device()
    logger.info(f"Device: {device}")

    # ── Iterate over crowd members ──────────────────────────────────────────
    for subject_id, ckpt_path in manifest.items():
        out_path = resp_dir / f"{subject_id}.json"
        if out_path.exists() and not args.force:
            logger.info(f"[SKIP] {subject_id} – already exists")
            continue

        logger.info(f"Collecting responses for: {subject_id}")

        # Infer architecture from subject_id prefix
        arch = next(
            (a for a in ARCH_MAP if subject_id.startswith(a)), None
        )
        if arch is None:
            logger.warning(f"  Cannot determine arch from '{subject_id}', skipping")
            continue

        try:
            model = load_model(ckpt_path, arch, num_classes=1000, device=device)
        except Exception as e:
            logger.error(f"  Failed to load checkpoint {ckpt_path}: {e}")
            continue

        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=(device.type == "cuda"),
        )

        responses = collect_responses_for_model(model, loader, device)

        record = {"subject_id": subject_id, "responses": responses}
        with open(out_path, "w") as f:
            json.dump(record, f)
        logger.info(f"  Saved {len(responses)} responses → {out_path}")

        # Free GPU memory
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    logger.info("Done collecting responses.")


if __name__ == "__main__":
    main()
