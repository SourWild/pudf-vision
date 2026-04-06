"""
Phase 3 – Training Curves & Comparison Visualisations.

Reads training_stats.json from each experiment directory and produces:

  1. loss_curves.png          – train/val loss vs epoch for all strategies
  2. accuracy_curves.png      – val top-1 accuracy vs epoch for all strategies
  3. theta_curves.png         – θ trajectory over epochs (PUDF only)
  4. sample_count_curves.png  – number of training samples per epoch
  5. difficulty_selection.png – per-epoch difficulty histogram of selected samples
  6. final_comparison.png     – bar chart of final top-1 accuracy
  7. eval_table.png           – rendered table of evaluation results

Usage:
  cd /home/students/code/pudf_vision
  python phase3_eval/plot_results.py --config config.yaml
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, load_config, load_json

logger = get_logger("plot_results")

# ── Colour palette ────────────────────────────────────────────────────────────
COLORS = {
    "theta":    "#2196F3",   # blue  – PUDF/DDS-MAE
    "naive_cl": "#FF9800",   # orange – Naive CL
    "baseline": "#9E9E9E",   # grey  – Standard
}
LABELS = {
    "theta":    "PUDF (DDS-MAE)",
    "naive_cl": "Naive CL",
    "baseline": "Standard",
}


# ── Load helpers ──────────────────────────────────────────────────────────────

def load_stats(base_dir: Path) -> Dict[str, List[dict]]:
    """Return {strategy: list_of_epoch_dicts}."""
    all_stats = {}
    for strategy in ["theta", "naive_cl", "baseline"]:
        p = base_dir / f"train_{strategy}" / "training_stats.json"
        if p.exists():
            all_stats[strategy] = load_json(str(p))
            logger.info(f"Loaded {len(all_stats[strategy])} epochs for '{strategy}'")
        else:
            logger.warning(f"No training_stats.json for strategy '{strategy}' at {p}")
    return all_stats


def _field(stats: List[dict], key: str) -> np.ndarray:
    return np.array([r.get(key) for r in stats], dtype=float)


# ── Plot functions ────────────────────────────────────────────────────────────

def plot_loss_curves(all_stats: Dict, plot_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    for strategy, stats in all_stats.items():
        epochs    = _field(stats, "epoch")
        train_loss = _field(stats, "train_loss")
        val_loss   = _field(stats, "val_loss")
        c = COLORS[strategy]
        l = LABELS[strategy]
        axes[0].plot(epochs, train_loss, color=c, label=l, linewidth=1.8)
        axes[1].plot(epochs, val_loss,   color=c, label=l, linewidth=1.8)

    axes[0].set_title("Training Loss", fontsize=13)
    axes[1].set_title("Validation Loss", fontsize=13)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = str(plot_dir / "loss_curves.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info(f"Saved → {out}")


def plot_accuracy_curves(all_stats: Dict, plot_dir: Path):
    fig, ax = plt.subplots(figsize=(10, 5))

    for strategy, stats in all_stats.items():
        epochs   = _field(stats, "epoch")
        val_acc  = _field(stats, "val_acc")
        ax.plot(epochs, val_acc, color=COLORS[strategy],
                label=LABELS[strategy], linewidth=2)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Validation Top-1 Accuracy (%)", fontsize=12)
    ax.set_title("Validation Accuracy: PUDF vs Baselines", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = str(plot_dir / "accuracy_curves.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info(f"Saved → {out}")


def plot_theta_curves(all_stats: Dict, plot_dir: Path):
    if "theta" not in all_stats:
        logger.warning("No PUDF stats found – skipping theta curve plot")
        return

    stats  = all_stats["theta"]
    epochs = _field(stats, "epoch")
    theta_raw  = _field(stats, "theta_raw")
    theta_used = _field(stats, "theta_used")

    fig, ax = plt.subplots(figsize=(10, 4))
    mask_raw = ~np.isnan(theta_raw)
    ax.plot(epochs[mask_raw], theta_raw[mask_raw],
            "o--", color="#90CAF9", label="θ raw (estimated)", alpha=0.7, markersize=4)
    ax.plot(epochs, theta_used,
            "-",  color=COLORS["theta"], label="θ used (monotonic)", linewidth=2)
    ax.axhline(0, color="black", linewidth=0.6, linestyle=":")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Ability θ", fontsize=12)
    ax.set_title("Model Ability Trajectory (PUDF)", fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = str(plot_dir / "theta_curves.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info(f"Saved → {out}")


def plot_sample_count(all_stats: Dict, plot_dir: Path):
    fig, ax = plt.subplots(figsize=(10, 4))

    for strategy, stats in all_stats.items():
        if "n_train_samples" not in stats[0]:
            continue
        epochs = _field(stats, "epoch")
        counts = _field(stats, "n_train_samples")
        ax.plot(epochs, counts, color=COLORS[strategy],
                label=LABELS[strategy], linewidth=2)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("# Training Samples Used", fontsize=12)
    ax.set_title("Effective Training Set Size per Epoch", fontsize=13)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{int(x):,}"
    ))
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = str(plot_dir / "sample_count_curves.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info(f"Saved → {out}")


def plot_final_comparison(all_stats: Dict, eval_results: Optional[List[dict]],
                          plot_dir: Path):
    """Bar chart of final validation accuracy."""
    strategies, accs = [], []

    if eval_results:
        for r in eval_results:
            strategies.append(LABELS.get(r["strategy"], r["strategy"]))
            accs.append(r["top1_acc"])
    else:
        # Fall back to last epoch in training stats
        for strategy, stats in all_stats.items():
            strategies.append(LABELS[strategy])
            accs.append(stats[-1].get("val_acc", 0.0))

    colors = [COLORS.get(s.split()[0].lower(), "#888") for s in
              ["theta", "naive_cl", "baseline"][:len(strategies)]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(strategies, accs, color=list(COLORS.values())[:len(strategies)],
                  alpha=0.85, edgecolor="white", width=0.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=11)

    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=12)
    ax.set_title("Final Validation Accuracy Comparison", fontsize=13)
    ax.set_ylim(0, min(100, max(accs) + 5))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = str(plot_dir / "final_comparison.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info(f"Saved → {out}")


def plot_eval_table(eval_results: List[dict], plot_dir: Path):
    """Render evaluation results as a matplotlib table image."""
    if not eval_results:
        return

    rows   = []
    cols   = ["Strategy", "Epoch", "Top-1 (%)", "Top-5 (%)"]
    for r in eval_results:
        rows.append([
            LABELS.get(r["strategy"], r["strategy"]),
            str(r["epoch"]),
            f"{r['top1_acc']:.2f}",
            f"{r['top5_acc']:.2f}",
        ])

    fig, ax = plt.subplots(figsize=(8, 1 + 0.5 * len(rows)))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=cols,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(12)
    tbl.scale(1.2, 1.6)
    ax.set_title("Evaluation Results Summary", fontsize=14, pad=20)
    fig.tight_layout()
    out = str(plot_dir / "eval_table.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Plot training results")
    parser.add_argument("--config",     default="config.yaml")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg      = load_config(args.config)
    base_dir = Path(args.output_dir or cfg["output_dir"])
    plot_dir = base_dir / "plots" / "phase3"
    plot_dir.mkdir(parents=True, exist_ok=True)

    log_file = str(plot_dir / "plot_results.log")
    global logger
    logger = get_logger("plot_results", log_file=log_file)

    # Load training stats
    all_stats = load_stats(base_dir)
    if not all_stats:
        logger.error("No training_stats.json found. Train at least one model first.")
        sys.exit(1)

    # Load eval results (if available)
    eval_path = base_dir / "eval" / "eval_results.json"
    eval_results = load_json(str(eval_path)) if eval_path.exists() else None

    # Generate all plots
    plot_loss_curves(all_stats, plot_dir)
    plot_accuracy_curves(all_stats, plot_dir)
    plot_theta_curves(all_stats, plot_dir)
    plot_sample_count(all_stats, plot_dir)
    plot_final_comparison(all_stats, eval_results, plot_dir)
    if eval_results:
        plot_eval_table(eval_results, plot_dir)

    logger.info(f"\nAll plots saved to {plot_dir}")


if __name__ == "__main__":
    main()
