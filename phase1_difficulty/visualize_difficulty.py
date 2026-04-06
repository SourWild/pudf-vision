"""
Phase 1 – Step 4: Visualise the IRT difficulty distribution.

Produces:
  • difficulty_histogram.png   – overall difficulty histogram
  • difficulty_by_class.png    – per-class mean difficulty (top-30 easiest/hardest)
  • difficulty_stats.json      – summary statistics

Usage:
  cd /home/students/code/pudf_vision
  python phase1_difficulty/visualize_difficulty.py --config config.yaml
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, load_config, load_json, save_json

logger = get_logger("visualize_difficulty")


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_imagenet_class_names(devkit_dir: str) -> dict:
    """
    Try to load WordNet→class-name mapping from the ImageNet devkit.
    Falls back to using the synset folder name as-is.
    """
    meta_path = os.path.join(devkit_dir, "data", "meta.mat")
    try:
        import scipy.io
        meta = scipy.io.loadmat(meta_path)
        synsets = meta["synsets"]
        wnid_to_name = {}
        for entry in synsets[0]:
            wnid = str(entry[1][0])
            name = str(entry[2][0]).split(",")[0]
            wnid_to_name[wnid] = name
        return wnid_to_name
    except Exception:
        logger.warning("Could not load devkit meta.mat – using synset IDs as names")
        return {}


def group_by_class(diff_map: dict) -> dict:
    """
    Group difficulty values by ImageNet class (synset).

    sample_id format: "n01440764/n01440764_10026"
    """
    by_class: dict = defaultdict(list)
    for sample_id, diff in diff_map.items():
        cls = sample_id.split("/")[0]
        by_class[cls].append(diff)
    return dict(by_class)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_histogram(diff_values: list, out_path: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(diff_values, bins=80, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(diff_values), color="red",    linestyle="--", label=f"mean={np.mean(diff_values):.2f}")
    ax.axvline(np.median(diff_values), color="orange", linestyle="--", label=f"median={np.median(diff_values):.2f}")
    ax.set_xlabel("IRT Difficulty (β)", fontsize=13)
    ax.set_ylabel("Number of Images", fontsize=13)
    ax.set_title("ImageNet Training Set: IRT Difficulty Distribution", fontsize=14)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved histogram → {out_path}")


def plot_class_difficulty(by_class: dict, wnid_to_name: dict,
                          out_path: str, top_n: int = 30):
    class_means = {cls: np.mean(vals) for cls, vals in by_class.items()}
    sorted_cls  = sorted(class_means, key=class_means.get)

    # Show top_n easiest and top_n hardest
    selected = sorted_cls[:top_n] + sorted_cls[-top_n:]
    means    = [class_means[c] for c in selected]
    labels   = [wnid_to_name.get(c, c) for c in selected]

    colors = ["#2ecc71"] * top_n + ["#e74c3c"] * top_n

    fig, ax = plt.subplots(figsize=(14, max(8, len(selected) * 0.3)))
    y_pos = np.arange(len(selected))
    ax.barh(y_pos, means, color=colors, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean IRT Difficulty (β)", fontsize=12)
    ax.set_title(f"Top-{top_n} Easiest (green) vs Hardest (red) Classes", fontsize=13)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved class difficulty chart → {out_path}")


def plot_class_difficulty_boxplot(by_class: dict, wnid_to_name: dict,
                                  out_path: str, top_n: int = 20):
    """Box-plot for the top_n hardest and easiest classes."""
    class_means = {cls: np.mean(vals) for cls, vals in by_class.items()}
    sorted_cls  = sorted(class_means, key=class_means.get)
    selected    = sorted_cls[:top_n] + sorted_cls[-top_n:]

    data   = [by_class[c] for c in selected]
    labels = [wnid_to_name.get(c, c) for c in selected]

    fig, ax = plt.subplots(figsize=(14, max(8, len(selected) * 0.35)))
    bp = ax.boxplot(data, vert=False, patch_artist=True, notch=False)

    colors = ["#2ecc71"] * top_n + ["#e74c3c"] * top_n
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_yticks(range(1, len(selected) + 1))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("IRT Difficulty (β)", fontsize=12)
    ax.set_title(f"Difficulty Distribution: Top-{top_n} Easiest vs Hardest Classes", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved boxplot → {out_path}")


# ── Summary statistics ────────────────────────────────────────────────────────

def compute_stats(diff_map: dict, by_class: dict) -> dict:
    vals = np.array(list(diff_map.values()))
    class_means = {cls: float(np.mean(v)) for cls, v in by_class.items()}
    sorted_cls  = sorted(class_means, key=class_means.get)

    return {
        "n_samples":     len(vals),
        "n_classes":     len(by_class),
        "min":           float(vals.min()),
        "max":           float(vals.max()),
        "mean":          float(vals.mean()),
        "median":        float(np.median(vals)),
        "std":           float(vals.std()),
        "p25":           float(np.percentile(vals, 25)),
        "p75":           float(np.percentile(vals, 75)),
        "easiest_class": sorted_cls[0],
        "hardest_class": sorted_cls[-1],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualise IRT difficulty distribution")
    parser.add_argument("--config",       default="config.yaml")
    parser.add_argument("--output-dir",   default=None)
    parser.add_argument("--top-n",        type=int, default=30,
                        help="Number of easiest/hardest classes to show")
    args = parser.parse_args()

    cfg      = load_config(args.config)
    base_dir = Path(args.output_dir or cfg["output_dir"])
    plot_dir = base_dir / "plots" / "phase1"
    plot_dir.mkdir(parents=True, exist_ok=True)

    log_file = str(plot_dir / "visualize_difficulty.log")
    global logger
    logger = get_logger("visualize_difficulty", log_file=log_file)

    # Load difficulty map
    diff_map_path = base_dir / "difficulty_map.json"
    if not diff_map_path.exists():
        logger.error(f"difficulty_map.json not found at {diff_map_path}. "
                     "Run fit_irt.py first.")
        sys.exit(1)

    diff_map = load_json(str(diff_map_path))
    logger.info(f"Loaded {len(diff_map)} difficulties from {diff_map_path}")

    # Load class names (optional)
    devkit_dir   = os.path.join(cfg["imagenet_dir"], "ILSVRC2012_devkit_t12")
    wnid_to_name = load_imagenet_class_names(devkit_dir)

    diff_values = list(diff_map.values())
    by_class    = group_by_class(diff_map)

    # ── Plots ────────────────────────────────────────────────────────────────
    plot_histogram(
        diff_values,
        str(plot_dir / "difficulty_histogram.png"),
    )
    plot_class_difficulty(
        by_class, wnid_to_name,
        str(plot_dir / "difficulty_by_class_bar.png"),
        top_n=args.top_n,
    )
    plot_class_difficulty_boxplot(
        by_class, wnid_to_name,
        str(plot_dir / "difficulty_by_class_box.png"),
        top_n=min(args.top_n, 20),
    )

    # ── Stats ─────────────────────────────────────────────────────────────────
    stats = compute_stats(diff_map, by_class)
    stats_path = str(plot_dir / "difficulty_stats.json")
    save_json(stats, stats_path)
    logger.info(f"Stats: {json.dumps(stats, indent=2)}")
    logger.info(f"Stats saved → {stats_path}")


if __name__ == "__main__":
    main()
