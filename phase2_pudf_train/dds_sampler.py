"""
Phase 2 – Dynamic Data Selection (DDS-MAE) and curriculum samplers.

Three sampling strategies are implemented:

1. DDSSampler  (strategy="theta")
   At the start of each epoch, filters the training pool to samples whose
   difficulty β satisfies:
       θ + lower_bound  ≤  β  ≤  θ + upper_bound
   This is the DDS-MAE strategy from the PUDF paper.

   Optionally, within the selected window, samples can be weighted by the
   IRT information function  I(θ, β) = P(β|θ)(1 − P(β|θ)), which peaks when
   β ≈ θ  (maximum information region).

2. NaiveCLSampler  (strategy="naive_cl")
   Fixed curriculum: sorts all samples from easiest to hardest once, then
   expands the selection linearly across epochs from 1% to 100% of the data
   (NAACL-19 linear pacing function).

3. StandardSampler  (strategy="baseline")
   Equivalent to a standard random shuffle — returns all indices shuffled.

All three expose the same interface:
    sampler.update(epoch, theta)  → updates the active index set
    sampler.indices               → current list of training indices
    iter(sampler)                 → iterates over shuffled active indices
    len(sampler)                  → number of active samples this epoch
"""

from __future__ import annotations

import math
import random
from typing import Iterator, List, Optional

import numpy as np
from scipy.special import expit
from torch.utils.data import Sampler

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger

logger = get_logger("dds_sampler")


# ── IRT information function ──────────────────────────────────────────────────

def irt_information(theta: float, difficulties: np.ndarray) -> np.ndarray:
    """
    1PL IRT information function.
        I(θ, β) = P(θ, β) * (1 − P(θ, β))
    where P(θ, β) = σ(θ − β).
    Peaks when θ == β.
    """
    p = expit(theta - difficulties)
    return p * (1.0 - p)


# ── Base sampler ──────────────────────────────────────────────────────────────

class _BaseSampler(Sampler):
    """Common interface shared by all curriculum samplers."""

    def __init__(self, num_total: int, min_samples: int = 1000, seed: int = 42):
        self._num_total   = num_total
        self._min_samples = min_samples
        self._seed        = seed
        self._rng         = random.Random(seed)
        self._indices: List[int] = list(range(num_total))

    @property
    def indices(self) -> List[int]:
        return self._indices

    def update(self, epoch: int, theta: Optional[float] = None):
        raise NotImplementedError

    def __iter__(self) -> Iterator[int]:
        shuffled = list(self._indices)
        self._rng.shuffle(shuffled)
        return iter(shuffled)

    def __len__(self) -> int:
        return len(self._indices)


# ── 1. DDS-MAE Sampler ────────────────────────────────────────────────────────

class DDSSampler(_BaseSampler):
    """
    Dynamic Data Selection via Model Ability Estimation (DDS-MAE).

    At each epoch:
      1. Receive the current ability estimate θ.
      2. Select all training samples with difficulty in
             [θ + lower_bound, θ + upper_bound].
      3. Optionally weight selection by IRT information (weighted sampling).

    Args:
        difficulties:   Array of shape (N,) with IRT difficulty per sample.
        lower_bound:    Left offset from θ for the difficulty window.
        upper_bound:    Right offset from θ for the difficulty window.
        use_info_weight: If True, sample proportionally to I(θ, β) instead
                         of uniform within the window.
        min_samples:    Hard floor on the number of selected samples.
        seed:           Random seed.
    """

    def __init__(
        self,
        difficulties: np.ndarray,
        lower_bound: float = -2.0,
        upper_bound: float = 0.5,
        use_info_weight: bool = False,
        min_samples: int = 1000,
        seed: int = 42,
    ):
        super().__init__(len(difficulties), min_samples, seed)
        self._diffs          = difficulties.astype(np.float32)
        self._lower_bound    = lower_bound
        self._upper_bound    = upper_bound
        self._use_info_weight = use_info_weight
        self._np_rng         = np.random.default_rng(seed)

        # Sort once by difficulty (ascending = easy→hard)
        self._sorted_idx = np.argsort(self._diffs).tolist()

        # Initialise to everything
        self._indices = list(range(len(difficulties)))

    def update(self, epoch: int, theta: Optional[float] = None):
        if theta is None:
            logger.warning("DDSSampler.update called without theta – using all data")
            self._indices = list(range(self._num_total))
            return

        lo = theta + self._lower_bound
        hi = theta + self._upper_bound

        selected = np.where((self._diffs >= lo) & (self._diffs <= hi))[0]

        if len(selected) < self._min_samples:
            # Expand to the closest min_samples samples by difficulty distance
            dist   = np.abs(self._diffs - theta)
            selected = np.argsort(dist)[:self._min_samples]
            logger.info(
                f"  [DDS] Window [{lo:.2f}, {hi:.2f}] too narrow "
                f"({len(selected)} < {self._min_samples}). "
                f"Expanding to {self._min_samples} nearest samples."
            )
        else:
            logger.info(
                f"  [DDS] θ={theta:.3f}  window=[{lo:.2f},{hi:.2f}]  "
                f"selected={len(selected)}/{self._num_total}"
            )

        self._indices = selected.tolist()

    def __iter__(self) -> Iterator[int]:
        if not self._use_info_weight or len(self._indices) == 0:
            shuffled = list(self._indices)
            random.Random(self._seed).shuffle(shuffled)
            return iter(shuffled)

        # Weighted by IRT information function
        selected_diffs = self._diffs[self._indices]
        # Compute theta from most recent update – proxy by midpoint of window
        # (we don't store theta explicitly; this is only called after update)
        weights = irt_information(
            theta=np.median(selected_diffs),  # approximate; good enough
            difficulties=selected_diffs,
        )
        weights = weights / weights.sum()
        chosen  = self._np_rng.choice(
            self._indices, size=len(self._indices), replace=True, p=weights
        )
        return iter(chosen.tolist())


# ── 2. Naive Curriculum Sampler ───────────────────────────────────────────────

class NaiveCLSampler(_BaseSampler):
    """
    Naive Curriculum Learning with linear pacing (NAACL-19 style).

    Sorts all training samples from easiest to hardest once.
    Each epoch, the fraction of data visible increases linearly from
    c_init (1%) to 1.0 over *competency_epochs* epochs, then stays at 1.0.
    """

    def __init__(
        self,
        difficulties: np.ndarray,
        num_epochs: int,
        competency_epochs: int = 30,
        c_init: float = 0.01,
        min_samples: int = 1000,
        seed: int = 42,
    ):
        super().__init__(len(difficulties), min_samples, seed)
        self._diffs             = difficulties.astype(np.float32)
        self._num_epochs        = num_epochs
        self._competency_epochs = competency_epochs
        self._c_init            = c_init

        # Pre-sort by difficulty ascending (easy → hard)
        self._sorted_idx: List[int] = np.argsort(self._diffs).tolist()
        self._indices = self._sorted_idx  # start with all

    def _competency(self, epoch: int) -> float:
        """Linear pacing function: ramp from c_init to 1.0."""
        return min(
            1.0,
            epoch * (1.0 - self._c_init) / max(self._competency_epochs, 1) + self._c_init,
        )

    def update(self, epoch: int, theta: Optional[float] = None):
        comp     = self._competency(epoch)
        num_keep = max(
            min(self._min_samples, self._num_total),
            int(comp * self._num_total),
        )
        self._indices = self._sorted_idx[:num_keep]
        logger.info(
            f"  [NaiveCL] epoch={epoch}  competency={comp:.3f}  "
            f"selected={len(self._indices)}/{self._num_total}"
        )


# ── 3. Standard (baseline) Sampler ───────────────────────────────────────────

class StandardSampler(_BaseSampler):
    """
    Standard random sampling – equivalent to DataLoader(shuffle=True).
    update() is a no-op; all samples are always included.
    """

    def __init__(self, num_total: int, seed: int = 42):
        super().__init__(num_total, min_samples=num_total, seed=seed)
        self._indices = list(range(num_total))

    def update(self, epoch: int, theta: Optional[float] = None):
        pass  # Always use the full dataset


# ── Factory ───────────────────────────────────────────────────────────────────

def make_sampler(
    strategy: str,
    difficulties: np.ndarray,
    num_epochs: int,
    cfg_training: dict,
    seed: int = 42,
) -> _BaseSampler:
    """
    Build the appropriate sampler from a strategy name.

    Args:
        strategy:      "theta" | "naive_cl" | "baseline"
        difficulties:  Array of shape (N,) with per-sample IRT difficulty.
        num_epochs:    Total training epochs (needed for NaiveCL pacing).
        cfg_training:  Training config sub-dict from config.yaml.
        seed:          Random seed.
    """
    min_samples = cfg_training.get("min_train_samples", 5000)

    if strategy == "theta":
        return DDSSampler(
            difficulties=difficulties,
            lower_bound=cfg_training.get("lower_bound", -2.0),
            upper_bound=cfg_training.get("upper_bound", 0.5),
            use_info_weight=cfg_training.get("use_info_weight", False),
            min_samples=min_samples,
            seed=seed,
        )
    elif strategy == "naive_cl":
        return NaiveCLSampler(
            difficulties=difficulties,
            num_epochs=num_epochs,
            competency_epochs=cfg_training.get("competency_epochs", 30),
            min_samples=min_samples,
            seed=seed,
        )
    elif strategy == "baseline":
        return StandardSampler(num_total=len(difficulties), seed=seed)
    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. Choose: theta | naive_cl | baseline"
        )
