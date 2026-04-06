"""
Phase 2 – Online IRT ability (θ) estimation.

Directly ported from cl-irt/PUDF_GLUE/irt_scoring.py with vision-specific
inference helpers added.

Key functions
─────────────
calculate_theta(difficulties, response_pattern, num_obs)
    MLE estimate of a model's ability θ given item difficulties and a binary
    response pattern.  Response pattern uses ±1 encoding (1 = correct,
    −1 = incorrect), matching the original PUDF paper.

estimate_ability(model, calibration_loader, device, num_obs)
    Run inference over a calibration DataLoader, collect (difficulty, 0/1)
    pairs, convert to ±1, and call calculate_theta.

calculate_diff_threshold(p_correct, theta)
    Convenience: the IRT difficulty value at which P(correct|θ) = p_correct.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from torch.utils.data import DataLoader


# ── Core IRT maths ────────────────────────────────────────────────────────────

def _theta_fn(difficulties: List[float],
              student_prior,
              response_pattern: List[int]):
    """
    Return the negative log-posterior of θ given items and responses.

    response_pattern: list of +1 (correct) or -1 (incorrect)
    """
    def fn(theta_vec):
        theta = theta_vec[0]
        probs = expit(theta - np.array(difficulties))
        ll    = student_prior.logpdf(theta)
        for p, r in zip(probs, response_pattern):
            ll += np.log1p((2.0 * p - 1.0) * r)
        return -ll
    return fn


def calculate_theta(
    difficulties: List[float],
    response_pattern: List[int],
    num_obs: int = -1,
) -> np.ndarray:
    """
    Estimate model ability θ via MAP optimisation (Nelder-Mead).

    Args:
        difficulties:     List of IRT item difficulties (β).
        response_pattern: List of ±1 (1 = correct, −1 = wrong).
        num_obs:          If > 0, subsample this many observations for speed.

    Returns:
        1-element numpy array containing θ̂.
    """
    student_prior = norm(loc=0.0, scale=1.0)

    if num_obs > 0 and num_obs < len(difficulties):
        idx          = np.random.choice(len(difficulties), num_obs, replace=False)
        difficulties = [difficulties[i] for i in idx]
        response_pattern = [response_pattern[i] for i in idx]

    fn     = _theta_fn(difficulties, student_prior, response_pattern)
    result = minimize(fn, [0.1], method="Nelder-Mead")
    return result["x"]


def calculate_diff_threshold(p_correct: float, theta: float) -> float:
    """
    IRT difficulty value where P(correct|θ) = p_correct.

    Derivation: P = σ(θ − β)  ⟹  β = θ − logit(p_correct)
    """
    return np.log(1.0 / p_correct - 1.0) + theta


# ── Vision inference helper ───────────────────────────────────────────────────

@torch.no_grad()
def estimate_ability(
    model: nn.Module,
    calibration_loader: DataLoader,
    device: torch.device,
    num_obs: int = -1,
) -> Tuple[float, float]:
    """
    Estimate the current model's ability θ on the calibration subset.

    The calibration DataLoader must yield batches of
        (image, label, sample_id, difficulty).

    Args:
        model:              The model being trained (eval mode is set internally).
        calibration_loader: DataLoader over CalibrationSubset.
        device:             Compute device.
        num_obs:            Number of calibration items used for θ estimation.
                            -1 = use all.

    Returns:
        (theta_hat, elapsed_seconds)
    """
    model.eval()
    all_difficulties:     List[float] = []
    all_response_pattern: List[int]   = []

    for images, labels, _sids, diffs in calibration_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        preds  = logits.argmax(dim=1)
        correct = (preds == labels).cpu().numpy()  # bool array

        # Convert 0/1 to ±1 encoding required by calculate_theta
        rp = (correct.astype(np.int32) * 2 - 1).tolist()  # +1 or -1

        all_difficulties.extend(diffs.numpy().tolist())
        all_response_pattern.extend(rp)

    t0 = time.perf_counter()
    theta_vec = calculate_theta(all_difficulties, all_response_pattern, num_obs)
    elapsed   = time.perf_counter() - t0

    return float(theta_vec[0]), elapsed


# ── Monotonic theta tracker ───────────────────────────────────────────────────

class MonotonicThetaTracker:
    """
    Wraps theta estimation to enforce a monotonically non-decreasing ability
    estimate (with a small forced increment when theta regresses).

    Matches the `prev_cap` / `cur_cap` logic in the reference PUDF code.
    """

    def __init__(self, init_theta: float = -5.0, min_increment: float = 0.1):
        self.prev_theta    = init_theta
        self.min_increment = min_increment
        self.current_theta = init_theta

    def update(self, raw_theta: float) -> float:
        if raw_theta > self.prev_theta:
            self.current_theta = raw_theta
        else:
            # Force a small upward step to avoid getting stuck
            self.current_theta = self.prev_theta + self.min_increment
        self.prev_theta = raw_theta
        return self.current_theta

    @property
    def theta(self) -> float:
        return self.current_theta
