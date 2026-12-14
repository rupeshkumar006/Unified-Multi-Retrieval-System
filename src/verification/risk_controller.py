"""Risk-controlled answering.

The guarantee
-------------
Using a held-out calibration set, we pick a threshold lambda so that, for a new
claim that is NOT supported by its evidence,

        P( p_supported > lambda ) <= alpha

i.e. among claims that are not supported, at most alpha (for example 5%) are
wrongly shown as VERIFIED. This is split conformal prediction applied to the
not-supported class only (class-conditional conformal). It holds for any model,
provided calibration and new claims come from the same distribution
(exchangeability), so the calibration set must look like real usage.

How lambda is chosen
--------------------
Take the p_supported scores of the n0 NOT-supported calibration claims, sort
them ascending, and set lambda to the k-th smallest with

        k = ceil( (n0 + 1) * (1 - alpha) )

A new not-supported claim's score is equally likely to fall in any of the
n0 + 1 rank positions, so it exceeds the k-th smallest calibration score with
probability at most (n0 + 1 - k) / (n0 + 1) <= alpha. Claims are accepted only
when p_supported is strictly greater than lambda. If k > n0 there is not enough
calibration data for that alpha and lambda = 1.0 (nothing is accepted).
"""

import json
import math
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Union

import numpy as np

from src.verification.verification_result import (
    CONTRADICTED, FLAGGED, SUPPORTED, UNVERIFIED, VERIFIED, ClaimResult,
)

RISK_CONFIG_FILE = "risk_config.json"


def conformal_threshold(p_supported: Sequence[float], is_supported: Sequence[bool], alpha: float) -> float:
    """Threshold lambda that keeps the false acceptance rate <= alpha."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    scores = np.asarray(p_supported, dtype=float)
    positives = np.asarray(is_supported, dtype=bool)
    negative_scores = np.sort(scores[~positives])
    n0 = len(negative_scores)
    if n0 == 0:
        raise ValueError("Calibration set has no NOT-supported claims.")
    k = math.ceil((n0 + 1) * (1.0 - alpha))
    if k > n0:
        return 1.0
    return float(negative_scores[k - 1])


def min_calibration_negatives(alpha: float) -> int:
    """Smallest number of NOT-supported calibration claims for which alpha is achievable."""
    return math.ceil(1.0 / alpha) - 1


def compute_thresholds(p_supported: Sequence[float], is_supported: Sequence[bool],
                       alphas: Iterable[float]) -> Dict[str, float]:
    return {f"{a:g}": conformal_threshold(p_supported, is_supported, a) for a in alphas}


class RiskController:
    """Turns calibrated probabilities into VERIFIED / FLAGGED / UNVERIFIED."""

    def __init__(self, thresholds: Dict[str, float], alpha: float = 0.05):
        self.thresholds = {float(k): float(v) for k, v in thresholds.items()}
        self.set_alpha(alpha)

    @classmethod
    def from_file(cls, path: Union[str, Path], alpha: float = 0.05) -> "RiskController":
        path = Path(path)
        if path.is_dir():
            path = path / RISK_CONFIG_FILE
        data = json.loads(path.read_text())
        return cls(data["thresholds"], alpha)

    @classmethod
    def fixed(cls, threshold: float = 0.5, alpha: float = 0.05) -> "RiskController":
        """Fixed threshold without a guarantee. Only for demos before calibration
        and for the 'fixed vs conformal threshold' comparison."""
        return cls({alpha: threshold}, alpha)

    def set_alpha(self, alpha: float) -> None:
        if alpha not in self.thresholds:
            available = ", ".join(f"{a:g}" for a in sorted(self.thresholds))
            raise ValueError(f"No threshold for alpha={alpha:g}. Available: {available}")
        self.alpha = alpha
        self.threshold = self.thresholds[alpha]

    def accept(self, p_supported: float) -> bool:
        return p_supported > self.threshold

    def decide(self, probabilities: Dict[str, float]) -> str:
        if self.accept(probabilities.get(SUPPORTED, 0.0)):
            return VERIFIED
        best = max(probabilities, key=probabilities.get)
        if best == CONTRADICTED:
            return FLAGGED
        return UNVERIFIED

    def apply(self, result: ClaimResult) -> ClaimResult:
        result.status = self.decide(result.probabilities)
        result.threshold = self.threshold
        return result


def save_risk_config(path: Union[str, Path], thresholds: Dict[str, float],
                     extra: Optional[dict] = None) -> Path:
    path = Path(path)
    if path.is_dir():
        path = path / RISK_CONFIG_FILE
    payload = {"thresholds": thresholds, **(extra or {})}
    path.write_text(json.dumps(payload, indent=2))
    return path
