"""Data classes shared by the verification modules."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
NEI = "NOT_ENOUGH_EVIDENCE"
LABELS = [SUPPORTED, CONTRADICTED, NEI]

# Decision made by the risk controller for each claim
VERIFIED = "VERIFIED"        # shown as verified (p_supported above the risk threshold)
FLAGGED = "FLAGGED"          # evidence contradicts the claim
UNVERIFIED = "UNVERIFIED"    # not enough support to pass the threshold


@dataclass
class EvidenceSentence:
    text: str
    score: float                         # similarity to the claim
    chunk_index: int                     # position in the retrieved chunks list
    metadata: Dict[str, Any] = field(default_factory=dict)  # file, page, timestamp, ...


@dataclass
class ClaimResult:
    claim: str
    label: str                           # SUPPORTED / CONTRADICTED / NOT_ENOUGH_EVIDENCE
    probabilities: Dict[str, float]      # calibrated probability for each label
    status: str = UNVERIFIED             # VERIFIED / FLAGGED / UNVERIFIED
    threshold: Optional[float] = None    # risk threshold used (lambda)
    evidence: List[EvidenceSentence] = field(default_factory=list)

    @property
    def p_supported(self) -> float:
        return self.probabilities.get(SUPPORTED, 0.0)


@dataclass
class AnswerVerdict:
    claims: List[ClaimResult]
    alpha: float
    overall: str                         # VERIFIED / PARTIALLY_VERIFIED / FLAGGED / UNVERIFIED / NO_CLAIMS
    latency_ms: float = 0.0

    @property
    def verified_count(self) -> int:
        return sum(1 for c in self.claims if c.status == VERIFIED)

    def summary(self) -> Dict[str, Any]:
        return {
            "overall": self.overall,
            "alpha": self.alpha,
            "claims": len(self.claims),
            "verified": self.verified_count,
            "flagged": sum(1 for c in self.claims if c.status == FLAGGED),
            "unverified": sum(1 for c in self.claims if c.status == UNVERIFIED),
            "latency_ms": round(self.latency_ms, 1),
        }


def overall_status(claims: List[ClaimResult]) -> str:
    """Answer-level rule: any contradicted claim flags the answer; all verified
    means verified; a mix of verified and unverified is partially verified."""
    if not claims:
        return "NO_CLAIMS"
    statuses = [c.status for c in claims]
    if FLAGGED in statuses:
        return FLAGGED
    if all(s == VERIFIED for s in statuses):
        return VERIFIED
    if VERIFIED in statuses:
        return "PARTIALLY_VERIFIED"
    return UNVERIFIED
