"""EvidenceGuard inference: (evidence, claim) -> calibrated label probabilities.

Works with our fine-tuned model and with any ready-made NLI model from Hugging
Face (used as a baseline, and as a stand-in before our model is trained). Label
names are read from the model config and mapped to
SUPPORTED / CONTRADICTED / NOT_ENOUGH_EVIDENCE.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from src.verification.verification_result import CONTRADICTED, LABELS, NEI, SUPPORTED

TEMPERATURE_FILE = "temperature.json"


def map_label_name(name: str) -> Optional[str]:
    """Map a model's own label name to our three labels."""
    n = name.lower().replace("_", " ")
    if "entail" in n or "support" in n:
        return SUPPORTED
    if "contra" in n or "refut" in n:
        return CONTRADICTED
    if "neutral" in n or "not enough" in n or "nei" in n:
        return NEI
    return None


class EvidenceGuard:
    """Loads an NLI-style sequence classifier and scores (evidence, claim) pairs."""

    def __init__(self, model_path: Union[str, Path], device: Optional[str] = None,
                 max_length: int = 256, temperature: Optional[float] = None,
                 local_files_only: bool = False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.model_path = str(model_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path, local_files_only=local_files_only)
        self.model.to(self.device).eval()

        # Column order: model output index for each of our LABELS
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        mapped = {map_label_name(v): k for k, v in id2label.items()}
        missing = [lab for lab in LABELS if lab not in mapped]
        if missing:
            raise ValueError(f"Cannot map model labels {id2label} to {LABELS}; missing {missing}")
        self.label_columns = [mapped[lab] for lab in LABELS]

        self.temperature = temperature if temperature is not None else self._load_temperature()

    def _load_temperature(self) -> float:
        path = Path(self.model_path) / TEMPERATURE_FILE
        if path.exists():
            return float(json.loads(path.read_text())["temperature"])
        return 1.0

    def logits(self, evidences: Sequence[str], claims: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Raw logits in our label order, shape (n, 3)."""
        torch = self.torch
        out = []
        for start in range(0, len(claims), batch_size):
            enc = self.tokenizer(
                list(evidences[start:start + batch_size]),
                list(claims[start:start + batch_size]),
                truncation="longest_first",   # trims the longer text (normally the evidence)
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits.float().cpu().numpy()
            out.append(logits[:, self.label_columns])
        if not out:
            return np.zeros((0, len(LABELS)), dtype=np.float32)
        return np.concatenate(out, axis=0)

    def predict_proba(self, evidences: Sequence[str], claims: Sequence[str],
                      batch_size: int = 32) -> np.ndarray:
        """Temperature-calibrated probabilities in our label order, shape (n, 3)."""
        return softmax(self.logits(evidences, claims, batch_size) / self.temperature)

    def verify(self, claim: str, evidence: str) -> Dict[str, object]:
        """Score one claim against one evidence text."""
        probs = self.predict_proba([evidence], [claim])[0]
        return {
            "label": LABELS[int(probs.argmax())],
            "probabilities": {lab: float(p) for lab, p in zip(LABELS, probs)},
        }


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def labels_from_proba(probs: np.ndarray) -> List[str]:
    return [LABELS[int(i)] for i in np.asarray(probs).argmax(axis=1)]
