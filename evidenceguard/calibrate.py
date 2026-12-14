"""Temperature scaling: make EvidenceGuard's confidence scores honest.

A trained model is often over-confident (says 0.99 when it is right 85% of the
time). We learn one number T on the validation set and divide the logits by it.
This does not change which label is predicted, only how confident it is.

Usage:
    python evidenceguard/calibrate.py
Output:
    evidenceguard/models/evidenceguard/temperature.json
    evidenceguard/results/calibration.json, reliability.png
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evidenceguard import config  # noqa: E402
from evidenceguard.metrics import expected_calibration_error  # noqa: E402
from src.verification.evidence_guard import EvidenceGuard, softmax  # noqa: E402


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> float:
    import torch
    logits_t = torch.tensor(logits, dtype=torch.float64)
    labels_t = torch.tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)   # T = exp(log_t) stays positive
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits_t / log_t.exp(), labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=config.MODEL_OUTPUT_DIR)
    p.add_argument("--max-val", type=int, default=10000)
    args = p.parse_args()

    val = pd.read_csv(config.SPLITS_DIR / "val.csv").dropna(subset=["evidence", "claim", "label"])
    if len(val) > args.max_val:
        val = val.sample(n=args.max_val, random_state=config.SEED)
    labels = val["label"].map(config.LABEL2ID).to_numpy()

    guard = EvidenceGuard(args.model, temperature=1.0, max_length=config.MAX_LENGTH)
    logits = guard.logits(val["evidence"].tolist(), val["claim"].tolist(), batch_size=config.EVAL_BATCH_SIZE)

    temperature = fit_temperature(logits, labels)
    before = softmax(logits)
    after = softmax(logits / temperature)
    report = {
        "temperature": temperature,
        "val_pairs": len(val),
        "nll_before": nll(before, labels),
        "nll_after": nll(after, labels),
        "ece_before": expected_calibration_error(before, labels),
        "ece_after": expected_calibration_error(after, labels),
    }

    (args.model / "temperature.json").write_text(json.dumps({"temperature": temperature}, indent=2))
    config.ensure_dirs()
    (config.RESULTS_DIR / "calibration.json").write_text(json.dumps(report, indent=2))
    plot_reliability(before, after, labels)
    print(json.dumps(report, indent=2))


def plot_reliability(before: np.ndarray, after: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    edges = np.linspace(0, 1, n_bins + 1)
    for probs, name in ((before, "before"), (after, "after temperature scaling")):
        conf = probs.max(axis=1)
        correct = probs.argmax(axis=1) == labels
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (conf > lo) & (conf <= hi)
            if mask.sum() >= 10:
                xs.append(conf[mask].mean())
                ys.append(correct[mask].mean())
        ax.plot(xs, ys, "o-", label=name)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title("Reliability diagram (validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "reliability.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
