"""Compare EvidenceGuard with the baselines on the held-out test split.

Systems compared:
    phase1_validator  the rule-based ResponseValidator from Phase I (pass / fail only)
    ready_made_nli    a ready-made NLI model (config.BASELINE_NLI_MODEL), not trained by us
    evidenceguard     our fine-tuned model

Metrics:
    macro_f1 / accuracy      3-class (not available for the Phase I validator)
    supported_f1             F1 of the "Supported" decision (all systems)
    false_acceptance         share of NOT-supported claims accepted (lower is better)
    risk_controlled_*        same, using the conformal threshold at the default alpha
    latency_ms_per_claim

Test sets: the "test" split (FEVER + our own data, reported per source) and, if it
exists, the hand-labelled gold set from labelling_app.py.

Usage:
    python evidenceguard/evaluate.py
    python evidenceguard/evaluate.py --max-test 3000 --skip-baseline
Output:
    evidenceguard/results/evaluation.json, comparison.md, confusion_matrix.png,
    errors_by_perturbation.md
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evidenceguard import config  # noqa: E402
from evidenceguard.metrics import (  # noqa: E402
    accuracy, binary_f1, confusion_matrix, false_acceptance_rate, macro_f1,
)
from src.verification.evidence_guard import EvidenceGuard  # noqa: E402
from src.verification.risk_controller import RISK_CONFIG_FILE, RiskController  # noqa: E402

SUPPORTED_ID = config.LABEL2ID[config.SUPPORTED]


def load_test_sets(max_test: int = None) -> dict:
    sets = {}
    test = pd.read_csv(config.SPLITS_DIR / "test.csv").dropna(subset=["evidence", "claim", "label"])
    if max_test and len(test) > max_test:
        test = test.sample(n=max_test, random_state=config.SEED)
    for source, part in test.groupby("source"):
        sets[f"test_{source}"] = part.reset_index(drop=True)
    sets["test_all"] = test.reset_index(drop=True)
    gold = config.LABELS_DIR / "gold.csv"
    if gold.exists():
        sets["gold_hand_labelled"] = pd.read_csv(gold).dropna(subset=["evidence", "claim", "label"])
    return sets


def load_phase1_validator():
    """Import ResponseValidator by file path, so the whole Phase I LLM package
    (Ollama client etc.) is not imported."""
    path = config.REPO_ROOT / "src" / "llm" / "response_validator.py"
    spec = importlib.util.spec_from_file_location("phase1_response_validator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import logging
    logging.getLogger("offline_rag").setLevel(logging.ERROR)   # quiet per-claim validator logs
    return module.ResponseValidator


def eval_nli(guard: EvidenceGuard, df: pd.DataFrame, risk: RiskController = None) -> dict:
    start = time.perf_counter()
    probs = guard.predict_proba(df["evidence"].tolist(), df["claim"].tolist(), batch_size=config.EVAL_BATCH_SIZE)
    latency = (time.perf_counter() - start) * 1000 / max(1, len(df))
    y = df["label"].map(config.LABEL2ID).to_numpy()
    pred = probs.argmax(axis=1)
    is_sup = y == SUPPORTED_ID
    accepted = pred == SUPPORTED_ID
    out = {
        "pairs": len(df),
        "accuracy": accuracy(y, pred),
        "macro_f1": macro_f1(y, pred, len(config.LABELS)),
        "supported_f1": binary_f1(is_sup, accepted),
        "false_acceptance": false_acceptance_rate(is_sup, accepted),
        "latency_ms_per_claim": latency,
        "_probs": probs,
        "_pred": pred,
    }
    if risk is not None:
        rc_accept = probs[:, SUPPORTED_ID] > risk.threshold
        out["risk_controlled_false_acceptance"] = false_acceptance_rate(is_sup, rc_accept)
        out["risk_controlled_coverage"] = float(rc_accept[is_sup].mean()) if is_sup.any() else 0.0
    return out


def eval_phase1(validator, df: pd.DataFrame) -> dict:
    start = time.perf_counter()
    accepted = np.array([
        bool(validator.validate_detailed(answer=c, context=e, query="")[0])
        for e, c in zip(df["evidence"], df["claim"])
    ])
    latency = (time.perf_counter() - start) * 1000 / max(1, len(df))
    is_sup = (df["label"] == config.SUPPORTED).to_numpy()
    return {
        "pairs": len(df),
        "accuracy": None,
        "macro_f1": None,
        "supported_f1": binary_f1(is_sup, accepted),
        "false_acceptance": false_acceptance_rate(is_sup, accepted),
        "latency_ms_per_claim": latency,
    }


def public(metrics: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items() if not k.startswith("_")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=config.MODEL_OUTPUT_DIR)
    p.add_argument("--baseline", default=config.BASELINE_NLI_MODEL)
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--skip-phase1", action="store_true")
    p.add_argument("--max-test", type=int, default=None)
    p.add_argument("--alpha", type=float, default=config.DEFAULT_ALPHA)
    args = p.parse_args()

    config.ensure_dirs()
    sets = load_test_sets(args.max_test)

    # Load Hugging Face models before importing Phase I code (its settings switch HF to offline mode).
    ours = EvidenceGuard(args.model, max_length=config.MAX_LENGTH)
    risk = None
    if (args.model / RISK_CONFIG_FILE).exists():
        risk = RiskController.from_file(args.model, alpha=args.alpha)
    else:
        print("Note: no risk_config.json yet; run conformal.py for risk-controlled results.")
    baseline = None if args.skip_baseline else EvidenceGuard(args.baseline, max_length=config.MAX_LENGTH)
    validator = None if args.skip_phase1 else load_phase1_validator()

    results, table_rows = {}, []
    for set_name, df in sets.items():
        results[set_name] = {}
        systems = []
        if validator is not None:
            systems.append(("phase1_validator", lambda d: eval_phase1(validator, d)))
        if baseline is not None:
            systems.append(("ready_made_nli", lambda d: eval_nli(baseline, d)))
        systems.append(("evidenceguard", lambda d: eval_nli(ours, d, risk)))
        for name, fn in systems:
            print(f"Evaluating {name} on {set_name} ({len(df)} pairs) ...")
            m = fn(df)
            results[set_name][name] = m
            table_rows.append({"test set": set_name, "system": name, **public(m)})

        if set_name == "test_all":
            ours_m = results[set_name]["evidenceguard"]
            plot_confusion(df, ours_m["_pred"])
            error_analysis(df, ours_m["_pred"])

    table = pd.DataFrame(table_rows)
    (config.RESULTS_DIR / "comparison.md").write_text(table.to_markdown(index=False, floatfmt=".4f"))
    (config.RESULTS_DIR / "evaluation.json").write_text(json.dumps(
        {s: {n: public(m) for n, m in r.items()} for s, r in results.items()}, indent=2))
    print(table.to_string(index=False))
    print(f"\nResults saved to {config.RESULTS_DIR}")


def plot_confusion(df: pd.DataFrame, pred: np.ndarray) -> None:
    y = df["label"].map(config.LABEL2ID).to_numpy()
    cm = confusion_matrix(y, pred, len(config.LABELS))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names = ["Supported", "Contradicted", "Not enough"]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("EvidenceGuard confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def error_analysis(df: pd.DataFrame, pred: np.ndarray) -> None:
    """Accuracy by perturbation type on our own data (dates, numbers, names, negation)."""
    if "perturbation" not in df.columns:
        return
    own = df.assign(pred=[config.ID2LABEL[int(i)] for i in pred])
    own = own[own["source"] == "own"]
    if own.empty:
        return
    summary = (own.assign(correct=own["pred"] == own["label"])
                  .groupby(["label", "perturbation"])["correct"]
                  .agg(pairs="size", accuracy="mean").reset_index())
    (config.RESULTS_DIR / "errors_by_perturbation.md").write_text(summary.to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
