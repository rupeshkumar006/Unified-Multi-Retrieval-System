"""Compute risk-control thresholds (lambda) for each alpha and check the guarantee.

Guarantee: among claims that are NOT supported by their evidence, at most alpha
are shown as VERIFIED. See src/verification/risk_controller.py for the method.

Steps:
    1. Score the calibration split with the calibrated EvidenceGuard model.
    2. For each alpha in config.ALPHAS, compute lambda from the NOT-supported claims.
    3. Check on the untouched test split: measured false acceptance rate (should
       be <= alpha) and coverage (share of supported claims still shown).

Usage:
    python evidenceguard/conformal.py
    python evidenceguard/conformal.py --model cross-encoder/nli-MiniLM2-L6-H768 --no-save  # baseline
Output:
    evidenceguard/models/evidenceguard/risk_config.json   (used by the app)
    evidenceguard/results/risk_control.json, risk_control.md
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from evidenceguard import config  # noqa: E402
from evidenceguard.metrics import acceptance_coverage, false_acceptance_rate  # noqa: E402
from src.verification.evidence_guard import EvidenceGuard  # noqa: E402
from src.verification.risk_controller import (  # noqa: E402
    compute_thresholds, min_calibration_negatives, save_risk_config,
)

SUPPORTED_ID = config.LABEL2ID[config.SUPPORTED]


def score(guard: EvidenceGuard, df: pd.DataFrame):
    probs = guard.predict_proba(df["evidence"].tolist(), df["claim"].tolist(), batch_size=config.EVAL_BATCH_SIZE)
    return probs[:, SUPPORTED_ID], (df["label"] == config.SUPPORTED).to_numpy()


def load(name: str, limit: int = None) -> pd.DataFrame:
    df = pd.read_csv(config.SPLITS_DIR / f"{name}.csv").dropna(subset=["evidence", "claim", "label"])
    if limit and len(df) > limit:
        df = df.sample(n=limit, random_state=config.SEED)
    return df.reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(config.MODEL_OUTPUT_DIR))
    p.add_argument("--max-calibration", type=int, default=None)
    p.add_argument("--max-test", type=int, default=None)
    p.add_argument("--no-save", action="store_true", help="Do not write risk_config.json (for baselines).")
    p.add_argument("--tag", default="evidenceguard", help="Name used in the results files.")
    args = p.parse_args()

    calib = load("calibration", args.max_calibration)
    test = load("test", args.max_test)
    guard = EvidenceGuard(args.model, max_length=config.MAX_LENGTH)
    print(f"Model: {args.model}  temperature: {guard.temperature:.3f}")

    cal_scores, cal_pos = score(guard, calib)
    n_neg = int((~cal_pos).sum())
    print(f"Calibration pairs: {len(calib)} (not supported: {n_neg})")
    for a in config.ALPHAS:
        need = min_calibration_negatives(a)
        if n_neg < need:
            print(f"  WARNING: alpha={a:g} needs at least {need} not-supported calibration claims.")

    thresholds = compute_thresholds(cal_scores, cal_pos, config.ALPHAS)

    test_scores, test_pos = score(guard, test)
    rows = []
    for a in config.ALPHAS:
        lam = thresholds[f"{a:g}"]
        accepted = test_scores > lam
        rows.append({
            "alpha": a,
            "lambda": round(lam, 4),
            "test_false_acceptance": round(false_acceptance_rate(test_pos, accepted), 4),
            "guarantee_holds": bool(false_acceptance_rate(test_pos, accepted) <= a),
            "coverage_supported_shown": round(acceptance_coverage(test_pos, accepted), 4),
        })
    # Fixed 0.5 threshold for comparison (no guarantee)
    fixed = test_scores > 0.5
    rows.append({
        "alpha": "fixed 0.5",
        "lambda": 0.5,
        "test_false_acceptance": round(false_acceptance_rate(test_pos, fixed), 4),
        "guarantee_holds": None,
        "coverage_supported_shown": round(acceptance_coverage(test_pos, fixed), 4),
    })
    table = pd.DataFrame(rows)

    # Per source (FEVER vs our own data) at the default alpha
    per_source = {}
    lam = thresholds[f"{config.DEFAULT_ALPHA:g}"]
    for source, part in test.groupby("source"):
        idx = part.index.to_numpy()
        acc = test_scores[idx] > lam
        per_source[source] = {
            "pairs": len(part),
            "false_acceptance": round(false_acceptance_rate(test_pos[idx], acc), 4),
            "coverage": round(acceptance_coverage(test_pos[idx], acc), 4),
        }

    config.ensure_dirs()
    result = {"model": args.model, "temperature": guard.temperature, "calibration_pairs": len(calib),
              "calibration_not_supported": n_neg, "test_pairs": len(test), "thresholds": thresholds,
              "table": rows, f"per_source_alpha_{config.DEFAULT_ALPHA:g}": per_source}
    (config.RESULTS_DIR / f"risk_control_{args.tag}.json").write_text(json.dumps(result, indent=2))
    (config.RESULTS_DIR / f"risk_control_{args.tag}.md").write_text(table.to_markdown(index=False))

    if not args.no_save:
        path = save_risk_config(Path(args.model), thresholds, {
            "guarantee": "P(p_supported > lambda | claim not supported) <= alpha",
            "calibration_pairs": len(calib),
            "calibration_not_supported": n_neg,
            "temperature": guard.temperature,
        })
        print(f"Saved thresholds to {path}")

    print(table.to_string(index=False))
    print(json.dumps(per_source, indent=2))


if __name__ == "__main__":
    main()
