"""Combine FEVER and our own perturbed pairs into train / val / calibration / test.

    train        FEVER train            + 70% of own pairs
    val          30% of FEVER dev       + 10% of own pairs   (early stopping, temperature)
    calibration  35% of FEVER dev       + 10% of own pairs   (conformal threshold)
    test         35% of FEVER dev       + 10% of own pairs   (final results, never tuned on)

Splitting is by "group" (one FEVER claim, or one of our sentences), so the same
claim never appears in two splits.

Usage:
    python evidenceguard/data/build_splits.py
    python evidenceguard/data/build_splits.py --no-own      # FEVER only (pilot run)

Output: evidenceguard/datasets/splits/{train,val,calibration,test}.csv
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evidenceguard import config  # noqa: E402

COLUMNS = ["id", "group", "evidence", "claim", "label", "source", "perturbation"]


def read_pairs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "perturbation" not in df.columns:
        df["perturbation"] = "none"
    return df[COLUMNS]


def split_by_group(df: pd.DataFrame, fractions: Dict[str, float], seed: int) -> Dict[str, pd.DataFrame]:
    """Assign whole groups to splits so their sizes roughly match `fractions`."""
    groups = df["group"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    names = list(fractions)
    bounds = np.cumsum([fractions[n] for n in names])
    bounds = bounds / bounds[-1]
    cut_points = (bounds * len(groups)).round().astype(int)
    out, start = {}, 0
    for name, end in zip(names, cut_points):
        chosen = set(groups[start:end])
        out[name] = df[df["group"].isin(chosen)]
        start = end
    return out


def summarise(splits: Dict[str, pd.DataFrame]) -> None:
    for name, df in splits.items():
        counts = df.groupby(["source", "label"]).size().unstack(fill_value=0)
        print(f"\n{name}: {len(df)} pairs")
        print(counts.to_string())


def main(argv: Sequence[str] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-own", action="store_true", help="Use FEVER only.")
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args(argv)

    fever_train_path = config.FEVER_DIR / "train.csv"
    fever_dev_path = config.FEVER_DIR / "dev.csv"
    if not fever_train_path.exists():
        sys.exit("FEVER data not found. Run evidenceguard/data/prepare_fever.py first.")

    fever_train = read_pairs(fever_train_path)
    fever_dev = read_pairs(fever_dev_path)
    dev_parts = split_by_group(fever_dev, {"val": 0.30, "calibration": 0.35, "test": 0.35}, args.seed)

    splits = {
        "train": [fever_train],
        "val": [dev_parts["val"]],
        "calibration": [dev_parts["calibration"]],
        "test": [dev_parts["test"]],
    }

    if not args.no_own:
        if config.PERTURBED_CSV.exists():
            own = read_pairs(config.PERTURBED_CSV)
            own_parts = split_by_group(
                own, {"train": 0.70, "val": 0.10, "calibration": 0.10, "test": 0.10}, args.seed)
            for name, part in own_parts.items():
                splits[name].append(part)
        else:
            print(f"Note: {config.PERTURBED_CSV} not found; building FEVER-only splits. "
                  "Run generate_perturbations.py to add our own data.")

    config.ensure_dirs()
    final = {}
    for name, parts in splits.items():
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=args.seed)
        df.to_csv(config.SPLITS_DIR / f"{name}.csv", index=False, encoding="utf-8")
        final[name] = df

    summarise(final)
    print(f"\nSaved to {config.SPLITS_DIR}")


if __name__ == "__main__":
    main()
