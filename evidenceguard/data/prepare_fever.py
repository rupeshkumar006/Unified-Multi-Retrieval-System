"""Download FEVER in NLI format and convert it to (evidence, claim, label) CSVs.

Usage:
    python evidenceguard/data/prepare_fever.py               # full data
    python evidenceguard/data/prepare_fever.py --limit 20000 # pilot run

Output:
    evidenceguard/datasets/raw/fever/train.csv
    evidenceguard/datasets/raw/fever/dev.csv

Notes:
    * In this dataset copy, "premise" is the CLAIM and "hypothesis" is the EVIDENCE.
    * Labels come from "fever_gold_label" (SUPPORTS / REFUTES / NOT ENOUGH INFO).
    * The "test" split has no labels, so it is skipped. build_splits.py divides the
      labelled "dev" split into calibration and test sets.
    * Needs internet once. Everything after this step works offline.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from evidenceguard import config  # noqa: E402


def convert_split(ds_split, split_name: str, limit: int = None, seed: int = config.SEED) -> pd.DataFrame:
    df = ds_split.to_pandas()
    df = df[df["fever_gold_label"].isin(config.FEVER_LABEL_MAP.keys())]
    out = pd.DataFrame({
        "id": [f"fever-{split_name}-{i}" for i in range(len(df))],
        "group": "fever-" + df["cid"].astype(str).values,   # claim id: keeps one claim in one split
        "evidence": df["hypothesis"].astype(str).str.strip().values,
        "claim": df["premise"].astype(str).str.strip().values,
        "label": df["fever_gold_label"].map(config.FEVER_LABEL_MAP).values,
        "source": "fever",
    })
    out = out[(out["evidence"].str.len() > 0) & (out["claim"].str.len() > 0)]
    out = out.drop_duplicates(subset=["evidence", "claim"])
    if limit and len(out) > limit:
        # stratified sample so every label keeps its share
        out = out.groupby("label").sample(frac=limit / len(out), random_state=seed)
    return out.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None,
                        help="Keep at most this many training pairs (e.g. 20000 for the pilot run).")
    parser.add_argument("--dev-limit", type=int, default=None,
                        help="Keep at most this many dev pairs.")
    parser.add_argument("--dataset", default=config.FEVER_HF_DATASET, help="Hugging Face dataset id.")
    args = parser.parse_args()

    from datasets import load_dataset

    config.ensure_dirs()
    print(f"Loading {args.dataset} ...")
    ds = load_dataset(args.dataset)

    train = convert_split(ds["train"], "train", args.limit)
    dev = convert_split(ds["dev"], "dev", args.dev_limit)

    train.to_csv(config.FEVER_DIR / "train.csv", index=False)
    dev.to_csv(config.FEVER_DIR / "dev.csv", index=False)

    for name, df in (("train", train), ("dev", dev)):
        print(f"{name}: {len(df)} pairs")
        print(df["label"].value_counts().to_string(), "\n")
    print(f"Saved to {config.FEVER_DIR}")


if __name__ == "__main__":
    main()
