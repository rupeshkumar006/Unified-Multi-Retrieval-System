"""Hand-labelling tool for (evidence, claim) pairs, with Cohen's kappa.

Run:
    streamlit run evidenceguard/data/labelling_app.py

How the team uses it:
    1. Choose the pairs file to label (default: our perturbed pairs). Each row needs
       "id", "evidence" and "claim". Any existing "label" column is hidden.
    2. Each member types their name and labels. Labels are saved after every click
       to evidenceguard/datasets/labels/labels_<name>.csv.
    3. The first SHARED_ITEMS pairs are the same for everyone, so agreement can be
       measured on the "Agreement" tab (pairwise Cohen's kappa).
    4. "Export gold set" writes the majority label of each item to
       evidenceguard/datasets/labels/gold.csv, which evaluate.py uses as the
       hand-labelled RAG test set.
"""

import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from evidenceguard import config  # noqa: E402
from evidenceguard.metrics import cohen_kappa  # noqa: E402

SHARED_ITEMS = 100
LABEL_BUTTONS = [
    (config.SUPPORTED, "✅ Supported"),
    (config.CONTRADICTED, "❌ Contradicted"),
    (config.NEI, "⚠️ Not enough evidence"),
]


@st.cache_data
def load_pairs(path: str, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"id", "evidence", "claim"} - set(df.columns)
    if missing:
        raise ValueError(f"Pairs file is missing columns: {missing}")
    df = df[["id", "evidence", "claim"]].drop_duplicates("id")
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # same order for everyone


def labels_path(annotator: str) -> Path:
    safe = "".join(ch for ch in annotator.strip().lower() if ch.isalnum() or ch in "-_") or "anonymous"
    return config.LABELS_DIR / f"labels_{safe}.csv"


def load_labels(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["id", "evidence", "claim", "label", "annotator"])


def labelling_tab() -> None:
    default_file = str(config.PERTURBED_CSV)
    pairs_file = st.text_input("Pairs file (CSV with id, evidence, claim)", value=default_file)
    annotator = st.text_input("Your name", value="")
    if not annotator:
        st.info("Type your name to start.")
        return
    if not Path(pairs_file).exists():
        st.error(f"File not found: {pairs_file}")
        return

    pairs = load_pairs(pairs_file, config.SEED)
    out_path = labels_path(annotator)
    done = load_labels(out_path)
    done_ids = set(done["id"].astype(str))

    remaining = pairs[~pairs["id"].astype(str).isin(done_ids)]
    shared_done = len(set(pairs["id"].astype(str).head(SHARED_ITEMS)) & done_ids)
    st.progress(len(done_ids) / max(1, len(pairs)),
                text=f"{len(done_ids)} / {len(pairs)} labelled · shared set {shared_done} / {min(SHARED_ITEMS, len(pairs))}")

    if remaining.empty:
        st.success("All pairs labelled.")
        return

    row = remaining.iloc[0]
    st.markdown("**Evidence**")
    st.info(row["evidence"])
    st.markdown("**Claim**")
    st.warning(row["claim"])
    st.caption("Does the evidence support the claim, contradict it, or not say enough?")

    cols = st.columns(len(LABEL_BUTTONS) + 1)
    for col, (label, text) in zip(cols, LABEL_BUTTONS):
        if col.button(text, key=f"{label}-{row['id']}", use_container_width=True):
            save(out_path, done, row, label, annotator)
    if cols[-1].button("Skip", key=f"skip-{row['id']}", use_container_width=True):
        save(out_path, done, row, "SKIP", annotator)


def save(out_path: Path, done: pd.DataFrame, row: pd.Series, label: str, annotator: str) -> None:
    new = pd.DataFrame([{"id": row["id"], "evidence": row["evidence"], "claim": row["claim"],
                         "label": label, "annotator": annotator}])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([done, new], ignore_index=True).to_csv(out_path, index=False, encoding="utf-8")
    st.rerun()


def agreement_tab() -> None:
    files = sorted(config.LABELS_DIR.glob("labels_*.csv"))
    if len(files) < 2:
        st.info("Agreement needs label files from at least two people.")
        return
    tables = {f.stem.replace("labels_", ""): pd.read_csv(f) for f in files}
    tables = {k: v[v["label"] != "SKIP"].drop_duplicates("id", keep="last").set_index("id")["label"]
              for k, v in tables.items()}

    rows = []
    for a, b in combinations(tables, 2):
        common = tables[a].index.intersection(tables[b].index)
        if len(common) == 0:
            continue
        kappa = cohen_kappa(tables[a][common].tolist(), tables[b][common].tolist())
        rows.append({"annotator A": a, "annotator B": b, "items": len(common), "Cohen's kappa": round(kappa, 3)})
    if not rows:
        st.info("No items were labelled by more than one person yet.")
        return
    result = pd.DataFrame(rows)
    st.dataframe(result, use_container_width=True)
    mean_kappa = result["Cohen's kappa"].mean()
    st.metric("Average pairwise kappa", f"{mean_kappa:.3f}")
    st.caption("Rough guide: 0.61–0.80 substantial agreement, above 0.80 almost perfect.")

    if st.button("Export gold set (majority label)"):
        all_labels = pd.concat(
            [pd.read_csv(f) for f in files], ignore_index=True)
        all_labels = all_labels[all_labels["label"] != "SKIP"]
        gold_rows = []
        for item_id, group in all_labels.groupby("id"):
            label, votes = Counter(group["label"]).most_common(1)[0]
            if votes > len(group) / 2:  # strict majority; ties are left out
                first = group.iloc[0]
                gold_rows.append({"id": item_id, "group": f"gold-{item_id}", "evidence": first["evidence"],
                                  "claim": first["claim"], "label": label, "source": "gold"})
        gold = pd.DataFrame(gold_rows)
        gold_path = config.LABELS_DIR / "gold.csv"
        gold.to_csv(gold_path, index=False, encoding="utf-8")
        st.success(f"Saved {len(gold)} items to {gold_path}")


def main() -> None:
    st.set_page_config(page_title="EvidenceGuard labelling", layout="wide")
    st.title("EvidenceGuard labelling")
    config.ensure_dirs()
    tab_label, tab_agree = st.tabs(["Label pairs", "Agreement"])
    with tab_label:
        labelling_tab()
    with tab_agree:
        agreement_tab()


main()
