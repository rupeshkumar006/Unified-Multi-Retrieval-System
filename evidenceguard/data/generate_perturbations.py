"""Create (evidence, claim, label) pairs from OUR OWN documents.

For every usable sentence of our documents we create:
    SUPPORTED     the sentence itself, or one clause of it
    CONTRADICTED  the sentence with a date, number, name or negation changed
    NOT ENOUGH    a sentence from a different document / chunk as the claim

These teach the verifier the kind of mistakes RAG answers really make (wrong
dates, numbers, names, negation), which FEVER does not cover well.

Sources (use one or more):
    --from-db                 chunk texts already indexed by the Phase I app
                              (data/database/metadata.db, table vector_metadata)
    --input-dir FOLDER        .txt / .md files, one document per file

Usage:
    python evidenceguard/data/generate_perturbations.py --from-db
    python evidenceguard/data/generate_perturbations.py --input-dir my_texts --max-per-sentence 2

Output:
    evidenceguard/datasets/raw/perturbed_own.csv
    columns: id, group, evidence, claim, label, source, perturbation
"""

import argparse
import random
import re
import sqlite3
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evidenceguard import config  # noqa: E402

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
MONTH_ABBR = [m[:3] for m in MONTHS]
_MONTH_ALT = "|".join(MONTHS + MONTH_ABBR)

# 15 December / 15th Dec / December 15 / 15/12/2026 / 2026
DAY_MONTH_RE = re.compile(rf"\b(\d{{1,2}})(st|nd|rd|th)?\s+({_MONTH_ALT})\b", re.IGNORECASE)
MONTH_DAY_RE = re.compile(rf"\b({_MONTH_ALT})\s+(\d{{1,2}})(st|nd|rd|th)?\b", re.IGNORECASE)
NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})([/\-.])(\d{1,2})\2(\d{2,4})\b")
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
NUMBER_RE = re.compile(r"(?<![\w/.\-])(\d+(?:\.\d+)?)(?![\w/\-]|\.\d)")

NEGATION_RULES: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bis not\b", re.I), "is"),
    (re.compile(r"\bare not\b", re.I), "are"),
    (re.compile(r"\bwas not\b", re.I), "was"),
    (re.compile(r"\bwere not\b", re.I), "were"),
    (re.compile(r"\bwill not\b", re.I), "will"),
    (re.compile(r"\bcannot\b", re.I), "can"),
    (re.compile(r"\bdoes not\b", re.I), "does"),
    (re.compile(r"\bis\b", re.I), "is not"),
    (re.compile(r"\bare\b", re.I), "are not"),
    (re.compile(r"\bwas\b", re.I), "was not"),
    (re.compile(r"\bwere\b", re.I), "were not"),
    (re.compile(r"\bwill\b", re.I), "will not"),
    (re.compile(r"\bcan\b", re.I), "cannot"),
    (re.compile(r"\bhas\b", re.I), "does not have"),
]

# Capitalised word sequences that are not the first word of the sentence.
NAME_RE = re.compile(r"(?<=[a-z,;:]\s)([A-Z][a-z]+(?:\s[A-Z][a-z]+){0,2})")
NAME_STOPWORDS = set(MONTHS) | set(MONTH_ABBR) | {
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "The", "This", "That", "These", "Those", "It", "He", "She", "They", "We", "I",
}


# ---------------------------------------------------------------------------
# Single perturbations. Each returns the changed sentence or None.
# ---------------------------------------------------------------------------

def _shift_day(day: int, rng: random.Random) -> int:
    choices = [d for d in range(1, 29) if d != day and abs(d - day) >= 2]
    return rng.choice(choices)


def perturb_date(sentence: str, rng: random.Random) -> Optional[str]:
    m = DAY_MONTH_RE.search(sentence)
    if m:
        if rng.random() < 0.5:
            new = f"{_shift_day(int(m.group(1)), rng)}{m.group(2) or ''} {m.group(3)}"
        else:
            month = m.group(3)
            pool = MONTHS if len(month) > 3 else MONTH_ABBR
            new = f"{m.group(1)}{m.group(2) or ''} {rng.choice([x for x in pool if x.lower() != month.lower()])}"
        return sentence[:m.start()] + new + sentence[m.end():]
    m = MONTH_DAY_RE.search(sentence)
    if m:
        new = f"{m.group(1)} {_shift_day(int(m.group(2)), rng)}{m.group(3) or ''}"
        return sentence[:m.start()] + new + sentence[m.end():]
    m = NUMERIC_DATE_RE.search(sentence)
    if m:
        day = _shift_day(int(m.group(1)), rng) if int(m.group(1)) <= 31 else int(m.group(1))
        new = f"{day:02d}{m.group(2)}{m.group(3)}{m.group(2)}{m.group(4)}"
        return sentence[:m.start()] + new + sentence[m.end():]
    m = YEAR_RE.search(sentence)
    if m:
        year = int(m.group(1))
        new_year = year + rng.choice([-3, -2, -1, 1, 2, 3])
        return sentence[:m.start()] + str(new_year) + sentence[m.end():]
    return None


def perturb_number(sentence: str, rng: random.Random) -> Optional[str]:
    # Skip numbers that are part of dates; perturb_date handles those.
    masked = DAY_MONTH_RE.sub(lambda m: "#" * len(m.group(0)), sentence)
    masked = MONTH_DAY_RE.sub(lambda m: "#" * len(m.group(0)), masked)
    masked = NUMERIC_DATE_RE.sub(lambda m: "#" * len(m.group(0)), masked)
    masked = YEAR_RE.sub(lambda m: "#" * len(m.group(0)), masked)
    matches = list(NUMBER_RE.finditer(masked))
    if not matches:
        return None
    m = rng.choice(matches)
    text = m.group(1)
    if "." in text:
        value = float(text)
        new = f"{value * rng.choice([0.5, 1.5, 2.0]):.{len(text.split('.')[1])}f}"
    else:
        value = int(text)
        if value == 0:
            new = str(rng.choice([1, 2, 5]))
        elif value < 10:
            new = str(rng.choice([v for v in range(1, 13) if v != value]))
        else:
            factor = rng.choice([0.5, 0.8, 1.25, 1.5, 2.0])
            new_value = int(round(value * factor))
            new = str(new_value if new_value != value else value + 1)
    if new == text:
        return None
    return sentence[:m.start(1)] + new + sentence[m.end(1):]


def perturb_negation(sentence: str, rng: random.Random) -> Optional[str]:
    for pattern, replacement in NEGATION_RULES:
        m = pattern.search(sentence)
        if m:
            rep = replacement
            if m.group(0)[0].isupper():
                rep = rep[0].upper() + rep[1:]
            return sentence[:m.start()] + rep + sentence[m.end():]
    return None


def extract_names(sentence: str) -> List[str]:
    names = []
    for m in NAME_RE.finditer(sentence):
        name = m.group(1)
        if name.split()[0] not in NAME_STOPWORDS:
            names.append(name)
    return names


def perturb_name(sentence: str, rng: random.Random, name_pool: List[str]) -> Optional[str]:
    names = extract_names(sentence)
    if not names or len(name_pool) < 2:
        return None
    target = rng.choice(names)
    candidates = [n for n in name_pool if n != target and n not in sentence]
    if not candidates:
        return None
    return sentence.replace(target, rng.choice(candidates), 1)


def supported_claim(sentence: str, rng: random.Random) -> str:
    """The sentence itself, or one of its clauses, so the model cannot learn
    'identical text = supported' as a shortcut."""
    clauses = [c.strip(" ,;") for c in re.split(r",|;|\band\b", sentence) if len(c.split()) >= 4]
    if len(clauses) >= 2 and rng.random() < 0.5:
        clause = rng.choice(clauses)
        return clause[0].upper() + clause[1:] + ("" if clause.endswith(".") else ".")
    return sentence


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> List[str]:
    from src.verification.claim_splitter import split_sentences as _split
    return _split(text)


def usable(sentence: str) -> bool:
    words = sentence.split()
    return 6 <= len(words) <= 60 and sum(ch.isalpha() for ch in sentence) > 20


def load_from_db(db_path: Path) -> Dict[str, List[str]]:
    docs: Dict[str, List[str]] = {}
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT document_id, chunk_text FROM vector_metadata WHERE chunk_text IS NOT NULL"
        ).fetchall()
    for doc_id, text in rows:
        docs.setdefault(str(doc_id), []).append(text)
    return docs


def load_from_dir(folder: Path) -> Dict[str, List[str]]:
    docs: Dict[str, List[str]] = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in {".txt", ".md"}:
            docs[path.stem] = [path.read_text(encoding="utf-8", errors="ignore")]
    return docs


# ---------------------------------------------------------------------------
# Pair generation
# ---------------------------------------------------------------------------

def generate_pairs(docs: Dict[str, List[str]], seed: int = config.SEED,
                   max_contradictions_per_sentence: int = 1) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    sentences: List[Tuple[str, str]] = []  # (doc_id, sentence)
    for doc_id, texts in docs.items():
        for text in texts:
            for s in split_sentences(text):
                if usable(s):
                    sentences.append((doc_id, s))
    # de-duplicate while keeping order
    seen = set()
    sentences = [(d, s) for d, s in sentences if not (s in seen or seen.add(s))]

    name_pool = sorted({n for _, s in sentences for n in extract_names(s)})
    perturbers: List[Tuple[str, Callable[[str], Optional[str]]]] = [
        ("date", lambda s: perturb_date(s, rng)),
        ("number", lambda s: perturb_number(s, rng)),
        ("negation", lambda s: perturb_negation(s, rng)),
        ("name", lambda s: perturb_name(s, rng, name_pool)),
    ]

    pairs: List[Dict[str, str]] = []

    def add(evidence: str, claim: str, label: str, kind: str, group: str) -> None:
        pairs.append({"id": f"own-{len(pairs)}", "group": group, "evidence": evidence,
                      "claim": claim, "label": label, "source": "own", "perturbation": kind})

    for idx, (doc_id, sentence) in enumerate(sentences):
        group = f"own-{doc_id}-{idx}"   # all pairs from one sentence stay in one split

        add(sentence, supported_claim(sentence, rng), config.SUPPORTED, "none", group)

        made = 0
        for kind, fn in rng.sample(perturbers, len(perturbers)):
            if made >= max_contradictions_per_sentence:
                break
            changed = fn(sentence)
            if changed and changed != sentence:
                add(sentence, changed, config.CONTRADICTED, kind, group)
                made += 1

        other = _pick_other(sentences, idx, doc_id, rng)
        if other:
            add(sentence, other, config.NEI, "other_chunk", group)

    return pairs


def _pick_other(sentences: List[Tuple[str, str]], idx: int, doc_id: str,
                rng: random.Random) -> Optional[str]:
    """A sentence from another document (or at least another sentence)."""
    if len(sentences) < 2:
        return None
    fallback = None
    for _ in range(30):
        j = rng.randrange(len(sentences))
        if j == idx:
            continue
        if sentences[j][0] != doc_id:
            return sentences[j][1]
        fallback = fallback or sentences[j][1]
    return fallback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-db", action="store_true", help="Read chunk texts from the Phase I metadata DB.")
    parser.add_argument("--db-path", type=Path, default=config.REPO_ROOT / "data" / "database" / "metadata.db")
    parser.add_argument("--input-dir", type=Path, help="Folder of .txt / .md files.")
    parser.add_argument("--max-per-sentence", type=int, default=1,
                        help="Contradicted examples to create per sentence.")
    parser.add_argument("--output", type=Path, default=config.PERTURBED_CSV)
    args = parser.parse_args()

    docs: Dict[str, List[str]] = {}
    if args.from_db:
        if not args.db_path.exists():
            sys.exit(f"Database not found: {args.db_path}. Upload documents in the app first, or use --input-dir.")
        docs.update(load_from_db(args.db_path))
    if args.input_dir:
        docs.update(load_from_dir(args.input_dir))
    if not docs:
        sys.exit("No documents found. Use --from-db and/or --input-dir.")

    import pandas as pd

    pairs = generate_pairs(docs, max_contradictions_per_sentence=args.max_per_sentence)
    df = pd.DataFrame(pairs)
    config.ensure_dirs()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8")

    print(f"Documents: {len(docs)}  Pairs: {len(df)}")
    print(df["label"].value_counts().to_string())
    print(df[df["label"] == config.CONTRADICTED]["perturbation"].value_counts().to_string())
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
