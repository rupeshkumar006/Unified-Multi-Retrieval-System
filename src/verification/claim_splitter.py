"""Split an LLM answer into single-fact claims.

Steps:
    1. Remove markdown (bold, headings, bullets) and citation markers.
    2. Split into sentences (handles abbreviations such as Dr., Mr., e.g.).
    3. Split sentences joined by ';'.
    4. Drop fragments that are not claims: very short text, questions, headings,
       and decline phrases ("the documents do not mention ...").

Breaking compound sentences into smaller facts with the LLM is planned for the
integration stage; this rule-based version needs no model.
"""

import re
from typing import List

# Abbreviations after which a full stop does not end a sentence. Month names are
# deliberately NOT listed, so "on 15 Dec. It starts at 10 AM" splits correctly.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "eg", "ie", "no", "fig", "approx", "dept", "govt", "inc", "ltd", "co", "a.m", "p.m",
}

_CITATION_RE = re.compile(r"\[(?:\d+|source[^\]]*|page[^\]]*|doc[^\]]*)\]|\((?:source|page|p\.)\s*[^)]*\)", re.I)
_MARKDOWN_RE = re.compile(r"(\*\*|__|`|^#{1,6}\s*)", re.M)
_BULLET_RE = re.compile(r"^\s*(?:[-*•▪◦]|\d+[.)])\s+", re.M)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?।])\s+(?=[\"'(\[]?[A-Z0-9஀-௿])")

DECLINE_PHRASES = (
    "do not contain", "does not contain", "not mentioned", "no information", "not specified",
    "limited information", "not available in", "i'm sorry", "i am sorry", "cannot find",
    "could not find", "not present in", "தகவல் இல்லை",
)


def clean_text(text: str) -> str:
    text = _CITATION_RE.sub("", text)
    text = _MARKDOWN_RE.sub("", text)
    text = _BULLET_RE.sub("", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)   # "December [1]." -> "December."
    return text


def split_sentences(text: str) -> List[str]:
    """Sentence splitter used for answers and for evidence chunks."""
    if not text or not text.strip():
        return []
    sentences: List[str] = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*•]|\d+[.)])\s)", text):
        block = " ".join(block.split())
        if not block:
            continue
        parts = _SENTENCE_END_RE.split(block)
        buffer = ""
        for part in parts:
            candidate = f"{buffer} {part}".strip() if buffer else part.strip()
            last_word = candidate.split()[-1].lower().rstrip(".!?") if candidate.split() else ""
            if last_word in _ABBREVIATIONS or re.fullmatch(r"[a-z]", last_word):
                buffer = candidate          # "Dr." / "e.g." / initials: keep joining
                continue
            sentences.append(candidate)
            buffer = ""
        if buffer:
            sentences.append(buffer)
    return [s.strip() for s in sentences if s.strip()]


def is_claim(sentence: str) -> bool:
    s = sentence.strip()
    if len(s.split()) < 3:
        return False
    if s.endswith("?") or s.endswith(":"):
        return False
    lowered = s.lower()
    return not any(p in lowered for p in DECLINE_PHRASES)


def split_claims(answer: str) -> List[str]:
    """Answer text -> list of claims to verify."""
    claims: List[str] = []
    # In LLM answers every line break is a real boundary (bullets, headings), so
    # lines are split separately. Evidence chunks keep wrapped lines together.
    sentences = [s for line in clean_text(answer or "").splitlines() for s in split_sentences(line)]
    for sentence in sentences:
        for part in sentence.split(";"):
            part = part.strip()
            if not part:
                continue
            if part[-1] not in ".!?":
                part += "."
            part = part[0].upper() + part[1:]
            if is_claim(part) and part not in claims:
                claims.append(part)
    return claims
