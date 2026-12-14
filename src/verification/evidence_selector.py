"""Pick the evidence sentences most related to each claim.

Retrieved chunks are too long for the verifier (max 256 tokens), so each chunk
is split into sentences and the top-k sentences per claim are kept, ranked by
cosine similarity of their embeddings. By default the Phase I multilingual
MiniLM embedding model is reused, so no new model is needed.

The selected sentences are joined in document order to form the evidence text
passed to EvidenceGuard.
"""

import re
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from src.verification.claim_splitter import split_sentences
from src.verification.verification_result import EvidenceSentence


class Embedder(Protocol):
    def generate(self, texts: List[str]) -> np.ndarray: ...


class LexicalEmbedder:
    """Bag-of-words embedder with no model. Used in tests and as a fallback when
    the embedding model is unavailable."""

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def generate(self, texts: List[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                vectors[i, hash(token) % self.dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1.0, norms)


def _chunk_text_and_meta(chunk: Any) -> Tuple[str, Dict[str, Any]]:
    """Accepts plain strings, dicts, or chunk objects from the Phase I retriever."""
    if isinstance(chunk, str):
        return chunk, {}
    if isinstance(chunk, dict):
        text = chunk.get("chunk_text") or chunk.get("text") or chunk.get("content") or ""
        meta = {k: v for k, v in chunk.items() if k not in ("chunk_text", "text", "content", "embedding")}
        return text, meta
    text = (getattr(chunk, "chunk_text", None) or getattr(chunk, "text", None)
            or getattr(chunk, "content", None) or "")
    meta = {}
    for key in ("source_file", "source_reference", "document_id", "page", "timestamp", "chunk_id", "metadata"):
        if hasattr(chunk, key):
            meta[key] = getattr(chunk, key)
    return text, meta


class EvidenceSelector:
    def __init__(self, embedder: Optional[Embedder] = None, top_k: int = 3, min_words: int = 3):
        self._embedder = embedder
        self.top_k = top_k
        self.min_words = min_words

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            from src.embedding.embedding_engine import EmbeddingEngine  # Phase I model, loaded lazily
            self._embedder = EmbeddingEngine()
        return self._embedder

    def candidate_sentences(self, chunks: Sequence[Any]) -> List[EvidenceSentence]:
        candidates: List[EvidenceSentence] = []
        for idx, chunk in enumerate(chunks):
            text, meta = _chunk_text_and_meta(chunk)
            for position, sentence in enumerate(split_sentences(text)):
                if len(sentence.split()) >= self.min_words:
                    candidates.append(EvidenceSentence(
                        text=sentence, score=0.0, chunk_index=idx,
                        metadata={**meta, "sentence_position": position}))
        return candidates

    def select(self, claims: Sequence[str], chunks: Sequence[Any]) -> List[List[EvidenceSentence]]:
        """Top-k evidence sentences for every claim, in document order."""
        candidates = self.candidate_sentences(chunks)
        if not claims:
            return []
        if not candidates:
            return [[] for _ in claims]
        vectors = self.embedder.generate([c.text for c in candidates] + list(claims))
        sent_vecs, claim_vecs = vectors[:len(candidates)], vectors[len(candidates):]
        sims = claim_vecs @ sent_vecs.T

        results: List[List[EvidenceSentence]] = []
        for row in sims:
            top = np.argsort(-row)[:self.top_k]
            chosen = [EvidenceSentence(candidates[j].text, float(row[j]), candidates[j].chunk_index,
                                       candidates[j].metadata) for j in top]
            chosen.sort(key=lambda e: (e.chunk_index, e.metadata.get("sentence_position", 0)))
            results.append(chosen)
        return results

    @staticmethod
    def join(evidence: Sequence[EvidenceSentence]) -> str:
        return " ".join(e.text for e in evidence)
