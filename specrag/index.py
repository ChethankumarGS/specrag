import math
import re
from collections import Counter

from .chunker import Chunk, chunk_markdown

STOP = set(
    "a an the of to in on for and or is are was be by with at as it this that from what which how do does "
    "should must can per when then than into its".split()
)


def stem(t: str) -> str:
    """Very light suffix stripping so that calibrate, calibrated and calibrates match."""
    if not t.isalpha():
        return t
    for suf in ("ing", "ed", "es", "s", "e"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)]
    return t


def tokens(text: str) -> list:
    return [stem(t) for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if t not in STOP]


class Index:
    """TF-IDF index with cosine scoring. There are no neural embeddings and no LLM in this class."""

    def __init__(self):
        self.chunks = []
        self._tf = []
        self._df = Counter()
        self._vecs = None

    def add_document(self, source: str, text: str) -> int:
        new = chunk_markdown(source, text)
        for c in new:
            tf = Counter(tokens(c.text + " " + c.section.replace("-", " ")))
            self.chunks.append(c)
            self._tf.append(tf)
            self._df.update(tf.keys())
        self._vecs = None
        return len(new)

    def _idf(self, term: str) -> float:
        return math.log((1 + len(self.chunks)) / (1 + self._df.get(term, 0))) + 1.0

    def _build(self):
        self._vecs = []
        for tf in self._tf:
            vec = {t: (1 + math.log(n)) * self._idf(t) for t, n in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._vecs.append({t: v / norm for t, v in vec.items()})

    def search(self, query: str, k: int = 3) -> list:
        if not self.chunks:
            return []
        if self._vecs is None:
            self._build()
        q = Counter(tokens(query))
        qvec = {t: (1 + math.log(n)) * self._idf(t) for t, n in q.items() if t in self._df}
        qnorm = math.sqrt(sum(v * v for v in qvec.values()))
        if qnorm == 0:
            return []
        scored = []
        for chunk, vec in zip(self.chunks, self._vecs):
            s = sum(w * vec.get(t, 0.0) for t, w in qvec.items()) / qnorm
            if s > 0:
                scored.append((s, chunk))
        scored.sort(key=lambda p: p[0], reverse=True)
        return scored[:k]


def best_sentences(chunk: Chunk, query: str, n: int = 2) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
    qt = set(tokens(query))
    ranked = sorted(sentences, key=lambda s: len(qt & set(tokens(s))), reverse=True)
    picked = [s for s in ranked[:n] if qt & set(tokens(s))]
    return " ".join(s for s in sentences if s in picked)


def answer(index: Index, query: str, min_score: float = 0.15) -> dict:
    """Extractive answer: the best matching sentences from the top chunks, each with a citation.
    Returns found=False instead of guessing when nothing scores above min_score."""
    hits = [(s, c) for s, c in index.search(query, k=3) if s >= min_score]
    if not hits:
        return {"found": False, "answer": "No matching passage found in the indexed documents.", "citations": []}
    top_score, top = hits[0]
    return {
        "found": True,
        "answer": best_sentences(top, query) or top.text,
        "citations": [{"source": c.source, "section": c.section, "score": round(s, 3)} for s, c in hits],
    }
