import itertools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

SYNONYMS = {
    "pay": "salary",
    "wages": "salary",
    "compensation": "salary",
    "earnings": "salary",
    "postings": "jobs",
    "internship": "coop",
    "co-op": "coop",
    "placement": "coop",
    "prerequisite": "requirements",
    "admission": "requirements",
    "courses": "program",
    "degree": "program",
    "skills": "curriculum",
    "python": "programming",
    "ml": "machine learning",
    "ai": "machine learning",
}

STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "of",
    "for",
    "to",
    "in",
    "on",
    "and",
    "or",
    "what",
    "which",
    "who",
    "how",
    "can",
    "does",
    "do",
    "my",
    "me",
    "i",
    "you",
    "your",
    "about",
    "with",
    "from",
    "at",
    "by",
    "be",
    "it",
    "this",
    "that",
    "should",
    "would",
    "could",
    "include",
    "used",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("co-op", "coop"))


def expand_tokens(text: str) -> list[str]:
    tokens = tokenize(text)
    expanded = list(tokens)
    for token in tokens:
        synonym = SYNONYMS.get(token)
        if synonym:
            expanded.extend(tokenize(synonym))
    return expanded


def feature_terms(text: str) -> list[str]:
    tokens = [token for token in expand_tokens(text) if token not in STOPWORDS]
    terms = []
    for token in tokens:
        terms.append(token)
        if len(token) > 4:
            terms.append("~" + token[:-1])
    for left, right in itertools.pairwise(tokens):
        terms.append(f"^{left}_{right}")
    return terms


def embed_text(text: str, idf: dict[str, float] | None = None) -> dict[str, float]:
    counts: dict[str, float] = {}
    for term in feature_terms(text):
        counts[term] = counts.get(term, 0.0) + 1.0
    if not counts:
        return {}
    vector = {}
    for term, count in counts.items():
        weight = (1.0 + math.log(count)) * (idf.get(term, 1.0) if idf else 1.0)
        vector[term] = weight
    norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
    return {term: value / norm for term, value in vector.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(term, 0.0) for term, value in a.items())


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    metadata: dict[str, str]
    vector: dict[str, float]


class LocalVectorStore:
    def __init__(self, path: str):
        self.path = Path(path)
        self.chunks: list[Chunk] = []

    def load(self) -> None:
        if not self.path.exists():
            self.chunks = []
            return
        payload = json.loads(self.path.read_text())
        self.chunks = [Chunk(**item) for item in payload.get("chunks", [])]

    def save(self) -> None:
        idf = self._idf()
        for chunk in self.chunks:
            chunk.vector = embed_text(chunk.text, idf=idf)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [chunk.__dict__ for chunk in self.chunks]}
        self.path.write_text(json.dumps(payload))

    def _idf(self) -> dict[str, float]:
        if not self.chunks:
            return {}
        df: dict[str, int] = {}
        for chunk in self.chunks:
            for term in set(feature_terms(chunk.text)):
                df[term] = df.get(term, 0) + 1
        n = len(self.chunks)
        return {term: math.log(1.0 + n / (1.0 + count)) for term, count in df.items()}

    def add_texts(
        self, texts: list[str], source: str, metadata: dict[str, str] | None = None
    ) -> int:
        base = len(self.chunks)
        meta = metadata or {}
        for i, text in enumerate(texts):
            chunk = Chunk(
                chunk_id=f"{Path(source).stem}-{base + i}",
                source=source,
                text=text,
                metadata=meta,
                vector=embed_text(text),
            )
            self.chunks.append(chunk)
        return len(texts)

    def search(self, query: str, top_k: int = 4) -> list[dict[str, object]]:
        idf = self._idf()
        q = embed_text(query, idf=idf)
        scored = [(cosine(q, chunk.vector), chunk) for chunk in self.chunks]
        scored.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, chunk in scored[:top_k]:
            results.append(
                {
                    "score": round(score, 4),
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                }
            )
        return results
