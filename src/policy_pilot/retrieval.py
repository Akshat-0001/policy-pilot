"""Hybrid retrieval: BM25 keyword search and vector search, merged with
reciprocal rank fusion (RRF).

Keyword search is strong on exact terms like product codes and numbers; vector
search helps when the question uses different words from the document. RRF
combines the two rankings without having to tune score scales.
"""

from __future__ import annotations

import json
import math
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ingest import Chunk
from .text import tokenize

RRF_K = 60


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lengths = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.lengths.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avgdl or 1))
            for t in set(query):
                f = tf.get(t)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return out


class HashingEmbedder:
    """Offline embedder: hashed unigrams and bigrams, log-scaled and L2-normalised.
    No model download and fully deterministic, which keeps tests and CI fast.
    Swap in OpenAIEmbedder (PP_EMBEDDINGS=openai) for real semantic search."""

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            for feat in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]:
                h = zlib.crc32(feat.encode())
                m[row, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        m = np.sign(m) * np.log1p(np.abs(m))
        return _l2(m)


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model
        self.name = f"openai-{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), 100):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + 100])
            vectors.extend(d.embedding for d in resp.data)
        return _l2(np.array(vectors, dtype=np.float32))


def get_embedder(kind: str):
    if kind == "openai":
        return OpenAIEmbedder()
    if kind == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown embeddings backend: {kind!r} (use 'hashing' or 'openai')")


def _l2(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    vector_rank: int | None

    def to_dict(self) -> dict:
        return {
            **self.chunk.to_dict(),
            "source": self.chunk.title,
            "score": round(self.score, 5),
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
        }


class HybridIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors are out of sync")
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.bm25 = BM25([tokenize(c.index_text) for c in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder) -> "HybridIndex":
        return cls(chunks, embedder.embed([c.index_text for c in chunks]), embedder)

    def save(self, index_dir: Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks], indent=1))
        np.save(index_dir / "vectors.npy", self.vectors)
        (index_dir / "meta.json").write_text(json.dumps({"embedder": self.embedder.name, "chunks": len(self.chunks)}))

    @classmethod
    def load(cls, index_dir: Path, embedder) -> "HybridIndex":
        index_dir = Path(index_dir)
        if not (index_dir / "meta.json").exists():
            raise FileNotFoundError(f"No index in {index_dir}. Run `policy-pilot ingest` first.")
        meta = json.loads((index_dir / "meta.json").read_text())
        if meta["embedder"] != embedder.name:
            raise ValueError(
                f"Index was built with {meta['embedder']} but {embedder.name} is configured. Re-run ingest."
            )
        chunks = [Chunk(**c) for c in json.loads((index_dir / "chunks.json").read_text())]
        return cls(chunks, np.load(index_dir / "vectors.npy"), embedder)

    def search(self, query: str, k: int = 5, pool: int = 20) -> list[Hit]:
        if not self.chunks:
            return []
        bm = self.bm25.scores(tokenize(query))
        vec = self.vectors @ self.embedder.embed([query])[0]

        bm_order = [i for i in np.argsort(-bm)[:pool] if bm[i] > 0]
        vec_order = [i for i in np.argsort(-vec)[:pool] if vec[i] > 0]
        bm_rank = {int(i): r for r, i in enumerate(bm_order, 1)}
        vec_rank = {int(i): r for r, i in enumerate(vec_order, 1)}

        fused: dict[int, float] = {}
        for ranks in (bm_rank, vec_rank):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)

        best = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(self.chunks[i], fused[i], bm_rank.get(i), vec_rank.get(i)) for i in best]
