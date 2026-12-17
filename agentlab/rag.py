"""Retrieval for agents (book ch.3.2 - 3.3).

- chunking with overlap, each chunk prefixed with its document title and
  section heading ("contextual retrieval", 3.3.5) so a chunk still makes
  sense on its own
- sparse retrieval: BM25, implemented here (3.2.3); CJK text is tokenised
  into character bigrams so Chinese works without a segmenter
- optional dense retrieval through an embeddings API (3.2.2)
- hybrid: Reciprocal Rank Fusion of both lists (3.2.4)
- `as_tools()` exposes search as a TOOL, which turns plain RAG into
  Agentic RAG: the model decides whether / what / how often to search (3.3.4)
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .tools import ToolRegistry

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"


def tokenize(text: str) -> list[str]:
    """Lowercased latin/number words + CJK character bigrams (and unigrams)."""
    text = text.lower()
    tokens: list[str] = re.findall(r"[a-z0-9][a-z0-9\-_.]*", text)
    for run in re.findall(f"[{_CJK}]+", text):
        tokens.extend(run)  # unigrams
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))  # bigrams
    return tokens


@dataclass
class Chunk:
    id: str
    doc: str
    heading: str
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def indexed_text(self) -> str:
        # Contextual prefix: title + heading travel with the chunk.
        return f"{self.doc} / {self.heading}\n{self.text}"


def chunk_markdown(doc_name: str, text: str, max_chars: int = 500, overlap: int = 80, meta: dict | None = None) -> list[Chunk]:
    """Split by markdown headings, then by size with overlap."""
    chunks: list[Chunk] = []
    sections = re.split(r"(?m)^(#{1,6} .*)$", text)
    heading = doc_name
    pieces: list[tuple[str, str]] = []
    for part in sections:
        if re.match(r"^#{1,6} ", part):
            heading = part.lstrip("#").strip()
        elif part.strip():
            pieces.append((heading, part.strip()))
    for heading, body in pieces:
        start = 0
        while start < len(body):
            end = min(len(body), start + max_chars)
            chunks.append(Chunk(f"{doc_name}#{len(chunks)}", doc_name, heading, body[start:end], dict(meta or {})))
            if end == len(body):
                break
            start = end - overlap
    return chunks


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / max(1, len(self.docs))
        self.tf = [Counter(d) for d in self.docs]
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tf, self.doc_len):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: merge ranked id lists without calibrating scores."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=lambda i: -score[i])


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], embed_client=None, embed_model: str | None = None):
        self.chunks = chunks
        self.bm25 = BM25([c.indexed_text for c in chunks])
        self.embed_client = embed_client
        self.embed_model = embed_model or os.getenv("EMBED_MODEL")
        self._vectors: list[list[float]] | None = None

    @classmethod
    def from_dir(cls, path: str | Path, **kwargs) -> "KnowledgeBase":
        chunks: list[Chunk] = []
        for f in sorted(Path(path).glob("*.md")):
            chunks.extend(chunk_markdown(f.stem, f.read_text(encoding="utf-8")))
        return cls(chunks, **kwargs)

    @property
    def dense_enabled(self) -> bool:
        return self.embed_client is not None and bool(self.embed_model)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.embed_client.embeddings.create(model=self.embed_model, input=texts)
        return [d.embedding for d in resp.data]

    def search(self, query: str, k: int = 4, mode: str = "hybrid") -> list[Chunk]:
        bm = self.bm25.scores(query)
        sparse_rank = [i for i in sorted(range(len(bm)), key=lambda i: -bm[i]) if bm[i] > 0]
        if mode == "sparse" or not self.dense_enabled:
            return [self.chunks[i] for i in sparse_rank[:k]]
        if self._vectors is None:
            self._vectors = self._embed([c.indexed_text for c in self.chunks])
        qv = self._embed([query])[0]
        sims = [_cosine(qv, v) for v in self._vectors]
        dense_rank = sorted(range(len(sims)), key=lambda i: -sims[i])
        if mode == "dense":
            return [self.chunks[i] for i in dense_rank[:k]]
        return [self.chunks[i] for i in rrf([sparse_rank, dense_rank])[:k]]

    def get_document(self, doc: str) -> str:
        parts = [c for c in self.chunks if c.doc == doc]
        if not parts:
            raise KeyError(f"No document {doc!r}. Known: {sorted({c.doc for c in self.chunks})}")
        return "\n\n".join(f"## {c.heading}\n{c.text}" for c in parts)

    def as_tools(self) -> ToolRegistry:
        reg = ToolRegistry()
        kb = self

        @reg.tool
        def search_knowledge_base(query: str, k: int = 4) -> list[dict]:
            """Search the company knowledge base (products, policies, FAQs). Use for any question
            about products, returns, warranty or rules. Returns passages with a `source` id to cite.
            If results are not enough, search again with a more specific query (e.g. a product
            category or policy name found in the previous results).

            Args:
                query: Keywords or a question, e.g. "AX-200 類別" or "耳機 拆封 退貨".
                k: Number of passages to return (1-8).
            """
            hits = kb.search(query, k=max(1, min(8, k)))
            return [{"source": c.id, "doc": c.doc, "section": c.heading, "text": c.text} for c in hits]

        @reg.tool
        def read_document(doc: str) -> str:
            """Read a whole knowledge-base document when a passage is cut off or you need full context.

            Args:
                doc: Document name as given in the `doc` field of search results.
            """
            return kb.get_document(doc)

        return reg
