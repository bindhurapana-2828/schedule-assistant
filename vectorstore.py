"""
Vector store layer for the schedule assistant, backed by ChromaDB.

Uses a small self-contained TF-IDF embedding function instead of downloading
an external sentence-transformer model. This keeps startup fast and reliable
on constrained free-tier hosting (no large model download, no network call
needed at embed time).
"""
import math
import re
from collections import Counter

import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str):
    return _TOKEN_RE.findall(text.lower())


class TfidfEmbeddingFunction(EmbeddingFunction):
    """
    A minimal, dependency-free TF-IDF embedding function compatible with
    Chroma's EmbeddingFunction interface. It builds (or extends) its
    vocabulary from whatever text it has seen so far and returns fixed-length
    hashed TF-IDF vectors, so it works without any pre-trained model or
    external API call.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.doc_freq = Counter()
        self.num_docs = 0

    def _hash(self, token: str) -> int:
        return hash(token) % self.dim

    def _vectorize(self, tokens):
        vec = [0.0] * self.dim
        counts = Counter(tokens)
        for token, tf in counts.items():
            idx = self._hash(token)
            df = self.doc_freq.get(token, 1)
            idf = math.log((self.num_docs + 1) / (df + 1)) + 1.0
            vec[idx] += tf * idf
        # normalize
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _update_vocab(self, all_tokens_per_doc):
        self.num_docs += len(all_tokens_per_doc)
        for tokens in all_tokens_per_doc:
            for token in set(tokens):
                self.doc_freq[token] += 1

    def __call__(self, input: Documents) -> Embeddings:
        tokenized = [_tokenize(doc) for doc in input]
        self._update_vocab(tokenized)
        return [self._vectorize(tokens) for tokens in tokenized]


def _event_to_doc(event: dict) -> str:
    parts = [
        event.get("title", ""),
        event.get("category", ""),
        event.get("date", ""),
        event.get("start_time", ""),
        event.get("location") or "",
        event.get("notes") or "",
    ]
    return " ".join(str(p) for p in parts if p)


class ScheduleVectorStore:
    """Wraps a Chroma in-memory collection holding the user's schedule events."""

    def __init__(self, collection_name: str = "schedule_events"):
        self.client = chromadb.Client()
        self.embedding_fn = TfidfEmbeddingFunction(dim=256)
        # Drop any stale collection from a prior run (in-memory client, so
        # this mainly matters for hot-reload during development).
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=collection_name, embedding_function=self.embedding_fn
        )

    def index_events(self, events: list):
        if not events:
            return
        ids = [str(e["id"]) for e in events]
        docs = [_event_to_doc(e) for e in events]
        metadatas = [
            {
                "title": e["title"],
                "category": e["category"],
                "date": e["date"],
                "start_time": e["start_time"],
                "end_time": e["end_time"],
                "location": e.get("location") or "",
            }
            for e in events
        ]
        self.collection.upsert(ids=ids, documents=docs, metadatas=metadatas)

    def upsert_event(self, event: dict):
        self.index_events([event])

    def delete_event(self, event_id):
        try:
            self.collection.delete(ids=[str(event_id)])
        except Exception:
            pass

    def query(self, text: str, n_results: int = 5, where: dict = None):
        n = max(1, min(n_results, self.collection.count() or 1))
        result = self.collection.query(
            query_texts=[text], n_results=n, where=where
        )
        return result
