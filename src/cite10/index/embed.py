"""Dense (BGE via FastEmbed ONNX) and sparse (BM25) embedding helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


def _l2_normalize(vec: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec.astype(np.float32).tolist()


class Embedder:
    """Lazy-loading hybrid embedder for BGE dense (ONNX) + FastEmbed BM25 sparse vectors."""

    def __init__(self, dense_model: str, sparse_model: str) -> None:
        self.dense_model_name = dense_model
        self.sparse_model_name = sparse_model
        self._dense: Any = None
        self._dense_is_torch: bool = False
        self._sparse: Any = None

    def _get_dense(self) -> Any:
        if self._dense is None:
            try:
                from fastembed import TextEmbedding

                self._dense = TextEmbedding(model_name=self.dense_model_name)
                self._dense_is_torch = False
            except ValueError:
                # Fall back to sentence-transformers for custom models not in fastembed registry
                from sentence_transformers import SentenceTransformer

                self._dense = SentenceTransformer(self.dense_model_name)
                self._dense_is_torch = True
        return self._dense

    def _get_sparse(self) -> Any:
        if self._sparse is None:
            from fastembed import SparseTextEmbedding

            self._sparse = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse

    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[SparseVec]]:
        """Compute normalized dense embeddings and BM25 sparse vectors for document chunks."""
        if not texts:
            return [], []
        dense_model = self._get_dense()
        sparse_model = self._get_sparse()

        if self._dense_is_torch:
            dense_arr = dense_model.encode(
                texts,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            dense_vecs = [row.tolist() for row in dense_arr]
        else:
            dense_vecs = [
                _l2_normalize(np.asarray(vec, dtype=np.float32))
                for vec in dense_model.embed(texts, batch_size=64)
            ]

        sparse_vecs = [
            SparseVec(indices=sv.indices.tolist(), values=sv.values.tolist())
            for sv in sparse_model.embed(texts)
        ]
        return dense_vecs, sparse_vecs

    def embed_query(self, query: str) -> tuple[list[float], SparseVec]:
        """Compute dense (with BGE query prefix) and sparse BM25 vectors for a search query."""
        dense_model = self._get_dense()
        sparse_model = self._get_sparse()

        prefixed = f"{BGE_QUERY_PREFIX}{query}" if "bge" in self.dense_model_name.lower() else query
        if self._dense_is_torch:
            dense_vec = dense_model.encode(
                [prefixed],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0].tolist()
        else:
            raw = next(dense_model.embed([prefixed]))
            dense_vec = _l2_normalize(np.asarray(raw, dtype=np.float32))

        sv = next(sparse_model.query_embed(query))
        return dense_vec, SparseVec(indices=sv.indices.tolist(), values=sv.values.tolist())


@lru_cache(maxsize=2)
def get_embedder(dense_model: str, sparse_model: str) -> Embedder:
    """Return cached Embedder instance."""
    return Embedder(dense_model=dense_model, sparse_model=sparse_model)
