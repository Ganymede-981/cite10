"""Dense (BGE) and sparse (BM25) embedding helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


class Embedder:
    """Lazy-loading hybrid embedder for BGE dense + FastEmbed BM25 sparse vectors."""

    def __init__(self, dense_model: str, sparse_model: str) -> None:
        self.dense_model_name = dense_model
        self.sparse_model_name = sparse_model
        self._dense: Any = None
        self._sparse: Any = None

    def _get_dense(self) -> Any:
        if self._dense is None:
            from sentence_transformers import SentenceTransformer

            self._dense = SentenceTransformer(self.dense_model_name)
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

        dense_arr = dense_model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        dense_vecs = [row.tolist() for row in dense_arr]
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
        dense_vec = dense_model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()
        sv = next(sparse_model.query_embed(query))
        return dense_vec, SparseVec(indices=sv.indices.tolist(), values=sv.values.tolist())


@lru_cache(maxsize=2)
def get_embedder(dense_model: str, sparse_model: str) -> Embedder:
    """Return cached Embedder instance."""
    return Embedder(dense_model=dense_model, sparse_model=sparse_model)
