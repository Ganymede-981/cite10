"""Unit tests for Phase 5 metadata-filtered hybrid retrieval and reranking."""

import datetime as dt
import json
from pathlib import Path

from qdrant_client import QdrantClient

from cite10.config import Settings
from cite10.db import Base, create_db_engine, get_session_factory
from cite10.index.embed import SparseVec
from cite10.index.qdrant_store import DENSE_DIM, index_all_filings
from cite10.ingest.entities import sync_configured_companies
from cite10.models import Filing
from cite10.query.rerank import retrieve_and_rerank
from cite10.query.retrieve import RetrievalFilters


class _KeywordEmbedder:
    """Deterministic toy embedder checking both dense and sparse BM25 matching + filters."""

    @staticmethod
    def _vec(text: str) -> tuple[list[float], SparseVec]:
        low = text.lower()
        v = [0.0] * DENSE_DIM
        v[0] = 1.0 if "gross margin" in low else 0.1
        v[1] = 1.0 if "supply chain" in low else 0.1
        indices = [10] if "gross margin" in low else [20]
        if "services" in low:
            indices.append(30)
        return v, SparseVec(indices=indices, values=[1.0] * len(indices))

    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[SparseVec]]:
        res = [self._vec(t) for t in texts]
        return [r[0] for r in res], [r[1] for r in res]

    def embed_query(self, query: str) -> tuple[list[float], SparseVec]:
        return self._vec(query)


class _ToyReranker:
    def rerank(self, query: str, chunks, *, top_n: int = 8):
        q_words = set(query.lower().split())
        for ch in chunks:
            overlap = sum(1 for w in q_words if w in ch.text.lower())
            ch.rerank_score = float(overlap)
        return sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)[:top_n]


def test_hybrid_retrieve_with_metadata_filters_and_rerank(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "parsed").mkdir(parents=True)
    settings = Settings(
        _env_file=None,
        cite10_data_dir=data_dir,
        cite10_db_url=f"sqlite:///{data_dir / 'test.db'}",
        qdrant_collection="test_ret",
    )
    engine = create_db_engine(settings.cite10_db_url)
    Base.metadata.create_all(engine)
    factory = get_session_factory(engine)
    qdrant = QdrantClient(":memory:")
    emb = _KeywordEmbedder()
    reranker = _ToyReranker()

    with factory() as session:
        sync_configured_companies(session, settings)
        docs = [
            (
                "AAPL",
                "0000320193-26-000026",
                "10-K",
                2026,
                "FY",
                "7",
                "Services gross margin expanded due to favorable mix and cloud efficiency.",
            ),
            (
                "MSFT",
                "0001193125-26-323660",
                "10-K",
                2026,
                "FY",
                "7",
                "Gross margin was impacted by AI infrastructure depreciation.",
            ),
            (
                "AAPL",
                "0000320193-26-000020",
                "10-Q",
                2026,
                "Q3",
                "P2_I1A",
                "Supply chain disruptions remain a material risk.",
            ),
        ]
        for cid, acc, form, fy, fp, sec, body in docs:
            session.add(
                Filing(
                    accession=acc,
                    company_id=cid,
                    cik=1,
                    form=form,
                    filing_date=dt.date(2026, 11, 1),
                    period_end=dt.date(2026, 9, 30),
                    fiscal_year=fy,
                    fiscal_period=fp,
                    source_url=f"https://sec.gov/{acc}",
                    local_path=f"data/raw/{cid}/{acc}.htm",
                    sha256=f"sha_{acc}",
                    status="parsed",
                )
            )
            (data_dir / "parsed" / f"{acc}.json").write_text(
                json.dumps(
                    {
                        "accession": acc,
                        "company_id": cid,
                        "form": form,
                        "fiscal_year": fy,
                        "fiscal_period": fp,
                        "full_text": body,
                        "sections": [
                            {
                                "item_code": sec,
                                "title": f"Item {sec}",
                                "char_start": 0,
                                "char_end": len(body),
                            }
                        ],
                        "tables": [],
                    }
                ),
                encoding="utf-8",
            )
        session.commit()

        index_all_filings(session, settings, client=qdrant, embedder=emb)

        # Filter strictly isolates AAPL Item 7
        hits = retrieve_and_rerank(
            session,
            "What drove Services gross margin?",
            filters=RetrievalFilters(company_id="AAPL", section_item="7"),
            client=qdrant,
            embedder=emb,
            reranker=reranker,
            settings=settings,
        )
        assert len(hits) == 1
        assert hits[0].company_id == "AAPL"
        assert hits[0].section_item == "7"
        assert "Services gross margin" in hits[0].text
        assert hits[0].source_url == "https://sec.gov/0000320193-26-000026"


def test_api_reranker_orders_results(monkeypatch) -> None:
    from types import SimpleNamespace

    import requests

    from cite10.query.rerank import APIReranker
    from cite10.query.retrieve import RetrievedChunk

    chunks = [
        RetrievedChunk(
            chunk_id=f"c{i}",
            company_id="AAPL",
            ticker="AAPL",
            form="10-K",
            fiscal_year=2026,
            fiscal_period="FY",
            period_end="2026-09-26",
            filing_date="2026-11-03",
            section_item="7",
            chunk_type="text",
            accession="acc",
            text=f"chunk {i}",
            table_json=None,
            char_start=0,
            char_end=10,
            source_url="https://sec.gov/acc",
            score=0.5,
        )
        for i in range(3)
    ]

    def fake_post(url, json, headers, timeout):
        assert url == "https://api.cohere.com/v2/rerank"
        assert headers["Authorization"] == "Bearer test-key"
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "results": [
                    {"index": 2, "relevance_score": 0.95},
                    {"index": 0, "relevance_score": 0.72},
                ]
            },
        )

    monkeypatch.setattr(requests, "post", fake_post)
    reranker = APIReranker("https://api.cohere.com/v2/rerank", "test-key", "rerank-v3.5")
    ranked = reranker.rerank("gross margin", chunks, top_n=2)
    assert [c.chunk_id for c in ranked] == ["c2", "c0"]
    assert ranked[0].rerank_score == 0.95
