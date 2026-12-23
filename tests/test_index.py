"""Unit tests for Phase 4 chunking, boilerplate deduplication, and incremental Qdrant indexing."""

import datetime as dt
import json
from pathlib import Path

from qdrant_client import QdrantClient

from cite10.config import Settings
from cite10.db import Base, create_db_engine, get_session_factory
from cite10.index.chunker import chunk_parsed_filing
from cite10.index.embed import SparseVec
from cite10.index.qdrant_store import DENSE_DIM, index_all_filings
from cite10.ingest.entities import sync_configured_companies
from cite10.models import Filing


class _FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[SparseVec]]:
        dense = [[0.01 * ((i % 5) + 1)] * DENSE_DIM for i in range(len(texts))]
        sparse = [SparseVec(indices=[1, 2], values=[1.0, 0.5]) for _ in texts]
        return dense, sparse


def test_chunker_splits_text_and_large_tables() -> None:
    para = "Gross margin improved due to favorable product mix and lower freight costs. " * 25
    big_rows = [[f"Segment Revenue Line Item {i}", f"${i * 10}", f"${i * 9}"] for i in range(100)]
    payload = {
        "accession": "0000320193-26-000026",
        "company_id": "AAPL",
        "form": "10-K",
        "fiscal_year": 2026,
        "fiscal_period": "FY",
        "full_text": f"Item 7. MD&A\n{para}\n{para}\n[[TABLE:T0001]]\nEnd.",
        "sections": [
            {
                "item_code": "7",
                "title": "Item 7. MD&A",
                "char_start": 0,
                "char_end": 10000,
            }
        ],
        "tables": [
            {
                "table_id": "T0001",
                "section_item": "7",
                "caption": "Segment revenue",
                "unit": "in millions",
                "headers": [["Segment", "2026", "2025"]],
                "rows": big_rows,
                "char_offset": 15,
            }
        ],
    }
    chunks = chunk_parsed_filing(payload)
    text_chunks = [c for c in chunks if c.chunk_type == "text"]
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(text_chunks) >= 1
    assert all(c.text.startswith("[AAPL | 10-K | FY2026 FY | Item 7") for c in text_chunks)
    # Large table should split by row groups while repeating headers and unit note
    assert len(table_chunks) >= 2
    assert all("*(Units: in millions)*" in tc.text for tc in table_chunks)
    assert all("| Segment | 2026 | 2025 |" in tc.text for tc in table_chunks)


def test_incremental_indexing_and_boilerplate_dedupe(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "parsed").mkdir(parents=True)
    settings = Settings(
        _env_file=None,
        cite10_data_dir=data_dir,
        cite10_db_url=f"sqlite:///{data_dir / 'test.db'}",
        qdrant_collection="test_chunks",
    )
    engine = create_db_engine(settings.cite10_db_url)
    Base.metadata.create_all(engine)
    factory = get_session_factory(engine)
    qdrant = QdrantClient(":memory:")
    fake_emb = _FakeEmbedder()

    shared_risk = "Macroeconomic uncertainty and supply chain disruptions could affect operations."
    unique_q3 = "Third quarter revenue increased 12% driven by AI server demand."

    with factory() as session:
        sync_configured_companies(session, settings)
        for acc, fdate, fper, body in [
            ("0000320193-26-000020", dt.date(2026, 7, 31), "Q3", shared_risk),
            ("0000320193-26-000013", dt.date(2026, 5, 1), "Q2", f"{shared_risk}\n\n{unique_q3}"),
        ]:
            session.add(
                Filing(
                    accession=acc,
                    company_id="AAPL",
                    cik=320193,
                    form="10-Q",
                    filing_date=fdate,
                    period_end=fdate,
                    fiscal_year=2026,
                    fiscal_period=fper,
                    source_url=f"https://sec.gov/{acc}",
                    local_path=f"data/raw/AAPL/{acc}.htm",
                    sha256=f"sha_{acc}",
                    status="parsed",
                )
            )
            (data_dir / "parsed" / f"{acc}.json").write_text(
                json.dumps(
                    {
                        "accession": acc,
                        "company_id": "AAPL",
                        "form": "10-Q",
                        "fiscal_year": 2026,
                        "fiscal_period": fper,
                        "full_text": body,
                        "sections": [
                            {
                                "item_code": "P2_I1A",
                                "title": "Risk Factors",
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

        s1 = index_all_filings(session, settings, client=qdrant, embedder=fake_emb)
        assert s1.filings_indexed == 2
        assert s1.chunks_upserted >= 1

        # Re-running with unchanged SHA-256 must skip all filings
        s2 = index_all_filings(session, settings, client=qdrant, embedder=fake_emb)
        assert s2.filings_indexed == 0
        assert s2.filings_skipped_unchanged == 2
