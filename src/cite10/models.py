"""Relational ORM models matching Section 5.1 of PLAN.md."""

from datetime import date

from sqlalchemy import (
    Boolean,
    Date,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from cite10.db import Base


class Company(Base):
    __tablename__ = "company"

    company_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    primary_ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    sector: Mapped[str | None] = mapped_column(String(128), nullable=True)

    ciks: Mapped[list["CompanyCIK"]] = relationship(
        back_populates="company", cascade="all, delete-orphan"
    )
    aliases: Mapped[list["CompanyAlias"]] = relationship(
        back_populates="company", cascade="all, delete-orphan"
    )
    filings: Mapped[list["Filing"]] = relationship(
        back_populates="company", cascade="all, delete-orphan"
    )


class CompanyCIK(Base):
    __tablename__ = "company_cik"
    __table_args__ = (UniqueConstraint("company_id", "cik", name="uq_company_cik"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("company.company_id", ondelete="CASCADE"), index=True
    )
    cik: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False)
    valid_from: Mapped[date | None] = mapped_column(Date, nullable=True)
    valid_to: Mapped[date | None] = mapped_column(Date, nullable=True)

    company: Mapped["Company"] = relationship(back_populates="ciks")


class CompanyAlias(Base):
    __tablename__ = "company_alias"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("company.company_id", ondelete="CASCADE"), index=True
    )
    alias: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)

    company: Mapped["Company"] = relationship(back_populates="aliases")


class Filing(Base):
    __tablename__ = "filing"

    accession: Mapped[str] = mapped_column(String(32), primary_key=True)
    company_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("company.company_id", ondelete="CASCADE"), index=True
    )
    cik: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    form: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    filing_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    period_end: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    fiscal_year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    fiscal_period: Mapped[str] = mapped_column(String(8), nullable=False, index=True)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    local_path: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="downloaded")
    indexed_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    company: Mapped["Company"] = relationship(back_populates="filings")
    sections: Mapped[list["Section"]] = relationship(
        back_populates="filing", cascade="all, delete-orphan"
    )
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="filing", cascade="all, delete-orphan"
    )


class Section(Base):
    __tablename__ = "section"
    __table_args__ = (UniqueConstraint("filing_accession", "item_code", name="uq_filing_item"),)

    section_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filing_accession: Mapped[str] = mapped_column(
        String(32), ForeignKey("filing.accession", ondelete="CASCADE"), index=True
    )
    item_code: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)

    filing: Mapped["Filing"] = relationship(back_populates="sections")


class Chunk(Base):
    __tablename__ = "chunk"

    chunk_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    filing_accession: Mapped[str] = mapped_column(
        String(32), ForeignKey("filing.accession", ondelete="CASCADE"), index=True
    )
    section_item: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    chunk_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    table_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    filing: Mapped["Filing"] = relationship(back_populates="chunks")


class Fact(Base):
    __tablename__ = "fact"
    __table_args__ = (
        Index(
            "ix_fact_lookup",
            "company_id",
            "concept",
            "fiscal_year",
            "fiscal_period",
            "filed",
        ),
        UniqueConstraint(
            "company_id",
            "cik",
            "concept",
            "unit",
            "period_start",
            "period_end",
            "accession",
            name="uq_fact_row",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("company.company_id", ondelete="CASCADE"), index=True
    )
    cik: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    concept: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    unit: Mapped[str] = mapped_column(String(64), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    period_start: Mapped[date | None] = mapped_column(Date, nullable=True)
    period_end: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    fiscal_year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    fiscal_period: Mapped[str] = mapped_column(String(8), nullable=False, index=True)
    form: Mapped[str] = mapped_column(String(16), nullable=False)
    filed: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    accession: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
