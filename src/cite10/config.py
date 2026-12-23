"""Application configuration loaded from environment and .env."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central settings for the Cite10 pipeline and runtime services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # SEC EDGAR
    sec_user_agent: str = Field(
        default="Cite10 Research contact@example.com",
        description="Required SEC EDGAR User-Agent header (Name Email).",
    )
    sec_min_interval: float = 0.15
    years_back: int = 3

    # Storage paths & DB
    cite10_data_dir: Path = Path("data")
    companies_config_path: Path = Path("config/companies.json")
    cite10_db_url: str = "sqlite:///data/cite10.db"
    turso_database_url: str | None = None
    turso_auth_token: str | None = None

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_path: str | None = None  # Optional local embedded path when Docker is unavailable
    qdrant_collection: str = "cite10_chunks"
    qdrant_quantize_int8: bool = True
    qdrant_on_disk: bool = True

    # Models
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    reranker_backend: str = "api"  # api | fastembed | cross_encoder | none
    reranker_api_url: str = "https://api.cohere.com/v2/rerank"
    reranker_api_key: str | None = None
    reranker_model: str = "rerank-v3.5"

    # LLM
    llm_model: str = "gemini/gemini-3.5-flash-lite"
    llm_fallback_model: str | None = "gemini/gemini-2.5-flash"
    eval_llm_model: str = "gemini/gemini-3.5-flash-lite"
    llm_temperature: float = 0.0
    llm_max_tokens: int | None = 2048
    llm_max_context_tokens: int = 8000
    llm_max_retries: int = 2

    # API
    cors_origins: str = "*"

    # Observability
    langfuse_enabled: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def raw_dir(self) -> Path:
        return self.cite10_data_dir / "raw"

    @property
    def xbrl_dir(self) -> Path:
        return self.cite10_data_dir / "xbrl"

    @property
    def parsed_dir(self) -> Path:
        return self.cite10_data_dir / "parsed"

    @property
    def manifest_path(self) -> Path:
        return self.cite10_data_dir / "manifest.csv"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance (loading .env vars for LiteLLM/API keys)."""
    load_dotenv(override=False)
    return Settings()
