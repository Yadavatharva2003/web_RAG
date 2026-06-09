from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    start_url: str = "https://maulee.org"
    default_url: str = "https://python.langchain.com/docs/introduction/"
    max_pages: int = 50
    max_depth: int = 2

    collection_name: str = "website_docs"
    qdrant_path: Path | None = Path("./qdrant_db")
    qdrant_url: str | None = None

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 200

    retrieval_k: int = 5
    hybrid_dense_weight: float = Field(default=0.7, ge=0.0, le=1.0)

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    rerank_top_k: int = 5
    retrieval_pool_size: int = 15

@lru_cache
def get_settings() -> Settings:
    return Settings()

