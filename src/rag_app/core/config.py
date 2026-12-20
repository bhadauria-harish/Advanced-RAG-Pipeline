import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API Keys ---
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")

    # --- Paths ---
    data_dir: Path = Path("data")
    db_dir: Path = Path("chroma_db")
    log_file: Path = Path("logs/app.log")

    # --- Corpus Context (for domain-aware routing) ---
    corpus_description: str = (
        "Technical PDF documents uploaded to the local knowledge base "
        "(such as AI Engineering concepts, architectures, RAG, agents, and systems)."
    )

    # --- Models ---
    generation_model: str = "openai/gpt-oss-120b"
    router_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.0
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- OpenRouter (used by DeepEval judge) ---
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_judge_model: str = "openai/gpt-4o-mini"

    # --- Chunking & Retrieval ---
    chunk_size: int = 500
    chunk_overlap: int = 50
    dense_top_k: int = 10
    bm25_top_k: int = 10
    rerank_top_k: int = 5
    rrf_k: int = 60
    web_max_results: int = 3
    max_retries: int = 2

    # --- Advanced Indexing ---
    raptor_max_levels: int = 3
    raptor_min_cluster_size: int = 4
    raptor_target_cluster_size: int = 10
    multi_query_phrasings: int = 2

    # --- Feature Toggles (easy ablations in UI & DeepEval) ---
    routing: bool = True
    hybrid_search: bool = True
    deduplication: bool = True
    reranking: bool = True
    self_correction: bool = True
    use_advanced_indexing: bool = False
    default_strategy: Literal["rag_fusion", "decomposition", "step_back", "hyde", "direct"] = "direct"

    # --- Server / UI ---
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def setup_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    target_log = log_file or get_settings().log_file
    target_log.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    file_handler = logging.FileHandler(target_log, encoding="utf-8")
    file_handler.setFormatter(fmt)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger