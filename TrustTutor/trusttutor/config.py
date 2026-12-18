"""All settings in one place.

Every value can be overridden by an environment variable or a line in the
project's `.env` file, so nothing in the code needs to change to switch the
LLM provider, a model name or a threshold.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional; without it only real env vars are read
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

ROOT_DIR = Path(__file__).resolve().parent.parent
if load_dotenv:
    load_dotenv(ROOT_DIR / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


@dataclass
class Settings:
    # --- storage ---------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_env("TT_DATA_DIR", str(ROOT_DIR / "data"))))

    # --- LLM -------------------------------------------------------------
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini"))  # gemini | groq | ollama
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-flash-lite-latest"))
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "openai/gpt-oss-20b"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "llama3.2:3b"))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.1))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 1024))
    # Requests per minute we allow ourselves; keeps us under free-tier limits.
    llm_rpm: int = field(default_factory=lambda: _env_int("LLM_RPM", 12))
    llm_max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 4))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT_S", 90))

    # --- local models ----------------------------------------------------
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    # bge models want this prefix on queries (not on passages)
    embed_query_prefix: str = field(
        default_factory=lambda: _env("EMBED_QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")
    )
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "BAAI/bge-reranker-base"))
    # Verifier (gate 3): NLI cross-encoder that checks each claim against its cited source.
    verify_model: str = field(default_factory=lambda: _env("VERIFY_MODEL", "cross-encoder/nli-deberta-v3-base"))
    # A claim counts as supported when P(entailment) >= this.
    verify_threshold: float = field(default_factory=lambda: _env_float("VERIFY_THRESHOLD", 0.5))
    # Gate 3 refuses the whole answer when fewer than this share of claims are supported.
    verify_min_supported: float = field(default_factory=lambda: _env_float("VERIFY_MIN_SUPPORTED", 0.6))
    # What gate 3 does with claims the source does not back:
    #   trim   - remove those sentences and answer with the rest; refuse only when fewer than
    #            VERIFY_TRIM_MIN of the claims are supported (most of the answer is unbacked)
    #   refuse - refuse the whole answer below VERIFY_MIN_SUPPORTED (the Phase 1 behaviour)
    verify_policy: str = field(default_factory=lambda: _env("VERIFY_POLICY", "trim"))
    verify_trim_min: float = field(default_factory=lambda: _env_float("VERIFY_TRIM_MIN", 0.5))
    device: str = field(default_factory=lambda: _env("TT_DEVICE", "auto"))  # auto | cuda | cpu

    # --- ingestion -------------------------------------------------------
    chunk_tokens: int = field(default_factory=lambda: _env_int("CHUNK_TOKENS", 400))
    chunk_overlap_tokens: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP_TOKENS", 60))
    ocr_min_chars: int = field(default_factory=lambda: _env_int("OCR_MIN_CHARS", 50))
    tesseract_cmd: str = field(default_factory=lambda: _env("TESSERACT_CMD", ""))

    # --- retrieval -------------------------------------------------------
    retrieve_k: int = field(default_factory=lambda: _env_int("RETRIEVE_K", 20))
    final_k: int = field(default_factory=lambda: _env_int("FINAL_K", 5))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    # Gate 1: refuse when the best re-ranker score (0..1) is below this.
    # Starting value only; tune it on the dev questions.
    refuse_threshold: float = field(default_factory=lambda: _env_float("REFUSE_THRESHOLD", 0.20))
    # Same gate for basic (vector-only, no re-ranker) mode, on cosine similarity.
    refuse_threshold_vector: float = field(default_factory=lambda: _env_float("REFUSE_THRESHOLD_VECTOR", 0.55))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "trusttutor.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "indexes"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.uploads_dir, self.index_dir):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
