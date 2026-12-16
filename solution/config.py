"""Environment-backed application settings."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    model_name: str
    price_input_per_1m: float
    price_output_per_1m: float
    llm_rpm: int
    llm_tpm: int
    llm_timeout_seconds: float
    llm_cache: bool
    candidate_name: str
    embedding_model: str = "BAAI/bge-small-en-v1.5"


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Load .env without overriding values already present in the process."""
    load_dotenv(dotenv_path=env_file, override=False)
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        model_name=os.getenv("MODEL_NAME", "openai/gpt-oss-20b"),
        price_input_per_1m=float(os.getenv("PRICE_INPUT_PER_1M", "0.17")),
        price_output_per_1m=float(os.getenv("PRICE_OUTPUT_PER_1M", "0.36")),
        llm_rpm=max(1, int(os.getenv("LLM_RPM", "10"))),
        llm_tpm=max(1, int(os.getenv("LLM_TPM", "8000"))),
        llm_timeout_seconds=max(0.1, float(os.getenv("LLM_TIMEOUT_SECONDS", "8"))),
        llm_cache=os.getenv("LLM_CACHE", "0").strip() == "1",
        candidate_name=os.getenv("CANDIDATE_NAME", ""),
    )
