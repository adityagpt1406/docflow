"""Settings, from environment variables (prefix DOCFLOW_) or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCFLOW_", env_file=".env", extra="ignore", protected_namespaces=())

    # The model: any OpenAI-compatible server. Default: a vision model in Ollama on this machine.
    model: str = "qwen2.5vl:7b"
    model_base_url: str = "http://localhost:11434/v1"
    model_api_key: str | None = None
    model_response_format: str = "json_schema"  # json_schema | json_object | none
    model_timeout_s: float = 300.0  # a 7B vision model on a laptop can take a minute or more per page
    model_max_retries: int = 2
    model_max_output_tokens: int = 4096
    model_max_input_chars: int = 30_000

    # The agent
    max_revisions: int = 2  # check-and-revise rounds after the first read (0: read once, no checking)
    send_page_images: bool = True  # vision models read the page; set false for a text-only model
    max_page_images: int = 2
    page_image_dpi: int = 150
    page_image_max_side: int = 1280  # pixels; 1280 reads normal invoice print, 1600 for very small print
    amount_tolerance: str = "0.02"

    # Storage and app
    database_url: str = "sqlite:///./data/docflow.db"
    data_dir: Path = Path("./data")
    max_upload_mb: int = 15
    max_documents: int = 0  # 0: no limit. The public demo sets a cap.
    demo: bool = False  # public demo: shows a banner, enforces max_documents
    workers: int = 1  # documents processed at the same time (a laptop model: keep 1)
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
