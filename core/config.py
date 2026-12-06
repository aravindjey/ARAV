"""Central configuration management for ARAV."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AravSettings(BaseSettings):
    """Typed runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="ARAV_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # Paths & persistence
    data_dir: Path = Field(default=Path("./data"))
    database_url: str = "sqlite:///./data/arav.db"

    # Security & upload controls
    max_upload_mb: int = 250
    api_key: str = ""
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    rate_limit_per_minute: int = 120

    # Execution safety bounds
    max_eda_sample_rows: int = 50_000
    max_modeling_sample_rows: int = 50_000
    max_hypotheses_per_run: int = 12
    default_random_seed: int = 42

    # Optional LLM settings (ARAV runs deterministically without an API key)
    llm_provider: str = "none"
    llm_api_key: str = ""
    llm_model: str = ""

    # Rust streaming kernel path
    rust_kernel_path: Path = Field(
        default=Path("./rust/arav_kernel/target/release/arav_kernel")
    )

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def parquet_dir(self) -> Path:
        return self.data_dir / "parquet"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_provider and self.llm_provider.lower() != "none" and self.llm_api_key)

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> AravSettings:
    settings = AravSettings()
    settings.ensure_directories()
    return settings
