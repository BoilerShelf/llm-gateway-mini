"""Settings. The only place that reads the environment."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # One variable per provider, so a key is only ever sent to the provider it belongs to.
    # Secrets: loaded from the environment only, masked in repr and logs, never given a value here.
    openai_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")
    google_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")

    # The model list. A relative path is read from backend/.
    models_file: str = "models.json"
    default_model: str = "openai-main"
    # Used when the requested model keeps failing with temporary errors. Empty: no fallback.
    fallback_model: str = "openai-backup"

    max_retries: int = Field(default=1, ge=0, le=5)
    attempt_timeout_seconds: float = Field(default=20, gt=0)
    total_timeout_seconds: float = Field(default=60, gt=0)

    usage_log_size: int = Field(default=500, ge=1)
    # Comma-separated browser origins. Empty: no browser origin is allowed.
    cors_origins: str = ""

    @property
    def models_path(self) -> Path:
        return BACKEND_DIR / self.models_file

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
