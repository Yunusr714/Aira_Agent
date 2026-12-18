"""Application settings loaded from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the AIRA FastAPI backend."""

    app_name: str = "AIRA Backend"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "aira_db"
    use_inmemory_db: bool = False
    auto_fallback_local_db: bool = True
    local_db_path: str = ".aira_local_db.json"

    # Auth & Encryption
    jwt_secret: str = "aira-dev-jwt-secret-change-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 30  # 30 days
    encryption_secret: str = "aira-dev-encryption-secret-change-in-prod"

    # Google OAuth
    google_client_id: str = ""
    allow_dev_google_auth: bool = True

    # Groq API
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_default_model: str = "openai/gpt-oss-20b"
    groq_timeout_seconds: float = 30.0

    # Google Gemini API
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_default_model: str = "gemini-flash-latest"
    gemini_timeout_seconds: float = 30.0

    # Kaggle Self-Hosted LLM (Ollama / OpenAI-compatible - user-configured URL only)
    kaggle_base_url: str = ""
    kaggle_default_model: str = "qwen2.5:7b"
    kaggle_timeout_seconds: float = 60.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
