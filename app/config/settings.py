import logging
import os
from typing import Optional

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


def require_env(name: str) -> str:
    """Raise clearly if a required environment variable is missing."""
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"Missing required env var: {name}")
    return v


class AppConfig(BaseSettings):
    """SQL Agent application configuration."""

    # Azure OpenAI
    azure_endpoint: str
    azure_api_key: str
    azure_api_version: str
    embedding_model: str
    llm_model: str

    # Vector Service
    vector_service_url: str
    vector_size: int
    default_top_k: int

    # Auth
    api_secret_token: str

    # Feature flags
    enable_sql_agent: bool = True
    enable_llm_chat: bool = False

    model_config = {"env_file": ".env", "case_sensitive": False, "extra": "ignore"}


class ConfigLoader:
    """Load configuration from environment variables."""

    @staticmethod
    def load_app_config() -> AppConfig:
        """
        Load application configuration from environment variables.
        
        Returns:
            AppConfig: Configuration object with all settings.
        """
        return AppConfig(
            azure_endpoint=require_env("AZURE_ENDPOINT"),
            azure_api_key=require_env("AZURE_API_KEY"),
            azure_api_version=os.getenv("AZURE_API_VERSION", "2025-01-01-preview"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-large"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4.1"),
            vector_service_url=os.getenv("VECTOR_SERVICE_URL", "http://localhost:6333"),
            vector_size=int(os.getenv("VECTOR_SIZE", "3072")),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "5")),
            api_secret_token=require_env("API_SECRET_TOKEN"),
            enable_sql_agent=os.getenv("ENABLE_SQL_AGENT", "true").lower() == "true",
            enable_llm_chat=os.getenv("ENABLE_LLM_CHAT", "false").lower() == "true",
        )


_CONFIG: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """
    Return the global configuration singleton.
    
    Returns:
        AppConfig: The global configuration object.
    """
    global _CONFIG    
    if _CONFIG is None:
        load_dotenv(".env")
        _CONFIG = ConfigLoader.load_app_config()
        logger.info("Configuration loaded — llm: %s, embedding: %s, vector_service: %s",
                    _CONFIG.llm_model, _CONFIG.embedding_model, _CONFIG.vector_service_url)
    return _CONFIG
