"""
Application configuration loaded from variables / .env file.

Sources of truth:
- system_architecture_design_document.md §2, §3, §4
- software_requirements_specification.md NFR-2, NFR-3
- ai_prompting_evaluation_spec.md §2
- data_ingestion_normalization_spec.md §5
- phased_implementation_checklist.md Phase 2
"""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file = ".env",
        env_file_encoding = "utf-8",
        case_sensitive= False,
        extra="ignore"
    )


    # Persisten SQLite database file path
    db_path : str = Field(default="data/bible.db")

    # Embedding endpoint & model
    embedding_api_url : str
    embedding_api_key : SecretStr
    embedding_model : str = Field(default="nomic-embed-text")
    embedding_dimension: int = Field(default=768)

    # Chat / synthesis endpoint & model
    chat_api_url : str
    chat_api_key : SecretStr
    chat_model : str

    # Retrieval hyperparameters
    knn_k : int = Field(default=15)
    rrf_k : int = Field(default=60)
    xref_limit_per_seed: int = Field(default=5)
    top_context_passages: int = Field(default=8)

    # LLM inference parameters
    llm_temperature: float = Field(default=0.2)
    llm_max_tokens: int = Field(default=900)

    # External HTTP timeout (seconds)
    embedding_connect_timeout: float = Field(default=5.0)
    embedding_read_timeout: float = Field(default=30.0)
    chat_connect_timeout: float = Field(default=5.0)
    chat_read_timeout: float = Field(default=60.0)

settings = Settings()
