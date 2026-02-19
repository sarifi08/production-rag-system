"""
Configuration management using Pydantic Settings.
Handles environment variables and validation.
"""
from pathlib import Path
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Get the project root directory (parent of config/)
PROJECT_ROOT = Path(__file__).parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # API Keys
    openai_api_key: str = Field(..., description="OpenAI API key")
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    cohere_api_key: str = Field(default="", description="Cohere API key")
    
    # Vector Database
    vector_db: Literal["qdrant", "weaviate"] = Field(
        default="qdrant",
        description="Vector database to use"
    )
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str = Field(default="")
    weaviate_url: str = Field(default="http://localhost:8080")
    weaviate_api_key: str = Field(default="")
    
    # Monitoring
    wandb_api_key: str = Field(default="")
    wandb_project: str = Field(default="production-rag-system")
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")
    
    # Model Configuration
    embedding_model: str = Field(default="text-embedding-3-large")
    llm_model: str = Field(default="gpt-4-turbo-preview")
    reranking_model: str = Field(default="rerank-english-v3.0")
    
    # Retrieval Configuration
    top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    hybrid_alpha: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Hybrid search weight (0=sparse, 1=dense)"
    )
    
    # System Configuration
    max_retries: int = Field(default=3, ge=1)
    timeout_seconds: int = Field(default=30, ge=1)
    batch_size: int = Field(default=32, ge=1)
    chunk_size: int = Field(default=512, ge=100)
    chunk_overlap: int = Field(default=50, ge=0)
    
    # Cost Tracking
    enable_cost_tracking: bool = Field(default=True)
    cost_alert_threshold: float = Field(default=100.0, ge=0.0)
    
    # Data Paths
    data_raw_path: str = Field(default="data/raw")
    data_processed_path: str = Field(default="data/processed")
    embeddings_path: str = Field(default="data/embeddings")


def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


if __name__ == "__main__":
    # Test configuration loading
    settings = get_settings()
    print("✅ Configuration loaded successfully!")
    print(f"Vector DB: {settings.vector_db}")
    print(f"LLM Model: {settings.llm_model}")
    print(f"Top K: {settings.top_k}")
