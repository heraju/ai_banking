from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings"""
    
    # Database settings
    database_url: str = "postgresql+asyncpg://user:password@localhost:5432/ai_banking"
    
    # API settings
    api_title: str = "AI Banking API"
    api_version: str = "1.0.0"
    debug: bool = False
    
    # Agent settings
    agent_module: Optional[str] = None  # Optional: specific agent module to use
    agent_function: Optional[str] = None  # Optional: specific function name to use
    
    # MLflow settings
    mlflow_tracking_uri: Optional[str] = None  # Optional: MLflow tracking URI (default: local file store)
    mlflow_experiment_name: str = "ai_banking_llm_calls"  # MLflow experiment name
    mlflow_enabled: bool = True  # Enable/disable MLflow tracking
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
