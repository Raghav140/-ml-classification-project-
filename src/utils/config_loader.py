"""
Configuration loader for the Loan Approval Predictor system.
"""
import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import Field, ConfigDict
from pydantic_settings import BaseSettings


class DataConfig(BaseSettings):
    """Data configuration settings."""
    raw_data_path: str = Field(default="data/raw/loan_data.csv")
    processed_data_path: str = Field(default="data/processed/processed_data.csv")
    features_path: str = Field(default="data/features/features.csv")
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_state: int = Field(default=42)
    target_column: str = Field(default="Loan_Status")


class ModelConfig(BaseSettings):
    """Model configuration settings."""
    algorithm: str = Field(default="FocusedStacking_LR")
    max_features: int = Field(default=25, ge=1, le=100)
    cv_folds: int = Field(default=5, ge=3, le=10)
    n_trials: int = Field(default=100, ge=10, le=1000)
    
    # XGBoost parameters
    xgb_max_depth: int = Field(default=6, ge=3, le=15)
    xgb_learning_rate: float = Field(default=0.1, ge=0.01, le=0.3)
    xgb_n_estimators: int = Field(default=100, ge=50, le=500)
    
    # LightGBM parameters
    lgb_max_depth: int = Field(default=6, ge=3, le=15)
    lgb_learning_rate: float = Field(default=0.1, ge=0.01, le=0.3)
    lgb_n_estimators: int = Field(default=100, ge=50, le=500)


class RiskConfig(BaseSettings):
    """Risk assessment configuration."""
    max_dti_ratio: float = Field(default=0.43, ge=0.1, le=1.0)
    min_credit_score: int = Field(default=300, ge=0, le=850)
    max_loan_to_income: float = Field(default=0.5, ge=0.1, le=2.0)
    risk_categories: Dict[str, tuple] = Field(
        default={
            "Excellent": (750, 850),
            "Good": (700, 749),
            "Fair": (650, 699),
            "Poor": (600, 649),
            "Very Poor": (300, 599)
        }
    )


class APIConfig(BaseSettings):
    """API configuration settings."""
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1000, le=9999)
    reload: bool = Field(default=True)
    workers: int = Field(default=1, ge=1, le=10)
    timeout: int = Field(default=30, ge=5, le=300)
    
    model_config = ConfigDict(extra='allow')


class FrontendConfig(BaseSettings):
    """Frontend configuration settings."""
    host: str = Field(default="localhost")
    port: int = Field(default=8501, ge=1000, le=9999)
    theme: str = Field(default="light")


class MLConfig(BaseSettings):
    """ML configuration settings."""
    experiment_name: str = Field(default="loan-approval-predictor")
    tracking_uri: str = Field(default="http://localhost:5000")
    model_registry_path: str = Field(default="models/trained_models")
    enable_gpu: bool = Field(default=True)
    batch_size: int = Field(default=32, ge=1, le=256)


class LoggingConfig(BaseSettings):
    """Logging configuration settings."""
    level: str = Field(default="INFO")
    format: str = Field(default="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_path: str = Field(default="logs/app.log")
    max_file_size: int = Field(default=10 * 1024 * 1024)  # 10MB
    backup_count: int = Field(default=5)
    
    model_config = ConfigDict(extra='allow')


class Config(BaseSettings):
    """Main configuration class."""
    
    # Environment
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    
    # Sub-configurations
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    frontend: FrontendConfig = Field(default_factory=FrontendConfig)
    ml: MLConfig = Field(default_factory=MLConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    
    model_config = ConfigDict(extra='allow')


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file and environment variables.
    
    Args:
        config_path: Path to configuration YAML file
        
    Returns:
        Config: Configuration object
    """
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as file:
            config_dict = yaml.safe_load(file)
        return Config(**config_dict)
    
    return Config()


def get_config() -> Config:
    """
    Get global configuration instance.
    
    Returns:
        Config: Configuration object
    """
    # Try to load from config file first
    config_paths = [
        "config/config.yaml",
        "config/config.yml",
        "config.yaml",
        "config.yml"
    ]
    
    for path in config_paths:
        if os.path.exists(path):
            return load_config(path)
    
    # Fallback to default configuration
    return Config()


# Global configuration instance
config = get_config()
