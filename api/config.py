"""
Production configuration for the Loan Approval Predictor API
Environment-specific settings and configuration management
"""

import os
from typing import Dict, Any, Optional
from pydantic import BaseSettings, Field
from functools import lru_cache


class Settings(BaseSettings):
    """Production settings with environment variable support"""
    
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
    
    # API Configuration
    API_TITLE: str = "Loan Approval Predictor API"
    API_DESCRIPTION: str = "Production-ready API for loan approval predictions"
    API_VERSION: str = "2.0.0"
    API_PREFIX: str = "/api/v1"
    
    # Server Configuration
    HOST: str = Field(default="0.0.0.0", env="HOST")
    PORT: int = Field(default=8000, env="PORT")
    WORKERS: int = Field(default=1, env="WORKERS")
    RELOAD: bool = Field(default=False, env="RELOAD")
    
    # CORS Configuration
    CORS_ORIGINS: list = Field(
        default=["*"], 
        env="CORS_ORIGINS",
        description="List of allowed CORS origins"
    )
    
    # Logging Configuration
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    LOG_FORMAT: str = "json"
    LOG_FILE: Optional[str] = Field(default=None, env="LOG_FILE")
    
    # Model Configuration
    MODEL_PATH: str = Field(
        default="models/best_model.pkl",
        env="MODEL_PATH"
    )
    MODEL_CACHE_SIZE: int = Field(default=100, env="MODEL_CACHE_SIZE")
    
    # SHAP Configuration
    SHAP_BACKGROUND_SAMPLES: int = Field(default=100, env="SHAP_BACKGROUND_SAMPLES")
    SHAP_CACHE_SIZE: int = Field(default=50, env="SHAP_CACHE_SIZE")
    
    # Performance Configuration
    MAX_BATCH_SIZE: int = Field(default=1000, env="MAX_BATCH_SIZE")
    REQUEST_TIMEOUT: int = Field(default=30, env="REQUEST_TIMEOUT")
    MAX_CONCURRENT_REQUESTS: int = Field(default=100, env="MAX_CONCURRENT_REQUESTS")
    
    # Security Configuration
    SECRET_KEY: str = Field(
        default="your-secret-key-change-in-production",
        env="SECRET_KEY"
    )
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=30, env="ACCESS_TOKEN_EXPIRE_MINUTES")
    
    # Monitoring Configuration
    ENABLE_METRICS: bool = Field(default=True, env="ENABLE_METRICS")
    METRICS_PORT: int = Field(default=9090, env="METRICS_PORT")
    ENABLE_TRACING: bool = Field(default=False, env="ENABLE_TRACING")
    
    # Database Configuration (if needed for future enhancements)
    DATABASE_URL: Optional[str] = Field(default=None, env="DATABASE_URL")
    
    # Redis Configuration (for caching)
    REDIS_URL: Optional[str] = Field(default=None, env="REDIS_URL")
    REDIS_TTL: int = Field(default=3600, env="REDIS_TTL")
    
    # External Services
    NOTIFICATION_SERVICE_URL: Optional[str] = Field(default=None, env="NOTIFICATION_SERVICE_URL")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


class DevelopmentSettings(Settings):
    """Development environment settings"""
    
    DEBUG: bool = True
    RELOAD: bool = True
    LOG_LEVEL: str = "DEBUG"
    CORS_ORIGINS: list = ["*"]
    WORKERS: int = 1


class TestingSettings(Settings):
    """Testing environment settings"""
    
    DEBUG: bool = True
    LOG_LEVEL: str = "WARNING"
    CORS_ORIGINS: list = ["*"]
    WORKERS: int = 1
    MODEL_PATH: str = "tests/test_model.pkl"


class ProductionSettings(Settings):
    """Production environment settings"""
    
    DEBUG: bool = False
    RELOAD: bool = False
    LOG_LEVEL: str = "INFO"
    CORS_ORIGINS: list = []  # Configure appropriately
    WORKERS: int = 4
    ENABLE_METRICS: bool = True
    ENABLE_TRACING: bool = True


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings based on environment"""
    environment = os.getenv("ENVIRONMENT", "development").lower()
    
    if environment == "production":
        return ProductionSettings()
    elif environment == "testing":
        return TestingSettings()
    else:
        return DevelopmentSettings()


# Global settings instance
settings = get_settings()


def get_database_url() -> Optional[str]:
    """Get database URL with fallback"""
    return settings.DATABASE_URL


def get_redis_url() -> Optional[str]:
    """Get Redis URL with fallback"""
    return settings.REDIS_URL


def is_production() -> bool:
    """Check if running in production"""
    return isinstance(settings, ProductionSettings)


def is_development() -> bool:
    """Check if running in development"""
    return isinstance(settings, DevelopmentSettings)


def is_testing() -> bool:
    """Check if running in testing"""
    return isinstance(settings, TestingSettings)


# Configuration validation
def validate_settings() -> Dict[str, Any]:
    """Validate configuration settings"""
    issues = []
    warnings = []
    
    # Check critical settings
    if settings.SECRET_KEY == "your-secret-key-change-in-production" and is_production():
        issues.append("SECRET_KEY must be changed in production")
    
    if settings.MODEL_PATH and not os.path.exists(settings.MODEL_PATH):
        issues.append(f"Model file not found: {settings.MODEL_PATH}")
    
    if settings.MAX_BATCH_SIZE > 10000:
        warnings.append("Large batch size may cause memory issues")
    
    if settings.WORKERS > 8:
        warnings.append("High worker count may require more memory")
    
    # Check optional dependencies
    try:
        import psutil
    except ImportError:
        warnings.append("psutil not available - memory monitoring disabled")
    
    try:
        import redis
    except ImportError:
        if settings.REDIS_URL:
            warnings.append("Redis URL configured but redis not installed")
    
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "environment": os.getenv("ENVIRONMENT", "development")
    }


# Export commonly used settings
__all__ = [
    "Settings",
    "DevelopmentSettings",
    "TestingSettings",
    "ProductionSettings",
    "get_settings",
    "settings",
    "get_database_url",
    "get_redis_url",
    "is_production",
    "is_development",
    "is_testing",
    "validate_settings"
]
