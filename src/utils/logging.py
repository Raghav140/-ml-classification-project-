"""
Structured logging configuration for the Loan Approval Predictor system.
"""
import os
import sys
import logging
import structlog
from pathlib import Path
from typing import Any, Dict
from datetime import datetime

from .config_loader import config


def configure_logging() -> None:
    """
    Configure structured logging with both file and console handlers.
    """
    # Create logs directory if it doesn't exist
    log_dir = Path(config.logging.file_path).parent
    log_dir.mkdir(exist_ok=True)
    
    # Configure standard library logging
    logging.basicConfig(
        format=config.logging.format,
        level=getattr(logging, config.logging.level.upper()),
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(config.logging.file_path)
        ]
    )
    
    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer() if config.environment == "production" 
            else structlog.dev.ConsoleRenderer()
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.BoundLogger:
    """
    Get a structured logger instance.
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        Structured logger instance
    """
    return structlog.get_logger(name)


class LoggerMixin:
    """
    Mixin class to add logging capabilities to any class.
    """
    
    @property
    def logger(self) -> structlog.BoundLogger:
        """Get logger instance for this class."""
        return get_logger(self.__class__.__name__)


def log_function_call(func):
    """
    Decorator to log function calls with arguments and return values.
    
    Args:
        func: Function to decorate
        
    Returns:
        Decorated function
    """
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        logger.info(
            "Function called",
            function=func.__name__,
            args=str(args)[:100],  # Limit length
            kwargs=str(kwargs)[:100]  # Limit length
        )
        
        try:
            result = func(*args, **kwargs)
            logger.info(
                "Function completed",
                function=func.__name__,
                result_type=type(result).__name__
            )
            return result
        except Exception as e:
            logger.error(
                "Function failed",
                function=func.__name__,
                error=str(e),
                exc_info=True
            )
            raise
    
    return wrapper


def log_api_request(endpoint: str, method: str, user_id: str = None):
    """
    Log API request details.
    
    Args:
        endpoint: API endpoint
        method: HTTP method
        user_id: Optional user identifier
    """
    logger = get_logger("api")
    logger.info(
        "API request",
        endpoint=endpoint,
        method=method,
        user_id=user_id,
        timestamp=datetime.utcnow().isoformat()
    )


def log_prediction(
    prediction_id: str,
    model_version: str,
    prediction: Any,
    probability: float = None,
    latency_ms: float = None
):
    """
    Log prediction details for monitoring.
    
    Args:
        prediction_id: Unique prediction identifier
        model_version: Model version used
        prediction: Prediction result
        probability: Prediction probability (if available)
        latency_ms: Prediction latency in milliseconds
    """
    logger = get_logger("prediction")
    logger.info(
        "Prediction made",
        prediction_id=prediction_id,
        model_version=model_version,
        prediction=str(prediction),
        probability=probability,
        latency_ms=latency_ms,
        timestamp=datetime.utcnow().isoformat()
    )


def log_model_training(
    experiment_id: str,
    model_name: str,
    metrics: Dict[str, float],
    parameters: Dict[str, Any]
):
    """
    Log model training details.
    
    Args:
        experiment_id: Experiment identifier
        model_name: Name of the trained model
        metrics: Training metrics
        parameters: Model parameters
    """
    logger = get_logger("training")
    logger.info(
        "Model training completed",
        experiment_id=experiment_id,
        model_name=model_name,
        metrics=metrics,
        parameters=parameters,
        timestamp=datetime.utcnow().isoformat()
    )


def log_error(
    error: Exception,
    context: Dict[str, Any] = None,
    user_id: str = None
):
    """
    Log error details with context.
    
    Args:
        error: Exception that occurred
        context: Additional context information
        user_id: Optional user identifier
    """
    logger = get_logger("error")
    logger.error(
        "Error occurred",
        error_type=type(error).__name__,
        error_message=str(error),
        context=context or {},
        user_id=user_id,
        timestamp=datetime.utcnow().isoformat(),
        exc_info=True
    )


def log_data_quality(
    dataset_name: str,
    total_records: int,
    null_counts: Dict[str, int],
    data_types: Dict[str, str]
):
    """
    Log data quality metrics.
    
    Args:
        dataset_name: Name of the dataset
        total_records: Total number of records
        null_counts: Null value counts per column
        data_types: Data types per column
    """
    logger = get_logger("data_quality")
    logger.info(
        "Data quality check",
        dataset_name=dataset_name,
        total_records=total_records,
        null_counts=null_counts,
        data_types=data_types,
        timestamp=datetime.utcnow().isoformat()
    )


# Initialize logging configuration
configure_logging()
