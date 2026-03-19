"""
Production logging configuration for the Loan Approval Predictor API
Structured logging with JSON formatting and multiple handlers
"""

import logging
import logging.config
import json
import sys
import os
from datetime import datetime, timezone
from typing import Dict, Any, Optional
from pathlib import Path
import traceback

from config import settings


class StructuredFormatter(logging.Formatter):
    """Structured JSON formatter for production logging"""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as structured JSON"""
        
        # Create base log entry
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Add thread and process info
        if hasattr(record, 'thread'):
            log_entry["thread_id"] = record.thread
        if hasattr(record, 'process'):
            log_entry["process_id"] = record.process
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": traceback.format_exception(*record.exc_info)
            }
        
        # Add extra fields from record
        extra_fields = {}
        for key, value in record.__dict__.items():
            if key not in {
                'name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
                'filename', 'module', 'lineno', 'funcName', 'created',
                'msecs', 'relativeCreated', 'thread', 'threadName',
                'processName', 'process', 'getMessage', 'exc_info',
                'exc_text', 'stack_info'
            }:
                extra_fields[key] = value
        
        if extra_fields:
            log_entry["extra"] = extra_fields
        
        return json.dumps(log_entry, default=str)


class ColoredFormatter(logging.Formatter):
    """Colored formatter for development console output"""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
        'RESET': '\033[0m'        # Reset
    }
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record with colors"""
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset = self.COLORS['RESET']
        
        # Format the message
        formatted = super().format(record)
        
        # Add color
        return f"{color}{formatted}{reset}"


class ContextFilter(logging.Filter):
    """Filter to add contextual information to log records"""
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Add context to log record"""
        # Add request ID if available
        if hasattr(record, 'request_id'):
            record.request_id = getattr(record, 'request_id')
        
        # Add user ID if available
        if hasattr(record, 'user_id'):
            record.user_id = getattr(record, 'user_id')
        
        # Add correlation ID if available
        if hasattr(record, 'correlation_id'):
            record.correlation_id = getattr(record, 'correlation_id')
        
        return True


def get_logging_config() -> Dict[str, Any]:
    """Get logging configuration based on environment"""
    
    # Base configuration
    config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "structured": {
                "()": StructuredFormatter,
            },
            "colored": {
                "()": ColoredFormatter,
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            },
            "simple": {
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            }
        },
        "filters": {
            "context": {
                "()": ContextFilter,
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": settings.LOG_LEVEL,
                "formatter": "structured" if settings.LOG_FORMAT == "json" else "colored",
                "filters": ["context"],
                "stream": sys.stdout
            }
        },
        "loggers": {
            "": {  # Root logger
                "level": settings.LOG_LEVEL,
                "handlers": ["console"],
                "propagate": False
            },
            "uvicorn": {
                "level": "INFO",
                "handlers": ["console"],
                "propagate": False
            },
            "uvicorn.error": {
                "level": "INFO",
                "handlers": ["console"],
                "propagate": False
            },
            "uvicorn.access": {
                "level": "INFO",
                "handlers": ["console"],
                "propagate": False
            },
            "fastapi": {
                "level": settings.LOG_LEVEL,
                "handlers": ["console"],
                "propagate": False
            },
            "loan_approval_api": {
                "level": settings.LOG_LEVEL,
                "handlers": ["console"],
                "propagate": False
            }
        }
    }
    
    # Add file handler for production
    if settings.LOG_FILE and not settings.is_development():
        # Ensure log directory exists
        log_file_path = Path(settings.LOG_FILE)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        
        config["handlers"]["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "level": settings.LOG_LEVEL,
            "formatter": "structured",
            "filters": ["context"],
            "filename": settings.LOG_FILE,
            "maxBytes": 10485760,  # 10MB
            "backupCount": 5,
            "encoding": "utf8"
        }
        
        # Add file handler to all loggers
        for logger_config in config["loggers"].values():
            if "file" not in logger_config["handlers"]:
                logger_config["handlers"].append("file")
    
    # Add error file handler for production
    if settings.is_production():
        error_log_file = settings.LOG_FILE.replace('.log', '_error.log') if settings.LOG_FILE else "logs/error.log"
        error_log_path = Path(error_log_file)
        error_log_path.parent.mkdir(parents=True, exist_ok=True)
        
        config["handlers"]["error_file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "ERROR",
            "formatter": "structured",
            "filters": ["context"],
            "filename": error_log_file,
            "maxBytes": 10485760,  # 10MB
            "backupCount": 5,
            "encoding": "utf8"
        }
        
        # Add error file handler to all loggers
        for logger_config in config["loggers"].values():
            if "error_file" not in logger_config["handlers"]:
                logger_config["handlers"].append("error_file")
    
    return config


def setup_logging():
    """Setup logging configuration"""
    config = get_logging_config()
    logging.config.dictConfig(config)
    
    # Log configuration
    logger = logging.getLogger(__name__)
    logger.info(
        "Logging configured",
        log_level=settings.LOG_LEVEL,
        log_format=settings.LOG_FORMAT,
        log_file=settings.LOG_FILE,
        environment=os.getenv("ENVIRONMENT", "development")
    )


class LoggerMixin:
    """Mixin class to add logging capabilities to other classes"""
    
    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class"""
        if not hasattr(self, '_logger'):
            self._logger = logging.getLogger(self.__class__.__module__ + '.' + self.__class__.__name__)
        return self._logger
    
    def log_info(self, message: str, **kwargs):
        """Log info message with extra data"""
        self.logger.info(message, extra=kwargs)
    
    def log_warning(self, message: str, **kwargs):
        """Log warning message with extra data"""
        self.logger.warning(message, extra=kwargs)
    
    def log_error(self, message: str, **kwargs):
        """Log error message with extra data"""
        self.logger.error(message, extra=kwargs)
    
    def log_debug(self, message: str, **kwargs):
        """Log debug message with extra data"""
        self.logger.debug(message, extra=kwargs)


def get_logger(name: str) -> logging.Logger:
    """Get logger with context filter"""
    logger = logging.getLogger(name)
    logger.addFilter(ContextFilter())
    return logger


def log_function_call(func):
    """Decorator to log function calls"""
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        start_time = datetime.now()
        
        logger.debug(
            f"Function {func.__name__} called",
            function=func.__name__,
            args_count=len(args),
            kwargs=list(kwargs.keys())
        )
        
        try:
            result = func(*args, **kwargs)
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.debug(
                f"Function {func.__name__} completed",
                function=func.__name__,
                duration=duration,
                success=True
            )
            
            return result
            
        except Exception as e:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.error(
                f"Function {func.__name__} failed",
                function=func.__name__,
                duration=duration,
                error=str(e),
                error_type=type(e).__name__
            )
            
            raise
    
    return wrapper


def log_async_function_call(func):
    """Decorator to log async function calls"""
    async def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        start_time = datetime.now()
        
        logger.debug(
            f"Async function {func.__name__} called",
            function=func.__name__,
            args_count=len(args),
            kwargs=list(kwargs.keys())
        )
        
        try:
            result = await func(*args, **kwargs)
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.debug(
                f"Async function {func.__name__} completed",
                function=func.__name__,
                duration=duration,
                success=True
            )
            
            return result
            
        except Exception as e:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.error(
                f"Async function {func.__name__} failed",
                function=func.__name__,
                duration=duration,
                error=str(e),
                error_type=type(e).__name__
            )
            
            raise
    
    return wrapper


# Performance logging
class PerformanceLogger:
    """Logger for performance metrics"""
    
    def __init__(self, name: str = "performance"):
        self.logger = get_logger(name)
    
    def log_request(self, method: str, path: str, status_code: int, 
                   duration: float, request_id: str = None):
        """Log HTTP request performance"""
        self.logger.info(
            "HTTP request completed",
            method=method,
            path=path,
            status_code=status_code,
            duration=duration,
            request_id=request_id
        )
    
    def log_prediction(self, model_name: str, prediction_time: float, 
                      confidence: float, request_id: str = None):
        """Log prediction performance"""
        self.logger.info(
            "Model prediction completed",
            model_name=model_name,
            prediction_time=prediction_time,
            confidence=confidence,
            request_id=request_id
        )
    
    def log_batch_prediction(self, batch_size: int, total_time: float, 
                           success_count: int, request_id: str = None):
        """Log batch prediction performance"""
        self.logger.info(
            "Batch prediction completed",
            batch_size=batch_size,
            total_time=total_time,
            avg_time_per_prediction=total_time / batch_size if batch_size > 0 else 0,
            success_count=success_count,
            success_rate=success_count / batch_size if batch_size > 0 else 0,
            request_id=request_id
        )


# Global performance logger
performance_logger = PerformanceLogger()


# Export main components
__all__ = [
    "StructuredFormatter",
    "ColoredFormatter",
    "ContextFilter",
    "get_logging_config",
    "setup_logging",
    "LoggerMixin",
    "get_logger",
    "log_function_call",
    "log_async_function_call",
    "PerformanceLogger",
    "performance_logger"
]
