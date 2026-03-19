"""
Logging Configuration for Loan Approval Predictor
Centralized configuration for all logging components
"""

import os
import logging
import logging.handlers
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
import json

from .structured_logger import StructuredLogger, get_logger


class LoggingConfig:
    """Centralized logging configuration"""
    
    # Default configuration
    DEFAULT_CONFIG = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'structured': {
                '()': 'src.logging.structured_logger.StructuredFormatter'
            },
            'detailed': {
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
            },
            'simple': {
                'format': '%(asctime)s - %(levelname)s - %(message)s'
            }
        },
        'handlers': {},
        'loggers': {},
        'root': {
            'level': 'INFO',
            'handlers': ['console']
        }
    }
    
    def __init__(self, config_file: Optional[str] = None):
        self.config = self.DEFAULT_CONFIG.copy()
        self.environment = os.getenv('ENVIRONMENT', 'development')
        
        # Load configuration from file if provided
        if config_file and Path(config_file).exists():
            self.load_config_file(config_file)
        
        # Apply environment-specific settings
        self.apply_environment_config()
        
        # Setup logging
        self.setup_logging()
    
    def load_config_file(self, config_file: str):
        """Load logging configuration from JSON file"""
        try:
            with open(config_file, 'r') as f:
                file_config = json.load(f)
                self.config.update(file_config)
        except Exception as e:
            print(f"Warning: Could not load logging config from {config_file}: {e}")
    
    def apply_environment_config(self):
        """Apply environment-specific logging configuration"""
        
        if self.environment == 'production':
            self.setup_production_logging()
        elif self.environment == 'development':
            self.setup_development_logging()
        elif self.environment == 'testing':
            self.setup_testing_logging()
        
        # Apply environment variables
        self.apply_env_overrides()
    
    def setup_production_logging(self):
        """Setup production logging configuration"""
        
        # Create log directories
        log_dir = Path('logs')
        log_dir.mkdir(exist_ok=True)
        
        # Production handlers
        self.config['handlers'] = {
            'console': {
                'class': 'logging.StreamHandler',
                'level': 'INFO',
                'formatter': 'structured',
                'stream': 'ext://sys.stdout'
            },
            'application': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'INFO',
                'formatter': 'structured',
                'filename': str(log_dir / 'application.log'),
                'maxBytes': 50 * 1024 * 1024,  # 50MB
                'backupCount': 10,
                'encoding': 'utf-8'
            },
            'audit': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'INFO',
                'formatter': 'structured',
                'filename': str(log_dir / 'audit.log'),
                'maxBytes': 100 * 1024 * 1024,  # 100MB
                'backupCount': 20,
                'encoding': 'utf-8'
            },
            'error': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'ERROR',
                'formatter': 'structured',
                'filename': str(log_dir / 'error.log'),
                'maxBytes': 50 * 1024 * 1024,  # 50MB
                'backupCount': 10,
                'encoding': 'utf-8'
            },
            'performance': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'INFO',
                'formatter': 'structured',
                'filename': str(log_dir / 'performance.log'),
                'maxBytes': 50 * 1024 * 1024,  # 50MB
                'backupCount': 5,
                'encoding': 'utf-8'
            },
            'security': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'WARNING',
                'formatter': 'structured',
                'filename': str(log_dir / 'security.log'),
                'maxBytes': 50 * 1024 * 1024,  # 50MB
                'backupCount': 20,
                'encoding': 'utf-8'
            }
        }
        
        # Production loggers
        self.config['loggers'] = {
            '': {  # Root logger
                'level': 'INFO',
                'handlers': ['console', 'application'],
                'propagate': False
            },
            'audit': {
                'level': 'INFO',
                'handlers': ['audit'],
                'propagate': False
            },
            'prediction': {
                'level': 'INFO',
                'handlers': ['application', 'performance'],
                'propagate': False
            },
            'performance': {
                'level': 'INFO',
                'handlers': ['performance'],
                'propagate': False
            },
            'security': {
                'level': 'WARNING',
                'handlers': ['security', 'error'],
                'propagate': False
            },
            'uvicorn': {
                'level': 'INFO',
                'handlers': ['application'],
                'propagate': False
            },
            'uvicorn.error': {
                'level': 'INFO',
                'handlers': ['error'],
                'propagate': False
            },
            'uvicorn.access': {
                'level': 'INFO',
                'handlers': ['application'],
                'propagate': False
            }
        }
    
    def setup_development_logging(self):
        """Setup development logging configuration"""
        
        self.config['handlers'] = {
            'console': {
                'class': 'logging.StreamHandler',
                'level': 'DEBUG',
                'formatter': 'detailed',
                'stream': 'ext://sys.stdout'
            }
        }
        
        self.config['loggers'] = {
            '': {
                'level': 'DEBUG',
                'handlers': ['console'],
                'propagate': False
            },
            'uvicorn': {
                'level': 'INFO',
                'handlers': ['console'],
                'propagate': False
            }
        }
    
    def setup_testing_logging(self):
        """Setup testing logging configuration"""
        
        self.config['handlers'] = {
            'console': {
                'class': 'logging.StreamHandler',
                'level': 'WARNING',
                'formatter': 'simple',
                'stream': 'ext://sys.stdout'
            }
        }
        
        self.config['loggers'] = {
            '': {
                'level': 'WARNING',
                'handlers': ['console'],
                'propagate': False
            }
        }
    
    def apply_env_overrides(self):
        """Apply environment variable overrides"""
        
        # Log level override
        log_level = os.getenv('LOG_LEVEL', 'INFO')
        if log_level.upper() in ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']:
            self.config['root']['level'] = log_level.upper()
        
        # Log directory override
        log_dir = os.getenv('LOG_DIR')
        if log_dir:
            log_path = Path(log_dir)
            for handler_name, handler_config in self.config['handlers'].items():
                if 'filename' in handler_config:
                    filename = Path(handler_config['filename']).name
                    handler_config['filename'] = str(log_path / filename)
        
        # Console logging override
        console_only = os.getenv('CONSOLE_LOGGING_ONLY', 'false').lower() == 'true'
        if console_only:
            self.config['root']['handlers'] = ['console']
            for logger_config in self.config['loggers'].values():
                logger_config['handlers'] = ['console']
    
    def setup_logging(self):
        """Apply the logging configuration"""
        try:
            logging.config.dictConfig(self.config)
        except Exception as e:
            print(f"Error setting up logging: {e}")
            # Fallback to basic configuration
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
    
    def get_logger(self, name: str) -> StructuredLogger:
        """Get a structured logger instance"""
        log_file = None
        
        # Determine log file based on logger name
        if self.environment == 'production':
            if name == 'audit':
                log_file = 'logs/audit.log'
            elif name == 'performance':
                log_file = 'logs/performance.log'
            elif name == 'security':
                log_file = 'logs/security.log'
            else:
                log_file = 'logs/application.log'
        
        return StructuredLogger(name, self.config['root']['level'], log_file)


class LogAnalyzer:
    """Analyze and query structured logs"""
    
    def __init__(self, log_file: str):
        self.log_file = Path(log_file)
    
    def query_logs(self, 
                   start_time: Optional[datetime] = None,
                   end_time: Optional[datetime] = None,
                   event_type: Optional[str] = None,
                   level: Optional[str] = None,
                   **filters) -> List[Dict[str, Any]]:
        """Query logs with filters"""
        
        if not self.log_file.exists():
            return []
        
        results = []
        
        with open(self.log_file, 'r') as f:
            for line in f:
                try:
                    log_entry = json.loads(line.strip())
                    
                    # Apply filters
                    if start_time and datetime.fromisoformat(log_entry['timestamp']) < start_time:
                        continue
                    if end_time and datetime.fromisoformat(log_entry['timestamp']) > end_time:
                        continue
                    if event_type and log_entry.get('event_type') != event_type:
                        continue
                    if level and log_entry.get('level') != level:
                        continue
                    
                    # Apply additional filters
                    match = True
                    for key, value in filters.items():
                        if key not in log_entry or log_entry[key] != value:
                            match = False
                            break
                    
                    if match:
                        results.append(log_entry)
                        
                except json.JSONDecodeError:
                    continue
        
        return results
    
    def get_error_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get error summary for the last N hours"""
        from datetime import timedelta
        
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=hours)
        
        error_logs = self.query_logs(
            start_time=start_time,
            end_time=end_time,
            level='ERROR'
        )
        
        # Group by error type
        error_counts = {}
        for log in error_logs:
            error_type = log.get('error_type', 'Unknown')
            error_counts[error_type] = error_counts.get(error_type, 0) + 1
        
        return {
            'total_errors': len(error_logs),
            'time_range_hours': hours,
            'error_types': error_counts,
            'recent_errors': error_logs[-10:]  # Last 10 errors
        }
    
    def get_performance_metrics(self, hours: int = 24) -> Dict[str, Any]:
        """Get performance metrics from logs"""
        from datetime import timedelta
        import statistics
        
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=hours)
        
        perf_logs = self.query_logs(
            start_time=start_time,
            end_time=end_time,
            event_type='performance_metrics'
        )
        
        # Extract metrics
        response_times = []
        prediction_times = []
        
        for log in perf_logs:
            metrics = log.get('metrics', {})
            if 'response_time_ms' in metrics:
                response_times.append(metrics['response_time_ms'])
            if 'prediction_time_ms' in metrics:
                prediction_times.append(metrics['prediction_time_ms'])
        
        return {
            'time_range_hours': hours,
            'total_requests': len(response_times),
            'avg_response_time_ms': statistics.mean(response_times) if response_times else 0,
            'p95_response_time_ms': statistics.quantiles(response_times, n=20)[18] if len(response_times) > 20 else 0,
            'avg_prediction_time_ms': statistics.mean(prediction_times) if prediction_times else 0,
            'total_predictions': len(prediction_times)
        }
    
    def get_audit_trail(self, resource_id: str = None, actor: str = None) -> List[Dict[str, Any]]:
        """Get audit trail for specific resource or actor"""
        filters = {}
        if resource_id:
            filters['resource'] = resource_id
        if actor:
            filters['audit_actor'] = actor
        
        return self.query_logs(event_type='audit', **filters)


# Global configuration instance
_logging_config = None

def init_logging(config_file: Optional[str] = None) -> LoggingConfig:
    """Initialize logging configuration"""
    global _logging_config
    _logging_config = LoggingConfig(config_file)
    return _logging_config

def get_logging_config() -> LoggingConfig:
    """Get the current logging configuration"""
    global _logging_config
    if _logging_config is None:
        _logging_config = LoggingConfig()
    return _logging_config

def get_configured_logger(name: str) -> StructuredLogger:
    """Get a logger configured with the current configuration"""
    config = get_logging_config()
    return config.get_logger(name)
