"""
Structured Logging System for Loan Approval Predictor
Comprehensive logging for predictions, performance, errors, and audit trails
"""

import json
import logging
import time
import uuid
import traceback
from datetime import datetime, timezone
from typing import Dict, Any, Optional, Union
from pathlib import Path
import sys
import os
from contextlib import contextmanager
from functools import wraps
import threading


class StructuredLogger:
    """Enterprise-grade structured logger with correlation and audit capabilities"""
    
    def __init__(self, name: str, log_level: str = "INFO", log_file: Optional[str] = None):
        self.name = name
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # Thread-local storage for context
        self._context = threading.local()
        
        # Setup handlers
        self._setup_handlers(log_file)
        
        # Initialize context
        self.reset_context()
    
    def _setup_handlers(self, log_file: Optional[str] = None):
        """Setup console and file handlers with structured formatting"""
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Create formatter
        formatter = StructuredFormatter()
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler (if specified)
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.handlers.RotatingFileHandler(
                log_file,
                maxBytes=50*1024*1024,  # 50MB
                backupCount=10,
                encoding='utf-8'
            )
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
    
    def _get_context(self) -> Dict[str, Any]:
        """Get current logging context"""
        if not hasattr(self._context, 'data'):
            self._context.data = {}
        return self._context.data.copy()
    
    def _update_context(self, **kwargs):
        """Update logging context"""
        if not hasattr(self._context, 'data'):
            self._context.data = {}
        self._context.data.update(kwargs)
    
    def reset_context(self):
        """Reset logging context to defaults"""
        self._context.data = {
            'correlation_id': str(uuid.uuid4()),
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'service': 'loan-approval-predictor',
            'environment': os.getenv('ENVIRONMENT', 'development')
        }
    
    def set_correlation_id(self, correlation_id: str):
        """Set correlation ID for request tracing"""
        self._update_context(correlation_id=correlation_id)
    
    def set_user_context(self, user_id: Optional[str] = None, session_id: Optional[str] = None):
        """Set user-related context"""
        if user_id:
            self._update_context(user_id=user_id)
        if session_id:
            self._update_context(session_id=session_id)
    
    def set_request_context(self, request_id: str, method: str, path: str, client_ip: Optional[str] = None):
        """Set HTTP request context"""
        self._update_context(
            request_id=request_id,
            method=method,
            path=path,
            client_ip=client_ip
        )
    
    def _log(self, level: str, message: str, **kwargs):
        """Internal logging method with context"""
        # Merge context with provided data
        context = self._get_context()
        context.update(kwargs)
        
        # Create log record
        extra = {'structured_data': context}
        getattr(self.logger, level)(message, extra=extra)
    
    def debug(self, message: str, **kwargs):
        """Log debug message"""
        self._log('debug', message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message"""
        self._log('info', message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message"""
        self._log('warning', message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message"""
        self._log('error', message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message"""
        self._log('critical', message, **kwargs)
    
    # Specialized logging methods
    
    def log_prediction_request(self, applicant_data: Dict[str, Any], request_id: str, **kwargs):
        """Log prediction request with applicant data"""
        # Sanitize sensitive data
        sanitized_data = self._sanitize_applicant_data(applicant_data)
        
        self.info(
            "Prediction request received",
            event_type="prediction_request",
            request_id=request_id,
            applicant_data=sanitized_data,
            **kwargs
        )
    
    def log_prediction_response(self, prediction_result: Dict[str, Any], request_id: str, 
                              processing_time: float, **kwargs):
        """Log prediction response with results"""
        self.info(
            "Prediction completed",
            event_type="prediction_response",
            request_id=request_id,
            prediction=prediction_result.get('prediction'),
            confidence=prediction_result.get('confidence'),
            approved=prediction_result.get('approved'),
            processing_time_ms=processing_time * 1000,
            model_name=prediction_result.get('model_name'),
            **kwargs
        )
    
    def log_model_inference_latency(self, model_name: str, inference_time: float, 
                                 input_size: int, **kwargs):
        """Log model inference latency metrics"""
        self.info(
            "Model inference completed",
            event_type="model_inference",
            model_name=model_name,
            inference_time_ms=inference_time * 1000,
            input_size=input_size,
            throughput_ops_per_sec=input_size / inference_time if inference_time > 0 else 0,
            **kwargs
        )
    
    def log_api_error(self, error: Exception, request_id: str, status_code: int, 
                     endpoint: str, **kwargs):
        """Log API error with full context"""
        self.error(
            "API error occurred",
            event_type="api_error",
            request_id=request_id,
            error_type=type(error).__name__,
            error_message=str(error),
            status_code=status_code,
            endpoint=endpoint,
            traceback=traceback.format_exc(),
            **kwargs
        )
    
    def log_loan_decision(self, decision_data: Dict[str, Any], request_id: str, **kwargs):
        """Log loan decision for audit purposes"""
        self.info(
            "Loan decision made",
            event_type="loan_decision",
            request_id=request_id,
            decision=decision_data.get('decision'),
            approved=decision_data.get('approved'),
            risk_score=decision_data.get('risk_score'),
            confidence=decision_data.get('confidence'),
            model_version=decision_data.get('model_version'),
            rule_engine_version=decision_data.get('rule_engine_version'),
            **kwargs
        )
    
    def log_audit_event(self, event_type: str, action: str, actor: str, 
                       resource: str, **kwargs):
        """Log audit event for compliance"""
        self.info(
            f"Audit event: {action}",
            event_type="audit",
            audit_action=action,
            audit_actor=actor,
            audit_resource=resource,
            audit_timestamp=datetime.now(timezone.utc).isoformat(),
            **kwargs
        )
    
    def log_performance_metrics(self, metrics: Dict[str, Any], **kwargs):
        """Log performance metrics"""
        self.info(
            "Performance metrics",
            event_type="performance_metrics",
            metrics=metrics,
            **kwargs
        )
    
    def log_model_drift(self, drift_metrics: Dict[str, Any], **kwargs):
        """Log model drift detection"""
        self.warning(
            "Model drift detected",
            event_type="model_drift",
            drift_metrics=drift_metrics,
            **kwargs
        )
    
    def log_security_event(self, event_type: str, severity: str, details: Dict[str, Any], **kwargs):
        """Log security-related events"""
        level = 'warning' if severity.lower() in ['low', 'medium'] else 'error'
        getattr(self, level)(
            f"Security event: {event_type}",
            event_type="security",
            security_event_type=event_type,
            security_severity=severity,
            security_details=details,
            **kwargs
        )
    
    def _sanitize_applicant_data(self, applicant_data: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize applicant data for logging (remove PII)"""
        sensitive_fields = ['email', 'phone', 'full_name', 'ssn', 'account_number']
        sanitized = applicant_data.copy()
        
        for field in sensitive_fields:
            if field in sanitized:
                sanitized[field] = "***REDACTED***"
        
        return sanitized
    
    @contextmanager
    def request_context(self, request_id: str, method: str, path: str, client_ip: Optional[str] = None):
        """Context manager for request-scoped logging"""
        old_context = self._get_context()
        self.set_request_context(request_id, method, path, client_ip)
        
        try:
            yield
        finally:
            # Restore old context
            self._context.data = old_context
    
    @contextmanager
    def performance_context(self, operation: str, **context):
        """Context manager for performance logging"""
        start_time = time.time()
        
        try:
            yield
        finally:
            duration = time.time() - start_time
            self.info(
                f"Operation completed: {operation}",
                event_type="performance",
                operation=operation,
                duration_ms=duration * 1000,
                **context
            )


class StructuredFormatter(logging.Formatter):
    """Custom formatter for structured logging"""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as structured JSON"""
        
        # Create base log entry
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'thread': record.thread,
            'process': record.process
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry['exception'] = {
                'type': record.exc_info[0].__name__,
                'message': str(record.exc_info[1]),
                'traceback': traceback.format_exception(*record.exc_info)
            }
        
        # Add structured data if present
        if hasattr(record, 'structured_data'):
            log_entry.update(record.structured_data)
        
        return json.dumps(log_entry, default=str, ensure_ascii=False)


class PredictionLogger:
    """Specialized logger for prediction operations"""
    
    def __init__(self, base_logger: StructuredLogger):
        self.logger = base_logger
    
    def log_prediction_start(self, request_id: str, applicant_data: Dict[str, Any]):
        """Log start of prediction process"""
        self.logger.log_prediction_request(
            applicant_data=applicant_data,
            request_id=request_id,
            stage="prediction_start"
        )
    
    def log_feature_engineering(self, request_id: str, features_count: int, processing_time: float):
        """Log feature engineering step"""
        self.logger.info(
            "Feature engineering completed",
            event_type="feature_engineering",
            request_id=request_id,
            features_count=features_count,
            processing_time_ms=processing_time * 1000
        )
    
    def log_model_inference(self, request_id: str, model_name: str, inference_time: float):
        """Log model inference step"""
        self.logger.log_model_inference_latency(
            model_name=model_name,
            inference_time=inference_time,
            input_size=1,  # Single prediction
            request_id=request_id
        )
    
    def log_shap_explanation(self, request_id: str, explanation_time: float, feature_count: int):
        """Log SHAP explanation generation"""
        self.logger.info(
            "SHAP explanation generated",
            event_type="shap_explanation",
            request_id=request_id,
            explanation_time_ms=explanation_time * 1000,
            feature_count=feature_count
        )
    
    def log_prediction_complete(self, request_id: str, result: Dict[str, Any], total_time: float):
        """Log completion of prediction process"""
        self.logger.log_prediction_response(
            prediction_result=result,
            request_id=request_id,
            processing_time=total_time,
            stage="prediction_complete"
        )


class AuditLogger:
    """Specialized logger for audit and compliance"""
    
    def __init__(self, base_logger: StructuredLogger):
        self.logger = base_logger
    
    def log_application_submission(self, application_id: str, user_id: str, 
                                 applicant_data: Dict[str, Any]):
        """Log loan application submission"""
        self.logger.log_audit_event(
            event_type="application_submitted",
            action="submit_application",
            actor=user_id,
            resource=f"application_{application_id}",
            application_id=application_id,
            applicant_data=self.logger._sanitize_applicant_data(applicant_data)
        )
    
    def log_decision_change(self, application_id: str, old_decision: str, 
                          new_decision: str, changed_by: str, reason: str):
        """Log decision change for audit trail"""
        self.logger.log_audit_event(
            event_type="decision_changed",
            action="modify_decision",
            actor=changed_by,
            resource=f"application_{application_id}",
            application_id=application_id,
            old_decision=old_decision,
            new_decision=new_decision,
            change_reason=reason
        )
    
    def log_data_access(self, user_id: str, resource_type: str, resource_id: str, 
                       action: str = "read"):
        """Log data access for audit"""
        self.logger.log_audit_event(
            event_type="data_accessed",
            action=action,
            actor=user_id,
            resource=f"{resource_type}_{resource_id}",
            resource_type=resource_type,
            resource_id=resource_id
        )
    
    def log_configuration_change(self, changed_by: str, config_type: str, 
                               old_value: Any, new_value: Any):
        """Log configuration changes"""
        self.logger.log_audit_event(
            event_type="configuration_changed",
            action="modify_configuration",
            actor=changed_by,
            resource=f"config_{config_type}",
            config_type=config_type,
            old_value=old_value,
            new_value=new_value
        )


class PerformanceLogger:
    """Specialized logger for performance monitoring"""
    
    def __init__(self, base_logger: StructuredLogger):
        self.logger = base_logger
    
    def log_request_metrics(self, endpoint: str, method: str, status_code: int, 
                          response_time: float, request_size: int, response_size: int):
        """Log HTTP request metrics"""
        self.logger.log_performance_metrics({
            'metric_type': 'http_request',
            'endpoint': endpoint,
            'method': method,
            'status_code': status_code,
            'response_time_ms': response_time * 1000,
            'request_size_bytes': request_size,
            'response_size_bytes': response_size,
            'timestamp': datetime.now(timezone.utc).isoformat()
        })
    
    def log_system_metrics(self, cpu_usage: float, memory_usage: float, disk_usage: float):
        """Log system performance metrics"""
        self.logger.log_performance_metrics({
            'metric_type': 'system',
            'cpu_usage_percent': cpu_usage,
            'memory_usage_percent': memory_usage,
            'disk_usage_percent': disk_usage,
            'timestamp': datetime.now(timezone.utc).isoformat()
        })
    
    def log_model_metrics(self, model_name: str, accuracy: float, precision: float, 
                         recall: float, f1_score: float, auc_roc: float):
        """Log model performance metrics"""
        self.logger.log_performance_metrics({
            'metric_type': 'model_performance',
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'auc_roc': auc_roc,
            'timestamp': datetime.now(timezone.utc).isoformat()
        })


# Global logger instances
_loggers = {}

def get_logger(name: str, log_level: str = "INFO", log_file: Optional[str] = None) -> StructuredLogger:
    """Get or create a structured logger instance"""
    if name not in _loggers:
        _loggers[name] = StructuredLogger(name, log_level, log_file)
    return _loggers[name]

def get_prediction_logger() -> PredictionLogger:
    """Get prediction logger instance"""
    base_logger = get_logger("prediction")
    return PredictionLogger(base_logger)

def get_audit_logger() -> AuditLogger:
    """Get audit logger instance"""
    base_logger = get_logger("audit")
    return AuditLogger(base_logger)

def get_performance_logger() -> PerformanceLogger:
    """Get performance logger instance"""
    base_logger = get_logger("performance")
    return PerformanceLogger(base_logger)


# Decorators for automatic logging

def log_execution_time(logger: StructuredLogger, operation: str = None):
    """Decorator to log function execution time"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            op_name = operation or f"{func.__module__}.{func.__name__}"
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start_time
                
                logger.info(
                    f"Function executed: {op_name}",
                    event_type="function_execution",
                    function=op_name,
                    duration_ms=duration * 1000,
                    success=True
                )
                
                return result
                
            except Exception as e:
                duration = time.time() - start_time
                
                logger.error(
                    f"Function failed: {op_name}",
                    event_type="function_execution",
                    function=op_name,
                    duration_ms=duration * 1000,
                    success=False,
                    error=str(e),
                    error_type=type(e).__name__
                )
                
                raise
        
        return wrapper
    return decorator

def log_api_call(logger: StructuredLogger):
    """Decorator to log API calls"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start_time
                
                logger.info(
                    f"API call successful: {func.__name__}",
                    event_type="api_call",
                    endpoint=func.__name__,
                    duration_ms=duration * 1000,
                    success=True
                )
                
                return result
                
            except Exception as e:
                duration = time.time() - start_time
                
                logger.log_api_error(
                    error=e,
                    request_id=kwargs.get('request_id', 'unknown'),
                    status_code=500,
                    endpoint=func.__name__,
                    duration_ms=duration * 1000
                )
                
                raise
        
        return wrapper
    return decorator


# Context manager for request logging
@contextmanager
def request_logging(logger: StructuredLogger, request_id: str, method: str, path: str):
    """Context manager for request-scoped logging"""
    with logger.request_context(request_id, method, path):
        start_time = time.time()
        
        logger.info(
            "Request started",
            event_type="request_start",
            request_id=request_id,
            method=method,
            path=path
        )
        
        try:
            yield
        finally:
            duration = time.time() - start_time
            
            logger.info(
                "Request completed",
                event_type="request_end",
                request_id=request_id,
                method=method,
                path=path,
                duration_ms=duration * 1000
            )
