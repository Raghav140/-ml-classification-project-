"""
Logging Package for Loan Approval Predictor
Structured logging, audit trails, and performance monitoring
"""

from .structured_logger import (
    StructuredLogger,
    PredictionLogger,
    AuditLogger,
    PerformanceLogger,
    get_logger,
    get_prediction_logger,
    get_audit_logger,
    get_performance_logger,
    request_logging,
    log_execution_time,
    log_api_call
)

from .audit_logger import (
    AuditLogger as FullAuditLogger,
    AuditEventType,
    DecisionType,
    RiskLevel,
    AuditEvent,
    LoanDecisionAudit,
    get_audit_logger as get_full_audit_logger,
    init_audit_logging,
    audit_action
)

from .log_config import (
    LoggingConfig,
    LogAnalyzer,
    init_logging,
    get_logging_config,
    get_configured_logger
)

__all__ = [
    # Core structured logging
    'StructuredLogger',
    'PredictionLogger', 
    'AuditLogger',
    'PerformanceLogger',
    'get_logger',
    'get_prediction_logger',
    'get_audit_logger',
    'get_performance_logger',
    
    # Utilities and decorators
    'request_logging',
    'log_execution_time',
    'log_api_call',
    
    # Full audit logging
    'FullAuditLogger',
    'AuditEventType',
    'DecisionType',
    'RiskLevel',
    'AuditEvent',
    'LoanDecisionAudit',
    'get_full_audit_logger',
    'init_audit_logging',
    'audit_action',
    
    # Configuration
    'LoggingConfig',
    'LogAnalyzer',
    'init_logging',
    'get_logging_config',
    'get_configured_logger'
]
