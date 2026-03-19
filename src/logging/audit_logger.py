"""
Audit Logging System for Loan Approval Predictor
Comprehensive audit trail for compliance and regulatory requirements
"""

import json
import hashlib
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List, Union
from pathlib import Path
import uuid
from dataclasses import dataclass, asdict
from enum import Enum

from .structured_logger import get_logger, StructuredLogger


class AuditEventType(Enum):
    """Audit event types"""
    APPLICATION_SUBMITTED = "application_submitted"
    APPLICATION_UPDATED = "application_updated"
    DECISION_MADE = "decision_made"
    DECISION_CHANGED = "decision_changed"
    DATA_ACCESSED = "data_accessed"
    DATA_MODIFIED = "data_modified"
    DATA_EXPORTED = "data_exported"
    USER_LOGIN = "user_login"
    USER_LOGOUT = "user_logout"
    CONFIGURATION_CHANGED = "configuration_changed"
    MODEL_DEPLOYED = "model_deployed"
    MODEL_RETRAINED = "model_retrained"
    SECURITY_EVENT = "security_event"
    SYSTEM_BACKUP = "system_backup"
    SYSTEM_RESTORE = "system_restore"


class DecisionType(Enum):
    """Decision types"""
    APPROVED = "approved"
    REJECTED = "rejected"
    MANUALLY_REVIEWED = "manually_reviewed"
    PENDING = "pending"
    CANCELLED = "cancelled"


class RiskLevel(Enum):
    """Risk levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


@dataclass
class AuditEvent:
    """Audit event data structure"""
    event_id: str
    timestamp: str
    event_type: str
    action: str
    actor: str
    actor_type: str  # user, system, api
    resource_type: str
    resource_id: str
    details: Dict[str, Any]
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    session_id: Optional[str] = None
    correlation_id: Optional[str] = None
    old_values: Optional[Dict[str, Any]] = None
    new_values: Optional[Dict[str, Any]] = None
    outcome: Optional[str] = None
    risk_level: Optional[str] = None
    compliance_tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)
    
    def get_hash(self) -> str:
        """Get hash of audit event for integrity verification"""
        event_str = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(event_str.encode()).hexdigest()


@dataclass
class LoanDecisionAudit:
    """Specific audit structure for loan decisions"""
    application_id: str
    decision: str
    decision_type: str
    confidence_score: float
    risk_score: float
    risk_level: str
    model_name: str
    model_version: str
    rule_engine_version: str
    feature_values: Dict[str, Any]
    shap_explanations: Optional[Dict[str, Any]] = None
    business_rules_applied: Optional[List[str]] = None
    manual_review_reason: Optional[str] = None
    reviewer_id: Optional[str] = None
    approval_conditions: Optional[List[str]] = None
    denial_reasons: Optional[List[str]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)


class AuditLogger:
    """Comprehensive audit logging system"""
    
    def __init__(self, log_file: Optional[str] = None):
        self.logger = get_logger("audit", log_file=log_file)
        self.compliance_mode = os.getenv('COMPLIANCE_MODE', 'false').lower() == 'true'
        
        # Initialize audit sequence
        self._sequence = 0
        
        # Compliance requirements
        self.required_fields = [
            'event_id', 'timestamp', 'event_type', 'action', 
            'actor', 'resource_type', 'resource_id', 'details'
        ]
    
    def _generate_event_id(self) -> str:
        """Generate unique event ID"""
        self._sequence += 1
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')
        return f"AUD_{timestamp}_{self._sequence:06d}"
    
    def _validate_audit_event(self, event: AuditEvent) -> bool:
        """Validate audit event meets compliance requirements"""
        event_dict = event.to_dict()
        
        # Check required fields
        for field in self.required_fields:
            if field not in event_dict or event_dict[field] is None:
                self.logger.error(
                    "Audit event validation failed",
                    event_id=event.event_id,
                    missing_field=field
                )
                return False
        
        # Check timestamp format
        try:
            datetime.fromisoformat(event.timestamp.replace('Z', '+00:00'))
        except ValueError:
            self.logger.error(
                "Invalid timestamp format in audit event",
                event_id=event.event_id,
                timestamp=event.timestamp
            )
            return False
        
        return True
    
    def _write_audit_event(self, event: AuditEvent):
        """Write audit event to log with integrity checks"""
        if not self._validate_audit_event(event):
            raise ValueError("Invalid audit event")
        
        # Add integrity hash
        event_hash = event.get_hash()
        
        # Log the audit event
        self.logger.info(
            f"Audit event: {event.action}",
            event_type="audit",
            audit_event=event.to_dict(),
            audit_hash=event_hash,
            compliance_mode=self.compliance_mode
        )
        
        # In compliance mode, also write to immutable storage
        if self.compliance_mode:
            self._write_to_compliance_storage(event)
    
    def _write_to_compliance_storage(self, event: AuditEvent):
        """Write audit event to compliance storage (WORM)"""
        # This would integrate with immutable storage systems
        # For now, we'll write to a separate compliance log
        compliance_log = Path("logs/compliance_audit.log")
        compliance_log.parent.mkdir(exist_ok=True)
        
        with open(compliance_log, 'a') as f:
            audit_entry = {
                'event': event.to_dict(),
                'hash': event.get_hash(),
                'written_at': datetime.now(timezone.utc).isoformat()
            }
            f.write(json.dumps(audit_entry, default=str) + '\n')
    
    def log_application_submission(self, 
                                 application_id: str,
                                 applicant_data: Dict[str, Any],
                                 user_id: str,
                                 user_type: str = "user",
                                 ip_address: Optional[str] = None,
                                 user_agent: Optional[str] = None,
                                 session_id: Optional[str] = None) -> str:
        """Log loan application submission"""
        
        event = AuditEvent(
            event_id=self._generate_event_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=AuditEventType.APPLICATION_SUBMITTED.value,
            action="submit_application",
            actor=user_id,
            actor_type=user_type,
            resource_type="application",
            resource_id=application_id,
            details={
                "application_data": self._sanitize_applicant_data(applicant_data),
                "submission_channel": "web_portal"
            },
            ip_address=ip_address,
            user_agent=user_agent,
            session_id=session_id,
            compliance_tags=["loan_application", "data_submission"]
        )
        
        self._write_audit_event(event)
        return event.event_id
    
    def log_loan_decision(self,
                         decision_audit: LoanDecisionAudit,
                         user_id: str,
                         user_type: str = "system",
                         ip_address: Optional[str] = None,
                         manual_review: bool = False) -> str:
        """Log loan decision with full audit trail"""
        
        event = AuditEvent(
            event_id=self._generate_event_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=AuditEventType.DECISION_MADE.value,
            action="make_loan_decision",
            actor=user_id,
            actor_type=user_type,
            resource_type="application",
            resource_id=decision_audit.application_id,
            details=decision_audit.to_dict(),
            ip_address=ip_address,
            outcome=decision_audit.decision,
            risk_level=decision_audit.risk_level,
            compliance_tags=["loan_decision", "risk_assessment"]
        )
        
        if manual_review:
            event.compliance_tags.append("manual_review")
        
        self._write_audit_event(event)
        return event.event_id
    
    def log_decision_change(self,
                           application_id: str,
                           old_decision: str,
                           new_decision: str,
                           changed_by: str,
                           change_reason: str,
                           ip_address: Optional[str] = None) -> str:
        """Log decision change for audit trail"""
        
        event = AuditEvent(
            event_id=self._generate_event_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=AuditEventType.DECISION_CHANGED.value,
            action="change_decision",
            actor=changed_by,
            actor_type="user",
            resource_type="application",
            resource_id=application_id,
            details={
                "change_reason": change_reason,
                "previous_decision": old_decision,
                "new_decision": new_decision
            },
            old_values={"decision": old_decision},
            new_values={"decision": new_decision},
            ip_address=ip_address,
            compliance_tags=["decision_change", "data_modification"]
        )
        
        self._write_audit_event(event)
        return event.event_id
    
    def log_data_access(self,
                       user_id: str,
                       resource_type: str,
                       resource_id: str,
                       action: str = "read",
                       access_purpose: str = "business",
                       ip_address: Optional[str] = None,
                       user_agent: Optional[str] = None) -> str:
        """Log data access for audit compliance"""
        
        event = AuditEvent(
            event_id=self._generate_event_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=AuditEventType.DATA_ACCESSED.value,
            action=action,
            actor=user_id,
            actor_type="user",
            resource_type=resource_type,
            resource_id=resource_id,
            details={
                "access_purpose": access_purpose,
                "access_method": "api"
            },
            ip_address=ip_address,
            user_agent=user_agent,
            compliance_tags=["data_access", "privacy"]
        )
        
        self._write_audit_event(event)
        return event.event_id
    
    def log_data_export(self,
                       user_id: str,
                       export_type: str,
                       record_count: int,
                       file_format: str,
                       export_purpose: str,
                       ip_address: Optional[str] = None) -> str:
        """Log data export for compliance"""
        
        event = AuditEvent(
            event_id=self._generate_event_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=AuditEventType.DATA_EXPORTED.value,
            action="export_data",
            actor=user_id,
            actor_type="user",
            resource_type="data_export",
            resource_id=f"export_{uuid.uuid4().hex[:8]}",
            details={
                "export_type": export_type,
                "record_count": record_count,
                "file_format": file_format,
                "export_purpose": export_purpose
            },
            ip_address=ip_address,
            compliance_tags=["data_export", "privacy", "gdpr"]
        )
        
        self._write_audit_event(event)
        return event.event_id
    
    def log_configuration_change(self,
                                changed_by: str,
                                config_type: str,
                                old_value: Any,
                                new_value: Any,
                                change_reason: str,
                                ip_address: Optional[str] = None) -> str:
        """Log configuration changes"""
        
        event = AuditEvent(
            event_id=self._generate_event_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=AuditEventType.CONFIGURATION_CHANGED.value,
            action="modify_configuration",
            actor=changed_by,
            actor_type="user",
            resource_type="configuration",
            resource_id=config_type,
            details={
                "config_type": config_type,
                "change_reason": change_reason
            },
            old_values={"value": old_value},
            new_values={"value": new_value},
            ip_address=ip_address,
            compliance_tags=["configuration_change", "system_administration"]
        )
        
        self._write_audit_event(event)
        return event.event_id
    
    def log_security_event(self,
                          event_type: str,
                          severity: str,
                          details: Dict[str, Any],
                          actor: str = "system",
                          ip_address: Optional[str] = None) -> str:
        """Log security-related events"""
        
        event = AuditEvent(
            event_id=self._generate_event_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=AuditEventType.SECURITY_EVENT.value,
            action=f"security_{event_type}",
            actor=actor,
            actor_type="system",
            resource_type="security",
            resource_id=f"security_{uuid.uuid4().hex[:8]}",
            details=details,
            ip_address=ip_address,
            risk_level=severity,
            compliance_tags=["security", "incident_response"]
        )
        
        self._write_audit_event(event)
        return event.event_id
    
    def log_model_deployment(self,
                           model_name: str,
                           model_version: str,
                           deployed_by: str,
                           deployment_type: str = "production",
                           performance_metrics: Optional[Dict[str, Any]] = None) -> str:
        """Log model deployment for audit trail"""
        
        event = AuditEvent(
            event_id=self._generate_event_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=AuditEventType.MODEL_DEPLOYED.value,
            action="deploy_model",
            actor=deployed_by,
            actor_type="user",
            resource_type="model",
            resource_id=f"{model_name}_v{model_version}",
            details={
                "model_name": model_name,
                "model_version": model_version,
                "deployment_type": deployment_type,
                "performance_metrics": performance_metrics or {}
            },
            compliance_tags=["model_deployment", "ml_ops"]
        )
        
        self._write_audit_event(event)
        return event.event_id
    
    def _sanitize_applicant_data(self, applicant_data: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize applicant data for audit logging"""
        sensitive_fields = [
            'email', 'phone', 'full_name', 'ssn', 'account_number',
            'bank_account', 'credit_card', 'passport', 'driver_license'
        ]
        
        sanitized = applicant_data.copy()
        
        for field in sensitive_fields:
            if field in sanitized:
                # Hash sensitive fields for audit purposes
                field_value = str(sanitized[field])
                hashed_value = hashlib.sha256(field_value.encode()).hexdigest()[:16]
                sanitized[field] = f"HASHED_{hashed_value}"
        
        return sanitized
    
    def query_audit_trail(self,
                         resource_id: Optional[str] = None,
                         actor: Optional[str] = None,
                         event_type: Optional[str] = None,
                         start_time: Optional[datetime] = None,
                         end_time: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Query audit trail with filters"""
        
        # This would integrate with a proper audit database
        # For now, we'll search the audit log file
        audit_logs = []
        
        audit_file = Path("logs/audit.log")
        if not audit_file.exists():
            return audit_logs
        
        with open(audit_file, 'r') as f:
            for line in f:
                try:
                    log_entry = json.loads(line.strip())
                    
                    # Check if this is an audit event
                    if log_entry.get('event_type') != 'audit':
                        continue
                    
                    audit_event = log_entry.get('audit_event', {})
                    
                    # Apply filters
                    if resource_id and audit_event.get('resource_id') != resource_id:
                        continue
                    if actor and audit_event.get('actor') != actor:
                        continue
                    if event_type and audit_event.get('event_type') != event_type:
                        continue
                    
                    # Time filtering
                    event_time = datetime.fromisoformat(audit_event['timestamp'])
                    if start_time and event_time < start_time:
                        continue
                    if end_time and event_time > end_time:
                        continue
                    
                    audit_logs.append(audit_event)
                    
                except json.JSONDecodeError:
                    continue
        
        return audit_logs
    
    def get_compliance_report(self, 
                             start_date: datetime,
                             end_date: datetime) -> Dict[str, Any]:
        """Generate compliance report for audit purposes"""
        
        audit_logs = self.query_audit_trail(
            start_time=start_date,
            end_time=end_date
        )
        
        # Aggregate by event type
        event_counts = {}
        risk_events = []
        decision_events = []
        
        for log in audit_logs:
            event_type = log.get('event_type', 'unknown')
            event_counts[event_type] = event_counts.get(event_type, 0) + 1
            
            if log.get('risk_level') in ['high', 'very_high']:
                risk_events.append(log)
            
            if log.get('event_type') in ['decision_made', 'decision_changed']:
                decision_events.append(log)
        
        return {
            'report_period': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat()
            },
            'total_audit_events': len(audit_logs),
            'event_type_breakdown': event_counts,
            'high_risk_events': len(risk_events),
            'decision_events': len(decision_events),
            'compliance_status': 'compliant' if len(risk_events) == 0 else 'attention_required',
            'generated_at': datetime.now(timezone.utc).isoformat()
        }


# Global audit logger instance
_audit_logger = None

def get_audit_logger() -> AuditLogger:
    """Get the global audit logger instance"""
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger

def init_audit_logging(log_file: Optional[str] = None) -> AuditLogger:
    """Initialize audit logging"""
    global _audit_logger
    _audit_logger = AuditLogger(log_file)
    return _audit_logger


# Decorator for automatic audit logging
def audit_action(event_type: str, resource_type: str):
    """Decorator to automatically audit function calls"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            audit_logger = get_audit_logger()
            
            # Extract user ID from kwargs or context
            user_id = kwargs.get('user_id', 'system')
            resource_id = kwargs.get('resource_id', kwargs.get('application_id', 'unknown'))
            
            # Log the action
            event_id = audit_logger.log_data_access(
                user_id=user_id,
                resource_type=resource_type,
                resource_id=resource_id,
                action=func.__name__
            )
            
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                # Log error in audit trail
                audit_logger.log_security_event(
                    event_type="function_error",
                    severity="medium",
                    details={
                        "function": func.__name__,
                        "error": str(e),
                        "audit_event_id": event_id
                    }
                )
                raise
        
        return wrapper
    return decorator


# Import os for environment variables
import os
