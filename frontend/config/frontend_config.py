"""
⚙️ Frontend Configuration
Centralized configuration for the Streamlit frontend
"""

import os
from typing import Dict, Any, List
import json

class FrontendConfig:
    """Frontend configuration class"""
    
    # Application settings
    APP_NAME = "Loan Approval Predictor"
    APP_VERSION = "2.0.0"
    APP_DESCRIPTION = "Enterprise-Grade ML-Powered Loan Decision System"
    
    # Page configuration
    PAGE_CONFIG = {
        "page_title": APP_NAME,
        "page_icon": "🏦",
        "layout": "wide",
        "initial_sidebar_state": "expanded"
    }
    
    # Theme colors
    COLORS = {
        "primary": "#667eea",
        "secondary": "#764ba2", 
        "success": "#10b981",
        "warning": "#f59e0b",
        "error": "#ef4444",
        "info": "#4facfe",
        "dark": "#1f2937",
        "light": "#f9fafb"
    }
    
    # Gradient colors
    GRADIENTS = {
        "primary": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
        "success": "linear-gradient(135deg, #10b981 0%, #059669 100%)",
        "warning": "linear-gradient(135deg, #f59e0b 0%, #d97706 100%)",
        "error": "linear-gradient(135deg, #ef4444 0%, #dc2626 100%)",
        "info": "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)"
    }
    
    # Chart settings
    CHART_CONFIG = {
        "template": "plotly_white",
        "color_scheme": [
            "#667eea", "#764ba2", "#f093fb", "#f5576c", 
            "#4facfe", "#00f2fe", "#43e97b", "#38f9d7"
        ],
        "default_height": 400,
        "showlegend": True
    }
    
    # Model settings
    MODEL_CONFIG = {
        "confidence_threshold": 0.65,
        "risk_threshold": 0.5,
        "max_loan_amount": 10000000,
        "min_loan_amount": 1000,
        "max_dti_ratio": 0.43,
        "min_credit_score": 300,
        "max_credit_score": 850
    }
    
    # Validation rules
    VALIDATION_RULES = {
        "email_pattern": r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
        "phone_pattern": r"^\(?([0-9]{3})\)?[-. ]?([0-9]{3})[-. ]?([0-9]{4})$",
        "ssn_pattern": r"^\d{3}-\d{2}-\d{4}$",
        "zip_pattern": r"^\d{5}(-\d{4})?$",
        "min_age": 18,
        "max_age": 100,
        "min_income": 0,
        "max_income": 1000000,
        "min_loan_term": 12,
        "max_loan_term": 360
    }
    
    # Business rules
    BUSINESS_RULES = {
        "auto_approval_credit_score": 750,
        "auto_rejection_credit_score": 500,
        "auto_approval_dti": 0.3,
        "auto_rejection_dti": 0.6,
        "min_income_for_loan": 2000,
        "max_loan_to_income": 5.0,
        "required_documents": [
            "Government ID",
            "Proof of Income",
            "Bank Statements",
            "Credit Report"
        ]
    }
    
    # API endpoints
    API_ENDPOINTS = {
        "base_url": "http://localhost:8000",
        "predict": "/predict",
        "business_rules": "/business-rules",
        "model_info": "/model/info",
        "health": "/health",
        "analytics": "/analytics"
    }
    
    # Cache settings
    CACHE_CONFIG = {
        "ttl": 3600,  # 1 hour
        "max_entries": 1000,
        "enable_model_cache": True,
        "enable_data_cache": True
    }
    
    # Security settings
    SECURITY_CONFIG = {
        "enable_auth": False,
        "session_timeout": 3600,
        "max_login_attempts": 3,
        "password_min_length": 8,
        "enable_rate_limiting": True,
        "max_requests_per_minute": 100
    }
    
    # Notification settings
    NOTIFICATION_CONFIG = {
        "enable_email": False,
        "enable_sms": False,
        "enable_push": True,
        "email_provider": "smtp",
        "sms_provider": "twilio",
        "notification_types": [
            "application_submitted",
            "application_approved",
            "application_rejected",
            "system_alert"
        ]
    }
    
    # Monitoring settings
    MONITORING_CONFIG = {
        "enable_analytics": True,
        "enable_error_tracking": True,
        "enable_performance_monitoring": True,
        "log_level": "INFO",
        "metrics_retention_days": 30,
        "alert_thresholds": {
            "cpu_usage": 80,
            "memory_usage": 85,
            "response_time": 500,
            "error_rate": 0.05
        }
    }
    
    # UI settings
    UI_CONFIG = {
        "items_per_page": 10,
        "max_file_size": 10,  # MB
        "supported_file_types": [".pdf", ".doc", ".docx", ".jpg", ".png"],
        "enable_dark_mode": False,
        "enable_animations": True,
        "auto_refresh_interval": 30,  # seconds
        "chart_animation_duration": 1000  # milliseconds
    }
    
    # Feature flags
    FEATURE_FLAGS = {
        "enable_advanced_analytics": True,
        "enable_real_time_monitoring": True,
        "enable_ml_explainability": True,
        "enable_business_rules": True,
        "enable_multi_language": False,
        "enable_mobile_view": True,
        "enable_export": True,
        "enable_print": True
    }
    
    # Error messages
    ERROR_MESSAGES = {
        "invalid_email": "Please enter a valid email address",
        "invalid_phone": "Please enter a valid phone number",
        "invalid_ssn": "Please enter a valid SSN (XXX-XX-XXXX)",
        "invalid_zip": "Please enter a valid ZIP code",
        "underage": "You must be at least 18 years old",
        "insufficient_income": "Income is insufficient for requested loan amount",
        "high_dti": "Debt-to-income ratio is too high",
        "low_credit_score": "Credit score is below minimum requirement",
        "missing_documents": "Please upload all required documents",
        "system_error": "System error occurred. Please try again later",
        "network_error": "Network error. Please check your connection",
        "timeout_error": "Request timed out. Please try again"
    }
    
    # Success messages
    SUCCESS_MESSAGES = {
        "application_submitted": "Application submitted successfully!",
        "document_uploaded": "Document uploaded successfully!",
        "profile_updated": "Profile updated successfully!",
        "settings_saved": "Settings saved successfully!",
        "password_changed": "Password changed successfully!"
    }
    
    # Help text
    HELP_TEXT = {
        "credit_score": "Credit score ranges from 300 (very poor) to 850 (excellent)",
        "dti_ratio": "Debt-to-income ratio should be below 43% for better approval chances",
        "loan_amount": "Loan amount depends on your income, credit score, and other factors",
        "loan_term": "Longer terms mean lower monthly payments but more total interest",
        "interest_rate": "Interest rates vary based on creditworthiness and market conditions",
        "collateral": "Collateral can help you get better loan terms and higher amounts"
    }
    
    # Default values
    DEFAULT_VALUES = {
        "loan_amount": 50000,
        "loan_term": 360,
        "interest_rate": 8.0,
        "credit_score": 650,
        "monthly_income": 5000,
        "monthly_expenses": 2000,
        "down_payment": 0.2
    }
    
    # Export settings
    EXPORT_CONFIG = {
        "formats": ["csv", "excel", "pdf"],
        "include_charts": True,
        "include_raw_data": True,
        "max_export_records": 10000
    }
    
    @classmethod
    def get_color(cls, color_name: str) -> str:
        """Get color by name"""
        return cls.COLORS.get(color_name, "#667eea")
    
    @classmethod
    def get_gradient(cls, gradient_name: str) -> str:
        """Get gradient by name"""
        return cls.GRADIENTS.get(gradient_name, cls.GRADIENTS["primary"])
    
    @classmethod
    def get_error_message(cls, error_key: str) -> str:
        """Get error message by key"""
        return cls.ERROR_MESSAGES.get(error_key, "An error occurred")
    
    @classmethod
    def get_success_message(cls, success_key: str) -> str:
        """Get success message by key"""
        return cls.SUCCESS_MESSAGES.get(success_key, "Operation successful")
    
    @classmethod
    def get_help_text(cls, help_key: str) -> str:
        """Get help text by key"""
        return cls.HELP_TEXT.get(help_key, "")
    
    @classmethod
    def is_feature_enabled(cls, feature_name: str) -> bool:
        """Check if feature is enabled"""
        return cls.FEATURE_FLAGS.get(feature_name, False)
    
    @classmethod
    def get_api_url(cls, endpoint: str) -> str:
        """Get full API URL for endpoint"""
        base_url = cls.API_ENDPOINTS["base_url"]
        endpoint_url = cls.API_ENDPOINTS.get(endpoint, "")
        return f"{base_url}{endpoint_url}"
    
    @classmethod
    def validate_field(cls, field_name: str, value: Any) -> tuple[bool, str]:
        """Validate a field against rules"""
        if field_name == "email":
            import re
            pattern = cls.VALIDATION_RULES["email_pattern"]
            if not re.match(pattern, value):
                return False, cls.get_error_message("invalid_email")
        
        elif field_name == "phone":
            import re
            pattern = cls.VALIDATION_RULES["phone_pattern"]
            if not re.match(pattern, value):
                return False, cls.get_error_message("invalid_phone")
        
        elif field_name == "age":
            min_age = cls.VALIDATION_RULES["min_age"]
            if value < min_age:
                return False, cls.get_error_message("underage")
        
        return True, ""
    
    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "app_name": cls.APP_NAME,
            "app_version": cls.APP_VERSION,
            "colors": cls.COLORS,
            "model_config": cls.MODEL_CONFIG,
            "business_rules": cls.BUSINESS_RULES,
            "feature_flags": cls.FEATURE_FLAGS
        }
    
    @classmethod
    def save_config(cls, file_path: str):
        """Save configuration to file"""
        config_dict = cls.to_dict()
        with open(file_path, 'w') as f:
            json.dump(config_dict, f, indent=2, default=str)
    
    @classmethod
    def load_config(cls, file_path: str):
        """Load configuration from file"""
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                config_dict = json.load(f)
                # Update class attributes from loaded config
                for key, value in config_dict.items():
                    if hasattr(cls, key.upper()):
                        setattr(cls, key.upper(), value)

# Environment-specific configurations
class DevelopmentConfig(FrontendConfig):
    """Development environment configuration"""
    
    DEBUG = True
    LOG_LEVEL = "DEBUG"
    API_ENDPOINTS = {
        **FrontendConfig.API_ENDPOINTS,
        "base_url": "http://localhost:8000"
    }
    
class ProductionConfig(FrontendConfig):
    """Production environment configuration"""
    
    DEBUG = False
    LOG_LEVEL = "INFO"
    SECURITY_CONFIG = {
        **FrontendConfig.SECURITY_CONFIG,
        "enable_auth": True,
        "enable_rate_limiting": True
    }
    
class TestingConfig(FrontendConfig):
    """Testing environment configuration"""
    
    DEBUG = True
    LOG_LEVEL = "DEBUG"
    CACHE_CONFIG = {
        **FrontendConfig.CACHE_CONFIG,
        "enable_model_cache": False,
        "enable_data_cache": False
    }

# Configuration factory
def get_config(env: str = "development") -> FrontendConfig:
    """Get configuration based on environment"""
    configs = {
        "development": DevelopmentConfig,
        "production": ProductionConfig,
        "testing": TestingConfig
    }
    
    return configs.get(env, DevelopmentConfig)()

# Current configuration
config = get_config(os.getenv("ENVIRONMENT", "development"))
