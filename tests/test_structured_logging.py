"""
Comprehensive test suite for the structured logging system
Tests all logging components, audit trails, and performance monitoring
"""

import json
import time
import tempfile
import os
import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Import logging components
try:
    from src.logging.structured_logger import (
        StructuredLogger, 
        PredictionLogger, 
        PerformanceLogger,
        get_logger,
        get_prediction_logger,
        get_performance_logger,
        log_execution_time,
        log_api_call
    )
    from src.logging.audit_logger import (
        AuditLogger, 
        AuditEventType, 
        DecisionType, 
        RiskLevel,
        LoanDecisionAudit,
        get_audit_logger
    )
    from src.logging.log_config import (
        LoggingConfig, 
        LogAnalyzer,
        init_logging,
        get_logging_config
    )
    LOGGING_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ Logging components not available: {e}")
    LOGGING_AVAILABLE = False


class StructuredLoggingTester:
    """Comprehensive tester for structured logging system"""
    
    def __init__(self):
        self.test_results = []
        self.temp_dir = tempfile.mkdtemp()
        
        # Test data
        self.test_applicant_data = {
            'ApplicationID': 'APP123456',
            'ApplicantIncome': 5000,
            'CoapplicantIncome': 2000,
            'LoanAmount': 150,
            'Loan_Amount_Term': 360,
            'Credit_History': 1,
            'Gender': 'Male',
            'Married': 'Yes',
            'Education': 'Graduate',
            'Self_Employed': 'No',
            'Property_Area': 'Urban',
            'Dependents': '1'
        }
        
        self.test_prediction_result = {
            'prediction': 'Y',
            'prediction_encoded': 1,
            'approved': True,
            'probability': {'Y': 0.85, 'N': 0.15},
            'confidence': 0.85,
            'model_name': 'RandomForestClassifier',
            'model_f1_score': 0.92
        }
        
        self.test_decision_audit = LoanDecisionAudit(
            application_id='APP123456',
            decision='Y',
            decision_type=DecisionType.APPROVED.value,
            confidence_score=0.85,
            risk_score=25.0,
            risk_level=RiskLevel.LOW.value,
            model_name='RandomForestClassifier',
            model_version='2.0.0',
            rule_engine_version='1.0.0',
            feature_values=self.test_applicant_data
        )
    
    def log_test(self, test_name: str, passed: bool, message: str = "", data: Any = None):
        """Log test result"""
        result = {
            'test_name': test_name,
            'passed': passed,
            'message': message,
            'timestamp': time.time(),
            'data': data
        }
        self.test_results.append(result)
        
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} {test_name}: {message}")
        
        if not passed and data:
            print(f"   Data: {data}")
    
    def test_structured_logger_creation(self) -> bool:
        """Test structured logger creation and basic functionality"""
        if not LOGGING_AVAILABLE:
            self.log_test("Structured Logger Creation", False, "Logging not available")
            return False
        
        try:
            # Create logger with temporary file
            log_file = os.path.join(self.temp_dir, "test.log")
            logger = StructuredLogger("test_logger", "INFO", log_file)
            
            # Test basic logging
            logger.info("Test message", test_key="test_value")
            
            # Check if log file was created
            if not os.path.exists(log_file):
                self.log_test("Structured Logger Creation", False, "Log file not created")
                return False
            
            # Check log content
            with open(log_file, 'r') as f:
                log_content = f.read()
                if "Test message" not in log_content:
                    self.log_test("Structured Logger Creation", False, "Log content incorrect")
                    return False
                
                # Try to parse as JSON
                try:
                    log_entry = json.loads(log_content.strip())
                    if log_entry.get('message') != "Test message":
                        self.log_test("Structured Logger Creation", False, "JSON log format incorrect")
                        return False
                except json.JSONDecodeError:
                    self.log_test("Structured Logger Creation", False, "Log not in JSON format")
                    return False
            
            self.log_test("Structured Logger Creation", True, "Logger created and logged successfully")
            return True
            
        except Exception as e:
            self.log_test("Structured Logger Creation", False, f"Error: {str(e)}")
            return False
    
    def test_context_management(self) -> bool:
        """Test logging context management"""
        if not LOGGING_AVAILABLE:
            self.log_test("Context Management", False, "Logging not available")
            return False
        
        try:
            logger = StructuredLogger("test_context")
            
            # Test correlation ID
            test_correlation_id = "test-correlation-123"
            logger.set_correlation_id(test_correlation_id)
            
            context = logger._get_context()
            if context.get('correlation_id') != test_correlation_id:
                self.log_test("Context Management", False, "Correlation ID not set correctly")
                return False
            
            # Test user context
            logger.set_user_context("user123", "session456")
            context = logger._get_context()
            if context.get('user_id') != "user123":
                self.log_test("Context Management", False, "User context not set correctly")
                return False
            
            # Test request context
            logger.set_request_context("req789", "POST", "/predict", "192.168.1.1")
            context = logger._get_context()
            if context.get('request_id') != "req789":
                self.log_test("Context Management", False, "Request context not set correctly")
                return False
            
            # Test context reset
            logger.reset_context()
            context = logger._get_context()
            if 'correlation_id' not in context:
                self.log_test("Context Management", False, "Context reset failed")
                return False
            
            self.log_test("Context Management", True, "All context operations successful")
            return True
            
        except Exception as e:
            self.log_test("Context Management", False, f"Error: {str(e)}")
            return False
    
    def test_prediction_logger(self) -> bool:
        """Test prediction logger functionality"""
        if not LOGGING_AVAILABLE:
            self.log_test("Prediction Logger", False, "Logging not available")
            return False
        
        try:
            prediction_logger = PredictionLogger(get_logger("test_prediction"))
            
            # Test prediction request logging
            request_id = "test-req-123"
            prediction_logger.log_prediction_request(
                applicant_data=self.test_applicant_data,
                request_id=request_id
            )
            
            # Test feature engineering logging
            prediction_logger.log_feature_engineering(
                request_id=request_id,
                features_count=10,
                processing_time=0.05
            )
            
            # Test model inference logging
            prediction_logger.log_model_inference(
                request_id=request_id,
                model_name="RandomForest",
                inference_time=0.02
            )
            
            # Test SHAP explanation logging
            prediction_logger.log_shap_explanation(
                request_id=request_id,
                explanation_time=0.1,
                feature_count=10
            )
            
            # Test prediction completion
            prediction_logger.log_prediction_complete(
                request_id=request_id,
                result=self.test_prediction_result,
                total_time=0.2
            )
            
            self.log_test("Prediction Logger", True, "All prediction logging operations successful")
            return True
            
        except Exception as e:
            self.log_test("Prediction Logger", False, f"Error: {str(e)}")
            return False
    
    def test_audit_logger(self) -> bool:
        """Test audit logger functionality"""
        if not LOGGING_AVAILABLE:
            self.log_test("Audit Logger", False, "Logging not available")
            return False
        
        try:
            audit_logger = AuditLogger(os.path.join(self.temp_dir, "test_audit.log"))
            
            # Test application submission logging
            event_id = audit_logger.log_application_submission(
                application_id="APP123456",
                applicant_data=self.test_applicant_data,
                user_id="user123",
                ip_address="192.168.1.1"
            )
            
            if not event_id:
                self.log_test("Audit Logger", False, "Application submission logging failed")
                return False
            
            # Test loan decision logging
            decision_event_id = audit_logger.log_loan_decision(
                decision_audit=self.test_decision_audit,
                user_id="system",
                user_type="system"
            )
            
            if not decision_event_id:
                self.log_test("Audit Logger", False, "Loan decision logging failed")
                return False
            
            # Test decision change logging
            change_event_id = audit_logger.log_decision_change(
                application_id="APP123456",
                old_decision="Y",
                new_decision="N",
                changed_by="admin",
                change_reason="Updated information"
            )
            
            if not change_event_id:
                self.log_test("Audit Logger", False, "Decision change logging failed")
                return False
            
            # Test data access logging
            access_event_id = audit_logger.log_data_access(
                user_id="user123",
                resource_type="application",
                resource_id="APP123456",
                access_purpose="review"
            )
            
            if not access_event_id:
                self.log_test("Audit Logger", False, "Data access logging failed")
                return False
            
            # Test security event logging
            security_event_id = audit_logger.log_security_event(
                event_type="failed_login",
                severity="medium",
                details={"attempts": 3, "user": "user123"},
                ip_address="192.168.1.1"
            )
            
            if not security_event_id:
                self.log_test("Audit Logger", False, "Security event logging failed")
                return False
            
            self.log_test("Audit Logger", True, "All audit logging operations successful")
            return True
            
        except Exception as e:
            self.log_test("Audit Logger", False, f"Error: {str(e)}")
            return False
    
    def test_performance_logger(self) -> bool:
        """Test performance logger functionality"""
        if not LOGGING_AVAILABLE:
            self.log_test("Performance Logger", False, "Logging not available")
            return False
        
        try:
            perf_logger = PerformanceLogger(get_logger("test_performance"))
            
            # Test request metrics logging
            perf_logger.log_request_metrics(
                endpoint="/predict",
                method="POST",
                status_code=200,
                response_time=0.15,
                request_size=1024,
                response_size=512
            )
            
            # Test system metrics logging
            perf_logger.log_system_metrics(
                cpu_usage=45.5,
                memory_usage=67.2,
                disk_usage=23.8
            )
            
            # Test model metrics logging
            perf_logger.log_model_metrics(
                model_name="RandomForest",
                accuracy=0.92,
                precision=0.89,
                recall=0.94,
                f1_score=0.91,
                auc_roc=0.95
            )
            
            self.log_test("Performance Logger", True, "All performance logging operations successful")
            return True
            
        except Exception as e:
            self.log_test("Performance Logger", False, f"Error: {str(e)}")
            return False
    
    def test_logging_configuration(self) -> bool:
        """Test logging configuration system"""
        if not LOGGING_AVAILABLE:
            self.log_test("Logging Configuration", False, "Logging not available")
            return False
        
        try:
            # Test configuration initialization
            config = LoggingConfig()
            
            if not config:
                self.log_test("Logging Configuration", False, "Configuration initialization failed")
                return False
            
            # Test getting configured logger
            logger = config.get_logger("test_config")
            
            if not logger:
                self.log_test("Logging Configuration", False, "Failed to get configured logger")
                return False
            
            # Test logging with configured logger
            logger.info("Test configuration logging", config_test=True)
            
            self.log_test("Logging Configuration", True, "Configuration system working correctly")
            return True
            
        except Exception as e:
            self.log_test("Logging Configuration", False, f"Error: {str(e)}")
            return False
    
    def test_log_analyzer(self) -> bool:
        """Test log analyzer functionality"""
        if not LOGGING_AVAILABLE:
            self.log_test("Log Analyzer", False, "Logging not available")
            return False
        
        try:
            # Create a test log file
            test_log_file = os.path.join(self.temp_dir, "test_analyzer.log")
            
            # Write test log entries
            with open(test_log_file, 'w') as f:
                # Write some test log entries
                test_entries = [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "level": "INFO",
                        "event_type": "test_event",
                        "test_key": "test_value"
                    },
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "level": "ERROR",
                        "event_type": "error_event",
                        "error_type": "TestError"
                    }
                ]
                
                for entry in test_entries:
                    f.write(json.dumps(entry) + '\n')
            
            # Create analyzer
            analyzer = LogAnalyzer(test_log_file)
            
            # Test query logs
            all_logs = analyzer.query_logs()
            if len(all_logs) != 2:
                self.log_test("Log Analyzer", False, f"Expected 2 logs, got {len(all_logs)}")
                return False
            
            # Test filtered query
            error_logs = analyzer.query_logs(level="ERROR")
            if len(error_logs) != 1:
                self.log_test("Log Analyzer", False, f"Expected 1 error log, got {len(error_logs)}")
                return False
            
            # Test error summary
            error_summary = analyzer.get_error_summary(hours=24)
            if 'total_errors' not in error_summary:
                self.log_test("Log Analyzer", False, "Error summary missing required fields")
                return False
            
            # Test performance metrics
            perf_metrics = analyzer.get_performance_metrics(hours=24)
            if 'total_requests' not in perf_metrics:
                self.log_test("Log Analyzer", False, "Performance metrics missing required fields")
                return False
            
            self.log_test("Log Analyzer", True, "All analyzer operations successful")
            return True
            
        except Exception as e:
            self.log_test("Log Analyzer", False, f"Error: {str(e)}")
            return False
    
    def test_decorators(self) -> bool:
        """Test logging decorators"""
        if not LOGGING_AVAILABLE:
            self.log_test("Logging Decorators", False, "Logging not available")
            return False
        
        try:
            logger = get_logger("test_decorators")
            
            # Test execution time decorator
            @log_execution_time(logger, "test_operation")
            def test_function():
                time.sleep(0.01)
                return "success"
            
            result = test_function()
            if result != "success":
                self.log_test("Logging Decorators", False, "Decorated function returned wrong result")
                return False
            
            # Test API call decorator
            @log_api_call(logger)
            def test_api_function():
                return {"status": "ok"}
            
            api_result = test_api_function()
            if api_result.get("status") != "ok":
                self.log_test("Logging Decorators", False, "API decorated function returned wrong result")
                return False
            
            self.log_test("Logging Decorators", True, "All decorators working correctly")
            return True
            
        except Exception as e:
            self.log_test("Logging Decorators", False, f"Error: {str(e)}")
            return False
    
    def test_audit_event_validation(self) -> bool:
        """Test audit event validation"""
        if not LOGGING_AVAILABLE:
            self.log_test("Audit Event Validation", False, "Logging not available")
            return False
        
        try:
            audit_logger = AuditLogger()
            
            # Create a valid audit event
            from src.logging.audit_logger import AuditEvent
            
            valid_event = AuditEvent(
                event_id="AUD_20240315123456_000001",
                timestamp=datetime.now(timezone.utc).isoformat(),
                event_type="test_event",
                action="test_action",
                actor="test_user",
                actor_type="user",
                resource_type="application",
                resource_id="APP123456",
                details={"test": "data"}
            )
            
            # Test validation
            is_valid = audit_logger._validate_audit_event(valid_event)
            if not is_valid:
                self.log_test("Audit Event Validation", False, "Valid event failed validation")
                return False
            
            # Test invalid event (missing required field)
            invalid_event = AuditEvent(
                event_id="AUD_20240315123456_000002",
                timestamp=datetime.now(timezone.utc).isoformat(),
                event_type="test_event",
                action="test_action",
                actor="",  # Empty actor should fail validation
                actor_type="user",
                resource_type="application",
                resource_id="APP123456",
                details={"test": "data"}
            )
            
            is_invalid = audit_logger._validate_audit_event(invalid_event)
            if is_invalid:
                self.log_test("Audit Event Validation", False, "Invalid event passed validation")
                return False
            
            self.log_test("Audit Event Validation", True, "Audit event validation working correctly")
            return True
            
        except Exception as e:
            self.log_test("Audit Event Validation", False, f"Error: {str(e)}")
            return False
    
    def test_data_sanitization(self) -> bool:
        """Test data sanitization for audit logging"""
        if not LOGGING_AVAILABLE:
            self.log_test("Data Sanitization", False, "Logging not available")
            return False
        
        try:
            audit_logger = AuditLogger()
            
            # Test data with sensitive fields
            sensitive_data = {
                'name': 'John Doe',
                'email': 'john.doe@example.com',
                'phone': '+1-555-0123',
                'ssn': '123-45-6789',
                'income': 75000,
                'credit_score': 720
            }
            
            sanitized = audit_logger._sanitize_applicant_data(sensitive_data)
            
            # Check that sensitive fields are sanitized
            if sanitized.get('email') != "***REDACTED***":
                self.log_test("Data Sanitization", False, "Email not properly sanitized")
                return False
            
            if sanitized.get('phone') != "***REDACTED***":
                self.log_test("Data Sanitization", False, "Phone not properly sanitized")
                return False
            
            if sanitized.get('ssn') != "***REDACTED***":
                self.log_test("Data Sanitization", False, "SSN not properly sanitized")
                return False
            
            # Check that non-sensitive fields are preserved
            if sanitized.get('income') != 75000:
                self.log_test("Data Sanitization", False, "Non-sensitive field was modified")
                return False
            
            self.log_test("Data Sanitization", True, "Data sanitization working correctly")
            return True
            
        except Exception as e:
            self.log_test("Data Sanitization", False, f"Error: {str(e)}")
            return False
    
    def cleanup(self):
        """Clean up temporary files"""
        import shutil
        try:
            shutil.rmtree(self.temp_dir)
        except:
            pass
    
    def run_all_tests(self) -> Dict[str, Any]:
        """Run all logging tests"""
        print("🧪 Starting Structured Logging Test Suite")
        print("=" * 60)
        
        # Test categories
        test_functions = [
            self.test_structured_logger_creation,
            self.test_context_management,
            self.test_prediction_logger,
            self.test_audit_logger,
            self.test_performance_logger,
            self.test_logging_configuration,
            self.test_log_analyzer,
            self.test_decorators,
            self.test_audit_event_validation,
            self.test_data_sanitization
        ]
        
        # Run all tests
        for test_func in test_functions:
            try:
                test_func()
                time.sleep(0.1)  # Small delay between tests
            except Exception as e:
                print(f"❌ Test {test_func.__name__} crashed: {e}")
                self.log_test(test_func.__name__, False, f"Test crashed: {str(e)}")
        
        # Cleanup
        self.cleanup()
        
        return self.generate_summary()
    
    def generate_summary(self) -> Dict[str, Any]:
        """Generate test summary"""
        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results if result['passed'])
        failed_tests = total_tests - passed_tests
        
        # Categorize tests
        core_tests = [r for r in self.test_results if any(keyword in r['test_name'] for keyword in ['Structured', 'Context', 'Configuration'])]
        audit_tests = [r for r in self.test_results if 'Audit' in r['test_name']]
        performance_tests = [r for r in self.test_results if 'Performance' in r['test_name']]
        
        summary = {
            'total_tests': total_tests,
            'passed': passed_tests,
            'failed': failed_tests,
            'success_rate': (passed_tests / total_tests * 100) if total_tests > 0 else 0,
            'core_tests': len(core_tests),
            'core_passed': sum(1 for r in core_tests if r['passed']),
            'audit_tests': len(audit_tests),
            'audit_passed': sum(1 for r in audit_tests if r['passed']),
            'performance_tests': len(performance_tests),
            'performance_passed': sum(1 for r in performance_tests if r['passed']),
            'test_results': self.test_results
        }
        
        print("\n" + "=" * 60)
        print("📊 STRUCTURED LOGGING TEST SUMMARY")
        print("=" * 60)
        print(f"Total Tests: {total_tests}")
        print(f"Passed: {passed_tests} ✅")
        print(f"Failed: {failed_tests} ❌")
        print(f"Success Rate: {summary['success_rate']:.1f}%")
        print(f"Core Tests: {summary['core_passed']}/{summary['core_tests']} passed")
        print(f"Audit Tests: {summary['audit_passed']}/{summary['audit_tests']} passed")
        print(f"Performance Tests: {summary['performance_passed']}/{summary['performance_tests']} passed")
        
        if failed_tests > 0:
            print("\n❌ Failed Tests:")
            for result in self.test_results:
                if not result['passed']:
                    print(f"   • {result['test_name']}: {result['message']}")
        
        return summary


def main():
    """Main test function"""
    print("🧪 Structured Logging Test Suite")
    print("📋 Comprehensive testing of logging, audit, and performance monitoring")
    print()
    
    # Check prerequisites
    print("📋 Checking prerequisites...")
    
    if not LOGGING_AVAILABLE:
        print("❌ Structured logging components not available")
        print("Please ensure all required dependencies are installed:")
        print("   pip install streamlit plotly pandas numpy requests")
        return
    
    print("✅ All prerequisites met")
    print()
    
    # Run tests
    tester = StructuredLoggingTester()
    summary = tester.run_all_tests()
    
    # Save results to file
    results_file = "structured_logging_test_results.json"
    try:
        import json
        with open(results_file, 'w') as f:
            # Convert non-serializable objects
            serializable_results = []
            for result in tester.test_results:
                serializable_result = {
                    'test_name': result['test_name'],
                    'passed': result['passed'],
                    'message': result['message'],
                    'timestamp': result['timestamp']
                }
                serializable_results.append(serializable_result)
            
            summary['test_results'] = serializable_results
            
            json.dump(summary, f, indent=2)
        print(f"\n💾 Test results saved to {results_file}")
    except Exception as e:
        print(f"⚠️ Could not save results to file: {e}")
    
    return summary


if __name__ == "__main__":
    main()
