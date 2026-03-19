"""
Comprehensive test suite for the production FastAPI backend
Tests async endpoints, validation, error handling, and performance
"""

import asyncio
import pytest
import time
import json
import requests
from typing import Dict, List, Any
import sys
import os
from concurrent.futures import ThreadPoolExecutor
import statistics

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Test configuration
API_BASE_URL = "http://localhost:8000"
TEST_TIMEOUT = 30

# Test data
VALID_APPLICANT = {
    "ApplicantIncome": 5000,
    "CoapplicantIncome": 2000,
    "LoanAmount": 150,
    "Loan_Amount_Term": 360,
    "Credit_History": 1,
    "Gender": "Male",
    "Married": "Yes",
    "Education": "Graduate",
    "Self_Employed": "No",
    "Property_Area": "Urban",
    "Dependents": "1",
    "ApplicationID": "TEST-001"
}

INVALID_APPLICANTS = [
    # Negative income
    {
        "ApplicantIncome": -1000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 150,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
        "Gender": "Male",
        "Married": "Yes",
        "Education": "Graduate",
        "Self_Employed": "No",
        "Property_Area": "Urban",
        "Dependents": "1"
    },
    # Invalid gender
    {
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 150,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
        "Gender": "Invalid",
        "Married": "Yes",
        "Education": "Graduate",
        "Self_Employed": "No",
        "Property_Area": "Urban",
        "Dependents": "1"
    },
    # Missing required fields
    {
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 150
    }
]

BATCH_TEST_DATA = [
    VALID_APPLICANT,
    {
        "ApplicantIncome": 3000,
        "CoapplicantIncome": 0,
        "LoanAmount": 100,
        "Loan_Amount_Term": 180,
        "Credit_History": 0,
        "Gender": "Female",
        "Married": "No",
        "Education": "Not Graduate",
        "Self_Employed": "Yes",
        "Property_Area": "Rural",
        "Dependents": "0",
        "ApplicationID": "TEST-002"
    },
    {
        "ApplicantIncome": 10000,
        "CoapplicantIncome": 5000,
        "LoanAmount": 300,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
        "Gender": "Male",
        "Married": "Yes",
        "Education": "Graduate",
        "Self_Employed": "No",
        "Property_Area": "Semiurban",
        "Dependents": "2",
        "ApplicationID": "TEST-003"
    }
]


class ProductionAPITester:
    """Comprehensive tester for production API"""
    
    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url
        self.test_results = []
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })
    
    def log_test(self, test_name: str, passed: bool, message: str = "", 
                data: Any = None, duration: float = 0):
        """Log test result with timing"""
        result = {
            'test_name': test_name,
            'passed': passed,
            'message': message,
            'timestamp': time.time(),
            'duration': duration,
            'data': data
        }
        self.test_results.append(result)
        
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} {test_name}: {message} ({duration:.3f}s)")
        
        if not passed and data:
            print(f"   Details: {data}")
    
    def check_api_health(self) -> bool:
        """Check API health and availability"""
        start_time = time.time()
        
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=TEST_TIMEOUT)
            duration = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                
                # Check health response structure
                required_fields = ['status', 'model_loaded', 'version', 'uptime']
                missing_fields = [f for f in required_fields if f not in data]
                
                if missing_fields:
                    self.log_test(
                        "API Health Check",
                        False,
                        f"Missing fields: {missing_fields}",
                        data,
                        duration
                    )
                    return False
                
                self.log_test(
                    "API Health Check",
                    True,
                    f"Status: {data['status']}, Model: {data['model_loaded']}",
                    data,
                    duration
                )
                return True
            else:
                self.log_test(
                    "API Health Check",
                    False,
                    f"HTTP {response.status_code}",
                    response.text,
                    duration
                )
                return False
                
        except Exception as e:
            duration = time.time() - start_time
            self.log_test("API Health Check", False, f"Connection error: {e}", duration=duration)
            return False
    
    def test_root_endpoint(self) -> bool:
        """Test root endpoint"""
        start_time = time.time()
        
        try:
            response = self.session.get(f"{self.base_url}/", timeout=TEST_TIMEOUT)
            duration = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                
                required_fields = ['message', 'version', 'status']
                missing_fields = [f for f in required_fields if f not in data]
                
                if missing_fields:
                    self.log_test(
                        "Root Endpoint",
                        False,
                        f"Missing fields: {missing_fields}",
                        data,
                        duration
                    )
                    return False
                
                self.log_test(
                    "Root Endpoint",
                    True,
                    f"API {data['version']} - {data['status']}",
                    data,
                    duration
                )
                return True
            else:
                self.log_test(
                    "Root Endpoint",
                    False,
                    f"HTTP {response.status_code}",
                    response.text,
                    duration
                )
                return False
                
        except Exception as e:
            duration = time.time() - start_time
            self.log_test("Root Endpoint", False, f"Request error: {e}", duration=duration)
            return False
    
    def test_single_prediction(self) -> bool:
        """Test single prediction endpoint"""
        start_time = time.time()
        
        try:
            response = self.session.post(
                f"{self.base_url}/predict",
                json=VALID_APPLICANT,
                timeout=TEST_TIMEOUT
            )
            duration = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                
                # Validate response structure
                required_fields = [
                    'prediction', 'prediction_encoded', 'approved', 
                    'probability', 'confidence', 'model_name', 
                    'model_f1_score', 'processing_time', 'request_id', 'timestamp'
                ]
                missing_fields = [f for f in required_fields if f not in data]
                
                if missing_fields:
                    self.log_test(
                        "Single Prediction",
                        False,
                        f"Missing fields: {missing_fields}",
                        data,
                        duration
                    )
                    return False
                
                # Validate data types and ranges
                if not isinstance(data['approved'], bool):
                    self.log_test(
                        "Single Prediction",
                        False,
                        "approved field must be boolean",
                        data,
                        duration
                    )
                    return False
                
                if not (0 <= data['confidence'] <= 1):
                    self.log_test(
                        "Single Prediction",
                        False,
                        "confidence must be between 0 and 1",
                        data,
                        duration
                    )
                    return False
                
                if data['processing_time'] <= 0:
                    self.log_test(
                        "Single Prediction",
                        False,
                        "processing_time must be positive",
                        data,
                        duration
                    )
                    return False
                
                self.log_test(
                    "Single Prediction",
                    True,
                    f"Prediction: {data['prediction']} ({data['confidence']:.1%}) in {data['processing_time']:.3f}s",
                    data,
                    duration
                )
                return True
            else:
                self.log_test(
                    "Single Prediction",
                    False,
                    f"HTTP {response.status_code}",
                    response.text,
                    duration
                )
                return False
                
        except Exception as e:
            duration = time.time() - start_time
            self.log_test("Single Prediction", False, f"Request error: {e}", duration=duration)
            return False
    
    def test_batch_prediction(self) -> bool:
        """Test batch prediction endpoint"""
        start_time = time.time()
        
        try:
            batch_request = {
                "applicants": BATCH_TEST_DATA,
                "batch_id": "TEST-BATCH-001",
                "priority": "normal"
            }
            
            response = self.session.post(
                f"{self.base_url}/predict/batch",
                json=batch_request,
                timeout=TEST_TIMEOUT
            )
            duration = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                
                # Validate response structure
                required_fields = [
                    'batch_id', 'predictions', 'total_applicants',
                    'approved_count', 'rejected_count', 'approval_rate',
                    'processing_time', 'timestamp'
                ]
                missing_fields = [f for f in required_fields if f not in data]
                
                if missing_fields:
                    self.log_test(
                        "Batch Prediction",
                        False,
                        f"Missing fields: {missing_fields}",
                        data,
                        duration
                    )
                    return False
                
                # Validate batch consistency
                if data['total_applicants'] != len(BATCH_TEST_DATA):
                    self.log_test(
                        "Batch Prediction",
                        False,
                        f"Expected {len(BATCH_TEST_DATA)} applicants, got {data['total_applicants']}",
                        data,
                        duration
                    )
                    return False
                
                if data['approved_count'] + data['rejected_count'] != data['total_applicants']:
                    self.log_test(
                        "Batch Prediction",
                        False,
                        "Count mismatch in batch results",
                        data,
                        duration
                    )
                    return False
                
                if not (0 <= data['approval_rate'] <= 1):
                    self.log_test(
                        "Batch Prediction",
                        False,
                        "approval_rate must be between 0 and 1",
                        data,
                        duration
                    )
                    return False
                
                # Validate individual predictions
                for i, prediction in enumerate(data['predictions']):
                    pred_required = ['prediction', 'approved', 'confidence', 'request_id']
                    pred_missing = [f for f in pred_required if f not in prediction]
                    
                    if pred_missing:
                        self.log_test(
                            "Batch Prediction",
                            False,
                            f"Prediction {i} missing fields: {pred_missing}",
                            prediction,
                            duration
                        )
                        return False
                
                self.log_test(
                    "Batch Prediction",
                    True,
                    f"Processed {data['total_applicants']} applications in {data['processing_time']:.3f}s",
                    {
                        "batch_id": data['batch_id'],
                        "approval_rate": data['approval_rate'],
                        "avg_time_per_prediction": data['processing_time'] / data['total_applicants']
                    },
                    duration
                )
                return True
            else:
                self.log_test(
                    "Batch Prediction",
                    False,
                    f"HTTP {response.status_code}",
                    response.text,
                    duration
                )
                return False
                
        except Exception as e:
            duration = time.time() - start_time
            self.log_test("Batch Prediction", False, f"Request error: {e}", duration=duration)
            return False
    
    def test_explained_prediction(self) -> bool:
        """Test prediction with SHAP explanation"""
        start_time = time.time()
        
        try:
            response = self.session.post(
                f"{self.base_url}/predict/explained",
                json=VALID_APPLICANT,
                timeout=TEST_TIMEOUT
            )
            duration = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                
                # Validate enhanced response structure
                required_fields = [
                    'prediction', 'explanation', 'prediction_probability',
                    'base_value', 'feature_contributions', 'top_positive_factors',
                    'top_negative_factors', 'summary'
                ]
                missing_fields = [f for f in required_fields if f not in data]
                
                if missing_fields:
                    self.log_test(
                        "Explained Prediction",
                        False,
                        f"Missing fields: {missing_fields}",
                        data,
                        duration
                    )
                    return False
                
                # Validate feature contributions
                contributions = data.get('feature_contributions', [])
                if not contributions:
                    self.log_test(
                        "Explained Prediction",
                        False,
                        "No feature contributions found",
                        data,
                        duration
                    )
                    return False
                
                # Validate contribution structure
                required_contrib_fields = ['feature', 'value', 'shap_value', 'impact']
                for i, contrib in enumerate(contributions[:3]):  # Check first 3
                    missing = [f for f in required_contrib_fields if f not in contrib]
                    if missing:
                        self.log_test(
                            "Explained Prediction",
                            False,
                            f"Contribution {i} missing fields: {missing}",
                            contrib,
                            duration
                        )
                        return False
                
                self.log_test(
                    "Explained Prediction",
                    True,
                    f"Generated explanation with {len(contributions)} features",
                    {
                        "feature_count": len(contributions),
                        "top_positive": len(data['top_positive_factors']),
                        "top_negative": len(data['top_negative_factors'])
                    },
                    duration
                )
                return True
            else:
                self.log_test(
                    "Explained Prediction",
                    False,
                    f"HTTP {response.status_code}",
                    response.text,
                    duration
                )
                return False
                
        except Exception as e:
            duration = time.time() - start_time
            self.log_test("Explained Prediction", False, f"Request error: {e}", duration=duration)
            return False
    
    def test_input_validation(self) -> bool:
        """Test input validation with invalid data"""
        all_passed = True
        
        for i, invalid_applicant in enumerate(INVALID_APPLICANTS):
            start_time = time.time()
            
            try:
                response = self.session.post(
                    f"{self.base_url}/predict",
                    json=invalid_applicant,
                    timeout=TEST_TIMEOUT
                )
                duration = time.time() - start_time
                
                # Should return 422 for validation errors
                if response.status_code == 422:
                    data = response.json()
                    
                    # Check error response structure
                    if 'error' in data and 'message' in data:
                        self.log_test(
                            f"Input Validation Test {i+1}",
                            True,
                            f"Correctly rejected: {data['message']}",
                            data,
                            duration
                        )
                    else:
                        self.log_test(
                            f"Input Validation Test {i+1}",
                            False,
                            "Invalid error response structure",
                            data,
                            duration
                        )
                        all_passed = False
                        
                else:
                    self.log_test(
                        f"Input Validation Test {i+1}",
                        False,
                        f"Expected 422, got {response.status_code}",
                        response.text,
                        duration
                    )
                    all_passed = False
                    
            except Exception as e:
                duration = time.time() - start_time
                self.log_test(
                    f"Input Validation Test {i+1}",
                    False,
                    f"Request error: {e}",
                    duration=duration
                )
                all_passed = False
        
        return all_passed
    
    def test_performance_under_load(self, concurrent_requests: int = 10) -> bool:
        """Test API performance under concurrent load"""
        print(f"\n🚀 Testing performance with {concurrent_requests} concurrent requests...")
        
        start_time = time.time()
        results = []
        
        def make_request():
            """Make a single prediction request"""
            request_start = time.time()
            try:
                response = self.session.post(
                    f"{self.base_url}/predict",
                    json=VALID_APPLICANT,
                    timeout=TEST_TIMEOUT
                )
                request_end = time.time()
                
                return {
                    'status_code': response.status_code,
                    'duration': request_end - request_start,
                    'success': response.status_code == 200
                }
            except Exception as e:
                request_end = time.time()
                return {
                    'status_code': 0,
                    'duration': request_end - request_start,
                    'success': False,
                    'error': str(e)
                }
        
        # Execute concurrent requests
        with ThreadPoolExecutor(max_workers=concurrent_requests) as executor:
            futures = [executor.submit(make_request) for _ in range(concurrent_requests)]
            results = [future.result() for future in futures]
        
        total_duration = time.time() - start_time
        
        # Analyze results
        successful_requests = [r for r in results if r['success']]
        failed_requests = [r for r in results if not r['success']]
        
        if successful_requests:
            response_times = [r['duration'] for r in successful_requests]
            avg_response_time = statistics.mean(response_times)
            min_response_time = min(response_times)
            max_response_time = max(response_times)
            p95_response_time = statistics.quantiles(response_times, n=20)[18]  # 95th percentile
        else:
            avg_response_time = min_response_time = max_response_time = p95_response_time = 0
        
        success_rate = len(successful_requests) / len(results)
        requests_per_second = len(results) / total_duration
        
        # Determine performance thresholds
        performance_good = (
            success_rate >= 0.95 and
            avg_response_time < 2.0 and
            p95_response_time < 5.0
        )
        
        self.log_test(
            "Performance Under Load",
            performance_good,
            f"Success rate: {success_rate:.1%}, Avg: {avg_response_time:.3f}s, P95: {p95_response_time:.3f}s",
            {
                "concurrent_requests": concurrent_requests,
                "successful_requests": len(successful_requests),
                "failed_requests": len(failed_requests),
                "success_rate": success_rate,
                "avg_response_time": avg_response_time,
                "min_response_time": min_response_time,
                "max_response_time": max_response_time,
                "p95_response_time": p95_response_time,
                "requests_per_second": requests_per_second,
                "total_duration": total_duration
            },
            total_duration
        )
        
        return performance_good
    
    def test_batch_size_limits(self) -> bool:
        """Test batch size validation"""
        # Test oversized batch
        oversized_batch = {
            "applicants": [VALID_APPLICANT] * 1001,  # Exceeds limit of 1000
            "batch_id": "OVERSIZED-BATCH"
        }
        
        start_time = time.time()
        
        try:
            response = self.session.post(
                f"{self.base_url}/predict/batch",
                json=oversized_batch,
                timeout=TEST_TIMEOUT
            )
            duration = time.time() - start_time
            
            if response.status_code == 400:
                self.log_test(
                    "Batch Size Limit",
                    True,
                    "Correctly rejected oversized batch",
                    response.json(),
                    duration
                )
                return True
            else:
                self.log_test(
                    "Batch Size Limit",
                    False,
                    f"Expected 400, got {response.status_code}",
                    response.text,
                    duration
                )
                return False
                
        except Exception as e:
            duration = time.time() - start_time
            self.log_test("Batch Size Limit", False, f"Request error: {e}", duration=duration)
            return False
    
    def test_metrics_endpoint(self) -> bool:
        """Test metrics collection endpoint"""
        start_time = time.time()
        
        try:
            response = self.session.get(f"{self.base_url}/metrics", timeout=TEST_TIMEOUT)
            duration = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                
                required_fields = ['status', 'request_id', 'timestamp', 'metrics', 'uptime']
                missing_fields = [f for f in required_fields if f not in data]
                
                if missing_fields:
                    self.log_test(
                        "Metrics Endpoint",
                        False,
                        f"Missing fields: {missing_fields}",
                        data,
                        duration
                    )
                    return False
                
                self.log_test(
                    "Metrics Endpoint",
                    True,
                    f"Metrics available, uptime: {data['uptime']:.1f}s",
                    {
                        "metrics_count": len(data['metrics']),
                        "uptime": data['uptime']
                    },
                    duration
                )
                return True
            else:
                self.log_test(
                    "Metrics Endpoint",
                    False,
                    f"HTTP {response.status_code}",
                    response.text,
                    duration
                )
                return False
                
        except Exception as e:
            duration = time.time() - start_time
            self.log_test("Metrics Endpoint", False, f"Request error: {e}", duration=duration)
            return False
    
    def run_all_tests(self) -> Dict[str, Any]:
        """Run all production API tests"""
        print("🔍 Starting Production API Test Suite")
        print("=" * 60)
        
        # Basic connectivity tests
        if not self.check_api_health():
            print("\n❌ API not available. Skipping remaining tests.")
            return self.generate_summary()
        
        # Run all test suites
        tests = [
            self.test_root_endpoint,
            self.test_single_prediction,
            self.test_batch_prediction,
            self.test_explained_prediction,
            self.test_input_validation,
            self.test_batch_size_limits,
            self.test_metrics_endpoint,
            lambda: self.test_performance_under_load(5),  # Light load test
            lambda: self.test_performance_under_load(10),  # Medium load test
        ]
        
        for test in tests:
            try:
                test()
                time.sleep(0.1)  # Small delay between tests
            except Exception as e:
                print(f"❌ Test {test.__name__} crashed: {e}")
        
        return self.generate_summary()
    
    def generate_summary(self) -> Dict[str, Any]:
        """Generate comprehensive test summary"""
        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results if result['passed'])
        failed_tests = total_tests - passed_tests
        
        # Calculate performance metrics
        total_duration = sum(r['duration'] for r in self.test_results)
        avg_duration = total_duration / total_tests if total_tests > 0 else 0
        
        # Performance-specific metrics
        performance_tests = [r for r in self.test_results if 'Performance' in r['test_name']]
        
        summary = {
            'total_tests': total_tests,
            'passed': passed_tests,
            'failed': failed_tests,
            'success_rate': (passed_tests / total_tests * 100) if total_tests > 0 else 0,
            'total_duration': total_duration,
            'avg_test_duration': avg_duration,
            'performance_tests': len(performance_tests),
            'test_results': self.test_results
        }
        
        print("\n" + "=" * 60)
        print("📊 PRODUCTION API TEST SUMMARY")
        print("=" * 60)
        print(f"Total Tests: {total_tests}")
        print(f"Passed: {passed_tests} ✅")
        print(f"Failed: {failed_tests} ❌")
        print(f"Success Rate: {summary['success_rate']:.1f}%")
        print(f"Total Duration: {total_duration:.3f}s")
        print(f"Average Test Duration: {avg_duration:.3f}s")
        
        if failed_tests > 0:
            print("\n❌ Failed Tests:")
            for result in self.test_results:
                if not result['passed']:
                    print(f"   • {result['test_name']}: {result['message']}")
        
        # Performance summary
        if performance_tests:
            print(f"\n🚀 Performance Tests: {len(performance_tests)} completed")
            for result in performance_tests:
                if result['passed']:
                    data = result.get('data', {})
                    if 'success_rate' in data:
                        print(f"   • {result['test_name']}: {data['success_rate']:.1%} success rate")
        
        return summary


def main():
    """Main test function"""
    print("🔍 Production API Test Suite")
    print("🏦 Loan Approval Predictor")
    print()
    
    # Check prerequisites
    print("📋 Checking prerequisites...")
    
    # Check if API is running
    print("🔌 Checking API connectivity...")
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print("✅ API is running")
        else:
            print(f"⚠️ API returned status {response.status_code}")
    except requests.exceptions.RequestException:
        print("❌ API is not running. Start the production API with:")
        print("   python api/production_app.py")
        print()
        print("Continuing with basic connectivity tests...")
    
    print()
    
    # Run tests
    tester = ProductionAPITester()
    summary = tester.run_all_tests()
    
    # Save results to file
    results_file = "production_api_test_results.json"
    try:
        with open(results_file, 'w') as f:
            # Convert non-serializable objects
            serializable_results = []
            for result in tester.test_results:
                serializable_result = {
                    'test_name': result['test_name'],
                    'passed': result['passed'],
                    'message': result['message'],
                    'timestamp': result['timestamp'],
                    'duration': result['duration']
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
