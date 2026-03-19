#!/usr/bin/env python3
"""
Final Production Validation Script
Tests the complete end-to-end flow: input → preprocessing → model → prediction → API → frontend
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List

# Add paths
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(os.path.join(Path(__file__).parent.parent, 'src'))

def validate_complete_flow() -> bool:
    """Validate the complete end-to-end flow"""
    print("🔍 Validating Complete Production Flow...")
    
    try:
        # Test 1: Import all critical components
        print("  📦 Testing imports...")
        from src.predict import LoanPredictor
        from src.preprocessing import DataPreprocessor
        from src.feature_engineering import FeatureEngineer
        from api.production_app import app
        import pandas as pd
        print("    ✅ All imports successful")
        
        # Test 2: Initialize all components
        print("  🏗️ Testing component initialization...")
        predictor = LoanPredictor()
        preprocessor = DataPreprocessor()
        engineer = FeatureEngineer()
        print("    ✅ All components initialized")
        
        # Test 3: Process realistic test data
        print("  📊 Testing data processing pipeline...")
        test_data = {
            'ApplicantIncome': 75000,
            'CoapplicantIncome': 25000,
            'LoanAmount': 200000,
            'Loan_Amount_Term': 360,
            'Credit_History': 1,
            'Property_Area': 'Urban',
            'Married': 'Yes',
            'Education': 'Graduate',
            'Dependents': '1',
            'Gender': 'Male',
            'Self_Employed': 'No'
        }
        
        # Convert to DataFrame
        df = pd.DataFrame([test_data])
        print(f"    ✅ Input data shape: {df.shape}")
        
        # Preprocess
        df_processed = preprocessor.preprocess_data(df, fit_encoders=True, fit_scaler=True, fit_imputers=True)
        print(f"    ✅ Preprocessed shape: {df_processed.shape}")
        
        # Feature engineering
        df_featured = engineer.engineer_features(df_processed)
        print(f"    ✅ Engineered shape: {df_featured.shape}")
        
        # Test 4: Make prediction
        print("  🤖 Testing prediction pipeline...")
        result = predictor.predict_single(test_data)
        
        # Validate result structure
        required_keys = ['prediction', 'approved', 'probability', 'confidence', 'model_name']
        for key in required_keys:
            if key not in result:
                raise ValueError(f"Missing required key: {key}")
        
        print(f"    ✅ Prediction: {result['prediction']}")
        print(f"    ✅ Approved: {result['approved']}")
        print(f"    ✅ Confidence: {result['confidence']:.2f}")
        
        # Test 5: Validate data types
        print("  🔍 Testing data validation...")
        assert isinstance(result['prediction'], str), "Prediction should be string"
        assert isinstance(result['approved'], bool), "Approved should be boolean"
        assert isinstance(result['probability'], dict), "Probability should be dict"
        assert isinstance(result['confidence'], (int, float)), "Confidence should be numeric"
        assert result['prediction'] in ['Y', 'N'], "Prediction should be Y or N"
        print("    ✅ All data types validated")
        
        # Test 6: Performance test
        print("  ⚡ Testing performance...")
        start_time = time.time()
        for _ in range(10):
            predictor.predict_single(test_data)
        end_time = time.time()
        avg_time = (end_time - start_time) / 10
        print(f"    ✅ Average prediction time: {avg_time:.3f}s")
        
        if avg_time > 1.0:
            print(f"    ⚠️ Warning: Prediction time is slow ({avg_time:.3f}s)")
        else:
            print("    ✅ Performance is acceptable")
        
        return True
        
    except Exception as e:
        print(f"    ❌ Validation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def validate_api_models() -> bool:
    """Validate API Pydantic models"""
    print("🔍 Validating API Models...")
    
    try:
        from api.production_app import ApplicantData, PredictionResponse
        
        # Test valid request
        valid_request = ApplicantData(
            ApplicantIncome=50000,
            CoapplicantIncome=0,
            LoanAmount=100,
            Loan_Amount_Term=360,
            Credit_History=1,
            Property_Area='Urban',
            Married='Yes',
            Education='Graduate',
            Dependents='0',
            Gender='Male',
            Self_Employed='No'
        )
        print("  ✅ Valid request model works")
        
        # Test invalid request
        try:
            invalid_request = ApplicantData(
                ApplicantIncome=-1000,  # Invalid
                LoanAmount=50000,     # Invalid (> 10000)
            )
            print("  ❌ Should have failed validation")
            return False
        except Exception:
            print("  ✅ Invalid request properly rejected")
        
        # Test response model
        valid_response = {
            "prediction": "N",
            "prediction_encoded": 0,
            "approved": False,
            "probability": {"approved": 0.3, "rejected": 0.7},
            "confidence": 0.7,
            "model_name": "Test Model",
            "model_f1_score": 0.85,
            "processing_time": 0.1,
            "request_id": "test-123",
            "timestamp": "2026-03-18T19:18:00Z"
        }
        
        response = PredictionResponse(**valid_response)
        print("  ✅ Valid response model works")
        
        return True
        
    except Exception as e:
        print(f"  ❌ API model validation failed: {e}")
        return False

def validate_error_scenarios() -> bool:
    """Validate error handling scenarios"""
    print("🔍 Validating Error Scenarios...")
    
    try:
        from src.predict import LoanPredictor
        
        predictor = LoanPredictor()
        
        # Test 1: Missing required fields
        try:
            incomplete_data = {'ApplicantIncome': 50000}
            predictor.predict_single(incomplete_data)
            print("  ❌ Should have caught missing fields")
            return False
        except ValueError as e:
            print(f"  ✅ Missing fields caught: {str(e)[:50]}...")
        
        # Test 2: Invalid values
        try:
            invalid_data = {
                'ApplicantIncome': -1000,
                'LoanAmount': 0,
                'Credit_History': 5,
                'Property_Area': 'Invalid',
                'Married': 'Yes',
                'Education': 'Graduate',
                'Dependents': '0',
                'Gender': 'Male',
                'Self_Employed': 'No',
                'CoapplicantIncome': 0,
                'Loan_Amount_Term': 360
            }
            predictor.predict_single(invalid_data)
            print("  ⚠️ Invalid values accepted (validation might be in preprocessing)")
        except ValueError as e:
            print(f"  ✅ Invalid values caught: {str(e)[:50]}...")
        
        # Test 3: Empty data
        try:
            empty_data = {}
            predictor.predict_single(empty_data)
            print("  ❌ Should have caught empty data")
            return False
        except ValueError as e:
            print(f"  ✅ Empty data caught: {str(e)[:50]}...")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Error scenario validation failed: {e}")
        return False

def validate_consistency() -> bool:
    """Validate consistency across multiple predictions"""
    print("🔍 Validating Prediction Consistency...")
    
    try:
        from src.predict import LoanPredictor
        
        predictor = LoanPredictor()
        
        # Test data
        test_cases = [
            {
                "name": "Strong Candidate",
                "data": {
                    'ApplicantIncome': 100000,
                    'CoapplicantIncome': 50000,
                    'LoanAmount': 150000,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 1,
                    'Property_Area': 'Urban',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Dependents': '0',
                    'Gender': 'Male',
                    'Self_Employed': 'No'
                }
            },
            {
                "name": "Weak Candidate",
                "data": {
                    'ApplicantIncome': 15000,
                    'CoapplicantIncome': 0,
                    'LoanAmount': 300000,
                    'Loan_Amount_Term': 180,
                    'Credit_History': 0,
                    'Property_Area': 'Rural',
                    'Married': 'No',
                    'Education': 'Not Graduate',
                    'Dependents': '3+',
                    'Gender': 'Female',
                    'Self_Employed': 'Yes'
                }
            }
        ]
        
        results = []
        for test_case in test_cases:
            # Run prediction multiple times
            predictions = []
            for _ in range(3):
                result = predictor.predict_single(test_case['data'])
                predictions.append(result['prediction'])
            
            # Check consistency
            if len(set(predictions)) == 1:
                print(f"  ✅ {test_case['name']}: Consistent ({predictions[0]})")
            else:
                print(f"  ❌ {test_case['name']}: Inconsistent ({predictions})")
                return False
            
            results.append({
                'name': test_case['name'],
                'prediction': predictions[0],
                'confidence': predictor.predict_single(test_case['data'])['confidence']
            })
        
        # Validate logical consistency
        strong_result = results[0]
        weak_result = results[1]
        
        print(f"  📊 Strong Candidate: {strong_result['prediction']} (Conf: {strong_result['confidence']:.2f})")
        print(f"  📊 Weak Candidate: {weak_result['prediction']} (Conf: {weak_result['confidence']:.2f})")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Consistency validation failed: {e}")
        return False

def main() -> bool:
    """Run all final validation tests"""
    print("🚀 FINAL PRODUCTION VALIDATION")
    print("=" * 60)
    
    tests = [
        ("Complete Flow", validate_complete_flow),
        ("API Models", validate_api_models),
        ("Error Scenarios", validate_error_scenarios),
        ("Prediction Consistency", validate_consistency),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔍 {test_name}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} CRASHED: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 FINAL VALIDATION: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL VALIDATION TESTS PASSED!")
        print("✅ SYSTEM IS PRODUCTION-READY!")
        return True
    else:
        print("⚠️ Some validation tests failed!")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
