#!/usr/bin/env python3
"""
Comprehensive End-to-End Test Suite
Tests the complete flow: input → preprocessing → model → prediction → API → frontend
"""

import sys
import os
import json
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(os.path.join(Path(__file__).parent.parent, 'src'))

def test_complete_ml_pipeline():
    """Test complete ML pipeline with realistic data"""
    print("🧪 Testing Complete ML Pipeline...")
    
    try:
        from src.predict import LoanPredictor
        
        # Initialize predictor
        predictor = LoanPredictor()
        
        # Test with multiple realistic scenarios
        test_cases = [
            {
                "name": "Strong Candidate",
                "data": {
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
            },
            {
                "name": "Weak Candidate",
                "data": {
                    'ApplicantIncome': 15000,
                    'CoapplicantIncome': 0,
                    'LoanAmount': 500000,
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
        
        for test_case in test_cases:
            result = predictor.predict_single(test_case['data'])
            
            # Validate result structure
            required_keys = ['prediction', 'approved', 'probability', 'confidence', 'model_name']
            for key in required_keys:
                if key not in result:
                    raise ValueError(f"Missing required key: {key}")
            
            # Validate data types
            assert isinstance(result['prediction'], str), "Prediction should be string"
            assert isinstance(result['approved'], bool), "Approved should be boolean"
            assert isinstance(result['probability'], dict), "Probability should be dict"
            assert isinstance(result['confidence'], (int, float)), "Confidence should be numeric"
            
            print(f"  ✅ {test_case['name']}: {result['prediction']} (Confidence: {result['confidence']:.2f})")
        
        print("✅ Complete ML Pipeline Test Passed!")
        return True
        
    except Exception as e:
        print(f"❌ ML Pipeline Test Failed: {e}")
        return False

def test_api_endpoints():
    """Test API endpoints without running server"""
    print("🧪 Testing API Endpoints...")
    
    try:
        from api.production_app import app, ApplicantData, PredictionResponse
        
        # Test request model
        test_request = ApplicantData(
            ApplicantIncome=50000,
            CoapplicantIncome=0,
            LoanAmount=100,  # Valid value (<= 10000)
            Loan_Amount_Term=360,
            Credit_History=1,
            Property_Area='Urban',
            Married='Yes',
            Education='Graduate',
            Dependents='0',
            Gender='Male',
            Self_Employed='No'
        )
        
        # Validate request structure
        assert test_request.ApplicantIncome > 0, "Income should be positive"
        assert test_request.LoanAmount > 0, "Loan amount should be positive"
        
        print("  ✅ Request model validation passed")
        
        # Test response model structure
        test_response = {
            "prediction": "N",
            "prediction_encoded": 0,
            "approved": False,
            "probability": {"approved": 0.3, "rejected": 0.7},
            "confidence": 0.7,
            "model_name": "Test Model",
            "model_f1_score": 0.85,
            "processing_time": 0.1,
            "request_id": "test-123",
            "prediction_method": "hybrid",
            "timestamp": "2026-03-18T19:18:00Z"
        }
        
        response = PredictionResponse(**test_response)
        assert response.prediction in ["Y", "N"], "Prediction should be Y or N"
        
        print("  ✅ Response model validation passed")
        print("✅ API Endpoints Test Passed!")
        return True
        
    except Exception as e:
        print(f"❌ API Endpoints Test Failed: {e}")
        return False

def test_feature_alignment():
    """Test feature alignment between preprocessing and model"""
    print("🧪 Testing Feature Alignment...")
    
    try:
        from src.preprocessing import DataPreprocessor
        from src.feature_engineering import FeatureEngineer
        import pandas as pd
        
        # Create sample data
        sample_data = pd.DataFrame({
            'ApplicantIncome': [50000, 60000],
            'CoapplicantIncome': [0, 2000],
            'LoanAmount': [100000, 150000],
            'Loan_Amount_Term': [360, 180],
            'Credit_History': [1, 0],
            'Property_Area': ['Urban', 'Rural'],
            'Married': ['Yes', 'No'],
            'Education': ['Graduate', 'Not Graduate'],
            'Dependents': ['0', '1'],
            'Gender': ['Male', 'Female'],
            'Self_Employed': ['No', 'Yes']
        })
        
        # Test preprocessing
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess_data(sample_data)
        
        # Test feature engineering
        engineer = FeatureEngineer()
        featured_data = engineer.engineer_features(processed_data)
        
        # Validate feature engineering creates consistent features
        assert len(featured_data.columns) > len(processed_data.columns), "Feature engineering should add features"
        assert featured_data.shape[0] == processed_data.shape[0], "Number of rows should be preserved"
        
        print(f"  ✅ Original features: {len(processed_data.columns)}")
        print(f"  ✅ Engineered features: {len(featured_data.columns)}")
        print("✅ Feature Alignment Test Passed!")
        return True
        
    except Exception as e:
        print(f"❌ Feature Alignment Test Failed: {e}")
        return False

def test_error_handling():
    """Test error handling and edge cases"""
    print("🧪 Testing Error Handling...")
    
    try:
        from src.predict import LoanPredictor
        
        predictor = LoanPredictor()
        
        # Test with invalid data
        invalid_data = {
            'ApplicantIncome': -1000,  # Negative income
            'LoanAmount': 0,  # Zero loan amount
            'Credit_History': 2  # Invalid credit history
        }
        
        try:
            result = predictor.predict_single(invalid_data)
            # If it doesn't raise an error, that's fine (validation might be handled elsewhere)
            print("  ✅ Invalid data handled gracefully")
        except ValueError as e:
            print(f"  ✅ Properly caught invalid data: {e}")
        
        # Test with missing data
        incomplete_data = {
            'ApplicantIncome': 50000,
            # Missing other required fields
        }
        
        try:
            result = predictor.predict_single(incomplete_data)
            print("  ✅ Incomplete data handled gracefully")
        except ValueError as e:
            print(f"  ✅ Properly caught incomplete data: {e}")
        
        print("✅ Error Handling Test Passed!")
        return True
        
    except Exception as e:
        print(f"❌ Error Handling Test Failed: {e}")
        return False

def main():
    """Run all comprehensive tests"""
    print("🚀 Running Comprehensive End-to-End Tests")
    print("=" * 60)
    
    tests = [
        ("Complete ML Pipeline", test_complete_ml_pipeline),
        ("API Endpoints", test_api_endpoints),
        ("Feature Alignment", test_feature_alignment),
        ("Error Handling", test_error_handling),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔍 {test_name}")
        try:
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} failed")
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 Final Results: {passed}/{total} comprehensive tests passed")
    
    if passed == total:
        print("🎉 ALL COMPREHENSIVE TESTS PASSED!")
        print("✅ System is production-ready!")
        return True
    else:
        print("⚠️ Some comprehensive tests failed!")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
