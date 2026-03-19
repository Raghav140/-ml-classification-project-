"""
Enhanced Prediction Module for Loan Approval Predictor
Combines ML predictions with realistic risk assessment for more accurate decisions
"""

import pandas as pd
import numpy as np
import joblib
import yaml
import logging
import os
from typing import Dict, List, Optional, Any, Tuple, Union
from pathlib import Path

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_risk_assessment import RealisticRiskAssessment


class EnhancedLoanPredictor:
    """
    Enhanced loan predictor that combines ML predictions with realistic risk assessment
    """
    
    def __init__(self, config_path: Union[str, Path] = "config/config.yaml") -> None:
        """
        Initialize the enhanced loan predictor
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.model = None
        self.model_metadata = None
        self.feature_names = None
        self.preprocessor = DataPreprocessor()
        self.engineer = FeatureEngineer()
        self.risk_assessor = RealisticRiskAssessment(config_path)
        
        # Prediction method (ml, realistic, or hybrid)
        self.prediction_method = self.config.get('prediction', {}).get('method', 'hybrid')
        
        self.logger.info(f"Enhanced loan predictor initialized with method: {self.prediction_method}")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            self.logger.error(f"Error loading config: {e}")
            return {}
    
    def _setup_logger(self):
        """Setup logging configuration"""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        logging.basicConfig(level=log_level, format=log_format)
        return logging.getLogger(__name__)
    
    def load_model_and_components(self, model_path="models/best_model.pkl"):
        """
        Load trained model and preprocessing components
        
        Args:
            model_path (str): Path to the trained model file
        """
        try:
            # Load model
            self.model = joblib.load(model_path)
            
            # Load model metadata
            metadata_path = model_path.replace('.pkl', '_metadata.pkl')
            self.model_metadata = joblib.load(metadata_path)
            self.feature_names = self.model_metadata['feature_names']
            
            # Load preprocessing components if available
            try:
                self.preprocessor.load_preprocessors(save_dir="models/")
            except FileNotFoundError:
                self.logger.warning("Preprocessing components not found, using default initialization")
            
            # Feature engineer is already initialized
            
            self.logger.info(f"Model loaded successfully: {self.model_metadata['model_name']}")
            
        except FileNotFoundError:
            self.logger.error("Model file not found. Please train the model first.")
            raise
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise
    
    def predict_single(self, applicant_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make enhanced prediction for a single applicant
        
        Args:
            applicant_data (Dict): Applicant information
            
        Returns:
            Dict: Enhanced prediction with risk assessment
        """
        # Validate input
        is_valid, error_message = self.validate_input_data(applicant_data)
        if not is_valid:
            raise ValueError(f"Invalid input data: {error_message}")
        
        # Get ML prediction (handles missing model gracefully)
        ml_result = self._get_ml_prediction(applicant_data)
        
        # Get realistic risk assessment
        risk_result = self.risk_assessor.make_realistic_decision(applicant_data)
        
        # Combine results based on prediction method
        final_result = self._combine_predictions(ml_result, risk_result, applicant_data)
        
        return final_result
    
    def _get_ml_prediction(self, applicant_data: Dict[str, Any]) -> Dict[str, Any]:
        """Get traditional ML prediction"""
        try:
            # Convert to DataFrame
            df = pd.DataFrame([applicant_data])
            
            # Preprocess
            try:
                df_processed = self.preprocessor.preprocess_data(df, fit_encoders=False, fit_scaler=False, fit_imputers=False)
            except Exception:
                # If preprocessing fails, fit on the data first
                df_processed = self.preprocessor.preprocess_data(df, fit_encoders=True, fit_scaler=True, fit_imputers=True)
            
            # Feature engineering
            df_featured = self.engineer.engineer_features(df_processed)
            
            # If model is not loaded, return mock prediction
            if self.model is None:
                return {
                    'ml_prediction': 'N',  # Default to rejection
                    'ml_approved': False,
                    'ml_probability': {'rejected': 0.7, 'approved': 0.3},
                    'ml_confidence': 0.7
                }
            
            # Ensure correct feature order
            if self.feature_names and set(self.feature_names).issubset(set(df_featured.columns)):
                df_featured = df_featured[self.feature_names]
            else:
                # If feature names don't match, use available features
                self.logger.warning(f"Feature mismatch. Available: {list(df_featured.columns)}, Expected: {self.feature_names}")
                df_featured = df_featured
            
            # Make prediction
            prediction = self.model.predict(df_featured)[0]
            
            # Get probability if available
            probability = None
            if hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(df_featured)[0]
                probability = {
                    'rejected': float(proba[0]),
                    'approved': float(proba[1])
                }
            
            return {
                'ml_prediction': 'Y' if prediction == 1 else 'N',
                'ml_approved': prediction == 1,
                'ml_probability': probability,
                'ml_confidence': max(probability['approved'], probability['rejected']) if probability else 1.0
            }
            
        except Exception as e:
            self.logger.error(f"Error in ML prediction: {e}")
            return {
                'ml_prediction': 'N',
                'ml_approved': False,
                'ml_probability': {'approved': 0.1, 'rejected': 0.9},
                'ml_confidence': 0.9
            }
    
    def _combine_predictions(self, ml_result: Dict, risk_result: Dict, applicant_data: Dict) -> Dict:
        """Combine ML and risk assessment results"""
        
        if self.prediction_method == 'ml':
            # Use only ML prediction
            return self._format_ml_result(ml_result)
        
        elif self.prediction_method == 'realistic':
            # Use only realistic risk assessment
            return self._format_risk_result(risk_result)
        
        else:  # hybrid
            # Combine both methods with weighted decision
            return self._create_hybrid_prediction(ml_result, risk_result, applicant_data)
    
    def _format_ml_result(self, ml_result: Dict) -> Dict:
        """Format ML-only result"""
        return {
            'prediction': ml_result['ml_prediction'],
            'prediction_encoded': 1 if ml_result['ml_approved'] else 0,
            'approved': ml_result['ml_approved'],
            'probability': ml_result['ml_probability'],
            'confidence': ml_result['ml_confidence'],
            'model_name': self.model_metadata['model_name'],
            'model_f1_score': self.model_metadata['metrics']['f1_score'],
            'prediction_method': 'ml_only',
            'risk_assessment': None,
            'reason': f"ML model prediction ({self.model_metadata['model_name']})"
        }
    
    def _format_risk_result(self, risk_result: Dict) -> Dict:
        """Format risk assessment result"""
        return {
            'prediction': 'Y' if risk_result['approved'] else 'N',
            'prediction_encoded': 1 if risk_result['approved'] else 0,
            'approved': risk_result['approved'],
            'probability': {
                'approved': risk_result.get('approval_probability', 0.5),
                'rejected': 1 - risk_result.get('approval_probability', 0.5)
            },
            'confidence': risk_result['confidence'],
            'model_name': 'Realistic Risk Assessment',
            'model_f1_score': None,
            'prediction_method': 'realistic_only',
            'risk_assessment': risk_result,
            'reason': risk_result['reason'],
            'rejection_reasons': risk_result.get('rejection_reasons', []),
            'recommendations': risk_result.get('recommendations', []),
            'loan_terms': risk_result.get('loan_terms')
        }
    
    def _create_hybrid_prediction(self, ml_result: Dict, risk_result: Dict, applicant_data: Dict) -> Dict:
        """Create hybrid prediction combining ML and risk assessment"""
        
        # Weight the decisions
        ml_weight = 0.4  # ML has 40% weight
        risk_weight = 0.6  # Risk assessment has 60% weight
        
        # Calculate weighted approval probability
        ml_prob = ml_result['ml_probability']['approved'] if ml_result['ml_probability'] else 0.5
        risk_prob = risk_result.get('approval_probability', 0.5)
        
        hybrid_prob = (ml_prob * ml_weight) + (risk_prob * risk_weight)
        
        # Make final decision
        hybrid_approved = hybrid_prob > 0.5
        
        # Calculate confidence
        if abs(hybrid_prob - 0.5) > 0.3:
            confidence = 0.9
        elif abs(hybrid_prob - 0.5) > 0.15:
            confidence = 0.7
        else:
            confidence = 0.5
        
        # Generate explanation
        if hybrid_approved:
            if risk_result['approved'] and ml_result['ml_approved']:
                reason = "Both ML model and risk assessment indicate approval"
                explanation = "Strong candidate - meets both statistical and risk criteria"
            elif risk_result['approved']:
                reason = "Risk assessment indicates approval despite ML concerns"
                explanation = "Approved based on strong risk profile"
            else:
                reason = "ML model indicates approval despite risk concerns"
                explanation = "Approved with conditions - monitor closely"
        else:
            if not risk_result['approved'] and not ml_result['ml_approved']:
                reason = "Both ML model and risk assessment indicate rejection"
                explanation = "High risk - fails both statistical and risk criteria"
            elif not risk_result['approved']:
                reason = "Risk assessment indicates rejection despite ML approval"
                explanation = "Rejected due to risk factors"
            else:
                reason = "ML model indicates rejection despite acceptable risk profile"
                explanation = "Rejected based on statistical patterns"
        
        return {
            'prediction': 'Y' if hybrid_approved else 'N',
            'prediction_encoded': 1 if hybrid_approved else 0,
            'approved': hybrid_approved,
            'probability': {
                'approved': hybrid_prob,
                'rejected': 1 - hybrid_prob
            },
            'confidence': confidence,
            'model_name': f"Hybrid ({self.model_metadata['model_name'] if self.model_metadata else 'Unknown Model'} + Risk Assessment)",
            'model_f1_score': self.model_metadata['metrics']['f1_score'] if self.model_metadata and 'metrics' in self.model_metadata else 0.7,
            'prediction_method': 'hybrid',
            'risk_assessment': risk_result,
            'ml_result': ml_result,
            'reason': reason,
            'explanation': explanation,
            'rejection_reasons': risk_result.get('rejection_reasons', []) if not hybrid_approved else [],
            'recommendations': risk_result.get('recommendations', []),
            'loan_terms': risk_result.get('loan_terms') if hybrid_approved else None,
            'hybrid_weights': {'ml': ml_weight, 'risk': risk_weight}
        }
    
    def predict_batch(self, applicant_data_list: List[Dict]) -> List[Dict]:
        """
        Make enhanced predictions for multiple applicants
        
        Args:
            applicant_data_list (List[Dict]): List of applicant information
            
        Returns:
            List[Dict]: List of enhanced predictions
        """
        results = []
        
        for i, applicant_data in enumerate(applicant_data_list):
            try:
                result = self.predict_single(applicant_data)
                result['applicant_id'] = i + 1
                results.append(result)
            except Exception as e:
                self.logger.error(f"Error predicting for applicant {i+1}: {e}")
                # Create error result
                error_result = {
                    'applicant_id': i + 1,
                    'prediction': 'N',
                    'prediction_encoded': 0,
                    'approved': False,
                    'probability': {'approved': 0.0, 'rejected': 1.0},
                    'confidence': 1.0,
                    'error': str(e),
                    'reason': 'Prediction failed due to error'
                }
                results.append(error_result)
        
        return results
    
    def predict_from_csv(self, csv_path: str) -> List[Dict]:
        """
        Make predictions from a CSV file
        
        Args:
            csv_path (str): Path to CSV file
            
        Returns:
            List[Dict]: List of predictions
        """
        try:
            df = pd.read_csv(csv_path)
            applicant_data_list = df.to_dict('records')
            return self.predict_batch(applicant_data_list)
        except Exception as e:
            self.logger.error(f"Error reading CSV file: {e}")
            raise
    
    def validate_input_data(self, applicant_data: Dict) -> Tuple[bool, str]:
        """
        Validate input data for prediction
        
        Args:
            applicant_data (Dict): Applicant data to validate
            
        Returns:
            Tuple[bool, str]: (is_valid, error_message)
        """
        required_fields = [
            'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
            'Loan_Amount_Term', 'Credit_History', 'Gender', 
            'Married', 'Education', 'Self_Employed', 
            'Property_Area', 'Dependents'
        ]
        
        # Check required fields
        for field in required_fields:
            if field not in applicant_data:
                return False, f"Missing required field: {field}"
        
        # Validate numerical fields
        try:
            income = float(applicant_data['ApplicantIncome'])
            co_income = float(applicant_data['CoapplicantIncome'])
            loan_amount = float(applicant_data['LoanAmount'])
            loan_term = int(applicant_data['Loan_Amount_Term'])
            credit_history = int(applicant_data['Credit_History'])
            
            if income <= 0:
                return False, "ApplicantIncome must be positive"
            if co_income < 0:
                return False, "CoapplicantIncome cannot be negative"
            if loan_amount <= 0:
                return False, "LoanAmount must be positive"
            if loan_term <= 0:
                return False, "Loan_Amount_Term must be positive"
            if credit_history not in [0, 1]:
                return False, "Credit_History must be 0 or 1"
                
        except (ValueError, TypeError):
            return False, "Invalid numerical values"
        
        # Validate categorical fields
        valid_genders = ['Male', 'Female']
        valid_married = ['Yes', 'No']
        valid_education = ['Graduate', 'Not Graduate']
        valid_employed = ['Yes', 'No']
        valid_property = ['Urban', 'Semiurban', 'Rural']
        valid_dependents = ['0', '1', '2', '3+']
        
        if applicant_data['Gender'] not in valid_genders:
            return False, f"Gender must be one of {valid_genders}"
        if applicant_data['Married'] not in valid_married:
            return False, f"Married must be one of {valid_married}"
        if applicant_data['Education'] not in valid_education:
            return False, f"Education must be one of {valid_education}"
        if applicant_data['Self_Employed'] not in valid_employed:
            return False, f"Self_Employed must be one of {valid_employed}"
        if applicant_data['Property_Area'] not in valid_property:
            return False, f"Property_Area must be one of {valid_property}"
        if applicant_data['Dependents'] not in valid_dependents:
            return False, f"Dependents must be one of {valid_dependents}"
        
        return True, ""
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model and prediction system
        
        Returns:
            Dict: Model information
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        cv_mean = 0
        cv_std = 0
        if 'cv_results' in self.model_metadata:
            cv_mean = self.model_metadata['cv_results'].get('cv_mean', 0)
            cv_std = self.model_metadata['cv_results'].get('cv_std', 0)
        info = {
            'model_name': self.model_metadata['model_name'],
            'model_type': self.model_metadata.get('model_type', 'Unknown'),
            'number_of_features': len(self.feature_names),
            'feature_names': self.feature_names,
            'training_f1_score': self.model_metadata['metrics']['f1_score'],
            'cv_mean_f1_score': cv_mean,
            'cv_std_f1_score': cv_std,
            'training_metrics': self.model_metadata.get('metrics', {}),
            'prediction_method': self.prediction_method,
            'risk_assessment_enabled': True,
            'system_type': 'Enhanced Hybrid Predictor'
        }
        
        return info
    
    def get_feature_explanation(self) -> Dict:
        """
        Get explanations of features used for prediction
        
        Returns:
            Dict: Feature explanations
        """
        explanations = {
            'Original Features': {
                'ApplicantIncome': "Primary applicant's monthly income in dollars",
                'CoapplicantIncome': "Co-applicant's monthly income in dollars",
                'LoanAmount': "Requested loan amount in thousands of dollars",
                'Loan_Amount_Term': "Loan repayment term in months",
                'Credit_History': "Credit history score (1 = good, 0 = bad)",
                'Gender': "Applicant's gender (Male/Female)",
                'Married': "Marital status (Yes/No)",
                'Education': "Education level (Graduate/Not Graduate)",
                'Self_Employed': "Employment type (Yes = self-employed)",
                'Property_Area': "Property location (Urban/Semiurban/Rural)",
                'Dependents': "Number of financial dependents (0/1/2/3+)"
            },
            'Engineered Features': {
                'TotalIncome': "Combined income of applicant and co-applicant",
                'IncomeToLoanRatio': "Ratio of total income to loan amount",
                'DebtToIncomeRatio': "Estimated debt-to-income ratio",
                'RiskScore': "Composite risk assessment score",
                'CreditWeightedIncome': "Income weighted by credit history",
                'LoanToIncomeRatio': "Loan amount as multiple of annual income"
            },
            'Risk Assessment Factors': {
                'Credit Score': "Calculated credit score (300-850 scale)",
                'Employment Stability': "Assessment of income stability",
                'Risk Category': "Risk classification (excellent/good/fair/poor/very_poor)",
                'DTI Ratio': "Debt-to-income ratio for loan affordability",
                'LTI Ratio': "Loan-to-income ratio for loan size assessment"
            }
        }
        
        return explanations


# Maintain backward compatibility
LoanPredictor = EnhancedLoanPredictor
