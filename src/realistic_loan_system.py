"""
Realistic Loan Approval System
Production-grade ML system with proper business logic and realistic predictions
"""

import pandas as pd
import numpy as np
import joblib
import yaml
import logging
import os
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class RealisticLoanSystem:
    """
    Production-grade loan approval system with realistic business rules
    and proper ML predictions
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the realistic loan system"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=3000)
        
        # System components
        self.scaler = RobustScaler()
        self.model = None
        self.calibrated_model = None
        self.optimal_threshold = 0.65  # Conservative threshold for loans
        
        # Business rules
        self.business_rules = {
            'min_credit_score': 450,
            'max_dti_ratio': 0.75,
            'min_income': 15000,  # Annual
            'max_loan_to_income': 5.0,
            'auto_approve_score': 780,
            'auto_reject_score': 400
        }
        
        self.logger.info("🏦 Realistic Loan System initialized")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        try:
            if not os.path.isabs(config_path):
                config_path = os.path.join(os.path.dirname(__file__), '..', config_path)
            
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            print(f"Error loading config: {e}")
            return {}
    
    def _setup_logger(self):
        """Setup logging configuration"""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        logging.basicConfig(level=log_level, format=log_format)
        return logging.getLogger(__name__)
    
    def create_realistic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create realistic financial features"""
        self.logger.info("🔧 Creating realistic financial features...")
        
        df_enhanced = df.copy()
        
        # Ensure numeric columns
        numeric_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
        for col in numeric_cols:
            if col in df_enhanced.columns:
                df_enhanced[col] = pd.to_numeric(df_enhanced[col], errors='coerce')
        
        # 1. Total Income
        if 'ApplicantIncome' in df_enhanced.columns and 'CoapplicantIncome' in df_enhanced.columns:
            df_enhanced['TotalIncome'] = (df_enhanced['ApplicantIncome'].fillna(0) + 
                                          df_enhanced['CoapplicantIncome'].fillna(0))
        
        # 2. Debt-to-Income Ratio
        if 'TotalIncome' in df_enhanced.columns and 'LoanAmount' in df_enhanced.columns:
            # Estimate monthly payment (10% annual interest)
            monthly_rate = 0.10 / 12
            months = df_enhanced['Loan_Amount_Term'].fillna(360)
            monthly_income = df_enhanced['TotalIncome'] / 12
            
            # Monthly payment calculation
            loan_amount = df_enhanced['LoanAmount'] * 1000
            monthly_payment = (loan_amount * monthly_rate * 
                             (1 + monthly_rate) ** months) / ((1 + monthly_rate) ** months - 1)
            
            df_enhanced['DTI_Ratio'] = np.where(monthly_income > 0, monthly_payment / monthly_income, 0.5)
            df_enhanced['DTI_Ratio'] = df_enhanced['DTI_Ratio'].clip(0, 2)
        
        # 3. Loan-to-Income Ratio
        if 'TotalIncome' in df_enhanced.columns and 'LoanAmount' in df_enhanced.columns:
            annual_income = df_enhanced['TotalIncome']
            loan_amount = df_enhanced['LoanAmount'] * 1000
            df_enhanced['LTI_Ratio'] = np.where(annual_income > 0, loan_amount / annual_income, 2)
            df_enhanced['LTI_Ratio'] = df_enhanced['LTI_Ratio'].clip(0, 10)
        
        # 4. Credit Utilization (estimated)
        if 'TotalIncome' in df_enhanced.columns and 'LoanAmount' in df_enhanced.columns:
            credit_limit = df_enhanced['TotalIncome'] * 3  # 3x income rule
            current_loan = df_enhanced['LoanAmount'] * 1000
            df_enhanced['Credit_Utilization'] = np.where(credit_limit > 0, current_loan / credit_limit, 0.3)
            df_enhanced['Credit_Utilization'] = df_enhanced['Credit_Utilization'].clip(0, 1)
        
        # 5. Employment Stability Score
        if 'Self_Employed' in df_enhanced.columns:
            df_enhanced['Employment_Stability'] = np.where(
                df_enhanced['Self_Employed'] == 'No', 0.8, 0.5
            )
        
        # 6. Financial Risk Score (0-1, higher is better)
        risk_score = 0.5  # Base score
        
        # Credit history factor
        if 'Credit_History' in df_enhanced.columns:
            risk_score += df_enhanced['Credit_History'].fillna(0) * 0.3
        
        # DTI factor (lower is better)
        if 'DTI_Ratio' in df_enhanced.columns:
            risk_score += (1 - np.clip(df_enhanced['DTI_Ratio'], 0, 1)) * 0.2
        
        # Employment factor
        if 'Employment_Stability' in df_enhanced.columns:
            risk_score += df_enhanced['Employment_Stability'] * 0.2
        
        df_enhanced['Financial_Risk_Score'] = np.clip(risk_score, 0, 1)
        
        self.logger.info(f"✅ Created realistic features")
        return df_enhanced
    
    def apply_business_rules(self, applicant_data: Dict) -> Tuple[bool, str]:
        """Apply business rules for automatic approval/rejection"""
        
        # Extract key metrics
        credit_score = applicant_data.get('Credit_History', 0) * 850  # Convert to 0-850 scale
        dti_ratio = applicant_data.get('DTI_Ratio', 0.5)
        total_income = applicant_data.get('TotalIncome', 20000)
        lti_ratio = applicant_data.get('LTI_Ratio', 2)
        
        # Auto-approve conditions
        if credit_score >= self.business_rules['auto_approve_score']:
            if dti_ratio < 0.3 and lti_ratio < 2:
                return True, "Auto-approved: Excellent credit score and low debt ratios"
        
        # Auto-reject conditions
        if credit_score < self.business_rules['auto_reject_score']:
            return False, "Auto-rejected: Very poor credit score"
        
        if dti_ratio > self.business_rules['max_dti_ratio']:
            return False, f"Auto-rejected: DTI ratio {dti_ratio:.2f} exceeds maximum {self.business_rules['max_dti_ratio']}"
        
        if total_income < self.business_rules['min_income']:
            return False, f"Auto-rejected: Income ${total_income:,.0f} below minimum ${self.business_rules['min_income']:,.0f}"
        
        if lti_ratio > self.business_rules['max_loan_to_income']:
            return False, f"Auto-rejected: Loan-to-income ratio {lti_ratio:.1f} exceeds maximum {self.business_rules['max_loan_to_income']}"
        
        # If no automatic decision, proceed to ML
        return None, "Proceed to ML evaluation"
    
    def train_realistic_model(self):
        """Train a realistic model for loan approval"""
        self.logger.info("🏋️ Training realistic loan approval model...")
        
        # Generate realistic dataset
        df = self.data_generator.generate_realistic_dataset()
        
        # Preprocess and engineer features
        df_processed = self.preprocessor.preprocess_data(df)
        if 'Loan_ID' in df_processed.columns:
            df_processed = df_processed.drop('Loan_ID', axis=1)
        
        df_enhanced = self.create_realistic_features(df_processed)
        df_featured = self.engineer.engineer_features(df_enhanced)
        
        # Prepare data
        X = df_featured.drop('Loan_Status', axis=1)
        y = df_featured['Loan_Status']
        
        # Clean data
        X = X.fillna(X.median())
        mask = ~X.isna().any(axis=1)
        X = X[mask]
        y = y[mask]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model with class weights for imbalance
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42
        )
        
        model.fit(X_train_scaled, y_train)
        
        # Calibrate model
        calibrated = CalibratedClassifierCV(model, method='isotonic', cv='prefit')
        calibrated.fit(X_train_scaled, y_train)
        
        self.model = model
        self.calibrated_model = calibrated
        
        # Evaluate
        y_pred_proba = calibrated.predict_proba(X_test_scaled)[:, 1]
        y_pred = (y_pred_proba >= self.optimal_threshold).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        self.logger.info(f"✅ Model trained - F1: {metrics['f1_score']:.4f}, ROC-AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def predict_loan_approval(self, applicant_data: Dict) -> Dict:
        """Make a realistic loan approval prediction"""
        
        # Apply business rules first
        rule_decision, rule_reason = self.apply_business_rules(applicant_data)
        
        if rule_decision is not None:
            return {
                'approved': rule_decision,
                'probability': 0.95 if rule_decision else 0.05,
                'reason': rule_reason,
                'method': 'business_rules',
                'risk_score': applicant_data.get('Financial_Risk_Score', 0.5)
            }
        
        # If no rule decision, use ML model
        if self.calibrated_model is None:
            return {
                'approved': False,
                'probability': 0.1,
                'reason': 'Model not trained',
                'method': 'error',
                'risk_score': 0.1
            }
        
        try:
            # Prepare data
            df_input = pd.DataFrame([applicant_data])
            df_processed = self.preprocessor.preprocess_data(df_input)
            if 'Loan_ID' in df_processed.columns:
                df_processed = df_processed.drop('Loan_ID', axis=1)
            
            df_enhanced = self.create_realistic_features(df_processed)
            df_featured = self.engineer.engineer_features(df_enhanced)
            
            X = df_featured.drop('Loan_Status', axis=1, errors='ignore')
            X = X.fillna(X.median())
            
            # Align features with training data
            if hasattr(self.model, 'feature_names_in_'):
                for feature in self.model.feature_names_in_:
                    if feature not in X.columns:
                        X[feature] = 0
                X = X[self.model.feature_names_in_]
            
            # Scale and predict
            X_scaled = self.scaler.transform(X)
            probability = self.calibrated_model.predict_proba(X_scaled)[0, 1]
            approved = probability >= self.optimal_threshold
            
            # Generate explanation
            risk_score = applicant_data.get('Financial_Risk_Score', 0.5)
            
            if approved:
                reason = f"ML approval: Probability {probability:.3f} >= threshold {self.optimal_threshold}"
            else:
                reason = f"ML rejection: Probability {probability:.3f} < threshold {self.optimal_threshold}"
            
            return {
                'approved': approved,
                'probability': probability,
                'reason': reason,
                'method': 'ml_model',
                'risk_score': risk_score,
                'threshold_used': self.optimal_threshold
            }
            
        except Exception as e:
            self.logger.error(f"Error in prediction: {e}")
            return {
                'approved': False,
                'probability': 0.1,
                'reason': f'Prediction error: {str(e)}',
                'method': 'error',
                'risk_score': 0.1
            }
    
    def test_realistic_scenarios(self):
        """Test with realistic loan scenarios"""
        self.logger.info("🧪 Testing realistic loan scenarios...")
        
        scenarios = [
            # Excellent candidate
            {
                'name': 'High Income, Excellent Credit',
                'data': {
                    'ApplicantIncome': 12000,
                    'CoapplicantIncome': 8000,
                    'LoanAmount': 200,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 1,
                    'Gender': 'Male',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Urban',
                    'Dependents': '1'
                },
                'expected': True
            },
            
            # Risky candidate
            {
                'name': 'Low Income, Poor Credit',
                'data': {
                    'ApplicantIncome': 2000,
                    'CoapplicantIncome': 0,
                    'LoanAmount': 300,
                    'Loan_Amount_Term': 360,
                    'Credit_History': 0,
                    'Gender': 'Male',
                    'Married': 'No',
                    'Education': 'Not Graduate',
                    'Self_Employed': 'Yes',
                    'Property_Area': 'Rural',
                    'Dependents': '3+'
                },
                'expected': False
            },
            
            # Moderate candidate
            {
                'name': 'Moderate Income, Average Credit',
                'data': {
                    'ApplicantIncome': 5000,
                    'CoapplicantIncome': 2000,
                    'LoanAmount': 150,
                    'Loan_Amount_Term': 240,
                    'Credit_History': 1,
                    'Gender': 'Female',
                    'Married': 'Yes',
                    'Education': 'Graduate',
                    'Self_Employed': 'No',
                    'Property_Area': 'Semiurban',
                    'Dependents': '1'
                },
                'expected': None  # ML decision
            }
        ]
        
        results = []
        
        for scenario in scenarios:
            prediction = self.predict_loan_approval(scenario['data'])
            
            result = {
                'scenario': scenario['name'],
                'expected': scenario['expected'],
                'predicted': prediction['approved'],
                'probability': prediction['probability'],
                'method': prediction['method'],
                'reason': prediction['reason'],
                'risk_score': prediction['risk_score'],
                'correct': scenario['expected'] is None or prediction['approved'] == scenario['expected']
            }
            
            results.append(result)
            
            status = "✅" if result['correct'] else "❌"
            self.logger.info(f"{status} {scenario['name']}: {prediction['approved']} ({prediction['method']})")
        
        # Calculate accuracy
        if results:
            accuracy = sum(1 for r in results if r['correct']) / len(results)
            self.logger.info(f"📊 Scenario accuracy: {accuracy:.2%}")
        
        return results
    
    def save_system(self):
        """Save the trained system"""
        os.makedirs('models/realistic_system', exist_ok=True)
        
        if self.calibrated_model:
            joblib.dump(self.calibrated_model, 'models/realistic_system/model.pkl')
        
        joblib.dump(self.scaler, 'models/realistic_system/scaler.pkl')
        
        # Save business rules and threshold
        system_config = {
            'business_rules': self.business_rules,
            'optimal_threshold': self.optimal_threshold,
            'version': '1.0'
        }
        
        with open('models/realistic_system/config.json', 'w') as f:
            json.dump(system_config, f, indent=2)
        
        self.logger.info("💾 Realistic loan system saved")
    
    def run_complete_system(self):
        """Run the complete realistic loan system"""
        self.logger.info("🚀 STARTING REALISTIC LOAN APPROVAL SYSTEM...")
        
        start_time = time.time()
        
        # 1. Train model
        metrics = self.train_realistic_model()
        
        # 2. Test scenarios
        scenario_results = self.test_realistic_scenarios()
        
        # 3. Save system
        self.save_system()
        
        total_time = time.time() - start_time
        
        self.logger.info(f"\n🎊 REALISTIC LOAN SYSTEM COMPLETED!")
        self.logger.info(f"⏱️ Total time: {total_time:.2f} seconds")
        self.logger.info(f"📊 Model F1 Score: {metrics['f1_score']:.4f}")
        self.logger.info(f"📈 Model ROC AUC: {metrics['roc_auc']:.4f}")
        
        return {
            'training_metrics': metrics,
            'scenario_results': scenario_results,
            'processing_time': total_time
        }


if __name__ == "__main__":
    # Run the realistic loan system
    system = RealisticLoanSystem()
    
    print("🏦 STARTING REALISTIC LOAN APPROVAL SYSTEM!")
    
    # Run complete system
    results = system.run_complete_system()
    
    print(f"\n🎊 REALISTIC LOAN SYSTEM COMPLETED!")
    
    # Display results
    if 'training_metrics' in results:
        metrics = results['training_metrics']
        print(f"\n📊 TRAINING METRICS:")
        print(f"   Accuracy: {metrics['accuracy']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall: {metrics['recall']:.4f}")
        print(f"   F1 Score: {metrics['f1_score']:.4f}")
        print(f"   ROC AUC: {metrics['roc_auc']:.4f}")
    
    if 'scenario_results' in results:
        print(f"\n🧪 SCENARIO TESTS:")
        for result in results['scenario_results']:
            status = "✅" if result['correct'] else "❌"
            print(f"   {status} {result['scenario']}: {result['predicted']} ({result['method']})")
    
    print(f"\n💾 System saved to models/realistic_system/")
    print(f"🚀 Production-ready loan approval system completed!")
