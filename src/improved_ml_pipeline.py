"""
Improved ML Pipeline for Production-Grade Loan Approval System
Addresses data quality, feature engineering, model training, and calibration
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

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek

import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class ImprovedMLPipeline:
    """
    Production-grade ML pipeline with data quality checks, advanced feature engineering,
    and robust model training with calibration
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the improved ML pipeline"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=5000)
        
        # Pipeline components
        self.scaler = RobustScaler()
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.calibrated_model = None
        self.optimal_threshold = 0.5
        
        # Data quality metrics
        self.data_quality_report = {}
        self.feature_importance = {}
        
        self.logger.info("🚀 Improved ML Pipeline initialized")
    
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
    
    def analyze_data_quality(self, df: pd.DataFrame) -> Dict:
        """Comprehensive data quality analysis"""
        self.logger.info("🔍 Analyzing data quality...")
        
        quality_report = {
            'basic_info': {
                'shape': df.shape,
                'missing_values': df.isnull().sum().to_dict(),
                'duplicate_rows': df.duplicated().sum(),
                'data_types': df.dtypes.to_dict()
            },
            'target_analysis': {},
            'feature_analysis': {},
            'class_balance': {},
            'outliers': {},
            'recommendations': []
        }
        
        # Target variable analysis
        if 'Loan_Status' in df.columns:
            target_counts = df['Loan_Status'].value_counts()
            quality_report['target_analysis'] = {
                'distribution': target_counts.to_dict(),
                'approval_rate': target_counts.get('Y', 0) / len(df),
                'imbalance_ratio': target_counts.get('N', 1) / max(target_counts.get('Y', 1), 1)
            }
            
            # Class balance assessment
            approval_rate = quality_report['target_analysis']['approval_rate']
            if approval_rate < 0.3 or approval_rate > 0.7:
                quality_report['recommendations'].append("Consider class balancing techniques")
            
            if approval_rate < 0.2:
                quality_report['class_balance']['severe_imbalance'] = True
                quality_report['recommendations'].append("Severe class imbalance detected - use SMOTE or class weights")
        
        # Feature analysis
        numeric_features = df.select_dtypes(include=[np.number]).columns
        categorical_features = df.select_dtypes(include=['object']).columns
        
        for feature in numeric_features:
            if feature != 'Loan_Status':
                # Basic statistics
                stats = df[feature].describe()
                
                # Outlier detection using IQR
                Q1 = df[feature].quantile(0.25)
                Q3 = df[feature].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = df[(df[feature] < lower_bound) | (df[feature] > upper_bound)]
                
                quality_report['feature_analysis'][feature] = {
                    'type': 'numeric',
                    'stats': stats.to_dict(),
                    'outliers_count': len(outliers),
                    'outlier_percentage': len(outliers) / len(df) * 100,
                    'missing_percentage': df[feature].isnull().sum() / len(df) * 100
                }
                
                # Check for unrealistic values
                if feature == 'ApplicantIncome':
                    if (df[feature] < 1000).any() or (df[feature] > 50000).any():
                        quality_report['recommendations'].append(f"Unreasonable income values detected in {feature}")
                
                if feature == 'LoanAmount':
                    if (df[feature] < 10).any() or (df[feature] > 1000).any():
                        quality_report['recommendations'].append(f"Unreasonable loan amounts detected in {feature}")
        
        for feature in categorical_features:
            quality_report['feature_analysis'][feature] = {
                'type': 'categorical',
                'unique_values': df[feature].nunique(),
                'value_counts': df[feature].value_counts().to_dict(),
                'missing_percentage': df[feature].isnull().sum() / len(df) * 100
            }
        
        self.data_quality_report = quality_report
        self.logger.info(f"✅ Data quality analysis completed - {len(quality_report['recommendations'])} recommendations")
        
        return quality_report
    
    def create_realistic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create realistic financial features"""
        self.logger.info("🔧 Creating realistic financial features...")
        
        df_enhanced = df.copy()
        
        # Ensure numeric columns are properly typed
        numeric_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
        for col in numeric_cols:
            if col in df_enhanced.columns:
                df_enhanced[col] = pd.to_numeric(df_enhanced[col], errors='coerce')
        
        # 1. Debt-to-Income Ratio (DTI)
        if 'ApplicantIncome' in df_enhanced.columns and 'LoanAmount' in df_enhanced.columns:
            # Calculate monthly loan payment (assuming 10% annual interest)
            monthly_rate = 0.10 / 12
            if 'Loan_Amount_Term' in df_enhanced.columns:
                months = df_enhanced['Loan_Amount_Term'].fillna(360)
            else:
                months = 360
            
            # Avoid division by zero
            monthly_income = df_enhanced['ApplicantIncome'].fillna(0) / 12
            monthly_payment = (df_enhanced['LoanAmount'] * 1000 * monthly_rate * 
                             (1 + monthly_rate) ** months) / ((1 + monthly_rate) ** months - 1)
            
            df_enhanced['debt_to_income_ratio'] = np.where(
                monthly_income > 0,
                monthly_payment / monthly_income,
                np.nan
            )
            
            # Cap DTI at reasonable values
            df_enhanced['debt_to_income_ratio'] = df_enhanced['debt_to_income_ratio'].clip(0, 2)
        
        # 2. Loan-to-Income Ratio
        if 'ApplicantIncome' in df_enhanced.columns and 'LoanAmount' in df_enhanced.columns:
            annual_income = df_enhanced['ApplicantIncome'].fillna(0)
            loan_amount = df_enhanced['LoanAmount'].fillna(0) * 1000
            
            df_enhanced['loan_to_income_ratio'] = np.where(
                annual_income > 0,
                loan_amount / annual_income,
                np.nan
            )
            
            # Cap at reasonable values
            df_enhanced['loan_to_income_ratio'] = df_enhanced['loan_to_income_ratio'].clip(0, 10)
        
        # 3. Total Income (Applicant + Coapplicant)
        if 'ApplicantIncome' in df_enhanced.columns and 'CoapplicantIncome' in df_enhanced.columns:
            df_enhanced['total_income'] = (df_enhanced['ApplicantIncome'].fillna(0) + 
                                          df_enhanced['CoapplicantIncome'].fillna(0))
        
        # 4. Credit Utilization (estimated)
        if 'LoanAmount' in df_enhanced.columns:
            # Assume credit limit is 3x annual income (banking industry standard)
            if 'total_income' in df_enhanced.columns:
                estimated_credit_limit = df_enhanced['total_income'] * 3
                current_loan_amount = df_enhanced['LoanAmount'] * 1000
                
                df_enhanced['credit_utilization'] = np.where(
                    estimated_credit_limit > 0,
                    current_loan_amount / estimated_credit_limit,
                    np.nan
                )
                
                df_enhanced['credit_utilization'] = df_enhanced['credit_utilization'].clip(0, 1)
        
        # 5. Employment Stability Score
        if 'Self_Employed' in df_enhanced.columns:
            df_enhanced['employment_stability_score'] = np.where(
                df_enhanced['Self_Employed'] == 'No',
                0.8,  # Higher stability for employed
                0.5   # Lower stability for self-employed
            )
            
            # Adjust based on income level
            if 'total_income' in df_enhanced.columns:
                high_income = df_enhanced['total_income'] > df_enhanced['total_income'].median()
                df_enhanced['employment_stability_score'] = np.where(
                    high_income,
                    df_enhanced['employment_stability_score'] + 0.1,
                    df_enhanced['employment_stability_score']
                )
                df_enhanced['employment_stability_score'] = df_enhanced['employment_stability_score'].clip(0, 1)
        
        # 6. Financial Risk Score (0-1, higher is better)
        risk_factors = []
        
        # Credit history factor
        if 'Credit_History' in df_enhanced.columns:
            credit_factor = df_enhanced['Credit_History'].fillna(0)
            risk_factors.append(credit_factor * 0.3)  # 30% weight
        
        # Income stability factor
        if 'employment_stability_score' in df_enhanced.columns:
            employment_factor = df_enhanced['employment_stability_score']
            risk_factors.append(employment_factor * 0.2)  # 20% weight
        
        # DTI factor (lower DTI is better)
        if 'debt_to_income_ratio' in df_enhanced.columns:
            dti_factor = 1 - np.clip(df_enhanced['debt_to_income_ratio'].fillna(0.5), 0, 1)
            risk_factors.append(dti_factor * 0.3)  # 30% weight
        
        # Loan amount factor (moderate loans are better)
        if 'loan_to_income_ratio' in df_enhanced.columns:
            loan_factor = np.where(
                df_enhanced['loan_to_income_ratio'] < 3,
                1.0,
                np.where(
                    df_enhanced['loan_to_income_ratio'] < 5,
                    0.7,
                    0.4
                )
            )
            risk_factors.append(loan_factor * 0.2)  # 20% weight
        
        if risk_factors:
            df_enhanced['financial_risk_score'] = sum(risk_factors)
        else:
            df_enhanced['financial_risk_score'] = 0.5  # Default neutral score
        
        self.logger.info(f"✅ Created {len([col for col in df_enhanced.columns if col not in df.columns])} realistic features")
        
        return df_enhanced
    
    def handle_class_imbalance(self, X, y, method='smote'):
        """Handle class imbalance using various techniques"""
        self.logger.info(f"⚖️ Handling class imbalance using {method}...")
        
        original_shape = X.shape
        
        if method == 'smote':
            sampler = SMOTE(random_state=42)
            X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        elif method == 'undersample':
            sampler = RandomUnderSampler(random_state=42)
            X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        elif method == 'smote_tomek':
            sampler = SMOTETomek(random_state=42)
            X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        elif method == 'class_weight':
            # Return original data, but use class weights in training
            return X, y
        
        else:
            self.logger.warning(f"Unknown imbalance method: {method}")
            return X, y
        
        self.logger.info(f"✅ Class imbalance handled: {original_shape[0]} → {X_resampled.shape[0]} samples")
        
        return X_resampled, y_resampled
    
    def define_models(self):
        """Define models with proper hyperparameters for realistic loan approval"""
        self.logger.info("🤖 Defining models with realistic hyperparameters...")
        
        self.models = {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42, class_weight='balanced'),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 15, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2']
                }
            },
            
            'XGBoost': {
                'model': xgb.XGBClassifier(random_state=42, eval_metric='logloss', use_label_encoder=False),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0],
                    'colsample_bytree': [0.8, 0.9, 1.0],
                    'scale_pos_weight': [1, 2, 3]  # Handle class imbalance
                }
            },
            
            'LightGBM': {
                'model': lgb.LGBMClassifier(random_state=42, verbose=-1),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0],
                    'colsample_bytree': [0.8, 0.9, 1.0],
                    'scale_pos_weight': [1, 2, 3]
                }
            },
            
            'LogisticRegression': {
                'model': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
                'params': {
                    'C': [0.1, 1.0, 10.0],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga']
                }
            },
            
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0]
                }
            }
        }
        
        self.logger.info(f"✅ Defined {len(self.models)} models for training")
    
    def train_models_with_cv(self, X_train, y_train, X_val, y_val, imbalance_method='smote'):
        """Train models with cross-validation and hyperparameter tuning"""
        self.logger.info("🏋️ Training models with cross-validation...")
        
        # Handle class imbalance
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(X_train, y_train, imbalance_method)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train_balanced)
        X_val_scaled = self.scaler.transform(X_val)
        
        results = {}
        
        for name, model_config in self.models.items():
            self.logger.info(f"   Training {name}...")
            
            try:
                # Hyperparameter tuning
                if imbalance_method == 'class_weight' and 'scale_pos_weight' in model_config['params']:
                    # Calculate scale_pos_weight for class imbalance
                    pos_weight = len(y_train_balanced[y_train_balanced == 0]) / len(y_train_balanced[y_train_balanced == 1])
                    model_config['params']['scale_pos_weight'] = [pos_weight]
                
                # Use RandomizedSearchCV for efficiency
                search = RandomizedSearchCV(
                    model_config['model'],
                    model_config['params'],
                    n_iter=20,  # Reduced for efficiency
                    cv=5,
                    scoring='f1',
                    random_state=42,
                    n_jobs=-1
                )
                
                search.fit(X_train_scaled, y_train_balanced)
                
                # Best model
                best_model = search.best_estimator_
                
                # Validation predictions
                y_val_pred = best_model.predict(X_val_scaled)
                y_val_proba = best_model.predict_proba(X_val_scaled)[:, 1]
                
                # Calculate metrics
                metrics = {
                    'accuracy': accuracy_score(y_val, y_val_pred),
                    'precision': precision_score(y_val, y_val_pred),
                    'recall': recall_score(y_val, y_val_pred),
                    'f1_score': f1_score(y_val, y_val_pred),
                    'roc_auc': roc_auc_score(y_val, y_val_proba),
                    'best_params': search.best_params_,
                    'cv_score': search.best_score_
                }
                
                results[name] = metrics
                
                # Store feature importance if available
                if hasattr(best_model, 'feature_importances_'):
                    self.feature_importance[name] = dict(zip(X_train.columns, best_model.feature_importances_))
                
                self.logger.info(f"   ✅ {name}: F1={metrics['f1_score']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}")
                
            except Exception as e:
                self.logger.error(f"   ❌ Error training {name}: {e}")
                continue
        
        # Select best model
        if results:
            best_model_name = max(results.keys(), key=lambda x: results[x]['f1_score'])
            self.best_model_name = best_model_name
            
            # Retrain best model on full training data
            best_config = self.models[best_model_name]
            self.best_model = best_config['model']
            
            # Apply best parameters
            if 'best_params' in results[best_model_name]:
                self.best_model.set_params(**results[best_model_name]['best_params'])
            
            self.best_model.fit(X_train_scaled, y_train_balanced)
            
            self.logger.info(f"🏆 Best model: {best_model_name} (F1: {results[best_model_name]['f1_score']:.4f})")
        
        return results
    
    def calibrate_model(self, X_val, y_val):
        """Calibrate the best model for better probability estimates"""
        if self.best_model is None:
            self.logger.warning("⚠️ No model to calibrate")
            return
        
        self.logger.info("🎯 Calibrating model probabilities...")
        
        # Scale validation data
        X_val_scaled = self.scaler.transform(X_val)
        
        # Calibrate using isotonic regression
        calibrated = CalibratedClassifierCV(self.best_model, method='isotonic', cv='prefit')
        calibrated.fit(X_val_scaled, y_val)
        
        self.calibrated_model = calibrated
        
        # Find optimal threshold
        y_val_proba = calibrated.predict_proba(X_val_scaled)[:, 1]
        
        # Test different thresholds
        thresholds = np.arange(0.3, 0.8, 0.05)
        best_threshold = 0.5
        best_f1 = 0
        
        for threshold in thresholds:
            y_pred = (y_val_proba >= threshold).astype(int)
            f1 = f1_score(y_val, y_pred)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        self.optimal_threshold = best_threshold
        
        self.logger.info(f"✅ Model calibrated - Optimal threshold: {best_threshold:.3f}")
    
    def evaluate_final_model(self, X_test, y_test):
        """Evaluate the final calibrated model"""
        if self.calibrated_model is None:
            self.logger.warning("⚠️ No calibrated model to evaluate")
            return {}
        
        self.logger.info("📊 Evaluating final model...")
        
        # Scale test data
        X_test_scaled = self.scaler.transform(X_test)
        
        # Predictions
        y_pred_proba = self.calibrated_model.predict_proba(X_test_scaled)[:, 1]
        y_pred = (y_pred_proba >= self.optimal_threshold).astype(int)
        
        # Metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'optimal_threshold': self.optimal_threshold
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        self.logger.info(f"📊 Final Model Performance:")
        self.logger.info(f"   Accuracy: {metrics['accuracy']:.4f}")
        self.logger.info(f"   Precision: {metrics['precision']:.4f}")
        self.logger.info(f"   Recall: {metrics['recall']:.4f}")
        self.logger.info(f"   F1 Score: {metrics['f1_score']:.4f}")
        self.logger.info(f"   ROC AUC: {metrics['roc_auc']:.4f}")
        self.logger.info(f"   Threshold: {metrics['optimal_threshold']:.3f}")
        
        return metrics
    
    def run_complete_pipeline(self, use_realistic_data=True, imbalance_method='smote'):
        """Run the complete improved ML pipeline"""
        self.logger.info("🚀 STARTING IMPROVED ML PIPELINE...")
        total_start_time = time.time()
        
        # 1. Load and analyze data
        if use_realistic_data:
            self.logger.info("📊 Generating realistic dataset...")
            df = self.data_generator.generate_realistic_dataset()
        else:
            # Load existing data
            data_path = self.config['data']['raw_data_path']
            df = pd.read_csv(data_path)
        
        # Data quality analysis
        quality_report = self.analyze_data_quality(df)
        
        # 2. Enhanced preprocessing and feature engineering
        self.logger.info("🔧 Preprocessing and feature engineering...")
        
        # Basic preprocessing
        df_processed = self.preprocessor.preprocess_data(df)
        if 'Loan_ID' in df_processed.columns:
            df_processed = df_processed.drop('Loan_ID', axis=1)
        
        # Enhanced feature engineering
        df_enhanced = self.create_realistic_features(df_processed)
        
        # Standard feature engineering
        df_featured = self.engineer.engineer_features(df_enhanced)
        
        # 3. Prepare data
        X = df_featured.drop('Loan_Status', axis=1)
        y = df_featured['Loan_Status']
        
        # Clean data
        X = X.fillna(X.median())
        mask = ~X.isna().any(axis=1)
        X = X[mask]
        y = y[mask]
        
        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
        
        self.logger.info(f"📊 Data split - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        
        # 4. Model training
        self.define_models()
        training_results = self.train_models_with_cv(X_train, y_train, X_val, y_val, imbalance_method)
        
        # 5. Model calibration
        self.calibrate_model(X_val, y_val)
        
        # 6. Final evaluation
        final_metrics = self.evaluate_final_model(X_test, y_test)
        
        total_time = time.time() - total_start_time
        
        # 7. Save results
        results = {
            'pipeline_summary': {
                'data_quality_report': quality_report,
                'training_results': training_results,
                'final_metrics': final_metrics,
                'best_model_name': self.best_model_name,
                'optimal_threshold': self.optimal_threshold,
                'feature_importance': self.feature_importance,
                'processing_time': total_time
            }
        }
        
        # Save models and artifacts
        self.save_pipeline_artifacts(results)
        
        self.logger.info(f"\n🎊 IMPROVED ML PIPELINE COMPLETED!")
        self.logger.info(f"⏱️ Total time: {total_time:.2f} seconds")
        self.logger.info(f"🏆 Best model: {self.best_model_name}")
        self.logger.info(f"🎯 Final F1 Score: {final_metrics.get('f1_score', 0):.4f}")
        self.logger.info(f"📈 Final ROC AUC: {final_metrics.get('roc_auc', 0):.4f}")
        
        return results
    
    def save_pipeline_artifacts(self, results):
        """Save models and pipeline artifacts"""
        os.makedirs('models/improved_pipeline', exist_ok=True)
        
        # Save calibrated model
        if self.calibrated_model:
            joblib.dump(self.calibrated_model, 'models/improved_pipeline/calibrated_model.pkl')
        
        # Save scaler
        joblib.dump(self.scaler, 'models/improved_pipeline/scaler.pkl')
        
        # Save results
        with open('models/improved_pipeline/pipeline_results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        self.logger.info("💾 Pipeline artifacts saved to models/improved_pipeline/")


if __name__ == "__main__":
    # Run the improved ML pipeline
    pipeline = ImprovedMLPipeline()
    
    print("🚀 STARTING IMPROVED ML PIPELINE FOR PRODUCTION!")
    
    # Run complete pipeline
    results = pipeline.run_complete_pipeline(use_realistic_data=True, imbalance_method='smote')
    
    print(f"\n🎊 IMPROVED ML PIPELINE COMPLETED!")
    
    # Display results
    if 'pipeline_summary' in results:
        summary = results['pipeline_summary']
        
        print(f"🏆 Best Model: {summary['best_model_name']}")
        print(f"🎯 Optimal Threshold: {summary['optimal_threshold']:.3f}")
        
        if 'final_metrics' in summary:
            metrics = summary['final_metrics']
            print(f"\n📊 FINAL MODEL PERFORMANCE:")
            print(f"   Accuracy: {metrics.get('accuracy', 0):.4f}")
            print(f"   Precision: {metrics.get('precision', 0):.4f}")
            print(f"   Recall: {metrics.get('recall', 0):.4f}")
            print(f"   F1 Score: {metrics.get('f1_score', 0):.4f}")
            print(f"   ROC AUC: {metrics.get('roc_auc', 0):.4f}")
        
        if 'data_quality_report' in summary:
            quality = summary['data_quality_report']
            if 'recommendations' in quality:
                print(f"\n💡 DATA QUALITY RECOMMENDATIONS:")
                for rec in quality['recommendations']:
                    print(f"   • {rec}")
    
    print(f"\n💾 Results saved to models/improved_pipeline/")
    print(f"🚀 Production-ready ML pipeline completed!")
