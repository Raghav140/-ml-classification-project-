"""
Advanced Model Training Module for Loan Approval Predictor
Implements sophisticated ML models with proper hyperparameter tuning and ensemble methods
"""

import pandas as pd
import numpy as np
import joblib
import yaml
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class AdvancedModelTrainer:
    """
    Advanced model trainer with ensemble methods and hyperparameter tuning
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize the advanced model trainer
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator()
        
        # Models dictionary
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        
        # Training data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        
        self.logger.info("Advanced model trainer initialized")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        try:
            # Adjust path to be relative to project root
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
    
    def load_and_prepare_data(self, use_realistic_data=True):
        """
        Load and prepare training data
        
        Args:
            use_realistic_data (bool): Whether to use realistic generated data
        """
        self.logger.info("Loading and preparing training data...")
        
        if use_realistic_data:
            # Generate realistic training data
            self.logger.info("Generating realistic training data...")
            self.data_generator = RealisticDataGenerator(num_samples=2000)
            df = self.data_generator.generate_realistic_dataset()
            
            # Save realistic data
            df.to_csv('data/realistic_training_data.csv', index=False)
            self.logger.info("Realistic training data saved")
        else:
            # Load original data
            data_path = self.config['data']['raw_data_path']
            df = pd.read_csv(data_path)
        
        self.logger.info(f"Dataset shape: {df.shape}")
        self.logger.info(f"Target distribution:\n{df['Loan_Status'].value_counts(normalize=True)}")
        
        # Preprocess data
        df_processed = self.preprocessor.preprocess_data(df)
        
        # Remove any non-numeric columns that might interfere with ML
        if 'Loan_ID' in df_processed.columns:
            df_processed = df_processed.drop('Loan_ID', axis=1)
        
        # Feature engineering
        df_featured = self.engineer.engineer_features(df_processed)
        
        # Prepare features and target
        X = df_featured.drop('Loan_Status', axis=1)
        y = df_featured['Loan_Status']
        
        self.feature_names = X.columns.tolist()
        
        # Split data
        test_size = self.config['data']['test_size']
        random_state = self.config['data']['random_state']
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        self.logger.info(f"Training set shape: {self.X_train.shape}")
        self.logger.info(f"Test set shape: {self.X_test.shape}")
        self.logger.info(f"Feature count: {len(self.feature_names)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def define_models(self):
        """Define advanced models with hyperparameter grids"""
        
        # Random Forest with hyperparameters
        rf_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2'],
            'class_weight': ['balanced']
        }
        
        # Gradient Boosting with hyperparameters
        gb_params = {
            'n_estimators': [100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 0.9, 1.0],
            'min_samples_split': [2, 5]
        }
        
        # XGBoost with hyperparameters
        xgb_params = {
            'n_estimators': [100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9],
            'scale_pos_weight': [1, 2]  # Handle class imbalance
        }
        
        # LightGBM with hyperparameters
        lgb_params = {
            'n_estimators': [100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9],
            'scale_pos_weight': [1, 2]
        }
        
        # SVM with hyperparameters
        svm_params = {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto'],
            'probability': [True]
        }
        
        # Logistic Regression with hyperparameters
        lr_params = {
            'C': [0.1, 1, 10],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga'],
            'class_weight': ['balanced'],
            'max_iter': [1000]
        }
        
        self.models = {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42),
                'params': rf_params
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': gb_params
            },
            'XGBoost': {
                'model': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
                'params': xgb_params
            },
            'LightGBM': {
                'model': lgb.LGBMClassifier(random_state=42, verbose=-1),
                'params': lgb_params
            },
            'SVM': {
                'model': SVC(random_state=42),
                'params': svm_params
            },
            'LogisticRegression': {
                'model': LogisticRegression(random_state=42),
                'params': lr_params
            }
        }
        
        self.logger.info(f"Defined {len(self.models)} advanced models")
    
    def train_models_with_hyperparameter_tuning(self):
        """Train all models with hyperparameter tuning"""
        self.logger.info("Starting hyperparameter tuning for all models...")
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        results = {}
        
        for model_name, model_info in self.models.items():
            self.logger.info(f"Training {model_name}...")
            
            try:
                # Perform grid search with cross-validation
                grid_search = GridSearchCV(
                    model_info['model'],
                    model_info['params'],
                    cv=cv,
                    scoring='f1',
                    n_jobs=-1,
                    verbose=0
                )
                
                grid_search.fit(self.X_train, self.y_train)
                
                # Get best model
                best_model = grid_search.best_estimator_
                best_params = grid_search.best_params_
                best_score = grid_search.best_score_
                
                # Evaluate on test set
                y_pred = best_model.predict(self.X_test)
                test_f1 = f1_score(self.y_test, y_pred)
                test_accuracy = accuracy_score(self.y_test, y_pred)
                
                results[model_name] = {
                    'model': best_model,
                    'best_params': best_params,
                    'cv_score': best_score,
                    'test_f1': test_f1,
                    'test_accuracy': test_accuracy,
                    'classification_report': classification_report(self.y_test, y_pred)
                }
                
                self.logger.info(f"{model_name} - CV F1: {best_score:.4f}, Test F1: {test_f1:.4f}")
                
                # Update best model
                if test_f1 > self.best_score:
                    self.best_score = test_f1
                    self.best_model = best_model
                    self.best_model_name = model_name
                
            except Exception as e:
                self.logger.error(f"Error training {model_name}: {e}")
                continue
        
        # Sort results by test F1 score
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1]['test_f1'], reverse=True))
        
        self.logger.info("Model training completed!")
        self.logger.info("Models ranked by test F1 score:")
        for i, (model_name, result) in enumerate(sorted_results.items(), 1):
            self.logger.info(f"{i}. {model_name}: F1={result['test_f1']:.4f}, Acc={result['test_accuracy']:.4f}")
        
        return sorted_results
    
    def create_ensemble_models(self, top_models=3):
        """Create ensemble models from top performing models"""
        self.logger.info("Creating ensemble models...")
        
        # Get top models
        model_results = self.train_models_with_hyperparameter_tuning()
        top_model_names = list(model_results.keys())[:top_models]
        
        if len(top_model_names) < 2:
            self.logger.warning("Not enough models for ensemble creation")
            return
        
        # Create voting ensemble
        voting_models = [(name, model_results[name]['model']) for name in top_model_names]
        
        # Hard voting
        voting_hard = VotingClassifier(estimators=voting_models, voting='hard')
        voting_hard.fit(self.X_train, self.y_train)
        
        # Soft voting
        voting_soft = VotingClassifier(estimators=voting_models, voting='soft')
        voting_soft.fit(self.X_train, self.y_train)
        
        # Stacking ensemble
        base_models = [(name, model_results[name]['model']) for name in top_model_names]
        meta_model = LogisticRegression(random_state=42, class_weight='balanced')
        
        stacking = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_model,
            cv=5
        )
        stacking.fit(self.X_train, self.y_train)
        
        # Evaluate ensembles
        ensembles = {
            'Voting_Hard': voting_hard,
            'Voting_Soft': voting_soft,
            'Stacking': stacking
        }
        
        for ensemble_name, ensemble_model in ensembles.items():
            y_pred = ensemble_model.predict(self.X_test)
            test_f1 = f1_score(self.y_test, y_pred)
            test_accuracy = accuracy_score(self.y_test, y_pred)
            
            self.logger.info(f"{ensemble_name} - F1: {test_f1:.4f}, Acc: {test_accuracy:.4f}")
            
            # Update best model if ensemble is better
            if test_f1 > self.best_score:
                self.best_score = test_f1
                self.best_model = ensemble_model
                self.best_model_name = ensemble_name
        
        return ensembles
    
    def train_best_model(self):
        """Train the best model with full dataset"""
        if self.best_model is None:
            self.logger.error("No best model available for training")
            return False
            
        self.logger.info(f"Training best model: {self.best_model_name}")
        
        # Combine train and test data for final training
        X_full = pd.concat([self.X_train, self.X_test])
        y_full = pd.concat([self.y_train, self.y_test])
        
        # Train on full dataset
        self.best_model.fit(X_full, y_full)
        
        self.logger.info("Best model trained on full dataset")
        return True
    
    def save_model_and_components(self, save_dir="models/"):
        """Save the best model and preprocessing components"""
        self.logger.info("Saving model and components...")
        
        # Create directory if it doesn't exist
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save best model
        model_path = f"{save_dir}/best_model.pkl"
        joblib.dump(self.best_model, model_path)
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model_name,
            'model_type': type(self.best_model).__name__,
            'feature_names': self.feature_names,
            'best_score': self.best_score,
            'metrics': {
                'accuracy': accuracy_score(self.y_test, self.best_model.predict(self.X_test)),
                'precision': precision_score(self.y_test, self.best_model.predict(self.X_test)),
                'recall': recall_score(self.y_test, self.best_model.predict(self.X_test)),
                'f1_score': f1_score(self.y_test, self.best_model.predict(self.X_test)),
                'confusion_matrix': confusion_matrix(self.y_test, self.best_model.predict(self.X_test)).tolist(),
                'classification_report': classification_report(self.y_test, self.best_model.predict(self.X_test))
            }
        }
        
        metadata_path = f"{save_dir}/best_model_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        
        # Save preprocessing components
        self.preprocessor.save_preprocessors(save_dir)
        
        self.logger.info(f"Model and components saved to {save_dir}")
        self.logger.info(f"Best model: {self.best_model_name} (F1: {self.best_score:.4f})")
        
        return model_path, metadata_path
    
    def get_feature_importance(self):
        """Get feature importance from the best model"""
        if hasattr(self.best_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance_df
        else:
            self.logger.warning("Model does not support feature importance")
            return None
    
    def run_complete_training_pipeline(self, use_realistic_data=True):
        """Run the complete advanced training pipeline"""
        self.logger.info("Starting complete advanced training pipeline...")
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data)
        
        # Define models
        self.define_models()
        
        # Train models with hyperparameter tuning
        model_results = self.train_models_with_hyperparameter_tuning()
        
        # Create ensemble models
        ensembles = self.create_ensemble_models()
        
        # Train best model on full dataset
        training_success = self.train_best_model()
        
        if not training_success:
            self.logger.error("Failed to train any models successfully")
            return None
        
        # Save model and components
        model_path, metadata_path = self.save_model_and_components()
        
        # Get feature importance
        feature_importance = self.get_feature_importance()
        
        self.logger.info("Complete training pipeline finished!")
        
        return {
            'best_model_name': self.best_model_name,
            'best_score': self.best_score,
            'model_path': model_path,
            'metadata_path': metadata_path,
            'feature_importance': feature_importance,
            'all_results': model_results,
            'ensembles': ensembles
        }


if __name__ == "__main__":
    # Example usage
    trainer = AdvancedModelTrainer()
    
    # Run complete training pipeline
    results = trainer.run_complete_training_pipeline(use_realistic_data=True)
    
    print(f"\n🏆 TRAINING COMPLETED!")
    print(f"Best Model: {results['best_model_name']}")
    print(f"Best F1 Score: {results['best_score']:.4f}")
    print(f"Model saved to: {results['model_path']}")
    
    if results['feature_importance'] is not None:
        print(f"\n📊 Top 10 Important Features:")
        print(results['feature_importance'].head(10))
