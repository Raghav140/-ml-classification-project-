"""
Professional GPU-Accelerated Model Trainer for Loan Approval Predictor
Uses RTX 3050 GPU for faster training with advanced optimization techniques
"""

import pandas as pd
import numpy as np
import joblib
import yaml
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.calibration import CalibratedClassifierCV

import xgboost as xgb
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class GPUModelTrainer:
    """
    Professional GPU-accelerated model trainer with advanced optimization
    """
    
    def __init__(self, config_path="config/config.yaml", use_gpu=True):
        """
        Initialize the GPU model trainer
        
        Args:
            config_path (str): Path to configuration file
            use_gpu (bool): Whether to use GPU acceleration
        """
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        self.use_gpu = use_gpu
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=10000)  # Larger dataset
        
        # Models and results
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        self.training_history = {}
        
        # Training data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_val = None
        self.y_val = None
        self.feature_names = None
        self.selected_features = None
        
        # GPU detection
        self.gpu_available = self._check_gpu_availability()
        self.logger.info(f"GPU Available: {self.gpu_available}")
        
        self.logger.info("GPU Model Trainer initialized")
    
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
    
    def _check_gpu_availability(self):
        """Check if GPU is available for XGBoost and LightGBM"""
        try:
            # Check XGBoost GPU
            xgb_gpu_available = False
            try:
                # Try to create a small XGBoost GPU model
                temp_model = xgb.XGBClassifier(
                    tree_method='gpu_hist',
                    gpu_id=0,
                    n_estimators=1,
                    max_depth=1
                )
                xgb_gpu_available = True
                self.logger.info("XGBoost GPU support detected")
            except Exception as e:
                self.logger.warning(f"XGBoost GPU not available: {e}")
            
            # Check LightGBM GPU
            lgb_gpu_available = False
            try:
                # Try to create a small LightGBM GPU model
                temp_model = lgb.LGBMClassifier(
                    device='gpu',
                    gpu_platform_id=0,
                    gpu_device_id=0,
                    n_estimators=1,
                    max_depth=1,
                    verbose=-1
                )
                lgb_gpu_available = True
                self.logger.info("LightGBM GPU support detected")
            except Exception as e:
                self.logger.warning(f"LightGBM GPU not available: {e}")
            
            return xgb_gpu_available or lgb_gpu_available
            
        except Exception as e:
            self.logger.error(f"GPU detection failed: {e}")
            return False
    
    def load_and_prepare_data(self, use_realistic_data=True, test_size=0.2, val_size=0.2):
        """
        Load and prepare training data with train/validation/test split
        
        Args:
            use_realistic_data (bool): Whether to use realistic generated data
            test_size (float): Proportion of data for test set
            val_size (float): Proportion of training data for validation
        """
        self.logger.info("Loading and preparing training data...")
        
        if use_realistic_data:
            # Generate large realistic training dataset
            self.logger.info("Generating large realistic training dataset...")
            df = self.data_generator.generate_realistic_dataset()
            
            # Save realistic data
            df.to_csv('data/large_realistic_training_data.csv', index=False)
            self.logger.info(f"Large realistic training data saved: {df.shape}")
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
        
        # Split data: train -> (train+val), test
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Split temp into train and validation
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=42, stratify=y_temp
        )
        
        self.logger.info(f"Training set shape: {self.X_train.shape}")
        self.logger.info(f"Validation set shape: {self.X_val.shape}")
        self.logger.info(f"Test set shape: {self.X_test.shape}")
        self.logger.info(f"Feature count: {len(self.feature_names)}")
        
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    def perform_feature_selection(self, method='rfe', k=20):
        """
        Perform feature selection to improve model performance
        
        Args:
            method (str): Feature selection method ('rfe', 'kbest', 'importance')
            k (int): Number of features to select
        """
        self.logger.info(f"Performing feature selection using {method}...")
        
        if method == 'kbest':
            # SelectKBest with F-test
            selector = SelectKBest(score_func=f_classif, k=k)
            selector.fit(self.X_train, self.y_train)
            
            selected_mask = selector.get_support()
            self.selected_features = [f for f, selected in zip(self.feature_names, selected_mask) if selected]
            
        elif method == 'rfe':
            # Recursive Feature Elimination with Random Forest
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            selector = RFE(estimator=rf, n_features_to_select=k, step=1)
            selector.fit(self.X_train, self.y_train)
            
            selected_mask = selector.support_
            self.selected_features = [f for f, selected in zip(self.feature_names, selected_mask) if selected]
            
        elif method == 'importance':
            # Feature importance from Random Forest
            rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
            rf.fit(self.X_train, self.y_train)
            
            importances = pd.DataFrame({
                'feature': self.feature_names,
                'importance': rf.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.selected_features = importances['feature'].head(k).tolist()
            
        # Apply feature selection
        self.X_train = self.X_train[self.selected_features]
        self.X_val = self.X_val[self.selected_features]
        self.X_test = self.X_test[self.selected_features]
        self.feature_names = self.selected_features
        
        self.logger.info(f"Feature selection completed. Selected {len(self.selected_features)} features:")
        self.logger.info(f"Features: {self.selected_features}")
    
    def define_gpu_optimized_models(self):
        """Define GPU-optimized models with appropriate parameters"""
        
        # GPU-optimized XGBoost
        xgb_params = {
            'tree_method': 'gpu_hist' if self.gpu_available and self.use_gpu else 'hist',
            'gpu_id': 0 if self.gpu_available and self.use_gpu else None,
            'predictor': 'gpu_predictor' if self.gpu_available and self.use_gpu else 'cpu_predictor',
            'n_estimators': [200, 300, 500],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'min_child_weight': [1, 3, 5],
            'gamma': [0, 0.1, 0.2],
            'reg_alpha': [0, 0.1, 0.5],
            'reg_lambda': [1, 1.5, 2],
            'scale_pos_weight': [1, 2, 3],
            'max_bin': [256, 512],
            'eval_metric': ['logloss', 'auc']
        }
        
        # GPU-optimized LightGBM
        lgb_params = {
            'device': 'gpu' if self.gpu_available and self.use_gpu else 'cpu',
            'gpu_platform_id': 0 if self.gpu_available and self.use_gpu else None,
            'gpu_device_id': 0 if self.gpu_available and self.use_gpu else None,
            'n_estimators': [200, 300, 500],
            'max_depth': [4, 6, 8, -1],
            'learning_rate': [0.01, 0.05, 0.1],
            'num_leaves': [31, 63, 127],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'min_child_samples': [20, 50, 100],
            'reg_alpha': [0, 0.1, 0.5],
            'reg_lambda': [0, 0.1, 0.5],
            'scale_pos_weight': [1, 2, 3],
            'objective': ['binary'],
            'metric': ['binary_logloss', 'auc']
        }
        
        # CPU-optimized models for comparison
        rf_params = {
            'n_estimators': [200, 300, 500],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2'],
            'class_weight': ['balanced'],
            'bootstrap': [True, False]
        }
        
        gb_params = {
            'n_estimators': [200, 300],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 0.9, 1.0],
            'min_samples_split': [2, 5, 10],
            'max_features': ['sqrt', 'log2']
        }
        
        self.models = {
            'XGBoost_GPU': {
                'model': xgb.XGBClassifier(
                    tree_method='gpu_hist' if self.gpu_available and self.use_gpu else 'hist',
                    gpu_id=0 if self.gpu_available and self.use_gpu else None,
                    random_state=42,
                    n_jobs=-1
                ),
                'params': xgb_params
            },
            'LightGBM_GPU': {
                'model': lgb.LGBMClassifier(
                    device='gpu' if self.gpu_available and self.use_gpu else 'cpu',
                    gpu_platform_id=0 if self.gpu_available and self.use_gpu else None,
                    gpu_device_id=0 if self.gpu_available and self.use_gpu else None,
                    random_state=42,
                    verbose=-1,
                    n_jobs=-1
                ),
                'params': lgb_params
            },
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42, n_jobs=-1),
                'params': rf_params
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': gb_params
            }
        }
        
        self.logger.info(f"Defined {len(self.models)} models with GPU optimization: {list(self.models.keys())}")
    
    def objective_xgboost(self, trial):
        """Optuna objective function for XGBoost"""
        params = {
            'tree_method': 'gpu_hist' if self.gpu_available and self.use_gpu else 'hist',
            'gpu_id': 0 if self.gpu_available and self.use_gpu else None,
            'predictor': 'gpu_predictor' if self.gpu_available and self.use_gpu else 'cpu_predictor',
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_loguniform('learning_rate', 0.01, 0.3),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0, 0.5),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 2),
            'scale_pos_weight': trial.suggest_int('scale_pos_weight', 1, 5),
            'max_bin': trial.suggest_int('max_bin', 128, 512),
            'random_state': 42,
            'eval_metric': 'logloss'
        }
        
        model = xgb.XGBClassifier(**params)
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, self.X_train, self.y_train, cv=cv, scoring='f1', n_jobs=-1)
        
        return scores.mean()
    
    def objective_lightgbm(self, trial):
        """Optuna objective function for LightGBM"""
        params = {
            'device': 'gpu' if self.gpu_available and self.use_gpu else 'cpu',
            'gpu_platform_id': 0 if self.gpu_available and self.use_gpu else None,
            'gpu_device_id': 0 if self.gpu_available and self.use_gpu else None,
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_loguniform('learning_rate', 0.01, 0.3),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 1),
            'scale_pos_weight': trial.suggest_int('scale_pos_weight', 1, 5),
            'objective': 'binary',
            'metric': 'binary_logloss',
            'random_state': 42,
            'verbose': -1,
            'n_jobs': -1
        }
        
        model = lgb.LGBMClassifier(**params)
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, self.X_train, self.y_train, cv=cv, scoring='f1', n_jobs=-1)
        
        return scores.mean()
    
    def optimize_with_optuna(self, n_trials=100):
        """
        Optimize models using Optuna with TPE sampler
        
        Args:
            n_trials (int): Number of optimization trials
        """
        self.logger.info("Starting Optuna optimization...")
        
        # Create study for XGBoost
        study_xgb = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner(n_warmup_steps=10)
        )
        
        # Create study for LightGBM
        study_lgb = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner(n_warmup_steps=10)
        )
        
        # Optimize XGBoost
        self.logger.info("Optimizing XGBoost...")
        start_time = time.time()
        study_xgb.optimize(self.objective_xgboost, n_trials=n_trials)
        xgb_time = time.time() - start_time
        
        # Optimize LightGBM
        self.logger.info("Optimizing LightGBM...")
        start_time = time.time()
        study_lgb.optimize(self.objective_lightgbm, n_trials=n_trials)
        lgb_time = time.time() - start_time
        
        # Get best parameters
        best_xgb_params = study_xgb.best_params
        best_lgb_params = study_lgb.best_params
        
        # Train models with best parameters
        best_xgb = xgb.XGBClassifier(**best_xgb_params)
        best_lgb = lgb.LGBMClassifier(**best_lgb_params)
        
        # Evaluate on validation set
        best_xgb.fit(self.X_train, self.y_train)
        best_lgb.fit(self.X_train, self.y_train)
        
        xgb_val_score = f1_score(self.y_val, best_xgb.predict(self.X_val))
        lgb_val_score = f1_score(self.y_val, best_lgb.predict(self.X_val))
        
        self.logger.info(f"XGBoost optimization completed in {xgb_time:.2f}s")
        self.logger.info(f"Best XGBoost F1: {study_xgb.best_value:.4f}, Validation F1: {xgb_val_score:.4f}")
        self.logger.info(f"LightGBM optimization completed in {lgb_time:.2f}s")
        self.logger.info(f"Best LightGBM F1: {study_lgb.best_value:.4f}, Validation F1: {lgb_val_score:.4f}")
        
        # Store results
        self.models['XGBoost_Optimized'] = {
            'model': best_xgb,
            'params': best_xgb_params,
            'cv_score': study_xgb.best_value,
            'val_score': xgb_val_score,
            'optimization_time': xgb_time
        }
        
        self.models['LightGBM_Optimized'] = {
            'model': best_lgb,
            'params': best_lgb_params,
            'cv_score': study_lgb.best_value,
            'val_score': lgb_val_score,
            'optimization_time': lgb_time
        }
        
        # Update best model
        for model_name, model_info in [('XGBoost_Optimized', xgb_val_score), ('LightGBM_Optimized', lgb_val_score)]:
            if model_info['val_score'] > self.best_score:
                self.best_score = model_info['val_score']
                self.best_model = model_info['model']
                self.best_model_name = model_name
        
        return study_xgb, study_lgb
    
    def create_advanced_ensembles(self):
        """Create advanced ensemble models with calibration"""
        self.logger.info("Creating advanced ensembles...")
        
        # Get top performing models
        model_scores = []
        for name, info in self.models.items():
            if 'model' in info:
                model = info['model']
                score = f1_score(self.y_val, model.predict(self.X_val))
                model_scores.append((name, score, model))
        
        # Sort by validation score
        model_scores.sort(key=lambda x: x[1], reverse=True)
        top_models = model_scores[:3]
        
        if len(top_models) < 2:
            self.logger.warning("Not enough models for ensemble creation")
            return {}
        
        self.logger.info(f"Top models for ensemble: {[m[0] for m in top_models]}")
        
        ensembles = {}
        
        # Weighted voting (weights based on validation scores)
        weights = [m[1] for m in top_models]
        voting_models = [(m[0], m[2]) for m in top_models]
        
        weighted_voting = VotingClassifier(
            estimators=voting_models,
            voting='soft',
            weights=weights
        )
        weighted_voting.fit(self.X_train, self.y_train)
        
        # Stacking with meta-learner
        stacking = StackingClassifier(
            estimators=voting_models,
            final_estimator=LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000),
            cv=5,
            stack_method='predict_proba'
        )
        stacking.fit(self.X_train, self.y_train)
        
        # Calibrated ensembles for better probability estimates
        calibrated_voting = CalibratedClassifierCV(weighted_voting, method='isotonic', cv=3)
        calibrated_voting.fit(self.X_train, self.y_train)
        
        calibrated_stacking = CalibratedClassifierCV(stacking, method='isotonic', cv=3)
        calibrated_stacking.fit(self.X_train, self.y_train)
        
        # Store ensembles
        ensembles['WeightedVoting'] = weighted_voting
        ensembles['Stacking'] = stacking
        ensembles['CalibratedVoting'] = calibrated_voting
        ensembles['CalibratedStacking'] = calibrated_stacking
        
        # Evaluate ensembles
        for name, model in ensembles.items():
            y_pred = model.predict(self.X_val)
            y_proba = model.predict_proba(self.X_val)[:, 1]
            
            score = f1_score(self.y_val, y_pred)
            auc = roc_auc_score(self.y_val, y_proba)
            
            self.logger.info(f"{name} - Validation F1: {score:.4f}, AUC: {auc:.4f}")
            
            # Update best model
            if score > self.best_score:
                self.best_score = score
                self.best_model = model
                self.best_model_name = name
        
        return ensembles
    
    def final_evaluation(self):
        """Final evaluation on test set with comprehensive metrics"""
        self.logger.info("Performing final evaluation on test set...")
        
        if self.best_model is None:
            self.logger.error("No best model available for evaluation")
            return None
        
        # Predictions
        y_pred = self.best_model.predict(self.X_test)
        y_proba = self.best_model.predict_proba(self.X_test)[:, 1]
        
        # Metrics
        metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred),
            'recall': recall_score(self.y_test, y_pred),
            'f1_score': f1_score(self.y_test, y_pred),
            'roc_auc': roc_auc_score(self.y_test, y_proba),
            'confusion_matrix': confusion_matrix(self.y_test, y_pred).tolist(),
            'classification_report': classification_report(self.y_test, y_pred)
        }
        
        self.logger.info(f"Final Test Results for {self.best_model_name}:")
        self.logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        self.logger.info(f"Precision: {metrics['precision']:.4f}")
        self.logger.info(f"Recall: {metrics['recall']:.4f}")
        self.logger.info(f"F1 Score: {metrics['f1_score']:.4f}")
        self.logger.info(f"ROC AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def save_model_and_components(self, save_dir="models/"):
        """Save the best model and all components"""
        self.logger.info("Saving model and components...")
        
        # Create directory if it doesn't exist
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save best model
        model_path = f"{save_dir}/gpu_best_model.pkl"
        joblib.dump(self.best_model, model_path)
        
        # Save model metadata
        metrics = self.final_evaluation()
        
        metadata = {
            'model_name': self.best_model_name,
            'model_type': type(self.best_model).__name__,
            'feature_names': self.feature_names,
            'selected_features': self.selected_features,
            'best_score': self.best_score,
            'gpu_used': self.gpu_available and self.use_gpu,
            'training_samples': len(self.X_train),
            'validation_samples': len(self.X_val),
            'test_samples': len(self.X_test),
            'metrics': metrics,
            'training_history': self.training_history
        }
        
        metadata_path = f"{save_dir}/gpu_best_model_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        
        # Save preprocessing components
        self.preprocessor.save_preprocessors(save_dir)
        
        self.logger.info(f"GPU model and components saved to {save_dir}")
        self.logger.info(f"Best model: {self.best_model_name} (F1: {self.best_score:.4f})")
        
        return model_path, metadata_path
    
    def run_professional_training_pipeline(self, use_realistic_data=True, use_optuna=True, n_trials=100):
        """Run the complete professional training pipeline"""
        self.logger.info("Starting PROFESSIONAL GPU training pipeline...")
        start_time = time.time()
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data)
        
        # Feature selection
        self.perform_feature_selection(method='importance', k=25)
        
        # Define models
        self.define_gpu_optimized_models()
        
        # Optimize with Optuna if requested
        if use_optuna:
            study_xgb, study_lgb = self.optimize_with_optuna(n_trials)
        
        # Create advanced ensembles
        ensembles = self.create_advanced_ensembles()
        
        # Final evaluation
        final_metrics = self.final_evaluation()
        
        # Save model and components
        model_path, metadata_path = self.save_model_and_components()
        
        total_time = time.time() - start_time
        
        self.logger.info("🏆 PROFESSIONAL TRAINING PIPELINE COMPLETED!")
        self.logger.info(f"Total training time: {total_time:.2f} seconds")
        self.logger.info(f"Best model: {self.best_model_name}")
        self.logger.info(f"Best F1 Score: {self.best_score:.4f}")
        self.logger.info(f"GPU Acceleration: {'Enabled' if self.gpu_available and self.use_gpu else 'Disabled'}")
        
        return {
            'best_model_name': self.best_model_name,
            'best_score': self.best_score,
            'model_path': model_path,
            'metadata_path': metadata_path,
            'final_metrics': final_metrics,
            'training_time': total_time,
            'gpu_used': self.gpu_available and self.use_gpu,
            'ensembles': ensembles,
            'all_models': self.models
        }


if __name__ == "__main__":
    # Example usage
    trainer = GPUModelTrainer(use_gpu=True)
    
    # Run professional training pipeline
    results = trainer.run_professional_training_pipeline(
        use_realistic_data=True,
        use_optuna=True,
        n_trials=50  # Reduced for demo, increase to 100+ for production
    )
    
    print(f"\n🏆 PROFESSIONAL TRAINING COMPLETED!")
    print(f"Best Model: {results['best_model_name']}")
    print(f"Best F1 Score: {results['best_score']:.4f}")
    print(f"Training Time: {results['training_time']:.2f} seconds")
    print(f"GPU Used: {results['gpu_used']}")
    print(f"Model saved to: {results['model_path']}")
    
    if results['final_metrics']:
        metrics = results['final_metrics']
        print(f"\n📊 FINAL TEST METRICS:")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
