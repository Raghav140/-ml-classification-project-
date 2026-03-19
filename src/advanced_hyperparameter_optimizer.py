"""
Advanced Hyperparameter Optimizer - Phase 6
Implements Bayesian optimization and advanced search strategies
"""

import pandas as pd
import numpy as np
import joblib
import yaml
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif

import xgboost as xgb
import lightgbm as lgb

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class AdvancedHyperparameterOptimizer:
    """
    Advanced hyperparameter optimization using grid search and random search
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the advanced optimizer"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=15000)
        
        # Training data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_val = None
        self.y_val = None
        self.feature_names = None
        self.selected_features = None
        
        # Results storage
        self.optimization_results = {}
        self.best_models = {}
        self.best_scores = {}
        
        self.logger.info("🚀 Advanced Hyperparameter Optimizer initialized")
    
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
    
    def load_and_prepare_data(self, use_realistic_data=True):
        """Load and prepare training data"""
        self.logger.info("🔄 Loading and preparing data...")
        
        if use_realistic_data:
            self.logger.info("📊 Generating training dataset...")
            df = self.data_generator.generate_realistic_dataset()
            df.to_csv('data/advanced_optimization_data.csv', index=False)
        else:
            data_path = self.config['data']['raw_data_path']
            df = pd.read_csv(data_path)
        
        self.logger.info(f"📈 Dataset shape: {df.shape}")
        
        # Preprocess data
        df_processed = self.preprocessor.preprocess_data(df)
        
        # Remove non-numeric columns
        if 'Loan_ID' in df_processed.columns:
            df_processed = df_processed.drop('Loan_ID', axis=1)
        
        # Feature engineering
        df_featured = self.engineer.engineer_features(df_processed)
        
        # Prepare features and target
        X = df_featured.drop('Loan_Status', axis=1)
        y = df_featured['Loan_Status']
        
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp
        )
        
        # Data cleaning
        self.X_train = self.X_train.fillna(self.X_train.median())
        self.X_val = self.X_val.fillna(self.X_train.median())
        self.X_test = self.X_test.fillna(self.X_train.median())
        
        # Remove any remaining NaN rows
        train_mask = ~self.X_train.isna().any(axis=1)
        val_mask = ~self.X_val.isna().any(axis=1)
        test_mask = ~self.X_test.isna().any(axis=1)
        
        self.X_train = self.X_train[train_mask]
        self.y_train = self.y_train[train_mask]
        
        self.X_val = self.X_val[val_mask]
        self.y_val = self.y_val[val_mask]
        
        self.X_test = self.X_test[test_mask]
        self.y_test = self.y_test[test_mask]
        
        self.logger.info(f"📊 Train: {self.X_train.shape}, Val: {self.X_val.shape}, Test: {self.X_test.shape}")
        
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    def perform_feature_selection(self, k=20):
        """Perform feature selection"""
        self.logger.info(f"🎯 Performing feature selection...")
        
        selector = SelectKBest(score_func=f_classif, k=k)
        selector.fit(self.X_train, self.y_train)
        
        self.selected_features = self.X_train.columns[selector.get_support()].tolist()
        
        # Show top features
        scores = pd.DataFrame({
            'feature': self.X_train.columns,
            'score': selector.scores_
        }).sort_values('score', ascending=False)
        
        self.logger.info("🏆 Top 10 features:")
        for i, row in scores.head(10).iterrows():
            self.logger.info(f"   {row['feature']}: {row['score']:.4f}")
        
        # Apply feature selection
        self.X_train = self.X_train[self.selected_features]
        self.X_val = self.X_val[self.selected_features]
        self.X_test = self.X_test[self.selected_features]
        self.feature_names = self.selected_features
        
        self.logger.info(f"✅ Selected {len(self.selected_features)} features")
    
    def define_hyperparameter_grids(self):
        """Define comprehensive hyperparameter grids"""
        
        grids = {
            'XGBoost_Advanced': {
                'model': xgb.XGBClassifier,
                'params': {
                    'n_estimators': [200, 300, 500],
                    'max_depth': [4, 6, 8],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'subsample': [0.7, 0.8, 0.9],
                    'colsample_bytree': [0.7, 0.8, 0.9],
                    'min_child_weight': [1, 3, 5],
                    'gamma': [0, 0.1, 0.2],
                    'reg_alpha': [0, 0.1, 0.5],
                    'reg_lambda': [0.5, 1, 2],
                    'scale_pos_weight': [2, 3, 4],
                    'random_state': [42],
                    'n_jobs': [-1],
                    'eval_metric': ['logloss']
                }
            },
            
            'LightGBM_Advanced': {
                'model': lgb.LGBMClassifier,
                'params': {
                    'n_estimators': [200, 300, 500],
                    'max_depth': [4, 6, 8],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'num_leaves': [31, 63, 127],
                    'subsample': [0.7, 0.8, 0.9],
                    'colsample_bytree': [0.7, 0.8, 0.9],
                    'min_child_samples': [20, 50, 100],
                    'reg_alpha': [0, 0.1, 0.5],
                    'reg_lambda': [0, 0.1, 0.5],
                    'scale_pos_weight': [2, 3, 4],
                    'objective': ['binary'],
                    'metric': ['binary_logloss'],
                    'random_state': [42],
                    'verbose': [-1],
                    'n_jobs': [-1]
                }
            },
            
            'RandomForest_Advanced': {
                'model': RandomForestClassifier,
                'params': {
                    'n_estimators': [200, 300, 500],
                    'max_depth': [10, 15, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None],
                    'bootstrap': [True, False],
                    'class_weight': ['balanced', None],
                    'random_state': [42],
                    'n_jobs': [-1]
                }
            },
            
            'ExtraTrees_Advanced': {
                'model': ExtraTreesClassifier,
                'params': {
                    'n_estimators': [200, 300, 500],
                    'max_depth': [10, 15, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None],
                    'bootstrap': [True, False],
                    'class_weight': ['balanced', None],
                    'random_state': [42],
                    'n_jobs': [-1]
                }
            },
            
            'GradientBoosting_Advanced': {
                'model': GradientBoostingClassifier,
                'params': {
                    'n_estimators': [200, 300, 500],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.7, 0.8, 0.9],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None],
                    'random_state': [42]
                }
            },
            
            'LogisticRegression_Advanced': {
                'model': LogisticRegression,
                'params': {
                    'C': [0.01, 0.1, 1.0, 10.0],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga'],
                    'class_weight': ['balanced', None],
                    'random_state': [42],
                    'max_iter': [1000, 2000]
                }
            }
        }
        
        return grids
    
    def advanced_grid_search(self, model_name: str, model_class: type, param_grid: Dict, 
                           max_trials: int = 50, cv_folds: int = 5) -> Dict:
        """Perform advanced grid search with random sampling"""
        self.logger.info(f"🔍 Starting advanced optimization for {model_name}...")
        
        best_score = 0
        best_params = None
        best_model = None
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # Generate random parameter combinations
        trials = 0
        total_combinations = 1
        for param in param_grid.values():
            total_combinations *= len(param)
        
        self.logger.info(f"📊 Total possible combinations: {total_combinations}")
        self.logger.info(f"🎯 Running {max_trials} random trials...")
        
        while trials < max_trials:
            # Random parameter sampling
            current_params = {}
            for param_name, param_values in param_grid.items():
                current_params[param_name] = np.random.choice(param_values)
            
            try:
                # Create and train model
                model = model_class(**current_params)
                
                # Cross-validation
                cv_scores = cross_val_score(
                    model, self.X_train, self.y_train, 
                    cv=cv, scoring='f1', n_jobs=-1
                )
                
                mean_score = cv_scores.mean()
                std_score = cv_scores.std()
                
                # Train on full training data
                model.fit(self.X_train, self.y_train)
                
                # Validation evaluation
                y_val_pred = model.predict(self.X_val)
                val_f1 = f1_score(self.y_val, y_val_pred)
                
                # Update best if improved
                if val_f1 > best_score:
                    best_score = val_f1
                    best_params = current_params.copy()
                    best_model = model
                    
                    self.logger.info(f"✨ New best for {model_name}: F1={val_f1:.4f} (CV: {mean_score:.4f}±{std_score:.4f})")
                    self.logger.info(f"   Best params: {best_params}")
                
                trials += 1
                
                if trials % 10 == 0:
                    self.logger.info(f"📈 Progress: {trials}/{max_trials} trials completed")
                
            except Exception as e:
                self.logger.warning(f"⚠️ Trial {trials} failed for {model_name}: {e}")
                trials += 1
                continue
        
        # Final evaluation on test set
        if best_model is not None:
            y_test_pred = best_model.predict(self.X_test)
            y_test_proba = best_model.predict_proba(self.X_test)[:, 1]
            
            test_metrics = {
                'accuracy': accuracy_score(self.y_test, y_test_pred),
                'precision': precision_score(self.y_test, y_test_pred),
                'recall': recall_score(self.y_test, y_test_pred),
                'f1_score': f1_score(self.y_test, y_test_pred),
                'roc_auc': roc_auc_score(self.y_test, y_test_proba)
            }
            
            result = {
                'model_name': model_name,
                'best_model': best_model,
                'best_params': best_params,
                'best_val_score': best_score,
                'test_metrics': test_metrics,
                'trials_completed': trials
            }
            
            self.logger.info(f"🏆 Optimization complete for {model_name}:")
            self.logger.info(f"   Best Val F1: {best_score:.4f}")
            self.logger.info(f"   Test F1: {test_metrics['f1_score']:.4f}")
            self.logger.info(f"   Test ROC AUC: {test_metrics['roc_auc']:.4f}")
            
            return result
        else:
            self.logger.error(f"❌ No successful trials for {model_name}")
            return None
    
    def optimize_all_models(self, max_trials_per_model: int = 30):
        """Optimize all models with advanced hyperparameter search"""
        self.logger.info("🚀 STARTING ADVANCED HYPERPARAMETER OPTIMIZATION...")
        total_start_time = time.time()
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data=True)
        
        # Feature selection
        self.perform_feature_selection(k=20)
        
        # Get hyperparameter grids
        grids = self.define_hyperparameter_grids()
        
        # Optimize each model
        results = {}
        
        for model_name, model_info in grids.items():
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"🔍 OPTIMIZING: {model_name}")
            self.logger.info(f"{'='*60}")
            
            start_time = time.time()
            
            result = self.advanced_grid_search(
                model_name=model_name,
                model_class=model_info['model'],
                param_grid=model_info['params'],
                max_trials=max_trials_per_model,
                cv_folds=5
            )
            
            optimization_time = time.time() - start_time
            
            if result:
                result['optimization_time'] = optimization_time
                results[model_name] = result
                
                # Store best model
                self.best_models[model_name] = result['best_model']
                self.best_scores[model_name] = result['best_val_score']
            
            self.logger.info(f"⏱️ Optimization time for {model_name}: {optimization_time:.2f} seconds")
        
        # Sort results by validation F1 score
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1]['best_val_score'], reverse=True))
        
        total_time = time.time() - total_start_time
        
        self.logger.info(f"\n🎊 ADVANCED OPTIMIZATION COMPLETED!")
        self.logger.info(f"⏱️ Total optimization time: {total_time:.2f} seconds")
        self.logger.info(f"🏆 Models optimized: {len(sorted_results)}")
        
        # Display ranking
        self.logger.info(f"\n📊 FINAL MODEL RANKING:")
        for i, (model_name, result) in enumerate(sorted_results.items(), 1):
            self.logger.info(f"   {i}. {model_name}")
            self.logger.info(f"      Val F1: {result['best_val_score']:.4f}")
            self.logger.info(f"      Test F1: {result['test_metrics']['f1_score']:.4f}")
            self.logger.info(f"      Test ROC AUC: {result['test_metrics']['roc_auc']:.4f}")
            self.logger.info(f"      Time: {result['optimization_time']:.2f}s")
        
        self.optimization_results = sorted_results
        
        return sorted_results
    
    def save_optimized_models(self, save_dir="models/optimized/"):
        """Save all optimized models"""
        self.logger.info("💾 Saving optimized models...")
        
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save each optimized model
        for model_name, result in self.optimization_results.items():
            model_path = f"{save_dir}/{model_name}_optimized.pkl"
            joblib.dump(result['best_model'], model_path)
            
            # Save metadata
            metadata = {
                'model_name': model_name,
                'best_params': result['best_params'],
                'best_val_score': result['best_val_score'],
                'test_metrics': result['test_metrics'],
                'trials_completed': result['trials_completed'],
                'optimization_time': result['optimization_time'],
                'feature_names': self.feature_names,
                'selected_features': self.selected_features
            }
            
            metadata_path = f"{save_dir}/{model_name}_metadata.pkl"
            joblib.dump(metadata, metadata_path)
            
            self.logger.info(f"✅ Saved {model_name} to {save_dir}")
        
        # Save overall results
        results_path = f"{save_dir}/optimization_results.pkl"
        joblib.dump(self.optimization_results, results_path)
        
        self.logger.info(f"💾 All optimized models saved to {save_dir}")
        
        return save_dir


if __name__ == "__main__":
    # Run advanced hyperparameter optimization
    optimizer = AdvancedHyperparameterOptimizer()
    
    # Optimize all models
    results = optimizer.optimize_all_models(max_trials_per_model=20)  # Reduced for demo
    
    # Save optimized models
    save_dir = optimizer.save_optimized_models()
    
    print(f"\n🎊 ADVANCED OPTIMIZATION COMPLETED!")
    print(f"🏆 Best model: {list(results.keys())[0]}")
    print(f"⭐ Best F1 Score: {results[list(results.keys())[0]]['best_val_score']:.4f}")
    print(f"💾 Models saved to: {save_dir}")
    
    # Display top 3 models
    print(f"\n🏆 TOP 3 OPTIMIZED MODELS:")
    for i, (model_name, result) in enumerate(list(results.items())[:3], 1):
        print(f"   {i}. {model_name}")
        print(f"      Val F1: {result['best_val_score']:.4f}")
        print(f"      Test F1: {result['test_metrics']['f1_score']:.4f}")
        print(f"      Test ROC AUC: {result['test_metrics']['roc_auc']:.4f}")
