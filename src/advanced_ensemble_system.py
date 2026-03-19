"""
Advanced Ensemble Techniques - Phase 6
Implements advanced ensemble methods: Blending, Custom Meta-Learners, and Stacking++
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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

import xgboost as xgb
import lightgbm as lgb

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class AdvancedEnsembleSystem:
    """
    Advanced ensemble system with blending, custom meta-learners, and stacking++
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the advanced ensemble system"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=10000)
        
        # Training data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_val = None
        self.y_val = None
        self.feature_names = None
        
        # Base models for ensembling
        self.base_models = {}
        self.ensemble_models = {}
        self.best_ensemble = None
        
        # Results storage
        self.results = {}
        
        self.logger.info("🚀 Advanced Ensemble System initialized")
    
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
            df.to_csv('data/advanced_ensemble_data.csv', index=False)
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
    
    def create_base_models(self):
        """Create diverse base models for ensembling"""
        self.logger.info("🤖 Creating base models...")
        
        base_models = {
            # Tree-based models
            'RandomForest': RandomForestClassifier(
                n_estimators=300, max_depth=15, random_state=42, n_jobs=-1, class_weight='balanced'
            ),
            'ExtraTrees': ExtraTreesClassifier(
                n_estimators=300, max_depth=15, random_state=42, n_jobs=-1, class_weight='balanced'
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42
            ),
            
            # Boosting models
            'XGBoost': xgb.XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.05, 
                random_state=42, n_jobs=-1, eval_metric='logloss', scale_pos_weight=2
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.05,
                random_state=42, n_jobs=-1, scale_pos_weight=2, verbose=-1
            ),
            
            # Linear models
            'LogisticRegression': LogisticRegression(
                C=1.0, random_state=42, max_iter=1000, class_weight='balanced'
            ),
            'RidgeClassifier': RidgeClassifier(alpha=1.0, random_state=42),
            
            # Other models
            'SVM': SVC(
                probability=True, random_state=42, class_weight='balanced'
            ),
            'KNN': KNeighborsClassifier(n_neighbors=5, weights='distance'),
            'NaiveBayes': GaussianNB(),
            'DecisionTree': DecisionTreeClassifier(
                max_depth=10, random_state=42, class_weight='balanced'
            )
        }
        
        self.base_models = base_models
        self.logger.info(f"✅ Created {len(base_models)} base models")
        
        return base_models
    
    def train_base_models(self):
        """Train all base models"""
        self.logger.info("🏋️ Training base models...")
        
        trained_models = {}
        
        for name, model in self.base_models.items():
            try:
                self.logger.info(f"   Training {name}...")
                start_time = time.time()
                
                # Train model
                model.fit(self.X_train, self.y_train)
                
                # Evaluate on validation set
                y_val_pred = model.predict(self.X_val)
                val_f1 = f1_score(self.y_val, y_val_pred)
                
                training_time = time.time() - start_time
                
                trained_models[name] = {
                    'model': model,
                    'val_f1': val_f1,
                    'training_time': training_time
                }
                
                self.logger.info(f"   ✅ {name}: Val F1 = {val_f1:.4f}, Time = {training_time:.2f}s")
                
            except Exception as e:
                self.logger.error(f"   ❌ Error training {name}: {e}")
                continue
        
        # Sort by validation performance
        self.base_models = dict(sorted(trained_models.items(), key=lambda x: x[1]['val_f1'], reverse=True))
        
        self.logger.info("🏋️ Base models training completed")
        return self.base_models
    
    def create_voting_ensemble(self, models_to_use=None, voting='soft'):
        """Create voting ensemble"""
        if models_to_use is None:
            # Use top 5 performing models
            models_to_use = list(self.base_models.keys())[:5]
        
        self.logger.info(f"🗳️ Creating {voting} voting ensemble with {models_to_use}")
        
        estimators = [(name, self.base_models[name]['model']) for name in models_to_use]
        
        voting_ensemble = VotingClassifier(
            estimators=estimators,
            voting=voting,
            n_jobs=-1
        )
        
        # Train ensemble
        voting_ensemble.fit(self.X_train, self.y_train)
        
        # Evaluate
        y_val_pred = voting_ensemble.predict(self.X_val)
        val_f1 = f1_score(self.y_val, y_val_pred)
        
        self.ensemble_models[f'Voting_{voting}'] = {
            'model': voting_ensemble,
            'val_f1': val_f1,
            'models_used': models_to_use
        }
        
        self.logger.info(f"✅ Voting_{voting}: Val F1 = {val_f1:.4f}")
        
        return voting_ensemble
    
    def create_blending_ensemble(self, models_to_use=None, meta_learner=None):
        """Create blending ensemble"""
        if models_to_use is None:
            models_to_use = list(self.base_models.keys())[:5]
        
        if meta_learner is None:
            meta_learner = LogisticRegression(random_state=42, class_weight='balanced')
        
        self.logger.info(f"🎨 Creating blending ensemble with {models_to_use}")
        
        # Split training data for blending
        X_blend_train, X_blend_val, y_blend_train, y_blend_val = train_test_split(
            self.X_train, self.y_train, test_size=0.3, random_state=42, stratify=self.y_train
        )
        
        # Train base models on blend training data
        blend_predictions = []
        
        for name in models_to_use:
            model = self.base_models[name]['model']
            
            # Clone the model to avoid reusing fitted model
            if hasattr(model, 'get_params'):
                from sklearn.base import clone
                model_clone = clone(model)
            else:
                model_clone = model
            
            # Train on blend training data
            model_clone.fit(X_blend_train, y_blend_train)
            
            # Get predictions on blend validation data
            if hasattr(model_clone, 'predict_proba'):
                preds = model_clone.predict_proba(X_blend_val)[:, 1]
            else:
                preds = model_clone.predict(X_blend_val)
            
            blend_predictions.append(preds)
        
        # Create meta-features
        meta_features = np.column_stack(blend_predictions)
        
        # Train meta-learner
        meta_learner.fit(meta_features, y_blend_val)
        
        # Create blending ensemble class
        class BlendingEnsemble:
            def __init__(self, base_models_dict, meta_learner, models_to_use):
                self.base_models_dict = base_models_dict
                self.meta_learner = meta_learner
                self.models_to_use = models_to_use
            
            def predict(self, X):
                # Get predictions from all base models
                blend_preds = []
                
                for name in self.models_to_use:
                    model = self.base_models_dict[name]['model']
                    
                    if hasattr(model, 'predict_proba'):
                        preds = model.predict_proba(X)[:, 1]
                    else:
                        preds = model.predict(X)
                    
                    blend_preds.append(preds)
                
                # Create meta-features
                meta_features = np.column_stack(blend_preds)
                
                # Meta-learner prediction
                return self.meta_learner.predict(meta_features)
            
            def predict_proba(self, X):
                # Get predictions from all base models
                blend_preds = []
                
                for name in self.models_to_use:
                    model = self.base_models_dict[name]['model']
                    
                    if hasattr(model, 'predict_proba'):
                        preds = model.predict_proba(X)[:, 1]
                    else:
                        preds = model.predict(X)
                    
                    blend_preds.append(preds)
                
                # Create meta-features
                meta_features = np.column_stack(blend_preds)
                
                # Meta-learner probabilities
                if hasattr(self.meta_learner, 'predict_proba'):
                    meta_probs = self.meta_learner.predict_proba(meta_features)
                    return meta_probs
                else:
                    meta_preds = self.meta_learner.predict(meta_features)
                    # Convert to probabilities
                    probs = np.zeros((len(meta_preds), 2))
                    probs[meta_preds == 1, 1] = 1
                    probs[meta_preds == 0, 0] = 1
                    return probs
        
        blending_ensemble = BlendingEnsemble(self.base_models, meta_learner, models_to_use)
        
        # Evaluate
        y_val_pred = blending_ensemble.predict(self.X_val)
        val_f1 = f1_score(self.y_val, y_val_pred)
        
        self.ensemble_models['Blending'] = {
            'model': blending_ensemble,
            'val_f1': val_f1,
            'models_used': models_to_use
        }
        
        self.logger.info(f"✅ Blending: Val F1 = {val_f1:.4f}")
        
        return blending_ensemble
    
    def create_stacking_plus_plus(self, models_to_use=None, meta_learners=None):
        """Create advanced stacking++ ensemble with multiple meta-learners"""
        if models_to_use is None:
            models_to_use = list(self.base_models.keys())[:6]
        
        if meta_learners is None:
            meta_learners = [
                ('LR', LogisticRegression(random_state=42, class_weight='balanced')),
                ('RF', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')),
                ('XGB', xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42, eval_metric='logloss'))
            ]
        
        self.logger.info(f"🏗️ Creating Stacking++ ensemble with {models_to_use}")
        
        # Create base estimators
        estimators = [(name, self.base_models[name]['model']) for name in models_to_use]
        
        # Create stacking ensemble with multiple meta-learners
        stacking_results = {}
        
        for meta_name, meta_learner in meta_learners:
            try:
                from sklearn.ensemble import StackingClassifier
                
                stacking_clf = StackingClassifier(
                    estimators=estimators,
                    final_estimator=meta_learner,
                    cv=5,
                    stack_method='predict_proba',
                    n_jobs=-1,
                    passthrough=True  # Include original features
                )
                
                # Train
                stacking_clf.fit(self.X_train, self.y_train)
                
                # Evaluate
                y_val_pred = stacking_clf.predict(self.X_val)
                val_f1 = f1_score(self.y_val, y_val_pred)
                
                stacking_results[f'Stacking_{meta_name}'] = {
                    'model': stacking_clf,
                    'val_f1': val_f1,
                    'meta_learner': meta_name
                }
                
                self.logger.info(f"   ✅ Stacking_{meta_name}: Val F1 = {val_f1:.4f}")
                
            except Exception as e:
                self.logger.error(f"   ❌ Error creating Stacking_{meta_name}: {e}")
                continue
        
        # Add to ensemble models
        self.ensemble_models.update(stacking_results)
        
        return stacking_results
    
    def create_bagging_ensemble(self, base_model_name='RandomForest', n_estimators=20):
        """Create bagging ensemble"""
        self.logger.info(f"👜 Creating bagging ensemble with {base_model_name}")
        
        base_model = self.base_models[base_model_name]['model']
        
        bagging_clf = BaggingClassifier(
            base_estimator=base_model,
            n_estimators=n_estimators,
            max_samples=0.8,
            max_features=0.8,
            random_state=42,
            n_jobs=-1
        )
        
        # Train
        bagging_clf.fit(self.X_train, self.y_train)
        
        # Evaluate
        y_val_pred = bagging_clf.predict(self.X_val)
        val_f1 = f1_score(self.y_val, y_val_pred)
        
        self.ensemble_models[f'Bagging_{base_model_name}'] = {
            'model': bagging_clf,
            'val_f1': val_f1,
            'base_model': base_model_name
        }
        
        self.logger.info(f"✅ Bagging_{base_model_name}: Val F1 = {val_f1:.4f}")
        
        return bagging_clf
    
    def evaluate_all_models(self):
        """Evaluate all models on test set"""
        self.logger.info("📊 Evaluating all models on test set...")
        
        results = {}
        
        # Evaluate base models
        for name, model_info in self.base_models.items():
            model = model_info['model']
            
            y_test_pred = model.predict(self.X_test)
            y_test_proba = model.predict_proba(self.X_test)[:, 1]
            
            metrics = {
                'accuracy': accuracy_score(self.y_test, y_test_pred),
                'precision': precision_score(self.y_test, y_test_pred),
                'recall': recall_score(self.y_test, y_test_pred),
                'f1_score': f1_score(self.y_test, y_test_pred),
                'roc_auc': roc_auc_score(self.y_test, y_test_proba)
            }
            
            results[name] = {
                'type': 'base_model',
                'val_f1': model_info['val_f1'],
                'test_metrics': metrics,
                'training_time': model_info['training_time']
            }
        
        # Evaluate ensemble models
        for name, ensemble_info in self.ensemble_models.items():
            model = ensemble_info['model']
            
            y_test_pred = model.predict(self.X_test)
            
            if hasattr(model, 'predict_proba'):
                y_test_proba = model.predict_proba(self.X_test)[:, 1]
            else:
                # For custom ensembles, use predict method
                y_test_proba = np.array([0.5 if pred == 0 else 0.5 for pred in y_test_pred])
            
            metrics = {
                'accuracy': accuracy_score(self.y_test, y_test_pred),
                'precision': precision_score(self.y_test, y_test_pred),
                'recall': recall_score(self.y_test, y_test_pred),
                'f1_score': f1_score(self.y_test, y_test_pred),
                'roc_auc': roc_auc_score(self.y_test, y_test_proba)
            }
            
            results[name] = {
                'type': 'ensemble',
                'val_f1': ensemble_info['val_f1'],
                'test_metrics': metrics,
                'models_used': ensemble_info.get('models_used', 'N/A')
            }
        
        self.results = results
        return results
    
    def find_best_model(self):
        """Find the best performing model"""
        if not self.results:
            self.logger.warning("⚠️ No results available. Run evaluation first.")
            return None
        
        # Sort by test F1 score
        sorted_results = dict(sorted(self.results.items(), key=lambda x: x[1]['test_metrics']['f1_score'], reverse=True))
        
        best_model_name = list(sorted_results.keys())[0]
        best_model_info = sorted_results[best_model_name]
        
        self.best_ensemble = {
            'name': best_model_name,
            'info': best_model_info,
            'model': self.ensemble_models.get(best_model_name, {}).get('model') or self.base_models.get(best_model_name, {}).get('model')
        }
        
        self.logger.info(f"🏆 Best model: {best_model_name}")
        self.logger.info(f"   Test F1: {best_model_info['test_metrics']['f1_score']:.4f}")
        self.logger.info(f"   Test ROC AUC: {best_model_info['test_metrics']['roc_auc']:.4f}")
        
        return self.best_ensemble
    
    def save_best_ensemble(self, save_dir="models/advanced_ensembles/"):
        """Save the best ensemble model"""
        if not self.best_ensemble:
            self.logger.warning("⚠️ No best ensemble found. Run find_best_model first.")
            return None
        
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        model_name = self.best_ensemble['name']
        model = self.best_ensemble['model']
        
        # Save model
        model_path = f"{save_dir}/{model_name}_best.pkl"
        joblib.dump(model, model_path)
        
        # Save metadata
        metadata = {
            'model_name': model_name,
            'model_type': self.best_ensemble['info']['type'],
            'val_f1': self.best_ensemble['info']['val_f1'],
            'test_metrics': self.best_ensemble['info']['test_metrics'],
            'feature_names': self.feature_names,
            'models_used': self.best_ensemble['info'].get('models_used', 'N/A')
        }
        
        metadata_path = f"{save_dir}/{model_name}_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        
        # Save all results
        results_path = f"{save_dir}/ensemble_results.pkl"
        joblib.dump(self.results, results_path)
        
        self.logger.info(f"💾 Best ensemble saved to {save_dir}")
        self.logger.info(f"   Model: {model_name}")
        self.logger.info(f"   Test F1: {self.best_ensemble['info']['test_metrics']['f1_score']:.4f}")
        
        return save_dir
    
    def run_advanced_ensemble_pipeline(self):
        """Run the complete advanced ensemble pipeline"""
        self.logger.info("🚀 STARTING ADVANCED ENSEMBLE PIPELINE...")
        total_start_time = time.time()
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data=True)
        
        # Create and train base models
        self.create_base_models()
        self.train_base_models()
        
        # Create various ensembles
        self.create_voting_ensemble(voting='soft')
        self.create_voting_ensemble(voting='hard')
        self.create_blending_ensemble()
        self.create_stacking_plus_plus()
        self.create_bagging_ensemble('RandomForest')
        self.create_bagging_ensemble('XGBoost')
        
        # Evaluate all models
        self.evaluate_all_models()
        
        # Find best model
        self.find_best_model()
        
        # Save results
        save_dir = self.save_best_ensemble()
        
        total_time = time.time() - total_start_time
        
        self.logger.info(f"\n🎊 ADVANCED ENSEMBLE PIPELINE COMPLETED!")
        self.logger.info(f"⏱️ Total time: {total_time:.2f} seconds")
        self.logger.info(f"🏆 Best model: {self.best_ensemble['name']}")
        self.logger.info(f"⭐ Best F1: {self.best_ensemble['info']['test_metrics']['f1_score']:.4f}")
        
        # Display top models
        self.logger.info(f"\n📊 TOP 5 MODELS:")
        sorted_results = dict(sorted(self.results.items(), key=lambda x: x[1]['test_metrics']['f1_score'], reverse=True))
        
        for i, (name, info) in enumerate(list(sorted_results.items())[:5], 1):
            self.logger.info(f"   {i}. {name} ({info['type']})")
            self.logger.info(f"      Test F1: {info['test_metrics']['f1_score']:.4f}")
            self.logger.info(f"      Test ROC AUC: {info['test_metrics']['roc_auc']:.4f}")
        
        return self.best_ensemble, self.results


if __name__ == "__main__":
    # Run advanced ensemble system
    ensemble_system = AdvancedEnsembleSystem()
    
    # Run complete pipeline
    best_ensemble, results = ensemble_system.run_advanced_ensemble_pipeline()
    
    print(f"\n🎊 ADVANCED ENSEMBLE SYSTEM COMPLETED!")
    print(f"🏆 Best Ensemble: {best_ensemble['name']}")
    print(f"⭐ Best F1 Score: {best_ensemble['info']['test_metrics']['f1_score']:.4f}")
    print(f"🎯 Best ROC AUC: {best_ensemble['info']['test_metrics']['roc_auc']:.4f}")
    
    # Display ensemble types comparison
    print(f"\n📊 ENSEMBLE TYPE COMPARISON:")
    ensemble_types = {}
    for name, info in results.items():
        ensemble_type = info['type']
        if ensemble_type not in ensemble_types:
            ensemble_types[ensemble_type] = []
        ensemble_types[ensemble_type].append(info['test_metrics']['f1_score'])
    
    for ensemble_type, f1_scores in ensemble_types.items():
        avg_f1 = np.mean(f1_scores)
        max_f1 = np.max(f1_scores)
        print(f"   {ensemble_type}: Avg F1 = {avg_f1:.4f}, Best F1 = {max_f1:.4f}")
