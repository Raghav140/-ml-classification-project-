"""
Fast Ultimate Trainer - Optimized for Speed and Performance
Focus on best models with efficient training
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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.calibration import CalibratedClassifierCV

import xgboost as xgb
import lightgbm as lgb

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class FastUltimateTrainer:
    """
    Fast ultimate trainer - optimized for speed with best models
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the fast ultimate trainer"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=12000)  # Smaller but effective
        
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
        
        self.logger.info("⚡ Fast Ultimate Trainer initialized")
    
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
        """Load and prepare training data efficiently"""
        self.logger.info("🔄 Loading and preparing data...")
        
        if use_realistic_data:
            self.logger.info("📊 Generating training dataset...")
            df = self.data_generator.generate_realistic_dataset()
            df.to_csv('data/fast_training_data.csv', index=False)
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
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
        )
        
        # Quick data cleaning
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
    
    def perform_fast_feature_selection(self, k=20):
        """Perform fast feature selection"""
        self.logger.info(f"🎯 Performing fast feature selection...")
        
        # Use SelectKBest for speed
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
    
    def define_fast_models(self):
        """Define fast but effective models"""
        
        models = {
            # Best performing models from previous runs
            'XGBoost_Fast': xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=1,
                gamma=0.1,
                reg_alpha=0.1,
                reg_lambda=1.5,
                scale_pos_weight=3,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss'
            ),
            
            'LightGBM_Fast': lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                num_leaves=63,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=50,
                reg_alpha=0.1,
                reg_lambda=0.1,
                scale_pos_weight=3,
                objective='binary',
                metric='binary_logloss',
                random_state=42,
                verbose=-1,
                n_jobs=-1
            ),
            
            'ExtraTrees_Fast': ExtraTreesClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                class_weight='balanced',
                bootstrap=False,
                random_state=42,
                n_jobs=-1
            ),
            
            'RandomForest_Fast': RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                class_weight='balanced',
                bootstrap=True,
                random_state=42,
                n_jobs=-1
            ),
            
            'GradientBoosting_Fast': GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                min_samples_split=5,
                max_features='sqrt',
                random_state=42
            )
        }
        
        self.models = {name: {'model': model, 'type': 'fast'} for name, model in models.items()}
        
        self.logger.info(f"🤖 Defined {len(self.models)} fast models")
    
    def train_fast_models(self):
        """Train models quickly with validation"""
        self.logger.info("🚀 Training fast models...")
        
        results = {}
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for model_name, model_info in self.models.items():
            self.logger.info(f"📊 Training {model_name}...")
            
            start_time = time.time()
            model = model_info['model']
            
            try:
                # Quick cross-validation (3 folds for speed)
                quick_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=quick_cv, scoring='f1', n_jobs=-1)
                
                # Train on full training data
                model.fit(self.X_train, self.y_train)
                
                training_time = time.time() - start_time
                
                # Validation predictions
                y_val_pred = model.predict(self.X_val)
                y_val_proba = model.predict_proba(self.X_val)[:, 1]
                
                # Test predictions
                y_test_pred = model.predict(self.X_test)
                y_test_proba = model.predict_proba(self.X_test)[:, 1]
                
                # Calculate metrics
                cv_f1 = cv_scores.mean()
                cv_std = cv_scores.std()
                val_f1 = f1_score(self.y_val, y_val_pred)
                val_auc = roc_auc_score(self.y_val, y_val_proba)
                test_f1 = f1_score(self.y_test, y_test_pred)
                test_auc = roc_auc_score(self.y_test, y_test_proba)
                
                results[model_name] = {
                    'model': model,
                    'cv_f1': cv_f1,
                    'cv_std': cv_std,
                    'training_time': training_time,
                    'val_f1': val_f1,
                    'val_auc': val_auc,
                    'test_f1': test_f1,
                    'test_auc': test_auc,
                    'type': 'fast'
                }
                
                self.logger.info(f"✅ {model_name} - CV F1: {cv_f1:.4f}±{cv_std:.4f}, Val F1: {val_f1:.4f}, Time: {training_time:.2f}s")
                
                # Update best model
                if val_f1 > self.best_score:
                    self.best_score = val_f1
                    self.best_model = model
                    self.best_model_name = model_name
                
            except Exception as e:
                self.logger.error(f"❌ Error training {model_name}: {e}")
                continue
        
        # Sort results
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1]['val_f1'], reverse=True))
        
        self.logger.info("🏆 Models ranked by validation F1:")
        for i, (model_name, result) in enumerate(sorted_results.items(), 1):
            self.logger.info(f"   {i}. {model_name}: F1={result['val_f1']:.4f}")
        
        return sorted_results
    
    def create_fast_ensembles(self, model_results):
        """Create fast ensembles"""
        self.logger.info("🎭 Creating fast ensembles...")
        
        # Get top 3 models
        top_models = list(model_results.keys())[:3]
        
        if len(top_models) < 2:
            self.logger.warning("⚠️ Not enough models for ensemble")
            return {}
        
        base_models = [(name, model_results[name]['model']) for name in top_models]
        
        # Calculate weights
        weights = [model_results[name]['val_f1'] for name in top_models]
        total_weight = sum(weights)
        weights = [w/total_weight for w in weights]
        
        ensembles = {}
        
        # Fast Voting Ensemble
        voting = VotingClassifier(
            estimators=base_models,
            voting='soft',
            weights=weights
        )
        
        start_time = time.time()
        voting.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = voting.predict(self.X_val)
        y_val_proba = voting.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['FastVoting'] = {
            'model': voting,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Fast Stacking
        stacking = StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000),
            cv=3,  # Fewer folds for speed
            stack_method='predict_proba'
        )
        
        start_time = time.time()
        stacking.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = stacking.predict(self.X_val)
        y_val_proba = stacking.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['FastStacking'] = {
            'model': stacking,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Calibrated Voting
        calibrated = CalibratedClassifierCV(voting, method='isotonic', cv=3)
        
        start_time = time.time()
        calibrated.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = calibrated.predict(self.X_val)
        y_val_proba = calibrated.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['CalibratedVoting'] = {
            'model': calibrated,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        self.logger.info("🎯 Fast Ensemble Results:")
        for name, result in ensembles.items():
            self.logger.info(f"   {name}: F1={result['val_f1']:.4f}, AUC={result['val_auc']:.4f}, Time={result['training_time']:.2f}s")
            
            # Update best model
            if result['val_f1'] > self.best_score:
                self.best_score = result['val_f1']
                self.best_model = result['model']
                self.best_model_name = name
        
        return ensembles
    
    def comprehensive_evaluation(self):
        """Comprehensive evaluation"""
        self.logger.info("🔍 Performing comprehensive evaluation...")
        
        if self.best_model is None:
            self.logger.error("❌ No best model available")
            return None
        
        # Test predictions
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
        
        self.logger.info(f"🏆 FINAL RESULTS for {self.best_model_name}:")
        self.logger.info(f"   📊 Accuracy: {metrics['accuracy']:.4f}")
        self.logger.info(f"   🎯 Precision: {metrics['precision']:.4f}")
        self.logger.info(f"   🔄 Recall: {metrics['recall']:.4f}")
        self.logger.info(f"   ⭐ F1 Score: {metrics['f1_score']:.4f}")
        self.logger.info(f"   📈 ROC AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def save_fast_model(self, save_dir="models/"):
        """Save the fast model"""
        self.logger.info("💾 Saving fast model...")
        
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save best model
        model_path = f"{save_dir}/fast_best_model.pkl"
        joblib.dump(self.best_model, model_path)
        
        # Save metadata
        metrics = self.comprehensive_evaluation()
        
        metadata = {
            'model_name': self.best_model_name,
            'model_type': type(self.best_model).__name__,
            'feature_names': self.feature_names,
            'selected_features': self.selected_features,
            'best_score': self.best_score,
            'training_samples': len(self.X_train),
            'validation_samples': len(self.X_val),
            'test_samples': len(self.X_test),
            'metrics': metrics,
            'fast_version': '1.0'
        }
        
        metadata_path = f"{save_dir}/fast_best_model_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        
        # Save preprocessing components
        self.preprocessor.save_preprocessors(save_dir)
        
        self.logger.info(f"✅ Fast model saved to {save_dir}")
        self.logger.info(f"🏆 Best model: {self.best_model_name} (F1: {self.best_score:.4f})")
        
        return model_path, metadata_path
    
    def run_fast_pipeline(self, use_realistic_data=True):
        """Run the fast training pipeline"""
        self.logger.info("⚡ STARTING FAST TRAINING PIPELINE...")
        total_start_time = time.time()
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data)
        
        # Fast feature selection
        self.perform_fast_feature_selection(k=20)
        
        # Define fast models
        self.define_fast_models()
        
        # Train models
        model_results = self.train_fast_models()
        
        # Create ensembles
        ensembles = self.create_fast_ensembles(model_results)
        
        # Evaluation
        final_metrics = self.comprehensive_evaluation()
        
        # Save model
        model_path, metadata_path = self.save_fast_model()
        
        total_time = time.time() - total_start_time
        
        self.logger.info("🎊 FAST TRAINING PIPELINE COMPLETED!")
        self.logger.info(f"⏱️ Total time: {total_time:.2f} seconds")
        self.logger.info(f"🏆 Best model: {self.best_model_name}")
        self.logger.info(f"⭐ Best F1 Score: {self.best_score:.4f}")
        
        return {
            'best_model_name': self.best_model_name,
            'best_score': self.best_score,
            'model_path': model_path,
            'metadata_path': metadata_path,
            'final_metrics': final_metrics,
            'training_time': total_time,
            'model_results': model_results,
            'ensembles': ensembles
        }


if __name__ == "__main__":
    # Run fast training
    trainer = FastUltimateTrainer()
    
    results = trainer.run_fast_pipeline(use_realistic_data=True)
    
    print(f"\n🎊 FAST TRAINING COMPLETED!")
    print(f"🏆 Best Model: {results['best_model_name']}")
    print(f"⭐ Best F1 Score: {results['best_score']:.4f}")
    print(f"⏱️ Training Time: {results['training_time']:.2f} seconds")
    print(f"💾 Model saved to: {results['model_path']}")
    
    if results['final_metrics']:
        metrics = results['final_metrics']
        print(f"\n📊 FINAL METRICS:")
        print(f"   📊 Accuracy: {metrics['accuracy']:.4f}")
        print(f"   🎯 Precision: {metrics['precision']:.4f}")
        print(f"   🔄 Recall: {metrics['recall']:.4f}")
        print(f"   ⭐ F1 Score: {metrics['f1_score']:.4f}")
        print(f"   📈 ROC AUC: {metrics['roc_auc']:.4f}")
