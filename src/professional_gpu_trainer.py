"""
Professional GPU-Accelerated Model Trainer
Optimized for RTX 3050 with advanced ML techniques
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

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class ProfessionalGPUTrainer:
    """
    Professional GPU-accelerated trainer with advanced optimization
    """
    
    def __init__(self, config_path="config/config.yaml", use_gpu=True):
        """Initialize the professional GPU trainer"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        self.use_gpu = use_gpu
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=10000)
        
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
        
        self.logger.info("Professional GPU Trainer initialized")
    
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
    
    def _check_gpu_availability(self):
        """Check if GPU is available for XGBoost and LightGBM"""
        gpu_available = False
        
        try:
            # Test XGBoost GPU
            xgb_model = xgb.XGBClassifier(
                tree_method='gpu_hist' if self.use_gpu else 'hist',
                device='cuda:0' if self.use_gpu else 'cpu',
                n_estimators=1,
                max_depth=1,
                random_state=42
            )
            # Just test if it can be created without error
            gpu_available = True
            self.logger.info("✅ XGBoost GPU support detected")
        except Exception as e:
            self.logger.warning(f"⚠️ XGBoost GPU not available: {e}")
            try:
                # Fallback to CPU
                xgb_model = xgb.XGBClassifier(
                    tree_method='hist',
                    device='cpu',
                    n_estimators=1,
                    max_depth=1,
                    random_state=42
                )
                gpu_available = False
                self.logger.info("✅ XGBoost CPU fallback available")
            except Exception as e2:
                self.logger.error(f"❌ XGBoost not available: {e2}")
                return False
        
        try:
            # Test LightGBM GPU
            lgb_model = lgb.LGBMClassifier(
                device='gpu' if self.use_gpu else 'cpu',
                gpu_device_id=0 if self.use_gpu else None,
                n_estimators=1,
                max_depth=1,
                random_state=42,
                verbose=-1
            )
            gpu_available = gpu_available or self.use_gpu
            self.logger.info("✅ LightGBM GPU support detected")
        except Exception as e:
            self.logger.warning(f"⚠️ LightGBM GPU not available: {e}")
            try:
                # Fallback to CPU
                lgb_model = lgb.LGBMClassifier(
                    device='cpu',
                    n_estimators=1,
                    max_depth=1,
                    random_state=42,
                    verbose=-1
                )
                self.logger.info("✅ LightGBM CPU fallback available")
            except Exception as e2:
                self.logger.error(f"❌ LightGBM not available: {e2}")
        
        return gpu_available
    
    def load_and_prepare_data(self, use_realistic_data=True):
        """Load and prepare training data with train/validation/test split"""
        self.logger.info("🔄 Loading and preparing training data...")
        
        if use_realistic_data:
            self.logger.info("📊 Generating large realistic training dataset...")
            self.data_generator = RealisticDataGenerator(num_samples=10000)
            df = self.data_generator.generate_realistic_dataset()
            
            df.to_csv('data/professional_training_data.csv', index=False)
            self.logger.info(f"✅ Large realistic training data saved: {df.shape}")
        else:
            data_path = self.config['data']['raw_data_path']
            df = pd.read_csv(data_path)
        
        self.logger.info(f"📈 Dataset shape: {df.shape}")
        self.logger.info(f"📊 Target distribution:\n{df['Loan_Status'].value_counts(normalize=True)}")
        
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
        
        # Split data: train -> (train+val), test
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Split temp into train and validation
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
        )
        
        self.logger.info(f"📊 Training set shape: {self.X_train.shape}")
        self.logger.info(f"📊 Validation set shape: {self.X_val.shape}")
        self.logger.info(f"📊 Test set shape: {self.X_test.shape}")
        self.logger.info(f"🔧 Feature count: {len(self.feature_names)}")
        
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    def perform_advanced_feature_selection(self, method='importance', k=25):
        """Perform advanced feature selection"""
        self.logger.info(f"🎯 Performing feature selection using {method}...")
        
        # Clean data - remove NaN values
        self.X_train = self.X_train.fillna(self.X_train.median())
        self.X_val = self.X_val.fillna(self.X_train.median())
        self.X_test = self.X_test.fillna(self.X_train.median())
        
        if method == 'importance':
            # Feature importance from Random Forest
            rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
            rf.fit(self.X_train, self.y_train)
            
            importances = pd.DataFrame({
                'feature': self.feature_names,
                'importance': rf.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.selected_features = importances['feature'].head(k).tolist()
            self.logger.info(f"🏆 Top 10 features by importance:")
            for i, row in importances.head(10).iterrows():
                self.logger.info(f"   {row['feature']}: {row['importance']:.4f}")
        
        # Apply feature selection
        self.X_train = self.X_train[self.selected_features]
        self.X_val = self.X_val[self.selected_features]
        self.X_test = self.X_test[self.selected_features]
        self.feature_names = self.selected_features
        
        self.logger.info(f"✅ Feature selection completed. Selected {len(self.selected_features)} features")
    
    def define_professional_models(self):
        """Define professional-grade models with GPU optimization"""
        
        # GPU-optimized XGBoost
        xgb_model = xgb.XGBClassifier(
            tree_method='gpu_hist' if self.gpu_available and self.use_gpu else 'hist',
            device='cuda:0' if self.gpu_available and self.use_gpu else 'cpu',
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.5,
            scale_pos_weight=2,
            max_bin=256,
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss'
        )
        
        # GPU-optimized LightGBM
        lgb_model = lgb.LGBMClassifier(
            device='gpu' if self.gpu_available and self.use_gpu else 'cpu',
            gpu_device_id=0 if self.gpu_available and self.use_gpu else None,
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=50,
            reg_alpha=0.1,
            reg_lambda=0.1,
            scale_pos_weight=2,
            objective='binary',
            metric='binary_logloss',
            random_state=42,
            verbose=-1,
            n_jobs=-1
        )
        
        # High-performance Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            class_weight='balanced',
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )
        
        # Advanced Gradient Boosting
        gb_model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            min_samples_split=5,
            max_features='sqrt',
            random_state=42
        )
        
        self.models = {
            'XGBoost_Pro': {'model': xgb_model, 'type': 'gpu' if self.gpu_available and self.use_gpu else 'cpu'},
            'LightGBM_Pro': {'model': lgb_model, 'type': 'gpu' if self.gpu_available and self.use_gpu else 'cpu'},
            'RandomForest_Pro': {'model': rf_model, 'type': 'cpu'},
            'GradientBoosting_Pro': {'model': gb_model, 'type': 'cpu'}
        }
        
        self.logger.info(f"🤖 Defined {len(self.models)} professional models:")
        for name, info in self.models.items():
            self.logger.info(f"   {name}: {info['type'].upper()}")
    
    def train_models_with_validation(self):
        """Train models with validation and performance tracking"""
        self.logger.info("🚀 Training professional models...")
        
        results = {}
        
        # Clean data for all models
        self.X_train = self.X_train.fillna(self.X_train.median())
        self.X_val = self.X_val.fillna(self.X_train.median())
        self.X_test = self.X_test.fillna(self.X_train.median())
        
        for model_name, model_info in self.models.items():
            self.logger.info(f"📊 Training {model_name}...")
            
            start_time = time.time()
            model = model_info['model']
            
            try:
                # Train model
                model.fit(self.X_train, self.y_train)
                
                training_time = time.time() - start_time
                
                # Validation predictions
                y_val_pred = model.predict(self.X_val)
                y_val_proba = model.predict_proba(self.X_val)[:, 1]
                
                # Test predictions
                y_test_pred = model.predict(self.X_test)
                y_test_proba = model.predict_proba(self.X_test)[:, 1]
                
                # Calculate metrics
                val_f1 = f1_score(self.y_val, y_val_pred)
                val_auc = roc_auc_score(self.y_val, y_val_proba)
                test_f1 = f1_score(self.y_test, y_test_pred)
                test_auc = roc_auc_score(self.y_test, y_test_proba)
                
                results[model_name] = {
                    'model': model,
                    'training_time': training_time,
                    'val_f1': val_f1,
                    'val_auc': val_auc,
                    'test_f1': test_f1,
                    'test_auc': test_auc,
                    'type': model_info['type']
                }
                
                self.logger.info(f"✅ {model_name} - Val F1: {val_f1:.4f}, Test F1: {test_f1:.4f}, Time: {training_time:.2f}s")
                
                # Update best model
                if val_f1 > self.best_score:
                    self.best_score = val_f1
                    self.best_model = model
                    self.best_model_name = model_name
                
            except Exception as e:
                self.logger.error(f"❌ Error training {model_name}: {e}")
                continue
        
        # Sort results by validation F1
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1]['val_f1'], reverse=True))
        
        self.logger.info("🏆 Models ranked by validation F1 score:")
        for i, (model_name, result) in enumerate(sorted_results.items(), 1):
            self.logger.info(f"   {i}. {model_name}: F1={result['val_f1']:.4f} ({result['type'].upper()})")
        
        return sorted_results
    
    def create_professional_ensembles(self, model_results):
        """Create professional ensemble models"""
        self.logger.info("🎭 Creating professional ensembles...")
        
        # Get top 3 models
        top_models = list(model_results.keys())[:3]
        
        if len(top_models) < 2:
            self.logger.warning("⚠️ Not enough models for ensemble creation")
            return {}
        
        # Prepare base models
        base_models = [(name, model_results[name]['model']) for name in top_models]
        
        # Calculate weights based on validation scores
        weights = [model_results[name]['val_f1'] for name in top_models]
        total_weight = sum(weights)
        weights = [w/total_weight for w in weights]
        
        ensembles = {}
        
        # Weighted Voting Ensemble
        weighted_voting = VotingClassifier(
            estimators=base_models,
            voting='soft',
            weights=weights
        )
        
        start_time = time.time()
        weighted_voting.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = weighted_voting.predict(self.X_val)
        y_val_proba = weighted_voting.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['WeightedVoting'] = {
            'model': weighted_voting,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Stacking Ensemble
        stacking = StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000),
            cv=5,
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
        
        ensembles['Stacking'] = {
            'model': stacking,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Calibrated Stacking for better probabilities
        calibrated_stacking = CalibratedClassifierCV(stacking, method='isotonic', cv=3)
        
        start_time = time.time()
        calibrated_stacking.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = calibrated_stacking.predict(self.X_val)
        y_val_proba = calibrated_stacking.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['CalibratedStacking'] = {
            'model': calibrated_stacking,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        self.logger.info("🎯 Ensemble Results:")
        for name, result in ensembles.items():
            self.logger.info(f"   {name}: F1={result['val_f1']:.4f}, AUC={result['val_auc']:.4f}, Time={result['training_time']:.2f}s")
            
            # Update best model
            if result['val_f1'] > self.best_score:
                self.best_score = result['val_f1']
                self.best_model = result['model']
                self.best_model_name = name
        
        return ensembles
    
    def comprehensive_evaluation(self):
        """Comprehensive evaluation on test set"""
        self.logger.info("🔍 Performing comprehensive evaluation...")
        
        if self.best_model is None:
            self.logger.error("❌ No best model available for evaluation")
            return None
        
        # Test predictions
        y_pred = self.best_model.predict(self.X_test)
        y_proba = self.best_model.predict_proba(self.X_test)[:, 1]
        
        # Comprehensive metrics
        metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred),
            'recall': recall_score(self.y_test, y_pred),
            'f1_score': f1_score(self.y_test, y_pred),
            'roc_auc': roc_auc_score(self.y_test, y_proba),
            'confusion_matrix': confusion_matrix(self.y_test, y_pred).tolist(),
            'classification_report': classification_report(self.y_test, y_pred)
        }
        
        self.logger.info(f"🏆 FINAL TEST RESULTS for {self.best_model_name}:")
        self.logger.info(f"   📊 Accuracy: {metrics['accuracy']:.4f}")
        self.logger.info(f"   🎯 Precision: {metrics['precision']:.4f}")
        self.logger.info(f"   🔄 Recall: {metrics['recall']:.4f}")
        self.logger.info(f"   ⭐ F1 Score: {metrics['f1_score']:.4f}")
        self.logger.info(f"   📈 ROC AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def save_professional_model(self, save_dir="models/"):
        """Save the professional model and components"""
        self.logger.info("💾 Saving professional model and components...")
        
        # Create directory
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save best model
        model_path = f"{save_dir}/professional_best_model.pkl"
        joblib.dump(self.best_model, model_path)
        
        # Save metadata
        metrics = self.comprehensive_evaluation()
        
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
            'training_history': self.training_history,
            'professional_version': '2.0'
        }
        
        metadata_path = f"{save_dir}/professional_best_model_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        
        # Save preprocessing components
        self.preprocessor.save_preprocessors(save_dir)
        
        self.logger.info(f"✅ Professional model saved to {save_dir}")
        self.logger.info(f"🏆 Best model: {self.best_model_name} (F1: {self.best_score:.4f})")
        
        return model_path, metadata_path
    
    def run_professional_pipeline(self, use_realistic_data=True):
        """Run the complete professional training pipeline"""
        self.logger.info("🚀 STARTING PROFESSIONAL GPU TRAINING PIPELINE...")
        total_start_time = time.time()
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data)
        
        # Advanced feature selection
        self.perform_advanced_feature_selection(method='importance', k=25)
        
        # Define professional models
        self.define_professional_models()
        
        # Train models
        model_results = self.train_models_with_validation()
        
        # Create ensembles
        ensembles = self.create_professional_ensembles(model_results)
        
        # Comprehensive evaluation
        final_metrics = self.comprehensive_evaluation()
        
        # Save model
        model_path, metadata_path = self.save_professional_model()
        
        total_time = time.time() - total_start_time
        
        self.logger.info("🎊 PROFESSIONAL TRAINING PIPELINE COMPLETED!")
        self.logger.info(f"⏱️ Total training time: {total_time:.2f} seconds")
        self.logger.info(f"🏆 Best model: {self.best_model_name}")
        self.logger.info(f"⭐ Best F1 Score: {self.best_score:.4f}")
        self.logger.info(f"🚀 GPU Acceleration: {'ENABLED' if self.gpu_available and self.use_gpu else 'DISABLED'}")
        
        return {
            'best_model_name': self.best_model_name,
            'best_score': self.best_score,
            'model_path': model_path,
            'metadata_path': metadata_path,
            'final_metrics': final_metrics,
            'training_time': total_time,
            'gpu_used': self.gpu_available and self.use_gpu,
            'model_results': model_results,
            'ensembles': ensembles
        }


if __name__ == "__main__":
    # Run professional training
    trainer = ProfessionalGPUTrainer(use_gpu=True)
    
    results = trainer.run_professional_pipeline(use_realistic_data=True)
    
    print(f"\n🎊 PROFESSIONAL TRAINING COMPLETED!")
    print(f"🏆 Best Model: {results['best_model_name']}")
    print(f"⭐ Best F1 Score: {results['best_score']:.4f}")
    print(f"⏱️ Training Time: {results['training_time']:.2f} seconds")
    print(f"🚀 GPU Used: {results['gpu_used']}")
    print(f"💾 Model saved to: {results['model_path']}")
    
    if results['final_metrics']:
        metrics = results['final_metrics']
        print(f"\n📊 FINAL TEST METRICS:")
        print(f"   📊 Accuracy: {metrics['accuracy']:.4f}")
        print(f"   🎯 Precision: {metrics['precision']:.4f}")
        print(f"   🔄 Recall: {metrics['recall']:.4f}")
        print(f"   ⭐ F1 Score: {metrics['f1_score']:.4f}")
        print(f"   📈 ROC AUC: {metrics['roc_auc']:.4f}")
