"""
Optimized Professional Model Trainer
Focus on CPU optimization with advanced techniques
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


class OptimizedTrainer:
    """
    Optimized professional trainer with advanced ML techniques
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the optimized trainer"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=15000)
        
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
        
        self.logger.info("🚀 Optimized Professional Trainer initialized")
    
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
        self.logger.info("🔄 Loading and preparing training data...")
        
        if use_realistic_data:
            self.logger.info("📊 Generating large realistic training dataset...")
            df = self.data_generator.generate_realistic_dataset()
            
            df.to_csv('data/optimized_training_data.csv', index=False)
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
        
        # Split data
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
        )
        
        self.logger.info(f"📊 Training set shape: {self.X_train.shape}")
        self.logger.info(f"📊 Validation set shape: {self.X_val.shape}")
        self.logger.info(f"📊 Test set shape: {self.X_test.shape}")
        self.logger.info(f"🔧 Feature count: {len(self.feature_names)}")
        
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    def clean_data(self):
        """Clean data by handling NaN values"""
        self.logger.info("🧹 Cleaning data...")
        
        # Fill NaN values with median for numerical columns
        self.X_train = self.X_train.fillna(self.X_train.median())
        self.X_val = self.X_val.fillna(self.X_train.median())
        self.X_test = self.X_test.fillna(self.X_train.median())
        
        # Remove any remaining rows with NaN
        train_mask = ~self.X_train.isna().any(axis=1)
        val_mask = ~self.X_val.isna().any(axis=1)
        test_mask = ~self.X_test.isna().any(axis=1)
        
        self.X_train = self.X_train[train_mask]
        self.y_train = self.y_train[train_mask]
        
        self.X_val = self.X_val[val_mask]
        self.y_val = self.y_val[val_mask]
        
        self.X_test = self.X_test[test_mask]
        self.y_test = self.y_test[test_mask]
        
        self.logger.info(f"✅ Data cleaned. Train: {self.X_train.shape}, Val: {self.X_val.shape}, Test: {self.X_test.shape}")
    
    def perform_feature_selection(self, method='importance', k=20):
        """Perform advanced feature selection"""
        self.logger.info(f"🎯 Performing feature selection using {method}...")
        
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
    
    def define_optimized_models(self):
        """Define optimized models with best parameters"""
        
        # Optimized XGBoost
        xgb_model = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.03,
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
        )
        
        # Optimized LightGBM
        lgb_model = lgb.LGBMClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.03,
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
        )
        
        # High-performance Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=400,
            max_depth=15,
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
            n_estimators=300,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            min_samples_split=5,
            max_features='sqrt',
            random_state=42
        )
        
        # Extra Trees for diversity
        from sklearn.ensemble import ExtraTreesClassifier
        et_model = ExtraTreesClassifier(
            n_estimators=400,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        
        self.models = {
            'XGBoost_Optimized': {'model': xgb_model, 'type': 'gradient_boosting'},
            'LightGBM_Optimized': {'model': lgb_model, 'type': 'gradient_boosting'},
            'RandomForest_Optimized': {'model': rf_model, 'type': 'tree'},
            'GradientBoosting_Optimized': {'model': gb_model, 'type': 'gradient_boosting'},
            'ExtraTrees_Optimized': {'model': et_model, 'type': 'tree'}
        }
        
        self.logger.info(f"🤖 Defined {len(self.models)} optimized models")
    
    def train_models_with_cross_validation(self):
        """Train models with cross-validation"""
        self.logger.info("🚀 Training optimized models with cross-validation...")
        
        results = {}
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for model_name, model_info in self.models.items():
            self.logger.info(f"📊 Training {model_name}...")
            
            start_time = time.time()
            model = model_info['model']
            
            try:
                # Cross-validation
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=cv, scoring='f1', n_jobs=-1)
                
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
                val_f1 = f1_score(self.y_val, y_val_pred)
                val_auc = roc_auc_score(self.y_val, y_val_proba)
                test_f1 = f1_score(self.y_test, y_test_pred)
                test_auc = roc_auc_score(self.y_test, y_test_proba)
                
                results[model_name] = {
                    'model': model,
                    'cv_f1': cv_f1,
                    'cv_std': cv_scores.std(),
                    'training_time': training_time,
                    'val_f1': val_f1,
                    'val_auc': val_auc,
                    'test_f1': test_f1,
                    'test_auc': test_auc,
                    'type': model_info['type']
                }
                
                self.logger.info(f"✅ {model_name} - CV F1: {cv_f1:.4f}±{cv_scores.std():.4f}, Val F1: {val_f1:.4f}, Test F1: {test_f1:.4f}, Time: {training_time:.2f}s")
                
                # Update best model based on validation F1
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
            self.logger.info(f"   {i}. {model_name}: F1={result['val_f1']:.4f} (CV: {result['cv_f1']:.4f}±{result['cv_std']:.4f})")
        
        return sorted_results
    
    def create_advanced_ensembles(self, model_results):
        """Create advanced ensemble models"""
        self.logger.info("🎭 Creating advanced ensembles...")
        
        # Get top 4 models
        top_models = list(model_results.keys())[:4]
        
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
        
        # Stacking Ensemble with Logistic Regression
        stacking_lr = StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000),
            cv=5,
            stack_method='predict_proba'
        )
        
        start_time = time.time()
        stacking_lr.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = stacking_lr.predict(self.X_val)
        y_val_proba = stacking_lr.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['Stacking_LR'] = {
            'model': stacking_lr,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Stacking Ensemble with Random Forest
        stacking_rf = StackingClassifier(
            estimators=base_models,
            final_estimator=RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
            cv=5,
            stack_method='predict_proba'
        )
        
        start_time = time.time()
        stacking_rf.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = stacking_rf.predict(self.X_val)
        y_val_proba = stacking_rf.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['Stacking_RF'] = {
            'model': stacking_rf,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Calibrated Weighted Voting for better probabilities
        calibrated_voting = CalibratedClassifierCV(weighted_voting, method='isotonic', cv=3)
        
        start_time = time.time()
        calibrated_voting.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = calibrated_voting.predict(self.X_val)
        y_val_proba = calibrated_voting.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['CalibratedVoting'] = {
            'model': calibrated_voting,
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
    
    def save_optimized_model(self, save_dir="models/"):
        """Save the optimized model and components"""
        self.logger.info("💾 Saving optimized model and components...")
        
        # Create directory
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save best model
        model_path = f"{save_dir}/optimized_best_model.pkl"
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
            'training_history': self.training_history,
            'optimized_version': '3.0'
        }
        
        metadata_path = f"{save_dir}/optimized_best_model_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        
        # Save preprocessing components
        self.preprocessor.save_preprocessors(save_dir)
        
        self.logger.info(f"✅ Optimized model saved to {save_dir}")
        self.logger.info(f"🏆 Best model: {self.best_model_name} (F1: {self.best_score:.4f})")
        
        return model_path, metadata_path
    
    def run_optimized_pipeline(self, use_realistic_data=True):
        """Run the complete optimized training pipeline"""
        self.logger.info("🚀 STARTING OPTIMIZED PROFESSIONAL TRAINING PIPELINE...")
        total_start_time = time.time()
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data)
        
        # Clean data
        self.clean_data()
        
        # Feature selection
        self.perform_feature_selection(method='importance', k=20)
        
        # Define optimized models
        self.define_optimized_models()
        
        # Train models with cross-validation
        model_results = self.train_models_with_cross_validation()
        
        # Create advanced ensembles
        ensembles = self.create_advanced_ensembles(model_results)
        
        # Comprehensive evaluation
        final_metrics = self.comprehensive_evaluation()
        
        # Save model
        model_path, metadata_path = self.save_optimized_model()
        
        total_time = time.time() - total_start_time
        
        self.logger.info("🎊 OPTIMIZED TRAINING PIPELINE COMPLETED!")
        self.logger.info(f"⏱️ Total training time: {total_time:.2f} seconds")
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
    # Run optimized training
    trainer = OptimizedTrainer()
    
    results = trainer.run_optimized_pipeline(use_realistic_data=True)
    
    print(f"\n🎊 OPTIMIZED TRAINING COMPLETED!")
    print(f"🏆 Best Model: {results['best_model_name']}")
    print(f"⭐ Best F1 Score: {results['best_score']:.4f}")
    print(f"⏱️ Training Time: {results['training_time']:.2f} seconds")
    print(f"💾 Model saved to: {results['model_path']}")
    
    if results['final_metrics']:
        metrics = results['final_metrics']
        print(f"\n📊 FINAL TEST METRICS:")
        print(f"   📊 Accuracy: {metrics['accuracy']:.4f}")
        print(f"   🎯 Precision: {metrics['precision']:.4f}")
        print(f"   🔄 Recall: {metrics['recall']:.4f}")
        print(f"   ⭐ F1 Score: {metrics['f1_score']:.4f}")
        print(f"   📈 ROC AUC: {metrics['roc_auc']:.4f}")
