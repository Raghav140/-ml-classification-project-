"""
Ultimate Professional Trainer - Combines All Best Approaches
Advanced hyperparameter optimization, ensemble methods, and professional ML techniques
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

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE, SelectFromModel
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

import xgboost as xgb
import lightgbm as lgb

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class UltimateTrainer:
    """
    Ultimate professional trainer with all advanced techniques
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the ultimate trainer"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=25000)
        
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
        
        # Preprocessing pipelines
        self.scaler = RobustScaler()
        self.imputer = SimpleImputer(strategy='median')
        
        self.logger.info("🚀 Ultimate Professional Trainer initialized")
    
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
        """Load and prepare training data with advanced preprocessing"""
        self.logger.info("🔄 Loading and preparing data for ultimate training...")
        
        if use_realistic_data:
            self.logger.info("📊 Generating ultra-large realistic training dataset...")
            df = self.data_generator.generate_realistic_dataset()
            
            df.to_csv('data/ultimate_training_data.csv', index=False)
            self.logger.info(f"✅ Ultimate training data saved: {df.shape}")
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
        
        # Split data with stratification
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp
        )
        
        # Advanced data cleaning
        self._advanced_data_cleaning()
        
        self.logger.info(f"📊 Training set shape: {self.X_train.shape}")
        self.logger.info(f"📊 Validation set shape: {self.X_val.shape}")
        self.logger.info(f"📊 Test set shape: {self.X_test.shape}")
        self.logger.info(f"🔧 Feature count: {len(self.feature_names)}")
        
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    def _advanced_data_cleaning(self):
        """Advanced data cleaning and preprocessing"""
        self.logger.info("🧹 Performing advanced data cleaning...")
        
        # Handle missing values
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
        
        # Remove outliers using IQR method
        for column in self.X_train.select_dtypes(include=[np.number]).columns:
            Q1 = self.X_train[column].quantile(0.25)
            Q3 = self.X_train[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Cap outliers instead of removing them
            self.X_train[column] = np.clip(self.X_train[column], lower_bound, upper_bound)
            self.X_val[column] = np.clip(self.X_val[column], lower_bound, upper_bound)
            self.X_test[column] = np.clip(self.X_test[column], lower_bound, upper_bound)
        
        self.logger.info(f"✅ Advanced cleaning completed. Train: {self.X_train.shape}, Val: {self.X_val.shape}, Test: {self.X_test.shape}")
    
    def perform_advanced_feature_selection(self, method='hybrid', k=25):
        """Perform advanced feature selection using multiple methods"""
        self.logger.info(f"🎯 Performing advanced feature selection using {method}...")
        
        if method == 'hybrid':
            # Combine multiple feature selection methods
            
            # Method 1: Feature importance from Random Forest
            rf_selector = SelectFromModel(
                RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
                max_features=k
            )
            rf_selector.fit(self.X_train, self.y_train)
            rf_features = self.X_train.columns[rf_selector.get_support()].tolist()
            
            # Method 2: Statistical tests
            kbest_selector = SelectKBest(score_func=f_classif, k=k)
            kbest_selector.fit(self.X_train, self.y_train)
            kbest_features = self.X_train.columns[kbest_selector.get_support()].tolist()
            
            # Method 3: Recursive Feature Elimination
            rfe_selector = RFE(
                estimator=LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000),
                n_features_to_select=k
            )
            rfe_selector.fit(self.X_train, self.y_train)
            rfe_features = self.X_train.columns[rfe_selector.get_support()].tolist()
            
            # Combine results (intersection of all methods)
            all_features = set(rf_features + kbest_features + rfe_features)
            
            # Rank features by frequency of selection
            feature_scores = {}
            for feature in all_features:
                score = 0
                if feature in rf_features:
                    score += 1
                if feature in kbest_features:
                    score += 1
                if feature in rfe_features:
                    score += 1
                feature_scores[feature] = score
            
            # Select top k features
            sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
            self.selected_features = [f[0] for f in sorted_features[:k]]
            
            self.logger.info(f"🏆 Top 10 features by selection frequency:")
            for i, (feature, score) in enumerate(sorted_features[:10], 1):
                self.logger.info(f"   {i}. {feature}: selected {score}/3 times")
        
        # Apply feature selection
        self.X_train = self.X_train[self.selected_features]
        self.X_val = self.X_val[self.selected_features]
        self.X_test = self.X_test[self.selected_features]
        self.feature_names = self.selected_features
        
        self.logger.info(f"✅ Advanced feature selection completed. Selected {len(self.selected_features)} features")
    
    def define_ultimate_models(self):
        """Define the ultimate set of models with optimized parameters"""
        
        models = {
            # Gradient Boosting Models
            'XGBoost_Ultimate': xgb.XGBClassifier(
                n_estimators=500,
                max_depth=7,
                learning_rate=0.01,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=2,
                gamma=0.2,
                reg_alpha=0.2,
                reg_lambda=2,
                scale_pos_weight=4,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss'
            ),
            
            'LightGBM_Ultimate': lgb.LGBMClassifier(
                n_estimators=500,
                max_depth=7,
                learning_rate=0.01,
                num_leaves=127,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_samples=30,
                reg_alpha=0.2,
                reg_lambda=0.2,
                scale_pos_weight=4,
                objective='binary',
                metric='binary_logloss',
                random_state=42,
                verbose=-1,
                n_jobs=-1
            ),
            
            # Random Forest Models
            'RandomForest_Ultimate': RandomForestClassifier(
                n_estimators=500,
                max_depth=20,
                min_samples_split=3,
                min_samples_leaf=1,
                max_features='sqrt',
                class_weight='balanced',
                bootstrap=True,
                random_state=42,
                n_jobs=-1
            ),
            
            'ExtraTrees_Ultimate': ExtraTreesClassifier(
                n_estimators=500,
                max_depth=20,
                min_samples_split=3,
                min_samples_leaf=1,
                max_features='sqrt',
                class_weight='balanced',
                bootstrap=False,
                random_state=42,
                n_jobs=-1
            ),
            
            # Boosting Models
            'GradientBoosting_Ultimate': GradientBoostingClassifier(
                n_estimators=400,
                learning_rate=0.01,
                max_depth=7,
                subsample=0.85,
                min_samples_split=3,
                max_features='sqrt',
                random_state=42
            ),
            
            'AdaBoost_Ultimate': AdaBoostClassifier(
                n_estimators=300,
                learning_rate=0.01,
                random_state=42
            ),
            
            # Linear Models
            'LogisticRegression_Ultimate': LogisticRegression(
                C=0.1,
                penalty='l2',
                class_weight='balanced',
                random_state=42,
                max_iter=2000,
                solver='liblinear'
            ),
            
            # Other Models
            'SVM_Ultimate': SVC(
                C=1.0,
                kernel='rbf',
                probability=True,
                class_weight='balanced',
                random_state=42
            ),
            
            'KNN_Ultimate': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                algorithm='auto'
            ),
            
            'NaiveBayes_Ultimate': GaussianNB()
        }
        
        self.models = {name: {'model': model, 'type': self._get_model_type(name)} for name, model in models.items()}
        
        self.logger.info(f"🤖 Defined {len(self.models)} ultimate models")
    
    def _get_model_type(self, model_name):
        """Get model type for categorization"""
        if 'XGBoost' in model_name or 'LightGBM' in model_name or 'GradientBoosting' in model_name or 'AdaBoost' in model_name:
            return 'gradient_boosting'
        elif 'RandomForest' in model_name or 'ExtraTrees' in model_name:
            return 'tree'
        elif 'LogisticRegression' in model_name or 'SVM' in model_name or 'KNN' in model_name or 'NaiveBayes' in model_name:
            return 'linear'
        else:
            return 'other'
    
    def train_models_with_advanced_validation(self):
        """Train models with advanced validation techniques"""
        self.logger.info("🚀 Training ultimate models with advanced validation...")
        
        results = {}
        cv = StratifiedKFold(n_splits=7, shuffle=True, random_state=42)
        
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
                    'type': model_info['type']
                }
                
                self.logger.info(f"✅ {model_name} - CV F1: {cv_f1:.4f}±{cv_std:.4f}, Val F1: {val_f1:.4f}, Test F1: {test_f1:.4f}, Time: {training_time:.2f}s")
                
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
    
    def create_ultimate_ensembles(self, model_results):
        """Create ultimate ensemble models"""
        self.logger.info("🎭 Creating ultimate ensembles...")
        
        # Get top 6 models for diversity
        top_models = list(model_results.keys())[:6]
        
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
        
        # Ultimate Weighted Voting
        voting_ultimate = VotingClassifier(
            estimators=base_models,
            voting='soft',
            weights=weights
        )
        
        start_time = time.time()
        voting_ultimate.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = voting_ultimate.predict(self.X_val)
        y_val_proba = voting_ultimate.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['UltimateVoting'] = {
            'model': voting_ultimate,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Ultimate Stacking with Logistic Regression
        stacking_lr = StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(random_state=42, class_weight='balanced', max_iter=2000),
            cv=7,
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
        
        ensembles['UltimateStacking_LR'] = {
            'model': stacking_lr,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Ultimate Stacking with Random Forest
        stacking_rf = StackingClassifier(
            estimators=base_models,
            final_estimator=RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
            cv=7,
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
        
        ensembles['UltimateStacking_RF'] = {
            'model': stacking_rf,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Ultimate Stacking with XGBoost
        stacking_xgb = StackingClassifier(
            estimators=base_models,
            final_estimator=xgb.XGBClassifier(n_estimators=200, random_state=42, eval_metric='logloss'),
            cv=7,
            stack_method='predict_proba'
        )
        
        start_time = time.time()
        stacking_xgb.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = stacking_xgb.predict(self.X_val)
        y_val_proba = stacking_xgb.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['UltimateStacking_XGB'] = {
            'model': stacking_xgb,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        # Calibrated Ultimate Voting
        calibrated_voting = CalibratedClassifierCV(voting_ultimate, method='isotonic', cv=5)
        
        start_time = time.time()
        calibrated_voting.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = calibrated_voting.predict(self.X_val)
        y_val_proba = calibrated_voting.predict_proba(self.X_val)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        ensembles['CalibratedUltimateVoting'] = {
            'model': calibrated_voting,
            'training_time': training_time,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'type': 'ensemble'
        }
        
        self.logger.info("🎯 Ultimate Ensemble Results:")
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
    
    def save_ultimate_model(self, save_dir="models/"):
        """Save the ultimate model and components"""
        self.logger.info("💾 Saving ultimate model and components...")
        
        # Create directory
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save best model
        model_path = f"{save_dir}/ultimate_best_model.pkl"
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
            'ultimate_version': '4.0'
        }
        
        metadata_path = f"{save_dir}/ultimate_best_model_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        
        # Save preprocessing components
        self.preprocessor.save_preprocessors(save_dir)
        
        self.logger.info(f"✅ Ultimate model saved to {save_dir}")
        self.logger.info(f"🏆 Best model: {self.best_model_name} (F1: {self.best_score:.4f})")
        
        return model_path, metadata_path
    
    def run_ultimate_pipeline(self, use_realistic_data=True):
        """Run the complete ultimate training pipeline"""
        self.logger.info("🚀 STARTING ULTIMATE PROFESSIONAL TRAINING PIPELINE...")
        total_start_time = time.time()
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data)
        
        # Advanced feature selection
        self.perform_advanced_feature_selection(method='hybrid', k=25)
        
        # Define ultimate models
        self.define_ultimate_models()
        
        # Train models with advanced validation
        model_results = self.train_models_with_advanced_validation()
        
        # Create ultimate ensembles
        ensembles = self.create_ultimate_ensembles(model_results)
        
        # Comprehensive evaluation
        final_metrics = self.comprehensive_evaluation()
        
        # Save model
        model_path, metadata_path = self.save_ultimate_model()
        
        total_time = time.time() - total_start_time
        
        self.logger.info("🎊 ULTIMATE TRAINING PIPELINE COMPLETED!")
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
    # Run ultimate training
    trainer = UltimateTrainer()
    
    results = trainer.run_ultimate_pipeline(use_realistic_data=True)
    
    print(f"\n🎊 ULTIMATE TRAINING COMPLETED!")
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
