"""
Deep Learning Model Trainer for Loan Approval Predictor
Implements neural networks with advanced optimization techniques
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

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class DeepLearningTrainer:
    """
    Deep Learning trainer with neural networks and advanced optimization
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the deep learning trainer"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=20000)
        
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
        
        # Scaler for neural networks
        self.scaler = StandardScaler()
        
        self.logger.info("🧠 Deep Learning Trainer initialized")
    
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
        """Load and prepare training data for deep learning"""
        self.logger.info("🔄 Loading and preparing data for deep learning...")
        
        if use_realistic_data:
            self.logger.info("📊 Generating large realistic training dataset...")
            df = self.data_generator.generate_realistic_dataset()
            
            df.to_csv('data/deep_learning_training_data.csv', index=False)
            self.logger.info(f"✅ Deep learning training data saved: {df.shape}")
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
        
        # Clean data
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
        
        # Scale features for neural networks
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_val_scaled = self.scaler.transform(self.X_val)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        self.logger.info(f"📊 Training set shape: {self.X_train.shape}")
        self.logger.info(f"📊 Validation set shape: {self.X_val.shape}")
        self.logger.info(f"📊 Test set shape: {self.X_test.shape}")
        self.logger.info(f"🔧 Feature count: {len(self.feature_names)}")
        
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    def create_simple_neural_network(self, input_dim):
        """Create a simple neural network using scikit-learn's MLPClassifier"""
        from sklearn.neural_network import MLPClassifier
        
        model = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=32,
            learning_rate_init=0.001,
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            verbose=False
        )
        
        return model
    
    def create_deep_neural_network(self, input_dim):
        """Create a deep neural network"""
        from sklearn.neural_network import MLPClassifier
        
        model = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64, 32, 16),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size=64,
            learning_rate_init=0.0001,
            max_iter=1000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            verbose=False
        )
        
        return model
    
    def create_wide_neural_network(self, input_dim):
        """Create a wide neural network"""
        from sklearn.neural_network import MLPClassifier
        
        model = MLPClassifier(
            hidden_layer_sizes=(512, 256, 128),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size=128,
            learning_rate_init=0.0001,
            max_iter=800,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=12,
            verbose=False
        )
        
        return model
    
    def train_neural_networks(self):
        """Train multiple neural network architectures"""
        self.logger.info("🧠 Training deep learning models...")
        
        input_dim = self.X_train_scaled.shape[1]
        
        # Define neural network models
        models = {
            'Simple_NN': self.create_simple_neural_network(input_dim),
            'Deep_NN': self.create_deep_neural_network(input_dim),
            'Wide_NN': self.create_wide_neural_network(input_dim)
        }
        
        results = {}
        
        for model_name, model in models.items():
            self.logger.info(f"📊 Training {model_name}...")
            
            start_time = time.time()
            
            try:
                # Train model
                model.fit(self.X_train_scaled, self.y_train)
                
                training_time = time.time() - start_time
                
                # Validation predictions
                y_val_pred = model.predict(self.X_val_scaled)
                y_val_proba = model.predict_proba(self.X_val_scaled)[:, 1]
                
                # Test predictions
                y_test_pred = model.predict(self.X_test_scaled)
                y_test_proba = model.predict_proba(self.X_test_scaled)[:, 1]
                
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
                    'type': 'neural_network'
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
        
        self.logger.info("🏆 Neural Networks ranked by validation F1 score:")
        for i, (model_name, result) in enumerate(sorted_results.items(), 1):
            self.logger.info(f"   {i}. {model_name}: F1={result['val_f1']:.4f}")
        
        return sorted_results
    
    def create_hybrid_ensemble(self, dl_results, traditional_results):
        """Create hybrid ensemble combining deep learning and traditional models"""
        self.logger.info("🎭 Creating hybrid ensemble...")
        
        # Get best models from each category
        best_dl = list(dl_results.keys())[0] if dl_results else None
        best_trad = list(traditional_results.keys())[0] if traditional_results else None
        
        if not best_dl or not best_trad:
            self.logger.warning("⚠️ Not enough models for hybrid ensemble")
            return {}
        
        from sklearn.ensemble import VotingClassifier
        
        # Prepare base models
        base_models = []
        
        if best_dl:
            base_models.append((f'DL_{best_dl}', dl_results[best_dl]['model']))
        
        if best_trad:
            base_models.append((f'TRAD_{best_trad}', traditional_results[best_trad]['model']))
        
        # Create hybrid ensemble
        hybrid = VotingClassifier(
            estimators=base_models,
            voting='soft'
        )
        
        start_time = time.time()
        hybrid.fit(self.X_train_scaled, self.y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_val_pred = hybrid.predict(self.X_val_scaled)
        y_val_proba = hybrid.predict_proba(self.X_val_scaled)[:, 1]
        val_f1 = f1_score(self.y_val, y_val_pred)
        val_auc = roc_auc_score(self.y_val, y_val_proba)
        
        hybrid_result = {
            'Hybrid_Ensemble': {
                'model': hybrid,
                'training_time': training_time,
                'val_f1': val_f1,
                'val_auc': val_auc,
                'type': 'hybrid_ensemble'
            }
        }
        
        self.logger.info(f"🎯 Hybrid Ensemble: F1={val_f1:.4f}, AUC={val_auc:.4f}, Time={training_time:.2f}s")
        
        # Update best model
        if val_f1 > self.best_score:
            self.best_score = val_f1
            self.best_model = hybrid
            self.best_model_name = 'Hybrid_Ensemble'
        
        return hybrid_result
    
    def load_traditional_models(self):
        """Load previously trained traditional models for comparison"""
        try:
            # Try to load the optimized model
            model_path = "models/optimized_best_model.pkl"
            if os.path.exists(model_path):
                traditional_model = joblib.load(model_path)
                
                # Test traditional model on current data
                y_val_pred = traditional_model.predict(self.X_val)
                y_val_proba = traditional_model.predict_proba(self.X_val)[:, 1]
                val_f1 = f1_score(self.y_val, y_val_pred)
                val_auc = roc_auc_score(self.y_val, y_val_proba)
                
                traditional_results = {
                    'Traditional_Optimized': {
                        'model': traditional_model,
                        'val_f1': val_f1,
                        'val_auc': val_auc,
                        'type': 'traditional'
                    }
                }
                
                self.logger.info(f"✅ Loaded traditional model: F1={val_f1:.4f}")
                return traditional_results
            else:
                self.logger.warning("⚠️ No traditional model found")
                return {}
                
        except Exception as e:
            self.logger.error(f"❌ Error loading traditional model: {e}")
            return {}
    
    def comprehensive_evaluation(self):
        """Comprehensive evaluation on test set"""
        self.logger.info("🔍 Performing comprehensive evaluation...")
        
        if self.best_model is None:
            self.logger.error("❌ No best model available for evaluation")
            return None
        
        # Test predictions
        if 'Hybrid' in self.best_model_name or 'NN' in self.best_model_name:
            y_pred = self.best_model.predict(self.X_test_scaled)
            y_proba = self.best_model.predict_proba(self.X_test_scaled)[:, 1]
        else:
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
    
    def save_deep_learning_model(self, save_dir="models/"):
        """Save the deep learning model and components"""
        self.logger.info("💾 Saving deep learning model and components...")
        
        # Create directory
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save best model
        model_path = f"{save_dir}/deep_learning_best_model.pkl"
        joblib.dump(self.best_model, model_path)
        
        # Save scaler
        scaler_path = f"{save_dir}/deep_learning_scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        
        # Save metadata
        metrics = self.comprehensive_evaluation()
        
        metadata = {
            'model_name': self.best_model_name,
            'model_type': type(self.best_model).__name__,
            'feature_names': self.feature_names,
            'best_score': self.best_score,
            'training_samples': len(self.X_train),
            'validation_samples': len(self.X_val),
            'test_samples': len(self.X_test),
            'metrics': metrics,
            'training_history': self.training_history,
            'deep_learning_version': '1.0'
        }
        
        metadata_path = f"{save_dir}/deep_learning_best_model_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        
        self.logger.info(f"✅ Deep learning model saved to {save_dir}")
        self.logger.info(f"🏆 Best model: {self.best_model_name} (F1: {self.best_score:.4f})")
        
        return model_path, metadata_path
    
    def run_deep_learning_pipeline(self, use_realistic_data=True):
        """Run the complete deep learning training pipeline"""
        self.logger.info("🚀 STARTING DEEP LEARNING TRAINING PIPELINE...")
        total_start_time = time.time()
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data)
        
        # Train neural networks
        dl_results = self.train_neural_networks()
        
        # Load traditional models for comparison
        traditional_results = self.load_traditional_models()
        
        # Create hybrid ensemble
        hybrid_results = self.create_hybrid_ensemble(dl_results, traditional_results)
        
        # Combine all results
        all_results = {**dl_results, **traditional_results, **hybrid_results}
        
        # Comprehensive evaluation
        final_metrics = self.comprehensive_evaluation()
        
        # Save model
        model_path, metadata_path = self.save_deep_learning_model()
        
        total_time = time.time() - total_start_time
        
        self.logger.info("🎊 DEEP LEARNING TRAINING PIPELINE COMPLETED!")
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
            'dl_results': dl_results,
            'traditional_results': traditional_results,
            'hybrid_results': hybrid_results,
            'all_results': all_results
        }


if __name__ == "__main__":
    # Run deep learning training
    trainer = DeepLearningTrainer()
    
    results = trainer.run_deep_learning_pipeline(use_realistic_data=True)
    
    print(f"\n🎊 DEEP LEARNING TRAINING COMPLETED!")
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
