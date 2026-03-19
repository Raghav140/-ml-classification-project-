"""
Model Training Module for Loan Approval Predictor
Trains and compares multiple ML algorithms
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import logging
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time

from data_loader import DataLoader
from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer


class ModelTrainer:
    """Handles training and comparison of multiple ML models"""
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize ModelTrainer with configuration
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        self.models = {}
        self.model_results = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            print(f"Error loading config: {e}")
            raise
            
    def _setup_logger(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=getattr(logging, self.config['logging']['level']),
            format=self.config['logging']['format']
        )
        return logging.getLogger(__name__)
    
    def initialize_models(self):
        """Initialize all models with configuration parameters"""
        self.logger.info("Initializing models")
        
        model_configs = self.config['models']['hyperparameters']
        training_cfg = self.config.get('training', {})
        class_weight_cfg = training_cfg.get('class_weight')  # e.g., 'balanced' or dict
        
        def with_class_weight(cls, base_params):
            params = dict(base_params)
            if class_weight_cfg is not None:
                params['class_weight'] = class_weight_cfg
            try:
                return cls(**params)
            except TypeError:
                # Model does not support class_weight; retry without it
                params.pop('class_weight', None)
                return cls(**params)
        
        self.models = {
            'LogisticRegression': with_class_weight(LogisticRegression, model_configs['LogisticRegression']),
            'KNeighborsClassifier': KNeighborsClassifier(**model_configs['KNeighborsClassifier']),
            'DecisionTreeClassifier': with_class_weight(DecisionTreeClassifier, model_configs['DecisionTreeClassifier']),
            'RandomForestClassifier': with_class_weight(RandomForestClassifier, model_configs['RandomForestClassifier']),
            'SVC': with_class_weight(SVC, model_configs['SVC'])
        }
        
        self.logger.info(f"Initialized {len(self.models)} models")
    
    def prepare_data(self):
        """
        Prepare data for training
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        self.logger.info("Preparing data for training")
        
        # Load data
        loader = DataLoader()
        preprocessor = DataPreprocessor()
        engineer = FeatureEngineer()
        
        df = loader.load_data()
        target_col = self.config['features']['target_column']
        y = df[target_col]
        
        # Split raw data first to avoid leakage
        train_idx, test_idx = train_test_split(
            df.index,
            test_size=self.config['data']['test_size'],
            random_state=self.config['data']['random_state'],
            stratify=y
        )
        train_df = df.loc[train_idx].reset_index(drop=True)
        test_df = df.loc[test_idx].reset_index(drop=True)
        
        # Fit preprocessors on training data only
        train_processed = preprocessor.preprocess_data(
            train_df,
            fit_encoders=True,
            fit_scaler=True,
            fit_imputers=True
        )
        # Transform test data with fitted preprocessors
        test_processed = preprocessor.preprocess_data(
            test_df,
            fit_encoders=False,
            fit_scaler=False,
            fit_imputers=False
        )
        
        # Feature engineering (apply separately to avoid leakage from train stats)
        train_featured = engineer.engineer_features(train_processed)
        test_featured = engineer.engineer_features(test_processed)
        
        # Feature columns from training set
        feature_cols = preprocessor.get_feature_columns(train_featured)
        self.feature_names = feature_cols
        
        # Extract X/y
        X_train = train_featured[feature_cols]
        y_train = train_featured[target_col]
        X_test = test_featured[feature_cols]
        y_test = test_featured[target_col]
        
        self.logger.info(f"Data prepared - Train: {X_train.shape}, Test: {X_test.shape}")
        
        # Save preprocessors fitted on training data
        preprocessor.save_preprocessors()
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, model_name, model, X_train, y_train):
        """
        Train a single model
        
        Args:
            model_name (str): Name of the model
            model: Model instance
            X_train: Training features
            y_train: Training target
            
        Returns:
            trained_model: Trained model instance
        """
        self.logger.info(f"Training {model_name}")
        
        start_time = time.time()
        
        # Train the model
        model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        
        self.logger.info(f"{model_name} trained in {training_time:.2f} seconds")
        
        return model
    
    def evaluate_model(self, model_name, model, X_test, y_test):
        """
        Evaluate a single model
        
        Args:
            model_name (str): Name of the model
            model: Trained model instance
            X_test: Test features
            y_test: Test target
            
        Returns:
            dict: Evaluation metrics
        """
        self.logger.info(f"Evaluating {model_name}")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = None
        
        # Get prediction probabilities if available
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred),
            'predictions': y_pred,
            'predictions_proba': y_pred_proba
        }
        
        self.logger.info(f"{model_name} - F1 Score: {metrics['f1_score']:.4f}")
        
        return metrics
    
    def cross_validate_model(self, model_name, model, X_train, y_train):
        """
        Perform cross-validation on a model
        
        Args:
            model_name (str): Name of the model
            model: Model instance
            X_train: Training features
            y_train: Training target
            
        Returns:
            dict: Cross-validation results
        """
        self.logger.info(f"Cross-validating {model_name}")
        
        cv_folds = self.config['training']['cross_validation_folds']
        scoring = self.config['training']['scoring_metric']
        
        # Perform cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring=scoring)
        
        cv_results = {
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        self.logger.info(f"{model_name} - CV {scoring}: {cv_results['cv_mean']:.4f} (+/- {cv_results['cv_std']:.4f})")
        
        return cv_results
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """
        Train and evaluate all models
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training target
            y_test: Test target
        """
        self.logger.info("Training all models")
        
        # Initialize models
        self.initialize_models()
        
        # Train and evaluate each model
        for model_name, model in self.models.items():
            try:
                # Train model
                trained_model = self.train_model(model_name, model, X_train, y_train)
                
                # Evaluate model
                test_metrics = self.evaluate_model(model_name, trained_model, X_test, y_test)
                
                # Cross-validate
                cv_results = self.cross_validate_model(model_name, trained_model, X_train, y_train)
                
                # Store results
                self.model_results[model_name] = {
                    'model': trained_model,
                    'test_metrics': test_metrics,
                    'cv_results': cv_results
                }
                
            except Exception as e:
                self.logger.error(f"Error training {model_name}: {e}")
                continue
        
        # Find best model based on F1 score
        self.find_best_model()
    
    def find_best_model(self):
        """Find the best model based on F1 score"""
        self.logger.info("Finding best model")
        
        if not self.model_results:
            self.logger.error("No models trained")
            return
        
        best_f1_score = 0
        best_model_name = None
        
        for model_name, results in self.model_results.items():
            f1_score = results['test_metrics']['f1_score']
            
            if f1_score > best_f1_score:
                best_f1_score = f1_score
                best_model_name = model_name
        
        self.best_model_name = best_model_name
        self.best_model = self.model_results[best_model_name]['model']
        
        self.logger.info(f"Best model: {best_model_name} with F1 score: {best_f1_score:.4f}")
    
    def save_best_model(self):
        """Save the best model to disk"""
        if self.best_model is None:
            self.logger.error("No best model to save")
            return
        
        save_path = self.config['training']['model_save_path']
        
        # Create directory if it doesn't exist
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        joblib.dump(self.best_model, save_path)
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model_name,
            'feature_names': self.feature_names,
            'metrics': self.model_results[self.best_model_name]['test_metrics'],
            'cv_results': self.model_results[self.best_model_name]['cv_results']
        }
        
        metadata_path = save_path.replace('.pkl', '_metadata.pkl')
        joblib.dump(metadata, metadata_path)
        
        self.logger.info(f"Best model saved to {save_path}")
    
    def generate_comparison_report(self):
        """Generate a model comparison report"""
        self.logger.info("Generating model comparison report")
        
        if not self.model_results:
            self.logger.error("No model results to compare")
            return
        
        # Create comparison DataFrame
        comparison_data = []
        
        for model_name, results in self.model_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['test_metrics']['accuracy'],
                'Precision': results['test_metrics']['precision'],
                'Recall': results['test_metrics']['recall'],
                'F1 Score': results['test_metrics']['f1_score'],
                'CV Mean F1': results['cv_results']['cv_mean'],
                'CV Std F1': results['cv_results']['cv_std']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('F1 Score', ascending=False)
        
        # Save comparison report
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        
        comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
        
        # Print comparison
        print("\n" + "="*80)
        print("MODEL COMPARISON REPORT")
        print("="*80)
        print(comparison_df.to_string(index=False, float_format='%.4f'))
        print("="*80)
        print(f"\nBest Model: {self.best_model_name}")
        print(f"Best F1 Score: {comparison_df.iloc[0]['F1 Score']:.4f}")
        print("="*80)
        
        return comparison_df
    
    def plot_model_comparison(self, comparison_df):
        """Create visualization of model comparison"""
        self.logger.info("Creating model comparison plots")
        
        reports_dir = Path("reports")
        
        # Set up the plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # Plot 1: F1 Scores
        ax1 = axes[0, 0]
        bars = ax1.bar(comparison_df['Model'], comparison_df['F1 Score'], color='skyblue')
        ax1.set_title('F1 Scores by Model')
        ax1.set_ylabel('F1 Score')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom')
        
        # Plot 2: All Metrics
        ax2 = axes[0, 1]
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        x = np.arange(len(comparison_df['Model']))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            ax2.bar(x + i*width, comparison_df[metric], width, label=metric, alpha=0.8)
        
        ax2.set_title('All Metrics by Model')
        ax2.set_ylabel('Score')
        ax2.set_xlabel('Model')
        ax2.set_xticks(x + width * 2)
        ax2.set_xticklabels(comparison_df['Model'], rotation=45)
        ax2.legend()
        ax2.tick_params(axis='x', rotation=45)
        
        # Plot 3: Cross-validation Results
        ax3 = axes[1, 0]
        ax3.errorbar(comparison_df['Model'], comparison_df['CV Mean F1'], 
                    yerr=comparison_df['CV Std F1'], fmt='o', capsize=5, capthick=2)
        ax3.set_title('Cross-Validation F1 Scores')
        ax3.set_ylabel('CV F1 Score')
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Model Rankings
        ax4 = axes[1, 1]
        comparison_df_sorted = comparison_df.sort_values('F1 Score', ascending=True)
        bars = ax4.barh(comparison_df_sorted['Model'], comparison_df_sorted['F1 Score'], 
                       color='lightgreen')
        ax4.set_title('Model Ranking by F1 Score')
        ax4.set_xlabel('F1 Score')
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax4.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{width:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        plt.savefig(reports_dir / "model_comparison.png", dpi=300, bbox_inches='tight')
        try:
            plt.show()
        finally:
            plt.close(fig)
        
        self.logger.info(f"Model comparison plot saved to {reports_dir / 'model_comparison.png'}")
    
    def run_training_pipeline(self):
        """Run the complete training pipeline"""
        self.logger.info("Starting complete training pipeline")
        
        try:
            # Prepare data
            X_train, X_test, y_train, y_test = self.prepare_data()
            
            # Train all models
            self.train_all_models(X_train, X_test, y_train, y_test)
            
            # Generate comparison report
            comparison_df = self.generate_comparison_report()
            
            # Create visualizations
            self.plot_model_comparison(comparison_df)
            
            # Save best model
            self.save_best_model()
            
            self.logger.info("Training pipeline completed successfully")
            
            return self.best_model, comparison_df
            
        except Exception as e:
            self.logger.error(f"Error in training pipeline: {e}")
            raise


if __name__ == "__main__":
    # Example usage
    trainer = ModelTrainer()
    best_model, comparison_df = trainer.run_training_pipeline()
