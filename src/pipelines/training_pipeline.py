"""
Training pipeline for the Loan Approval Predictor system.
"""
import os
import time
import uuid
from datetime import datetime
from typing import Dict, Any, Tuple, Optional, List
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
import joblib
from pathlib import Path

# Import our modules
from ..data.ingestion import data_ingestion
from ..data.validation import data_validator
from ..data.preprocessing import preprocessor
from ..features.feature_engineering import feature_engineer, FeatureSelector
from ..models.train import ModelTrainer
from ..experiments.tracking import ExperimentTracker
from ..utils.logging import get_logger, log_model_training
from ..utils.config_loader import config

logger = get_logger(__name__)


class TrainingPipeline:
    """
    Complete training pipeline for loan approval prediction.
    """
    
    def __init__(self, experiment_name: Optional[str] = None):
        self.experiment_name = experiment_name or config.ml.experiment_name
        self.experiment_tracker = ExperimentTracker(self.experiment_name)
        self.model_trainer = ModelTrainer()
        self.feature_selector = FeatureSelector(max_features=config.model.max_features)
        
        # Pipeline state
        self.run_id = str(uuid.uuid4())
        self.start_time = None
        self.end_time = None
        
        # Data
        self.raw_data = None
        self.processed_data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        # Models
        self.trained_model = None
        self.best_model_name = None
        self.training_metrics = {}
        
        logger.info("Training pipeline initialized", experiment_name=self.experiment_name)
    
    def run(self, data_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Run the complete training pipeline.
        
        Args:
            data_path: Optional path to training data
            
        Returns:
            Training results and metrics
        """
        self.start_time = datetime.utcnow()
        logger.info("Starting training pipeline", run_id=self.run_id)
        
        try:
            # Step 1: Data Ingestion
            self.raw_data, validation_report = self._ingest_data(data_path)
            
            # Step 2: Data Validation
            self._validate_data(validation_report)
            
            # Step 3: Data Preprocessing
            self.X_train, self.X_test, self.y_train, self.y_test = self._preprocess_data()
            
            # Step 4: Feature Engineering
            self.X_train, self.X_test = self._engineer_features()
            
            # Step 5: Feature Selection
            self.X_train, self.X_test = self._select_features()
            
            # Step 6: Model Training
            self._train_models()
            
            # Step 7: Model Evaluation
            evaluation_results = self._evaluate_models()
            
            # Step 8: Save Artifacts
            self._save_artifacts()
            
            self.end_time = datetime.utcnow()
            duration = (self.end_time - self.start_time).total_seconds()
            
            # Prepare results
            results = {
                "run_id": self.run_id,
                "status": "completed",
                "duration_seconds": duration,
                "start_time": self.start_time.isoformat(),
                "end_time": self.end_time.isoformat(),
                "data_info": {
                    "total_samples": len(self.raw_data),
                    "train_samples": len(self.X_train),
                    "test_samples": len(self.X_test),
                    "features": len(self.X_train.columns)
                },
                "model_info": {
                    "best_model": self.best_model_name,
                    "model_type": type(self.trained_model).__name__
                },
                "metrics": self.training_metrics,
                "evaluation": evaluation_results,
                "validation_report": validation_report
            }
            
            # Log to experiment tracker
            self.experiment_tracker.log_experiment(
                model=self.trained_model,
                params=self._get_model_params(),
                metrics=self.training_metrics,
                artifacts={
                    "confusion_matrix": self._create_confusion_matrix_plot(),
                    "feature_importance": self._create_feature_importance_plot()
                }
            )
            
            # Log training completion
            log_model_training(
                experiment_id=self.run_id,
                model_name=self.best_model_name,
                metrics=self.training_metrics,
                parameters=self._get_model_params()
            )
            
            logger.info(
                "Training pipeline completed successfully",
                run_id=self.run_id,
                duration_seconds=duration,
                best_model=self.best_model_name
            )
            
            return results
            
        except Exception as e:
            self.end_time = datetime.utcnow()
            logger.error(
                "Training pipeline failed",
                run_id=self.run_id,
                error=str(e),
                duration_seconds=(self.end_time - self.start_time).total_seconds()
            )
            raise
    
    def _ingest_data(self, data_path: Optional[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Step 1: Data ingestion."""
        logger.info("Step 1: Data ingestion")
        
        processed_data, validation_report = data_ingestion.ingest_data(data_path)
        self.raw_data = processed_data
        
        return processed_data, validation_report
    
    def _validate_data(self, validation_report: Dict[str, Any]) -> None:
        """Step 2: Data validation."""
        logger.info("Step 2: Data validation")
        
        if not validation_report.get("is_valid", False):
            raise ValueError(f"Data validation failed: {validation_report.get('errors', [])}")
        
        logger.info("Data validation passed", total_issues=validation_report.get("total_issues", 0))
    
    def _preprocess_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Step 3: Data preprocessing."""
        logger.info("Step 3: Data preprocessing")
        
        # Fit and transform data
        X_processed, y = preprocessor.fit_transform(self.raw_data)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y,
            test_size=config.data.test_size,
            random_state=config.data.random_state,
            stratify=y
        )
        
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        logger.info(
            "Data preprocessing completed",
            train_shape=X_train.shape,
            test_shape=X_test.shape
        )
        
        return X_train, X_test, y_train, y_test
    
    def _engineer_features(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Step 4: Feature engineering."""
        logger.info("Step 4: Feature engineering")
        
        # Fit feature engineer on training data
        feature_engineer.fit(self.X_train, self.y_train)
        
        # Transform both train and test data
        X_train_engineered = feature_engineer.transform(self.X_train)
        X_test_engineered = feature_engineer.transform(self.X_test)
        
        self.X_train = X_train_engineered
        self.X_test = X_test_engineered
        
        logger.info(
            "Feature engineering completed",
            train_features=X_train_engineered.shape[1],
            test_features=X_test_engineered.shape[1]
        )
        
        return X_train_engineered, X_test_engineered
    
    def _select_features(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Step 5: Feature selection."""
        logger.info("Step 5: Feature selection")
        
        # Fit feature selector
        self.feature_selector.fit(self.X_train, self.y_train)
        
        # Transform both train and test data
        X_train_selected = self.feature_selector.transform(self.X_train)
        X_test_selected = self.feature_selector.transform(self.X_test)
        
        self.X_train = X_train_selected
        self.X_test = X_test_selected
        
        logger.info(
            "Feature selection completed",
            input_features=self.X_train.shape[1],
            selected_features=len(self.feature_selector.selected_features)
        )
        
        return X_train_selected, X_test_selected
    
    def _train_models(self) -> None:
        """Step 6: Model training."""
        logger.info("Step 6: Model training")
        
        # Train models using the model trainer
        training_results = self.model_trainer.train_multiple_models(
            self.X_train, self.y_train
        )
        
        # Get best model
        self.trained_model = training_results["best_model"]
        self.best_model_name = training_results["best_model_name"]
        
        # Store training metrics
        self.training_metrics = training_results["metrics"]
        
        logger.info(
            "Model training completed",
            best_model=self.best_model_name,
            models_trained=len(training_results["all_models"])
        )
    
    def _evaluate_models(self) -> Dict[str, Any]:
        """Step 7: Model evaluation."""
        logger.info("Step 7: Model evaluation")
        
        # Make predictions on test set
        y_pred = self.trained_model.predict(self.X_test)
        y_pred_proba = self.trained_model.predict_proba(self.X_test)
        
        # Calculate metrics
        test_metrics = {
            "test_accuracy": self.trained_model.score(self.X_test, self.y_test),
            "test_f1": f1_score(self.y_test, y_pred, average='weighted'),
            "test_roc_auc": roc_auc_score(self.y_test, y_pred_proba[:, 1])
        }
        
        # Update training metrics
        self.training_metrics.update(test_metrics)
        
        # Generate classification report
        classification_rep = classification_report(self.y_test, y_pred, output_dict=True)
        
        # Generate confusion matrix
        conf_matrix = confusion_matrix(self.y_test, y_pred)
        
        evaluation_results = {
            "test_metrics": test_metrics,
            "classification_report": classification_rep,
            "confusion_matrix": conf_matrix.tolist(),
            "predictions": {
                "y_true": self.y_test.tolist(),
                "y_pred": y_pred.tolist(),
                "y_pred_proba": y_pred_proba[:, 1].tolist()
            }
        }
        
        logger.info(
            "Model evaluation completed",
            test_accuracy=test_metrics["test_accuracy"],
            test_f1=test_metrics["test_f1"],
            test_roc_auc=test_metrics["test_roc_auc"]
        )
        
        return evaluation_results
    
    def _save_artifacts(self) -> None:
        """Step 8: Save artifacts."""
        logger.info("Step 8: Saving artifacts")
        
        # Create models directory if it doesn't exist
        models_dir = Path(config.ml.model_registry_path)
        models_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = models_dir / f"loan_model_{self.best_model_name}_{self.run_id[:8]}.pkl"
        joblib.dump(self.trained_model, model_path)
        
        # Save preprocessor
        preprocessor_path = models_dir / f"preprocessor_{self.run_id[:8]}.pkl"
        preprocessor.save_preprocessor(str(preprocessor_path))
        
        # Save feature engineer
        feature_engineer_path = models_dir / f"feature_engineer_{self.run_id[:8]}.pkl"
        joblib.dump(feature_engineer, feature_engineer_path)
        
        # Save feature selector
        feature_selector_path = models_dir / f"feature_selector_{self.run_id[:8]}.pkl"
        joblib.dump(self.feature_selector, feature_selector_path)
        
        # Save metadata
        metadata = {
            "run_id": self.run_id,
            "model_name": self.best_model_name,
            "model_path": str(model_path),
            "preprocessor_path": str(preprocessor_path),
            "feature_engineer_path": str(feature_engineer_path),
            "feature_selector_path": str(feature_selector_path),
            "metrics": self.training_metrics,
            "feature_names": self.X_train.columns.tolist(),
            "timestamp": datetime.utcnow().isoformat()
        }
        
        metadata_path = models_dir / f"metadata_{self.run_id[:8]}.json"
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(
            "Artifacts saved successfully",
            model_path=str(model_path),
            metadata_path=str(metadata_path)
        )
    
    def _get_model_params(self) -> Dict[str, Any]:
        """Get model parameters for logging."""
        if hasattr(self.trained_model, 'get_params'):
            return self.trained_model.get_params()
        return {}
    
    def _create_confusion_matrix_plot(self) -> str:
        """Create confusion matrix plot and return path."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            y_pred = self.trained_model.predict(self.X_test)
            conf_matrix = confusion_matrix(self.y_test, y_pred)
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            
            # Save plot
            plots_dir = Path("experiments/plots")
            plots_dir.mkdir(parents=True, exist_ok=True)
            
            plot_path = plots_dir / f"confusion_matrix_{self.run_id[:8]}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(plot_path)
        except Exception as e:
            logger.warning("Failed to create confusion matrix plot", error=str(e))
            return ""
    
    def _create_feature_importance_plot(self) -> str:
        """Create feature importance plot and return path."""
        try:
            import matplotlib.pyplot as plt
            
            if hasattr(self.trained_model, 'feature_importances_'):
                importances = self.trained_model.feature_importances_
                feature_names = self.X_train.columns
                
                # Sort features by importance
                indices = np.argsort(importances)[::-1][:20]  # Top 20 features
                
                plt.figure(figsize=(12, 8))
                plt.title('Top 20 Feature Importances')
                plt.bar(range(len(indices)), importances[indices])
                plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
                plt.tight_layout()
                
                # Save plot
                plots_dir = Path("experiments/plots")
                plots_dir.mkdir(parents=True, exist_ok=True)
                
                plot_path = plots_dir / f"feature_importance_{self.run_id[:8]}.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                return str(plot_path)
        except Exception as e:
            logger.warning("Failed to create feature importance plot", error=str(e))
            return ""
    
    def get_pipeline_summary(self) -> Dict[str, Any]:
        """Get summary of the training pipeline."""
        return {
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
            "status": "completed" if self.end_time else "running",
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": (self.end_time - self.start_time).total_seconds() if self.end_time else None,
            "best_model": self.best_model_name,
            "training_metrics": self.training_metrics,
            "data_info": {
                "total_samples": len(self.raw_data) if self.raw_data is not None else None,
                "train_samples": len(self.X_train) if self.X_train is not None else None,
                "test_samples": len(self.X_test) if self.X_test is not None else None,
                "features": len(self.X_train.columns) if self.X_train is not None else None
            }
        }


# Global training pipeline instance
training_pipeline = TrainingPipeline()
