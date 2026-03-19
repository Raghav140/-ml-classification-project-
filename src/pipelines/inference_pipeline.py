"""
Inference pipeline for the Loan Approval Predictor system.
"""
import time
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional, Union
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Import our modules
from ..data.preprocessing import preprocessor
from ..features.feature_engineering import feature_engineer, FeatureSelector
from ..explainability.shap_explainer import SHAPExplainer
from ..utils.logging import get_logger, log_prediction
from ..utils.monitoring import monitor
from ..utils.config_loader import config

logger = get_logger(__name__)


class InferencePipeline:
    """
    Complete inference pipeline for loan approval prediction.
    """
    
    def __init__(self, model_version: str = "latest"):
        self.model_version = model_version
        self.model = None
        self.preprocessor = preprocessor
        self.feature_engineer = feature_engineer
        self.feature_selector = FeatureSelector()
        self.shap_explainer = SHAPExplainer()
        
        # Load artifacts
        self._load_artifacts()
        
        logger.info("Inference pipeline initialized", model_version=model_version)
    
    def predict_single(self, application_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make prediction for a single loan application.
        
        Args:
            application_data: Dictionary containing application features
            
        Returns:
            Prediction results with explanations
        """
        start_time = time.time()
        prediction_id = str(uuid.uuid4())
        
        try:
            logger.info("Processing single prediction", prediction_id=prediction_id)
            
            # Convert to DataFrame
            df = pd.DataFrame([application_data])
            
            # Preprocess data
            df_processed = self.preprocessor.transform(df)
            
            # Feature engineering
            df_features = self.feature_engineer.transform(df_processed)
            
            # Feature selection
            df_selected = self.feature_selector.transform(df_features)
            
            # Make prediction
            prediction = self.model.predict(df_selected)[0]
            prediction_proba = self.model.predict_proba(df_selected)[0]
            
            # Get explanation
            explanation = self.shap_explainer.explain(df_selected, self.model)
            
            # Calculate processing time
            latency_ms = (time.time() - start_time) * 1000
            
            # Create result
            result = {
                "prediction_id": prediction_id,
                "prediction": int(prediction),
                "prediction_label": "Approved" if prediction == 1 else "Rejected",
                "probability": {
                    "approved": float(prediction_proba[1]),
                    "rejected": float(prediction_proba[0])
                },
                "confidence": float(max(prediction_proba)),
                "explanation": explanation,
                "model_version": self.model_version,
                "timestamp": datetime.utcnow().isoformat(),
                "latency_ms": round(latency_ms, 2)
            }
            
            # Log prediction
            log_prediction(
                prediction_id=prediction_id,
                model_version=self.model_version,
                prediction=prediction,
                probability=max(prediction_proba),
                latency_ms=latency_ms
            )
            
            # Update monitor
            monitor.log_prediction(
                prediction_id=prediction_id,
                model_version=self.model_version,
                prediction=prediction,
                probability=max(prediction_proba),
                latency_ms=latency_ms
            )
            
            logger.info(
                "Single prediction completed",
                prediction_id=prediction_id,
                prediction=prediction,
                latency_ms=latency_ms
            )
            
            return result
            
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            logger.error(
                "Single prediction failed",
                prediction_id=prediction_id,
                error=str(e),
                latency_ms=latency_ms
            )
            
            # Log error
            monitor.log_error(e, context={"prediction_id": prediction_id})
            
            raise
    
    def predict_batch(self, applications_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Make predictions for multiple loan applications.
        
        Args:
            applications_data: List of application dictionaries
            
        Returns:
            Batch prediction results
        """
        start_time = time.time()
        batch_id = str(uuid.uuid4())
        
        try:
            logger.info(
                "Processing batch prediction",
                batch_id=batch_id,
                batch_size=len(applications_data)
            )
            
            # Convert to DataFrame
            df = pd.DataFrame(applications_data)
            
            # Preprocess data
            df_processed = self.preprocessor.transform(df)
            
            # Feature engineering
            df_features = self.feature_engineer.transform(df_processed)
            
            # Feature selection
            df_selected = self.feature_selector.transform(df_features)
            
            # Make predictions
            predictions = self.model.predict(df_selected)
            predictions_proba = self.model.predict_proba(df_selected)
            
            # Get explanations (for first few samples to save time)
            max_explanations = min(10, len(df_selected))
            explanations = []
            for i in range(max_explanations):
                explanation = self.shap_explainer.explain(
                    df_selected.iloc[[i]], self.model
                )
                explanations.append(explanation)
            
            # Calculate processing time
            latency_ms = (time.time() - start_time) * 1000
            
            # Create results
            results = []
            for i, (pred, pred_proba) in enumerate(zip(predictions, predictions_proba)):
                result = {
                    "index": i,
                    "prediction": int(pred),
                    "prediction_label": "Approved" if pred == 1 else "Rejected",
                    "probability": {
                        "approved": float(pred_proba[1]),
                        "rejected": float(pred_proba[0])
                    },
                    "confidence": float(max(pred_proba)),
                    "explanation": explanations[i] if i < len(explanations) else None
                }
                results.append(result)
            
            # Create batch result
            batch_result = {
                "batch_id": batch_id,
                "batch_size": len(applications_data),
                "results": results,
                "model_version": self.model_version,
                "timestamp": datetime.utcnow().isoformat(),
                "latency_ms": round(latency_ms, 2),
                "avg_latency_per_prediction": round(latency_ms / len(applications_data), 2)
            }
            
            # Log batch prediction
            logger.info(
                "Batch prediction completed",
                batch_id=batch_id,
                batch_size=len(applications_data),
                latency_ms=latency_ms
            )
            
            return batch_result
            
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            logger.error(
                "Batch prediction failed",
                batch_id=batch_id,
                error=str(e),
                latency_ms=latency_ms
            )
            
            # Log error
            monitor.log_error(e, context={"batch_id": batch_id})
            
            raise
    
    def predict_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions from a DataFrame.
        
        Args:
            df: Input DataFrame with application data
            
        Returns:
            DataFrame with predictions added
        """
        try:
            logger.info("Processing DataFrame prediction", input_rows=len(df))
            
            # Preprocess data
            df_processed = self.preprocessor.transform(df)
            
            # Feature engineering
            df_features = self.feature_engineer.transform(df_processed)
            
            # Feature selection
            df_selected = self.feature_selector.transform(df_features)
            
            # Make predictions
            predictions = self.model.predict(df_selected)
            predictions_proba = self.model.predict_proba(df_selected)
            
            # Add predictions to DataFrame
            result_df = df.copy()
            result_df['prediction'] = predictions
            result_df['prediction_label'] = np.where(predictions == 1, 'Approved', 'Rejected')
            result_df['probability_approved'] = predictions_proba[:, 1]
            result_df['probability_rejected'] = predictions_proba[:, 0]
            result_df['confidence'] = np.max(predictions_proba, axis=1)
            result_df['model_version'] = self.model_version
            result_df['prediction_timestamp'] = datetime.utcnow().isoformat()
            
            logger.info(
                "DataFrame prediction completed",
                input_rows=len(df),
                output_rows=len(result_df)
            )
            
            return result_df
            
        except Exception as e:
            logger.error("DataFrame prediction failed", error=str(e))
            raise
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, Any]:
        """
        Get feature importance from the trained model.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Feature importance information
        """
        try:
            if hasattr(self.model, 'feature_importances_'):
                importances = self.model.feature_importances_
                feature_names = self.feature_selector.selected_features
                
                # Create importance DataFrame
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False)
                
                # Get top features
                top_features = importance_df.head(top_n)
                
                return {
                    "top_features": top_features.to_dict('records'),
                    "total_features": len(feature_names),
                    "model_type": type(self.model).__name__
                }
            else:
                return {
                    "message": "Feature importance not available for this model type",
                    "model_type": type(self.model).__name__
                }
                
        except Exception as e:
            logger.error("Failed to get feature importance", error=str(e))
            return {"error": str(e)}
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Model information
        """
        try:
            return {
                "model_version": self.model_version,
                "model_type": type(self.model).__name__,
                "model_parameters": self.model.get_params() if hasattr(self.model, 'get_params') else {},
                "feature_count": len(self.feature_selector.selected_features),
                "feature_names": self.feature_selector.selected_features,
                "load_timestamp": datetime.utcnow().isoformat()
            }
        except Exception as e:
            logger.error("Failed to get model info", error=str(e))
            return {"error": str(e)}
    
    def validate_input(self, application_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate input data for prediction.
        
        Args:
            application_data: Application data to validate
            
        Returns:
            Validation result
        """
        try:
            required_fields = [
                'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
                'Loan_Amount_Term', 'Credit_History', 'Gender', 'Married',
                'Education', 'Self_Employed', 'Property_Area', 'Dependents'
            ]
            
            missing_fields = []
            invalid_fields = []
            
            # Check required fields
            for field in required_fields:
                if field not in application_data:
                    missing_fields.append(field)
            
            # Validate field types and values
            if 'ApplicantIncome' in application_data:
                try:
                    income = float(application_data['ApplicantIncome'])
                    if income < 0:
                        invalid_fields.append("ApplicantIncome must be non-negative")
                except (ValueError, TypeError):
                    invalid_fields.append("ApplicantIncome must be a number")
            
            if 'LoanAmount' in application_data:
                try:
                    amount = float(application_data['LoanAmount'])
                    if amount <= 0:
                        invalid_fields.append("LoanAmount must be positive")
                except (ValueError, TypeError):
                    invalid_fields.append("LoanAmount must be a number")
            
            if 'Credit_History' in application_data:
                if application_data['Credit_History'] not in [0, 1]:
                    invalid_fields.append("Credit_History must be 0 or 1")
            
            is_valid = len(missing_fields) == 0 and len(invalid_fields) == 0
            
            return {
                "is_valid": is_valid,
                "missing_fields": missing_fields,
                "invalid_fields": invalid_fields
            }
            
        except Exception as e:
            logger.error("Input validation failed", error=str(e))
            return {
                "is_valid": False,
                "error": str(e)
            }
    
    def _load_artifacts(self) -> None:
        """Load model and preprocessing artifacts."""
        try:
            models_dir = Path(config.ml.model_registry_path)
            
            if self.model_version == "latest":
                # Find the latest model
                model_files = list(models_dir.glob("loan_model_*.pkl"))
                if not model_files:
                    raise FileNotFoundError("No trained models found")
                
                # Sort by modification time and get the latest
                latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
                model_path = latest_model
                
                # Derive other artifact paths
                run_id = latest_model.stem.split('_')[-1]
                preprocessor_path = models_dir / f"preprocessor_{run_id}.pkl"
                feature_engineer_path = models_dir / f"feature_engineer_{run_id}.pkl"
                feature_selector_path = models_dir / f"feature_selector_{run_id}.pkl"
                
            else:
                # Load specific version
                model_path = models_dir / f"loan_model_{self.model_version}.pkl"
                preprocessor_path = models_dir / f"preprocessor_{self.model_version}.pkl"
                feature_engineer_path = models_dir / f"feature_engineer_{self.model_version}.pkl"
                feature_selector_path = models_dir / f"feature_selector_{self.model_version}.pkl"
            
            # Load model
            self.model = joblib.load(model_path)
            logger.info("Model loaded", model_path=str(model_path))
            
            # Load preprocessor
            if preprocessor_path.exists():
                self.preprocessor.load_preprocessor(str(preprocessor_path))
                logger.info("Preprocessor loaded", path=str(preprocessor_path))
            
            # Load feature engineer
            if feature_engineer_path.exists():
                self.feature_engineer = joblib.load(feature_engineer_path)
                logger.info("Feature engineer loaded", path=str(feature_engineer_path))
            
            # Load feature selector
            if feature_selector_path.exists():
                self.feature_selector = joblib.load(feature_selector_path)
                logger.info("Feature selector loaded", path=str(feature_selector_path))
            
            # Initialize SHAP explainer
            self.shap_explainer.fit(self.model, self.feature_selector.selected_features)
            
        except Exception as e:
            logger.error("Failed to load artifacts", error=str(e))
            raise
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check of the inference pipeline.
        
        Returns:
            Health check results
        """
        try:
            # Check if model is loaded
            model_loaded = self.model is not None
            
            # Check if preprocessor is ready
            preprocessor_ready = hasattr(self.preprocessor, 'scaler') and self.preprocessor.scaler is not None
            
            # Check if feature engineer is ready
            feature_engineer_ready = hasattr(self.feature_engineer, 'feature_names')
            
            # Check if feature selector is ready
            feature_selector_ready = hasattr(self.feature_selector, 'selected_features')
            
            # Check if SHAP explainer is ready
            explainer_ready = hasattr(self.shap_explainer, 'explainer') and self.shap_explainer.explainer is not None
            
            # Overall health
            is_healthy = all([
                model_loaded,
                preprocessor_ready,
                feature_engineer_ready,
                feature_selector_ready,
                explainer_ready
            ])
            
            return {
                "is_healthy": is_healthy,
                "model_loaded": model_loaded,
                "preprocessor_ready": preprocessor_ready,
                "feature_engineer_ready": feature_engineer_ready,
                "feature_selector_ready": feature_selector_ready,
                "explainer_ready": explainer_ready,
                "model_version": self.model_version,
                "timestamp": datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            logger.error("Health check failed", error=str(e))
            return {
                "is_healthy": False,
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }


# Global inference pipeline instance
inference_pipeline = InferencePipeline()
