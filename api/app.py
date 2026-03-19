"""
FastAPI Backend for Loan Approval Predictor
RESTful API for loan approval predictions with SHAP explainability
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import pandas as pd
import json
import logging
import yaml
from pathlib import Path
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Add parent directory to path for config
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from predict import LoanPredictor
from src.explainability.shap_explainer import SHAPExplainer, explain_loan_prediction


# Initialize FastAPI app
app = FastAPI(
    title="Loan Approval Predictor API",
    description="API for predicting loan approval status using machine learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor and explainer
predictor = LoanPredictor(config_path=os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml'))
shap_explainer = SHAPExplainer()

# Load model on startup
@app.on_event("startup")
async def startup_event():
    """Load model and components on startup"""
    try:
        # Set the correct model path relative to project root
        model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pkl')
        predictor.load_model_and_components(model_path)
        print("✅ Model loaded successfully")
        
        # Initialize SHAP explainer
        if predictor.model is not None and hasattr(predictor, 'feature_names'):
            try:
                # Create background data for SHAP (sample from training data if available)
                background_data = None
                if hasattr(predictor, 'X_train'):
                    background_data = predictor.X_train.sample(n=min(100, len(predictor.X_train)), random_state=42)
                
                shap_explainer.fit(
                    model=predictor.model,
                    feature_names=predictor.feature_names,
                    background_data=background_data
                )
                print("✅ SHAP explainer initialized successfully")
            except Exception as e:
                print(f"⚠️ Warning: Could not initialize SHAP explainer: {e}")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")


# Pydantic models for request/response
class ApplicantData(BaseModel):
    """Model for applicant data"""
    ApplicantIncome: float = Field(..., gt=0, description="Applicant's monthly income")
    CoapplicantIncome: float = Field(..., ge=0, description="Co-applicant's monthly income")
    LoanAmount: float = Field(..., gt=0, description="Loan amount in thousands")
    Loan_Amount_Term: int = Field(..., gt=0, description="Loan term in months")
    Credit_History: int = Field(..., ge=0, le=1, description="Credit history (0 or 1)")
    Gender: str = Field(..., pattern="^(Male|Female)$", description="Gender (Male or Female)")
    Married: str = Field(..., pattern="^(Yes|No)$", description="Marital status (Yes or No)")
    Education: str = Field(..., pattern="^(Graduate|Not Graduate)$", description="Education level")
    Self_Employed: str = Field(..., pattern="^(Yes|No)$", description="Self-employment status")
    Property_Area: str = Field(..., pattern="^(Urban|Semiurban|Rural)$", description="Property area")
    Dependents: str = Field(..., pattern="^(0|1|2|3+)$", description="Number of dependents")


class FeatureContribution(BaseModel):
    """Model for individual feature contribution"""
    feature: str = Field(..., description="Feature name")
    value: float = Field(..., description="Feature value")
    shap_value: float = Field(..., description="SHAP value (impact on prediction)")
    impact: str = Field(..., description="Direction of impact (positive/negative)")
    abs_impact: float = Field(..., description="Absolute impact magnitude")
    impact_percentage: float = Field(..., description="Impact as percentage of total")


class ExplanationSummary(BaseModel):
    """Model for explanation summary"""
    main_approval_factors: List[str] = Field(..., description="Top factors supporting approval")
    main_rejection_factors: List[str] = Field(..., description="Top factors supporting rejection")
    total_positive_impact: float = Field(..., description="Sum of positive SHAP values")
    total_negative_impact: float = Field(..., description="Sum of negative SHAP values")


class PredictionResponse(BaseModel):
    """Model for prediction response"""
    prediction: str = Field(..., description="Loan approval prediction (Y/N)")
    prediction_encoded: int = Field(..., description="Encoded prediction (0/1)")
    approved: bool = Field(..., description="Whether loan is approved")
    probability: Optional[Dict[str, float]] = Field(None, description="Prediction probabilities")
    confidence: Optional[float] = Field(None, description="Prediction confidence")
    model_name: str = Field(..., description="Name of the model used")
    model_f1_score: float = Field(..., description="Model's F1 score during training")
    explanation: Optional[Dict[str, Any]] = Field(None, description="SHAP explanation details")


class ExplainedPredictionResponse(BaseModel):
    """Model for prediction with detailed explanation"""
    prediction: str = Field(..., description="Loan approval prediction (Y/N)")
    prediction_encoded: int = Field(..., description="Encoded prediction (0/1)")
    approved: bool = Field(..., description="Whether loan is approved")
    probability: Optional[Dict[str, float]] = Field(None, description="Prediction probabilities")
    confidence: Optional[float] = Field(None, description="Prediction confidence")
    model_name: str = Field(..., description="Name of the model used")
    model_f1_score: float = Field(..., description="Model's F1 score during training")
    explanation: Dict[str, Any] = Field(..., description="SHAP explanation details")
    prediction_probability: float = Field(..., description="Prediction probability for approval")
    base_value: float = Field(..., description="Base prediction value")
    feature_contributions: List[FeatureContribution] = Field(..., description="Feature contributions")
    top_positive_factors: List[FeatureContribution] = Field(..., description="Top positive factors")
    top_negative_factors: List[FeatureContribution] = Field(..., description="Top negative factors")
    summary: ExplanationSummary = Field(..., description="Explanation summary")


class BatchPredictionRequest(BaseModel):
    """Model for batch prediction request"""
    applicants: List[ApplicantData] = Field(..., description="List of applicant data")


class BatchPredictionResponse(BaseModel):
    """Model for batch prediction response"""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_applicants: int = Field(..., description="Total number of applicants")
    approved_count: int = Field(..., description="Number of approved applications")
    rejected_count: int = Field(..., description="Number of rejected applications")
    approval_rate: float = Field(..., description="Approval rate percentage")


class ModelInfo(BaseModel):
    """Model for model information"""
    model_name: str
    model_type: str
    number_of_features: int
    feature_names: List[str]
    training_f1_score: float
    cv_mean_f1_score: float
    cv_std_f1_score: float
    training_metrics: Dict[str, float]


class HealthResponse(BaseModel):
    """Model for health check response"""
    status: str
    model_loaded: bool
    message: str


# API Endpoints

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Loan Approval Predictor API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        model_loaded = predictor.model is not None
        status = "healthy" if model_loaded else "unhealthy"
        message = "All systems operational" if model_loaded else "Model not loaded"
        
        return HealthResponse(
            status=status,
            model_loaded=model_loaded,
            message=message
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@app.post("/predict/explained", response_model=ExplainedPredictionResponse)
async def predict_loan_approval_with_explanation(applicant_data: ApplicantData):
    """
    Predict loan approval with detailed SHAP explanation
    
    Provides:
    - Prediction result
    - Feature contributions
    - Top positive/negative factors
    - Detailed explanation summary
    """
    try:
        # Validate input data
        is_valid, error_message = predictor.validate_input_data(applicant_data.dict())
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_message)
        
        # Make prediction
        result = predictor.predict_single(applicant_data.dict())
        
        # Generate SHAP explanation if explainer is available
        explanation = None
        prediction_probability = 0.0
        base_value = 0.0
        feature_contributions = []
        top_positive_factors = []
        top_negative_factors = []
        summary = None
        
        if shap_explainer.is_fitted:
            try:
                # Convert applicant data to DataFrame
                applicant_df = pd.DataFrame([applicant_data.dict()])
                
                # Generate local explanation
                local_explanation = shap_explainer.explain_local(applicant_df)
                
                # Convert to response format
                explanation = local_explanation
                prediction_probability = local_explanation['prediction_probability']
                base_value = local_explanation['base_value']
                
                # Convert feature contributions
                feature_contributions = [
                    FeatureContribution(**contrib) 
                    for contrib in local_explanation['feature_contributions']
                ]
                
                # Convert top factors
                top_positive_factors = [
                    FeatureContribution(**factor) 
                    for factor in local_explanation['top_positive_factors']
                ]
                
                top_negative_factors = [
                    FeatureContribution(**factor) 
                    for factor in local_explanation['top_negative_factors']
                ]
                
                # Convert summary
                summary = ExplanationSummary(**local_explanation['summary'])
                
            except Exception as e:
                print(f"⚠️ Warning: Could not generate SHAP explanation: {e}")
                explanation = {"error": f"Could not generate explanation: {str(e)}"}
        
        return ExplainedPredictionResponse(
            prediction=result['prediction'],
            prediction_encoded=result['prediction_encoded'],
            approved=result['approved'],
            probability=result.get('probability'),
            confidence=result.get('confidence'),
            model_name=result['model_name'],
            model_f1_score=result['model_f1_score'],
            explanation=explanation or {},
            prediction_probability=prediction_probability,
            base_value=base_value,
            feature_contributions=feature_contributions,
            top_positive_factors=top_positive_factors,
            top_negative_factors=top_negative_factors,
            summary=summary or ExplanationSummary(
                main_approval_factors=[],
                main_rejection_factors=[],
                total_positive_impact=0.0,
                total_negative_impact=0.0
            )
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction with explanation failed: {str(e)}")


@app.get("/explain/global")
async def get_global_feature_importance(max_display: int = 20):
    """
    Get global feature importance using SHAP values
    
    - **max_display**: Maximum number of features to display (default: 20)
    """
    try:
        if not shap_explainer.is_fitted:
            raise HTTPException(status_code=503, detail="SHAP explainer not initialized")
        
        # Get background data for global explanation
        if hasattr(predictor, 'X_train'):
            X_sample = predictor.X_train.sample(n=min(200, len(predictor.X_train)), random_state=42)
        else:
            raise HTTPException(status_code=503, detail="No training data available for global explanation")
        
        # Generate global explanations
        global_explanation = shap_explainer.explain_global(X_sample, max_display=max_display)
        
        return {
            "status": "success",
            "global_importance": global_explanation,
            "explainer_type": shap_explainer.explainer_type,
            "n_features_analyzed": len(X_sample)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Global explanation failed: {str(e)}")


@app.get("/explain/features")
async def get_top_influential_features(top_k: int = 10):
    """
    Get top influential features with detailed statistics
    
    - **top_k**: Number of top features to return (default: 10)
    """
    try:
        if not shap_explainer.is_fitted:
            raise HTTPException(status_code=503, detail="SHAP explainer not initialized")
        
        # Get background data
        if hasattr(predictor, 'X_train'):
            X_sample = predictor.X_train.sample(n=min(200, len(predictor.X_train)), random_state=42)
        else:
            raise HTTPException(status_code=503, detail="No training data available")
        
        # Get top influential features
        top_features = shap_explainer.get_top_influential_features(X_sample, top_k=top_k)
        
        return {
            "status": "success",
            "top_features": top_features,
            "explainer_type": shap_explainer.explainer_type,
            "n_features_analyzed": len(X_sample)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feature analysis failed: {str(e)}")


@app.post("/explain/custom")
async def explain_custom_data(applicant_data: ApplicantData):
    """
    Generate SHAP explanation for custom applicant data
    (Alternative endpoint with different response format)
    """
    try:
        if not shap_explainer.is_fitted:
            raise HTTPException(status_code=503, detail="SHAP explainer not initialized")
        
        # Validate input data
        is_valid, error_message = predictor.validate_input_data(applicant_data.dict())
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_message)
        
        # Convert to DataFrame
        applicant_df = pd.DataFrame([applicant_data.dict()])
        
        # Generate explanation
        explanation = shap_explainer.explain_local(applicant_df)
        
        # Also get prediction
        result = predictor.predict_single(applicant_data.dict())
        
        return {
            "status": "success",
            "prediction": result,
            "shap_explanation": explanation,
            "explainer_info": {
                "type": shap_explainer.explainer_type,
                "n_features": len(shap_explainer.feature_names)
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Custom explanation failed: {str(e)}")


@app.post("/predict", response_model=PredictionResponse)
async def predict_loan_approval(applicant_data: ApplicantData):
    """
    Predict loan approval for a single applicant
    
    - **ApplicantIncome**: Applicant's monthly income
    - **CoapplicantIncome**: Co-applicant's monthly income
    - **LoanAmount**: Loan amount in thousands
    - **Loan_Amount_Term**: Loan term in months
    - **Credit_History**: Credit history (0 or 1)
    - **Gender**: Gender (Male or Female)
    - **Married**: Marital status (Yes or No)
    - **Education**: Education level (Graduate or Not Graduate)
    - **Self_Employed**: Self-employment status (Yes or No)
    - **Property_Area**: Property area (Urban, Semiurban, or Rural)
    - **Dependents**: Number of dependents (0, 1, 2, or 3+)
    """
    try:
        # Validate input data
        is_valid, error_message = predictor.validate_input_data(applicant_data.dict())
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_message)
        
        # Make prediction
        result = predictor.predict_single(applicant_data.dict())
        
        return PredictionResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch_loan_approval(batch_request: BatchPredictionRequest):
    """
    Predict loan approval for multiple applicants
    
    - **applicants**: List of applicant data objects
    """
    try:
        # Convert to list of dictionaries
        applicants_data = [applicant.dict() for applicant in batch_request.applicants]
        
        # Validate all inputs
        for i, applicant_data in enumerate(applicants_data):
            is_valid, error_message = predictor.validate_input_data(applicant_data)
            if not is_valid:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Validation failed for applicant {i+1}: {error_message}"
                )
        
        # Make batch predictions
        results = predictor.predict_batch(applicants_data)
        
        # Calculate statistics
        approved_count = sum(1 for result in results if result['approved'])
        rejected_count = len(results) - approved_count
        approval_rate = (approved_count / len(results)) * 100 if results else 0
        
        return BatchPredictionResponse(
            predictions=[PredictionResponse(**result) for result in results],
            total_applicants=len(results),
            approved_count=approved_count,
            rejected_count=rejected_count,
            approval_rate=round(approval_rate, 2)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.post("/predict/csv")
async def predict_from_csv(file: UploadFile = File(...)):
    """
    Predict loan approval from a CSV file
    
    - **file**: CSV file with applicant data
    """
    try:
        # Validate file type
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="Only CSV files are supported")
        
        # Read CSV file
        contents = await file.read()
        df = pd.read_csv(pd.io.common.StringIO(contents.decode('utf-8')))
        
        # Validate required columns
        required_columns = [
            'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
            'Loan_Amount_Term', 'Credit_History', 'Gender', 
            'Married', 'Education', 'Self_Employed', 
            'Property_Area', 'Dependents'
        ]
        
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            raise HTTPException(
                status_code=400, 
                detail=f"Missing required columns: {missing_columns}"
            )
        
        # Make predictions
        results = predictor.predict_batch(df.to_dict('records'))
        
        # Combine with original data
        df_results = pd.DataFrame(results)
        final_df = pd.concat([df, df_results], axis=1)
        
        # Save results
        output_path = f"reports/batch_predictions_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        final_df.to_csv(output_path, index=False)
        
        # Calculate statistics
        approved_count = sum(1 for result in results if result['approved'])
        rejected_count = len(results) - approved_count
        approval_rate = (approved_count / len(results)) * 100 if results else 0
        
        return {
            "message": "Predictions completed successfully",
            "total_applicants": len(results),
            "approved_count": approved_count,
            "rejected_count": rejected_count,
            "approval_rate": round(approval_rate, 2),
            "results_file": output_path,
            "predictions": results
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CSV prediction failed: {str(e)}")


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get information about the loaded model"""
    try:
        if predictor.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        model_info = predictor.get_model_info()
        return ModelInfo(**model_info)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")


@app.get("/model/features")
async def get_feature_explanations():
    """Get explanations of features used for prediction"""
    try:
        if predictor.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        explanations = predictor.get_feature_explanation()
        return {
            "features": explanations,
            "total_features": len(explanations)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get feature explanations: {str(e)}")


@app.post("/train")
async def train_model(background_tasks: BackgroundTasks):
    """
    Trigger model training (runs in background)
    
    This endpoint starts the training process and returns immediately.
    Check the logs for training progress.
    """
    try:
        def train_background():
            """Background training task"""
            try:
                from train_models import ModelTrainer
                trainer = ModelTrainer()
                trainer.run_training_pipeline()
                print("✅ Model training completed successfully")
            except Exception as e:
                print(f"❌ Model training failed: {e}")
        
        # Add background task
        background_tasks.add_task(train_background)
        
        return {
            "message": "Model training started in background",
            "status": "training_started",
            "note": "Check logs for training progress"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start training: {str(e)}")


@app.get("/stats")
async def get_prediction_stats():
    """
    Get prediction statistics (placeholder for future implementation)
    """
    try:
        # This could be extended to track prediction statistics
        return {
            "message": "Prediction statistics endpoint",
            "total_predictions": 0,
            "approval_rate": 0.0,
            "last_updated": None
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Handle 404 errors"""
    return {"error": "Endpoint not found", "status_code": 404}


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Handle 500 errors"""
    return {"error": "Internal server error", "status_code": 500}


if __name__ == "__main__":
    import uvicorn
    
    # Load config
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    host = config['api']['host']
    port = config['api']['port']
    debug = config['api']['debug']
    
    print(f"🚀 Starting Loan Approval Predictor API on {host}:{port}")
    print(f"📚 API Documentation: http://{host}:{port}/docs")
    
    uvicorn.run(
        "app:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info"
    )
