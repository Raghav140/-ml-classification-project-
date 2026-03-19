"""
Production-Ready FastAPI Backend for Loan Approval Predictor
RESTful API with async endpoints, structured logging, latency measurement, and comprehensive error handling
"""

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any, Union
import logging
import json
import sys
import os
from pathlib import Path

# FastAPI and related imports
from fastapi import FastAPI, HTTPException, Request, Response, BackgroundTasks, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware
import uvicorn

# Pydantic for validation
from pydantic import BaseModel, Field, validator, model_validator
from pydantic.config import ConfigDict

# Data processing
import pandas as pd
import numpy as np

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Add parent directory to path for config
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import application modules
from predict import LoanPredictor
from src.explainability.shap_explainer import SHAPExplainer, explain_loan_prediction

# Import structured logging
from src.logging.structured_logger import (
    StructuredLogger, 
    get_logger, 
    get_prediction_logger, 
    get_audit_logger, 
    get_performance_logger,
    request_logging,
    log_execution_time,
    log_api_call
)
from src.logging.audit_logger import AuditLogger, LoanDecisionAudit, DecisionType, RiskLevel
from src.logging.log_config import init_logging


# ============================================================================
# LOGGING SYSTEM INITIALIZATION
# ============================================================================

# Initialize structured logging
init_logging()

# Get specialized loggers
main_logger = get_logger("loan_approval_api")
prediction_logger = get_prediction_logger()
audit_logger = get_audit_logger()
performance_logger = get_performance_logger()

# Log system startup
main_logger.info(
    "Loan Approval API starting up",
    event_type="system_startup",
    environment=os.getenv("ENVIRONMENT", "development"),
    version="2.0.0"
)


# Initialize structured logger
logger = StructuredLogger("production_api")


# ============================================================================
# PERFORMANCE MONITORING MIDDLEWARE
# ============================================================================

class PerformanceMonitoringMiddleware(BaseHTTPMiddleware):
    """Middleware for monitoring request latency and performance metrics"""
    
    def __init__(self, app):
        super().__init__(app)
        self.request_counts = {}
        self.response_times = {}
        self.logger = get_logger("performance")
    
    async def dispatch(self, request: Request, call_next):
        # Generate unique request ID
        request_id = str(uuid.uuid4())
        
        # Record start time
        start_time = time.time()
        
        # Set request context
        self.logger.set_request_context(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            client_ip=request.client.host if request.client else None
        )
        
        # Log request start
        self.logger.info(
            "Request started",
            event_type="request_start",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            client_ip=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent")
        )
        
        # Process request
        try:
            response = await call_next(request)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Add performance headers
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Processing-Time"] = f"{processing_time:.4f}"
            
            # Log successful request
            self.logger.info(
                "Request completed",
                event_type="request_end",
                request_id=request_id,
                status_code=response.status_code,
                processing_time_ms=processing_time * 1000,
                method=request.method,
                path=request.url.path
            )
            
            # Log performance metrics
            performance_logger.log_request_metrics(
                endpoint=request.url.path,
                method=request.method,
                status_code=response.status_code,
                response_time=processing_time,
                request_size=len(request.body) if hasattr(request, 'body') else 0,
                response_size=len(response.body) if hasattr(response, 'body') else 0
            )
            
            # Update internal metrics
            self._update_metrics(request.method, request.url.path, processing_time)
            
            return response
            
        except Exception as e:
            # Calculate processing time for failed request
            processing_time = time.time() - start_time
            
            # Log error
            self.logger.log_api_error(
                error=e,
                request_id=request_id,
                status_code=500,
                endpoint=request.url.path
            )
            
            # Re-raise the exception
            raise
    
    def _update_metrics(self, method: str, path: str, processing_time: float):
        """Update internal metrics"""
        endpoint = f"{method} {path}"
        
        # Update request counts
        self.request_counts[endpoint] = self.request_counts.get(endpoint, 0) + 1
        
        # Update response times (keep last 100 for rolling average)
        if endpoint not in self.response_times:
            self.response_times[endpoint] = []
        
        self.response_times[endpoint].append(processing_time)
        if len(self.response_times[endpoint]) > 100:
            self.response_times[endpoint] = self.response_times[endpoint][-100:]
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        metrics = {}
        
        for endpoint in self.request_counts:
            response_times = self.response_times.get(endpoint, [])
            metrics[endpoint] = {
                "request_count": self.request_counts[endpoint],
                "avg_response_time": np.mean(response_times) if response_times else 0,
                "min_response_time": np.min(response_times) if response_times else 0,
                "max_response_time": np.max(response_times) if response_times else 0,
                "p95_response_time": np.percentile(response_times, 95) if response_times else 0,
                "p99_response_time": np.percentile(response_times, 99) if response_times else 0
            }
        
        return metrics


# Global performance monitor
performance_monitor = PerformanceMonitoringMiddleware


# ============================================================================
# ENHANCED PYDANTIC MODELS
# ============================================================================

class ApplicantData(BaseModel):
    """Enhanced model for applicant data with comprehensive validation"""
    
    # Basic information
    ApplicantIncome: float = Field(
        ..., 
        gt=0, 
        le=1000000, 
        description="Applicant's monthly income",
        examples=[5000.0]
    )
    CoapplicantIncome: float = Field(
        ..., 
        ge=0, 
        le=1000000, 
        description="Co-applicant's monthly income",
        examples=[2000.0]
    )
    LoanAmount: float = Field(
        ..., 
        gt=0, 
        le=10000, 
        description="Loan amount in thousands",
        examples=[150.0]
    )
    Loan_Amount_Term: int = Field(
        ..., 
        gt=0, 
        le=480, 
        description="Loan term in months",
        examples=[360]
    )
    Credit_History: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Credit history (0 or 1)",
        examples=[1]
    )
    
    # Categorical fields
    Gender: str = Field(
        ..., 
        pattern="^(Male|Female)$", 
        description="Gender (Male or Female)",
        examples=["Male"]
    )
    Married: str = Field(
        ..., 
        pattern="^(Yes|No)$", 
        description="Marital status (Yes or No)",
        examples=["Yes"]
    )
    Education: str = Field(
        ..., 
        pattern="^(Graduate|Not Graduate)$", 
        description="Education level",
        examples=["Graduate"]
    )
    Self_Employed: str = Field(
        ..., 
        pattern="^(Yes|No)$", 
        description="Self-employment status",
        examples=["No"]
    )
    Property_Area: str = Field(
        ..., 
        pattern="^(Urban|Semiurban|Rural)$", 
        description="Property area",
        examples=["Urban"]
    )
    Dependents: str = Field(
        ..., 
        pattern="^(0|1|2|3+)$", 
        description="Number of dependents",
        examples=["1"]
    )
    
    # Optional metadata
    ApplicationID: Optional[str] = Field(
        None, 
        description="Unique application identifier",
        examples=["APP-12345"]
    )
    
    class Config:
        """Pydantic configuration"""
        str_strip_whitespace = True
        validate_assignment = True
        extra = "forbid"  # Reject additional fields
    
    @validator('ApplicantIncome')
    def validate_income(cls, v):
        """Validate income is reasonable"""
        if v < 1000:
            raise ValueError('Applicant income must be at least $1,000')
        return v
    
    @validator('LoanAmount')
    def validate_loan_amount(cls, v):
        """Validate loan amount is reasonable"""
        if v < 10:
            raise ValueError('Loan amount must be at least $10,000')
        return v
    
    @model_validator(mode='before')
    def validate_financial_ratios(cls, values):
        """Validate financial ratios are reasonable"""
        try:
            income = values.get('ApplicantIncome', 0)
            co_income = values.get('CoapplicantIncome', 0)
            loan_amount = values.get('LoanAmount', 0) * 1000  # Convert to actual amount
            term = values.get('Loan_Amount_Term', 1)
            
            total_income = income + co_income
            monthly_payment = loan_amount / term if term > 0 else 0
            
            # DTI ratio check (monthly payment / monthly income)
            if total_income > 0:
                dti_ratio = monthly_payment / total_income
                if dti_ratio > 0.5:  # 50% DTI limit
                    raise ValueError('Debt-to-income ratio too high (>50%)')
            
        except (ValueError, ZeroDivisionError):
            pass  # Will be caught by individual field validators
        
        return values


class BatchPredictionRequest(BaseModel):
    """Model for batch prediction request with validation"""
    
    applicants: List[ApplicantData] = Field(
        ..., 
        min_items=1, 
        max_items=1000, 
        description="List of applicant data (max 1000 per batch)"
    )
    
    batch_id: Optional[str] = Field(
        None, 
        description="Unique batch identifier",
        examples=["BATCH-12345"]
    )
    
    priority: Optional[str] = Field(
        "normal", 
        pattern="^(low|normal|high)$", 
        description="Processing priority"
    )
    
    class Config:
        str_strip_whitespace = True
        validate_assignment = True


class FeatureContribution(BaseModel):
    """Model for individual feature contribution"""
    
    feature: str = Field(..., description="Feature name")
    value: float = Field(..., description="Feature value")
    shap_value: float = Field(..., description="SHAP value (impact on prediction)")
    impact: str = Field(..., pattern="^(positive|negative)$", description="Direction of impact")
    abs_impact: float = Field(..., description="Absolute impact magnitude")
    impact_percentage: float = Field(..., ge=0, le=100, description="Impact as percentage of total")


class ExplanationSummary(BaseModel):
    """Model for explanation summary"""
    
    main_approval_factors: List[str] = Field(default_factory=list, description="Top factors supporting approval")
    main_rejection_factors: List[str] = Field(default_factory=list, description="Top factors supporting rejection")
    total_positive_impact: float = Field(..., description="Sum of positive SHAP values")
    total_negative_impact: float = Field(..., description="Sum of negative SHAP values")


class PredictionResponse(BaseModel):
    """Enhanced model for prediction response"""
    
    prediction: str = Field(..., description="Loan approval prediction (Y/N)")
    prediction_encoded: int = Field(..., description="Encoded prediction (0/1)")
    approved: bool = Field(..., description="Whether loan is approved")
    probability: Dict[str, float] = Field(..., description="Prediction probabilities")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    model_name: str = Field(..., description="Name of the model used")
    model_f1_score: float = Field(..., ge=0, le=1, description="Model's F1 score during training")
    processing_time: float = Field(..., description="Processing time in seconds")
    request_id: str = Field(..., description="Unique request identifier")
    timestamp: str = Field(..., description="Prediction timestamp")


class ExplainedPredictionResponse(PredictionResponse):
    """Model for prediction with detailed explanation"""
    
    explanation: Dict[str, Any] = Field(..., description="SHAP explanation details")
    prediction_probability: float = Field(..., ge=0, le=1, description="Prediction probability for approval")
    base_value: float = Field(..., description="Base prediction value")
    feature_contributions: List[FeatureContribution] = Field(..., description="Feature contributions")
    top_positive_factors: List[FeatureContribution] = Field(..., description="Top positive factors")
    top_negative_factors: List[FeatureContribution] = Field(..., description="Top negative factors")
    summary: ExplanationSummary = Field(..., description="Explanation summary")


class BatchPredictionResponse(BaseModel):
    """Enhanced model for batch prediction response"""
    
    batch_id: str = Field(..., description="Batch identifier")
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_applicants: int = Field(..., description="Total number of applicants")
    approved_count: int = Field(..., description="Number of approved applications")
    rejected_count: int = Field(..., description="Number of rejected applications")
    approval_rate: float = Field(..., ge=0, le=1, description="Approval rate percentage")
    processing_time: float = Field(..., description="Total processing time in seconds")
    timestamp: str = Field(..., description="Batch completion timestamp")


class ErrorResponse(BaseModel):
    """Standard error response model"""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    request_id: Optional[str] = Field(None, description="Request identifier")
    timestamp: str = Field(..., description="Error timestamp")


class HealthResponse(BaseModel):
    """Enhanced health check response"""
    
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    shap_explainer_ready: bool = Field(..., description="Whether SHAP explainer is ready")
    version: str = Field(..., description="API version")
    uptime: float = Field(..., description="Service uptime in seconds")
    memory_usage: Optional[Dict[str, float]] = Field(None, description="Memory usage statistics")
    message: str = Field(..., description="Status message")


# ============================================================================
# APPLICATION LIFECYCLE
# ============================================================================

# Global variables
predictor = None
shap_explainer = None
app_start_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting Loan Approval Predictor API")
    
    try:
        # Initialize global variables
        global predictor, shap_explainer
        
        # Initialize predictor
        predictor = LoanPredictor(
            config_path=os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
        )
        
        # Load model
        model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pkl')
        predictor.load_model_and_components(model_path)
        
        logger.info(
            "Model loaded successfully",
            model_path=model_path,
            model_type=type(predictor.model).__name__ if predictor.model else None
        )
        
        # Initialize SHAP explainer
        shap_explainer = SHAPExplainer()
        
        if predictor.model is not None and hasattr(predictor, 'feature_names'):
            try:
                # Create background data for SHAP
                background_data = None
                if hasattr(predictor, 'X_train'):
                    background_data = predictor.X_train.sample(
                        n=min(100, len(predictor.X_train)), 
                        random_state=42
                    )
                
                shap_explainer.fit(
                    model=predictor.model,
                    feature_names=predictor.feature_names,
                    background_data=background_data
                )
                
                logger.info(
                    "SHAP explainer initialized successfully",
                    explainer_type=shap_explainer.explainer_type,
                    background_samples=len(background_data) if background_data is not None else 0
                )
                
            except Exception as e:
                logger.warning(
                    "Could not initialize SHAP explainer",
                    error=str(e)
                )
        
        logger.info("API startup completed successfully")
        
    except Exception as e:
        logger.error(
            "Failed to start API",
            error=str(e),
            error_type=type(e).__name__
        )
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Loan Approval Predictor API")
    # Cleanup resources if needed


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

# Initialize FastAPI app with production settings
app = FastAPI(
    title="Loan Approval Predictor API - Production",
    description="Production-ready API for loan approval predictions with ML explainability",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
    contact={
        "name": "API Support",
        "email": "support@loanapproval.com",
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT",
    }
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

# Add performance monitoring (will be wrapped later)
performance_middleware = PerformanceMonitoringMiddleware(app)


# ============================================================================
# ERROR HANDLING
# ============================================================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle Pydantic validation errors"""
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    main_logger.warning(
        "Validation error occurred",
        event_type="validation_error",
        request_id=request_id,
        errors=exc.errors(),
        path=request.url.path,
        method=request.method,
        client_ip=request.client.host if request.client else None
    )
    
    # Log security event for potential injection attempts
    if any("sql" in str(error.get('input', '')).lower() for error in exc.errors()):
        audit_logger.log_security_event(
            event_type="potential_sql_injection",
            severity="medium",
            details={
                "validation_errors": exc.errors(),
                "request_id": request_id,
                "path": request.url.path
            },
            ip_address=request.client.host if request.client else None
        )
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            error="Validation Error",
            message="Invalid input data",
            details={"validation_errors": exc.errors()},
            request_id=request_id,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Handle HTTP exceptions"""
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    main_logger.warning(
        "HTTP exception occurred",
        event_type="http_error",
        request_id=request_id,
        status_code=exc.status_code,
        detail=exc.detail,
        path=request.url.path,
        method=request.method
    )
    
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="HTTP Error",
            message=exc.detail,
            request_id=request_id,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions"""
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    # Log error with structured logging
    main_logger.log_api_error(
        error=exc,
        request_id=request_id,
        status_code=500,
        endpoint=request.url.path
    )
    
    # Log security event for potential attacks
    error_str = str(exc).lower()
    suspicious_keywords = ["attack", "injection", "exploit", "malicious", "unauthorized"]
    
    if any(keyword in error_str for keyword in suspicious_keywords):
        audit_logger.log_security_event(
            event_type="suspicious_activity",
            severity="high",
            details={
                "error": str(exc),
                "error_type": type(exc).__name__,
                "request_id": request_id,
                "path": request.url.path
            },
            ip_address=request.client.host if request.client else None
        )
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal Server Error",
            message="An unexpected error occurred. Please try again later.",
            request_id=request_id,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
    ).model_dump()


# ============================================================================
# DEPENDENCY INJECTION
# ============================================================================

async def get_request_id(request: Request) -> str:
    """Extract or generate request ID"""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    return request_id


async def get_predictor():
    """Get predictor instance"""
    if predictor is None or predictor.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not available"
        )
    return predictor


async def get_shap_explainer():
    """Get SHAP explainer instance"""
    if shap_explainer is None or not shap_explainer.is_fitted:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SHAP explainer not available"
        )
    return shap_explainer


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Loan Approval Predictor API - Production",
        "version": "2.0.0",
        "status": "operational",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check(request_id: str = Depends(get_request_id)):
    """Comprehensive health check endpoint"""
    try:
        # Calculate uptime
        uptime = time.time() - app_start_time
        
        # Get memory usage (simplified)
        memory_usage = None
        try:
            import psutil
            process = psutil.Process()
            memory_usage = {
                "rss_mb": process.memory_info().rss / 1024 / 1024,
                "vms_mb": process.memory_info().vms / 1024 / 1024,
                "percent": process.memory_percent()
            }
        except ImportError:
            pass
        
        # Check components
        model_loaded = predictor is not None and predictor.model is not None
        shap_ready = shap_explainer is not None and shap_explainer.is_fitted
        
        # Determine overall status
        if model_loaded:
            status = "healthy"
            message = "All systems operational"
        else:
            status = "degraded"
            message = "Model not loaded"
        
        return HealthResponse(
            status=status,
            model_loaded=model_loaded,
            shap_explainer_ready=shap_ready,
            version="2.0.0",
            uptime=uptime,
            memory_usage=memory_usage,
            message=message
        )
        
    except Exception as e:
        logger.error(
            "Health check failed",
            request_id=request_id,
            error=str(e)
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Health check failed"
        )


@app.get("/metrics")
async def get_metrics(request_id: str = Depends(get_request_id)):
    """Get performance metrics"""
    try:
        metrics = performance_middleware.get_metrics()
        
        return {
            "status": "success",
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
            "uptime": time.time() - app_start_time
        }
        
    except Exception as e:
        logger.error(
            "Metrics retrieval failed",
            request_id=request_id,
            error=str(e)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve metrics"
        )


@app.post("/predict", response_model=PredictionResponse)
@log_api_call(main_logger)
async def predict_loan_approval(
    applicant_data: ApplicantData,
    request_id: str = Depends(get_request_id),
    predictor_instance=Depends(get_predictor)
):
    """
    Predict loan approval for a single applicant
    
    Enhanced with comprehensive validation, logging, and performance monitoring
    """
    start_time = time.time()
    
    # Set correlation ID for logging
    main_logger.set_correlation_id(request_id)
    
    try:
        # Log prediction request
        prediction_logger.log_prediction_request(
            applicant_data=applicant_data.model_dump(),
            request_id=request_id,
            endpoint="/predict"
        )
        
        # Validate input data
        is_valid, error_message = predictor_instance.validate_input_data(applicant_data.model_dump())
        if not is_valid:
            main_logger.warning(
                "Input validation failed",
                event_type="validation_failed",
                request_id=request_id,
                error=error_message,
                applicant_id=applicant_data.ApplicationID
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=error_message
            )
        
        # Feature engineering step
        feature_start = time.time()
        # (Feature engineering would happen here in predictor_instance.predict_single)
        feature_time = time.time() - feature_start
        
        # Model inference step
        inference_start = time.time()
        result = predictor_instance.predict_single(applicant_data.model_dump())
        inference_time = time.time() - inference_start
        
        # Calculate total processing time
        processing_time = time.time() - start_time
        
        # Log model inference latency
        prediction_logger.log_model_inference(
            request_id=request_id,
            model_name=result['model_name'],
            inference_time=inference_time
        )
        
        # Log feature engineering time
        if feature_time > 0:
            prediction_logger.log_feature_engineering(
                request_id=request_id,
                features_count=len(getattr(predictor_instance, 'feature_names', [])),
                processing_time=feature_time
            )
        
        # Create audit record for loan decision
        decision_audit = LoanDecisionAudit(
            application_id=applicant_data.ApplicationID or request_id,
            decision=result['prediction'],
            decision_type=DecisionType.APPROVED.value if result['approved'] else DecisionType.REJECTED.value,
            confidence_score=result.get('confidence', 0),
            risk_score=max(0, min(100, (1 - result.get('probability', {}).get('Y', 0)) * 100)),
            risk_level=RiskLevel.LOW.value if result['approved'] else RiskLevel.HIGH.value,
            model_name=result['model_name'],
            model_version="2.0.0",
            rule_engine_version="1.0.0",
            feature_values=applicant_data.model_dump()
        )
        
        # Log loan decision audit
        audit_logger.log_loan_decision(
            decision_audit=decision_audit,
            user_id="system",
            user_type="system"
        )
        
        # Log successful prediction
        prediction_logger.log_prediction_complete(
            request_id=request_id,
            result=result,
            total_time=processing_time
        )
        
        main_logger.info(
            "Prediction completed successfully",
            event_type="prediction_success",
            request_id=request_id,
            prediction=result['prediction'],
            approved=result['approved'],
            confidence=result.get('confidence', 0),
            processing_time_ms=processing_time * 1000,
            inference_time_ms=inference_time * 1000
        )
        
        return PredictionResponse(
            prediction=result['prediction'],
            prediction_encoded=result['prediction_encoded'],
            approved=result['approved'],
            probability=result.get('probability', {}),
            confidence=result.get('confidence', 0),
            model_name=result['model_name'],
            model_f1_score=result['model_f1_score'],
            processing_time=processing_time,
            request_id=request_id,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        
        # Log error with structured logging
        main_logger.log_api_error(
            error=e,
            request_id=request_id,
            status_code=500,
            endpoint="/predict"
        )
        
        # Log security event if suspicious
        if "suspicious" in str(e).lower() or "attack" in str(e).lower():
            audit_logger.log_security_event(
                event_type="suspicious_prediction_request",
                severity="medium",
                details={
                    "error": str(e),
                    "request_id": request_id,
                    "applicant_data": applicant_data.ApplicationID
                }
            )
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch_loan_approval(
    batch_request: BatchPredictionRequest,
    request_id: str = Depends(get_request_id),
    predictor_instance=Depends(get_predictor)
):
    """
    Predict loan approval for multiple applicants
    
    Optimized for batch processing with progress tracking and error handling
    """
    start_time = time.time()
    batch_id = batch_request.batch_id or f"BATCH-{uuid.uuid4().hex[:8]}"
    
    try:
        logger.info(
            "Processing batch prediction request",
            request_id=request_id,
            batch_id=batch_id,
            applicant_count=len(batch_request.applicants),
            priority=batch_request.priority
        )
        
        # Validate batch size
        if len(batch_request.applicants) > 1000:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Batch size exceeds maximum limit of 1000 applicants"
            )
        
        predictions = []
        approved_count = 0
        errors = []
        
        # Process each applicant
        for i, applicant in enumerate(batch_request.applicants):
            try:
                # Validate individual applicant
                is_valid, error_message = predictor_instance.validate_input_data(applicant.model_dump())
                if not is_valid:
                    errors.append({
                        "index": i,
                        "applicant_id": applicant.ApplicationID,
                        "error": error_message
                    })
                    continue
                
                # Make prediction
                result = predictor_instance.predict_single(applicant.model_dump())
                
                # Create response
                prediction_response = PredictionResponse(
                    prediction=result['prediction'],
                    prediction_encoded=result['prediction_encoded'],
                    approved=result['approved'],
                    probability=result.get('probability', {}),
                    confidence=result.get('confidence', 0),
                    model_name=result['model_name'],
                    model_f1_score=result['model_f1_score'],
                    processing_time=0,  # Individual timing not tracked for batch
                    request_id=f"{request_id}-{i}",
                    timestamp=datetime.now(timezone.utc).isoformat()
                )
                
                predictions.append(prediction_response)
                
                if result['approved']:
                    approved_count += 1
                    
            except Exception as e:
                errors.append({
                    "index": i,
                    "applicant_id": applicant.ApplicationID,
                    "error": str(e)
                })
                logger.warning(
                    "Individual prediction failed in batch",
                    request_id=request_id,
                    batch_id=batch_id,
                    applicant_index=i,
                    error=str(e)
                )
        
        # Calculate statistics
        total_processed = len(predictions)
        rejected_count = total_processed - approved_count
        approval_rate = approved_count / total_processed if total_processed > 0 else 0
        processing_time = time.time() - start_time
        
        # Log batch completion
        logger.info(
            "Batch prediction completed",
            request_id=request_id,
            batch_id=batch_id,
            total_processed=total_processed,
            approved_count=approved_count,
            rejected_count=rejected_count,
            approval_rate=approval_rate,
            error_count=len(errors),
            processing_time=processing_time
        )
        
        return BatchPredictionResponse(
            batch_id=batch_id,
            predictions=predictions,
            total_applicants=total_processed,
            approved_count=approved_count,
            rejected_count=rejected_count,
            approval_rate=approval_rate,
            processing_time=processing_time,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(
            "Batch prediction failed",
            request_id=request_id,
            batch_id=batch_id,
            error=str(e),
            processing_time=processing_time
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.post("/predict/explained", response_model=ExplainedPredictionResponse)
async def predict_loan_approval_with_explanation(
    applicant_data: ApplicantData,
    request_id: str = Depends(get_request_id),
    predictor_instance=Depends(get_predictor),
    shap_instance=Depends(get_shap_explainer)
):
    """
    Predict loan approval with detailed SHAP explanation
    
    Provides comprehensive feature-level explanations for predictions
    """
    start_time = time.time()
    
    try:
        logger.info(
            "Processing explained prediction request",
            request_id=request_id,
            applicant_id=applicant_data.ApplicationID
        )
        
        # Validate input data
        is_valid, error_message = predictor_instance.validate_input_data(applicant_data.model_dump())
        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=error_message
            )
        
        # Make prediction
        result = predictor_instance.predict_single(applicant_data.model_dump())
        
        # Generate SHAP explanation
        applicant_df = pd.DataFrame([applicant_data.model_dump()])
        local_explanation = shap_instance.explain_local(applicant_df)
        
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
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Log successful prediction
        logger.info(
            "Explained prediction completed successfully",
            request_id=request_id,
            prediction=result['prediction'],
            confidence=result.get('confidence', 0),
            processing_time=processing_time,
            feature_count=len(feature_contributions)
        )
        
        return ExplainedPredictionResponse(
            prediction=result['prediction'],
            prediction_encoded=result['prediction_encoded'],
            approved=result['approved'],
            probability=result.get('probability', {}),
            confidence=result.get('confidence', 0),
            model_name=result['model_name'],
            model_f1_score=result['model_f1_score'],
            processing_time=processing_time,
            request_id=request_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            explanation=local_explanation,
            prediction_probability=local_explanation['prediction_probability'],
            base_value=local_explanation['base_value'],
            feature_contributions=feature_contributions,
            top_positive_factors=top_positive_factors,
            top_negative_factors=top_negative_factors,
            summary=summary
        )
        
    except HTTPException:
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(
            "Explained prediction failed",
            request_id=request_id,
            error=str(e),
            processing_time=processing_time
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explained prediction failed: {str(e)}"
        )


# Additional SHAP endpoints would go here...
# For brevity, I'm including the main production enhancements

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "production_app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # Set to False for production
        workers=1,  # Adjust based on your server capacity
        log_level="info",
        access_log=True
    )
