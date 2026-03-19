"""
Scikit-learn pipeline integration for enhanced feature engineering.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
import warnings
warnings.filterwarnings('ignore')

from .feature_engineering import LoanFeatureEngineer
from ..utils.logging import get_logger
from ..utils.config_loader import config

logger = get_logger(__name__)


class CreditRiskFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Comprehensive credit risk feature engineering pipeline.
    
    This transformer creates advanced credit risk features including:
    - Debt-to-income ratio
    - Loan-to-income ratio  
    - Credit utilization ratio
    - Monthly disposable income
    - Employment stability score
    - Financial stability index
    """
    
    def __init__(self, 
                 create_financial_ratios: bool = True,
                 create_stability_scores: bool = True,
                 create_risk_features: bool = True,
                 scaling_method: str = 'standard'):
        """
        Initialize the credit risk feature engineer.
        
        Args:
            create_financial_ratios: Whether to create financial ratio features
            create_stability_scores: Whether to create stability score features
            create_risk_features: Whether to create risk assessment features
            scaling_method: Scaling method ('standard', 'minmax', 'robust', 'none')
        """
        self.create_financial_ratios = create_financial_ratios
        self.create_stability_scores = create_stability_scores
        self.create_risk_features = create_risk_features
        self.scaling_method = scaling_method
        
        # Initialize the base feature engineer
        self.feature_engineer = LoanFeatureEngineer(
            create_polynomial_features=False,
            create_interaction_features=True
        )
        
        # Initialize scaler
        self.scaler = None
        if scaling_method == 'standard':
            self.scaler = StandardScaler()
        elif scaling_method == 'minmax':
            self.scaler = MinMaxScaler()
        elif scaling_method == 'robust':
            self.scaler = RobustScaler()
        
        # Feature tracking
        self.numeric_features = []
        self.categorical_features = []
        self.engineered_features = []
        
        logger.info(
            "Credit risk feature engineer initialized",
            scaling_method=scaling_method,
            create_financial_ratios=create_financial_ratios,
            create_stability_scores=create_stability_scores
        )
    
    def fit(self, X, y: Optional[pd.Series] = None) -> 'CreditRiskFeatureEngineer':
        """
        Fit the feature engineer to the data.
        
        Args:
            X: Input features (DataFrame or array)
            y: Target variable (optional)
            
        Returns:
            Self
        """
        # Convert numpy array to DataFrame if needed
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        
        logger.info("Fitting credit risk feature engineer", input_shape=X.shape)
        
        # Fit the base feature engineer
        X_engineered = self.feature_engineer.fit_transform(X)
        
        # Identify feature types
        self.numeric_features = X_engineered.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features = X_engineered.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Track engineered features
        base_features = X.columns.tolist()
        self.engineered_features = [col for col in X_engineered.columns if col not in base_features]
        
        logger.info(
            "Feature types identified",
            numeric_features=len(self.numeric_features),
            categorical_features=len(self.categorical_features),
            engineered_features=len(self.engineered_features)
        )
        
        # Fit scaler if specified
        if self.scaler is not None and self.numeric_features:
            self.scaler.fit(X_engineered[self.numeric_features])
            logger.info("Scaler fitted", method=self.scaling_method)
        
        return self
    
    def transform(self, X) -> pd.DataFrame:
        """
        Transform the data with engineered features.
        
        Args:
            X: Input features (DataFrame or array)
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Transforming credit risk features", input_shape=X.shape)
        
        # Apply feature engineering
        X_engineered = self.feature_engineer.transform(X)
        
        # Apply scaling if specified
        if self.scaler is not None and self.numeric_features:
            X_engineered[self.numeric_features] = self.scaler.transform(X_engineered[self.numeric_features])
            logger.info("Features scaled", method=self.scaling_method)
        
        logger.info(
            "Credit risk feature engineering completed",
            input_features=X.shape[1],
            output_features=X_engineered.shape[1],
            engineered_features=len(self.engineered_features)
        )
        
        return X_engineered
    
    def get_feature_names_out(self) -> List[str]:
        """Get output feature names."""
        return self.feature_engineer.feature_names
    
    def get_engineered_features(self) -> List[str]:
        """Get list of engineered feature names."""
        return self.engineered_features
    
    def get_feature_importance_info(self) -> Dict[str, str]:
        """
        Get information about engineered features for interpretation.
        
        Returns:
            Dictionary mapping feature names to descriptions
        """
        feature_descriptions = {
            # Financial Ratios
            'DebtToIncomeRatio': 'Monthly debt payments divided by monthly income',
            'LoanToIncomeRatio': 'Loan amount divided by total annual income',
            'CreditUtilizationRatio': 'Estimated credit card usage versus limits',
            'MonthlyDisposableIncome': 'Monthly income minus monthly loan payment',
            'IncomePerDependent': 'Total income divided by number of dependents',
            'IncomeToLoanTermRatio': 'Income relative to loan term length',
            'FinancialBurdenRatio': 'Total loan payment as percentage of annual income',
            
            # Stability Scores
            'IncomeStabilityScore': 'Stability score based on income level (0-1)',
            'EmploymentStabilityScore': 'Employment stability assessment (0-1)',
            'FinancialStabilityIndex': 'Comprehensive financial stability measure (0-1)',
            
            # Risk Features
            'CreditScoreProxy': 'Estimated credit score (300-850 scale)',
            'RiskCategory': 'Risk category based on credit score (0-4)',
            'DTIRiskLevel': 'Debt-to-income risk level (0-3)',
            'StabilityCategory': 'Stability category (Excellent to Very Poor)',
            
            # Additional Features
            'TotalIncome': 'Combined applicant and coapplicant income',
            'LoanAmountPerDependent': 'Loan amount divided by number of dependents'
        }
        
        # Filter to only include features that were actually created
        available_descriptions = {}
        for feature in self.engineered_features:
            if feature in feature_descriptions:
                available_descriptions[feature] = feature_descriptions[feature]
        
        return available_descriptions


class FeatureEngineeringPipeline:
    """
    Complete feature engineering pipeline with preprocessing and engineering steps.
    """
    
    def __init__(self, 
                 impute_missing: bool = True,
                 imputation_strategy: str = 'median',
                 scaling_method: str = 'standard',
                 create_engineered_features: bool = True):
        """
        Initialize the feature engineering pipeline.
        
        Args:
            impute_missing: Whether to impute missing values
            imputation_strategy: Strategy for imputation ('median', 'mean', 'knn')
            scaling_method: Scaling method for numeric features
            create_engineered_features: Whether to create engineered features
        """
        self.impute_missing = impute_missing
        self.imputation_strategy = imputation_strategy
        self.scaling_method = scaling_method
        self.create_engineered_features = create_engineered_features
        
        # Build pipeline
        self.pipeline = self._build_pipeline()
        
        logger.info(
            "Feature engineering pipeline initialized",
            impute_missing=impute_missing,
            imputation_strategy=imputation_strategy,
            scaling_method=scaling_method
        )
    
    def _build_pipeline(self) -> Pipeline:
        """Build the complete feature engineering pipeline."""
        steps = []
        
        # Step 1: Missing value imputation
        if self.impute_missing:
            if self.imputation_strategy == 'knn':
                imputer = KNNImputer(n_neighbors=5)
            else:
                imputer = SimpleImputer(strategy=self.imputation_strategy)
            
            steps.append(('imputer', imputer))
            logger.info("Added imputation step", strategy=self.imputation_strategy)
        
        # Step 2: Feature engineering
        if self.create_engineered_features:
            feature_engineer = CreditRiskFeatureEngineer(
                create_financial_ratios=True,
                create_stability_scores=True,
                create_risk_features=True,
                scaling_method='none'  # We'll handle scaling separately
            )
            steps.append(('feature_engineering', feature_engineer))
            logger.info("Added feature engineering step")
        
        # Step 3: Scaling only for numeric features
        if self.scaling_method != 'none':
            if self.scaling_method == 'standard':
                scaler = StandardScaler()
            elif self.scaling_method == 'minmax':
                scaler = MinMaxScaler()
            elif self.scaling_method == 'robust':
                scaler = RobustScaler()
            else:
                scaler = None
            
            if scaler:
                # Use ColumnTransformer to only scale numeric features
                numeric_transformer = Pipeline([('scaler', scaler)])
                
                # We'll identify numeric features after feature engineering
                # For now, create a placeholder that will be configured during fit
                preprocessor = ColumnTransformer(
                    transformers=[
                        ('num', numeric_transformer, 'numeric')  # Will be updated during fit
                    ],
                    remainder='passthrough'  # Keep categorical features as-is
                )
                
                steps.append(('scaler', preprocessor))
                logger.info("Added scaling step", method=self.scaling_method)
        
        return Pipeline(steps)
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FeatureEngineeringPipeline':
        """
        Fit the feature engineering pipeline.
        
        Args:
            X: Input features
            y: Target variable (optional)
            
        Returns:
            Self
        """
        logger.info("Fitting feature engineering pipeline", input_shape=X.shape)
        
        self.pipeline.fit(X, y)
        
        logger.info("Feature engineering pipeline fitted successfully")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data through the pipeline.
        
        Args:
            X: Input features
            
        Returns:
            Transformed DataFrame
        """
        logger.info("Transforming data through pipeline", input_shape=X.shape)
        
        X_transformed = self.pipeline.transform(X)
        
        # Convert to DataFrame if it's a numpy array
        if isinstance(X_transformed, np.ndarray):
            # Get feature names if possible
            if hasattr(self.pipeline.named_steps.get('feature_engineering'), 'get_feature_names_out'):
                feature_names = self.pipeline.named_steps['feature_engineer'].get_feature_names_out()
            else:
                feature_names = [f'feature_{i}' for i in range(X_transformed.shape[1])]
            
            X_transformed = pd.DataFrame(X_transformed, columns=feature_names, index=X.index)
        
        logger.info(
            "Pipeline transformation completed",
            output_shape=X_transformed.shape
        )
        
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Fit and transform the data.
        
        Args:
            X: Input features
            y: Target variable (optional)
            
        Returns:
            Transformed DataFrame
        """
        return self.fit(X, y).transform(X)
    
    def get_engineered_features(self) -> List[str]:
        """Get list of engineered feature names."""
        if 'feature_engineering' in self.pipeline.named_steps:
            return self.pipeline.named_steps['feature_engineering'].get_engineered_features()
        return []
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Get descriptions of engineered features."""
        if 'feature_engineering' in self.pipeline.named_steps:
            return self.pipeline.named_steps['feature_engineering'].get_feature_importance_info()
        return {}


# Convenience functions for common use cases
def create_credit_risk_pipeline(scaling: str = 'standard') -> FeatureEngineeringPipeline:
    """
    Create a pipeline optimized for credit risk modeling.
    
    Args:
        scaling: Scaling method for numeric features
        
    Returns:
        Configured feature engineering pipeline
    """
    return FeatureEngineeringPipeline(
        impute_missing=True,
        imputation_strategy='median',
        scaling_method=scaling,
        create_engineered_features=True
    )


def create_basic_feature_pipeline() -> FeatureEngineeringPipeline:
    """
    Create a basic feature engineering pipeline with minimal processing.
    
    Returns:
        Basic feature engineering pipeline
    """
    return FeatureEngineeringPipeline(
        impute_missing=True,
        imputation_strategy='median',
        scaling_method='none',
        create_engineered_features=True
    )


def create_production_pipeline() -> FeatureEngineeringPipeline:
    """
    Create a production-ready pipeline with robust preprocessing.
    
    Returns:
        Production-ready feature engineering pipeline
    """
    return FeatureEngineeringPipeline(
        impute_missing=True,
        imputation_strategy='knn',
        scaling_method='robust',
        create_engineered_features=True
    )


# Global pipeline instance
credit_risk_pipeline = create_credit_risk_pipeline()
