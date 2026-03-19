"""
Advanced feature engineering module for the Loan Approval Predictor system.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')

from ..utils.logging import get_logger
from ..utils.config_loader import config

logger = get_logger(__name__)


class LoanFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Advanced feature engineering for loan approval prediction.
    """
    
    def __init__(self, create_polynomial_features: bool = False, 
                 create_interaction_features: bool = True,
                 polynomial_degree: int = 2):
        self.create_polynomial_features = create_polynomial_features
        self.create_interaction_features = create_interaction_features
        self.polynomial_degree = polynomial_degree
        self.polynomial_features = None
        self.feature_names = []
        self.original_feature_names = []  # Store original names
        
        # Financial ratios and thresholds
        self.max_dti_ratio = config.risk.max_dti_ratio
        self.min_credit_score = config.risk.min_credit_score
        self.max_loan_to_income = config.risk.max_loan_to_income
        
        logger.info("Loan feature engineer initialized")
    
    def fit(self, X, y: Optional[pd.Series] = None) -> 'LoanFeatureEngineer':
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
        
        # Store original feature names
        self.original_feature_names = X.columns.tolist()
        self.feature_names = X.columns.tolist()
        
        logger.info("Fitting feature engineer", input_features=X.shape[1])
        
        # Create polynomial features if requested
        if self.create_polynomial_features:
            numeric_features = X.select_dtypes(include=[np.number]).columns
            if len(numeric_features) > 0:
                self.polynomial_features = PolynomialFeatures(
                    degree=self.polynomial_degree, 
                    include_bias=False,
                    interaction_only=False
                )
                self.polynomial_features.fit(X[numeric_features])
                logger.info(
                    "Polynomial features fitted",
                    degree=self.polynomial_degree,
                    input_features=len(numeric_features)
                )
        
        return self
    
    def transform(self, X) -> pd.DataFrame:
        """
        Transform the data with engineered features.
        
        Args:
            X: Input features (DataFrame or array)
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Transforming features", input_shape=X.shape)
        
        # Convert numpy array to DataFrame if needed
        if isinstance(X, np.ndarray):
            # Use original feature names if available, otherwise generate generic names
            if hasattr(self, 'original_feature_names') and len(self.original_feature_names) == X.shape[1]:
                X = pd.DataFrame(X, columns=self.original_feature_names)
            else:
                X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        
        X_engineered = X.copy()
        
        # Create all feature groups
        X_engineered = self._create_financial_ratios(X_engineered)
        X_engineered = self._create_risk_assessment_features(X_engineered)
        X_engineered = self._create_stability_features(X_engineered)
        X_engineered = self._create_banking_features(X_engineered)
        X_engineered = self._create_interaction_features_custom(X_engineered)
        
        if self.create_polynomial_features and self.polynomial_features is not None:
            X_engineered = self._create_polynomial_features_custom(X_engineered)
        
        # Update feature names
        self.feature_names = X_engineered.columns.tolist()
        
        logger.info(
            "Feature engineering completed",
            input_features=X.shape[1],
            output_features=X_engineered.shape[1]
        )
        
        return X_engineered
    
    def _create_financial_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create advanced financial ratio features for credit risk modeling."""
        
        # Total Income
        if 'ApplicantIncome' in df.columns and 'CoapplicantIncome' in df.columns:
            df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']
        
        # Loan to Income Ratio
        if 'TotalIncome' in df.columns and 'LoanAmount' in df.columns:
            df['LoanToIncomeRatio'] = np.where(
                df['TotalIncome'] > 0,
                df['LoanAmount'] / df['TotalIncome'],
                0
            )
        
        # Enhanced Debt to Income Ratio
        if 'TotalIncome' in df.columns and 'LoanAmount' in df.columns and 'Loan_Amount_Term' in df.columns:
            # More realistic EMI calculation (assuming 10% annual interest rate)
            annual_interest_rate = 0.10
            monthly_rate = annual_interest_rate / 12
            
            # Calculate EMI using formula: EMI = P * r * (1+r)^n / ((1+r)^n - 1)
            loan_term_months = df['Loan_Amount_Term']
            loan_amount_principal = df['LoanAmount'] * 1000  # Convert to actual amount
            
            monthly_emi = np.where(
                (loan_term_months > 0) & (monthly_rate > 0),
                loan_amount_principal * monthly_rate * (1 + monthly_rate)**loan_term_months / 
                ((1 + monthly_rate)**loan_term_months - 1),
                loan_amount_principal / loan_term_months  # Fallback to simple division
            )
            
            monthly_income = df['TotalIncome']
            df['DebtToIncomeRatio'] = np.where(
                monthly_income > 0,
                monthly_emi / monthly_income,
                0
            )
            
            # Monthly Disposable Income
            df['MonthlyDisposableIncome'] = monthly_income - monthly_emi
            df['MonthlyDisposableIncome'] = np.where(
                df['MonthlyDisposableIncome'] < 0,
                0,
                df['MonthlyDisposableIncome']
            )
        
        # Credit Utilization Ratio (estimated based on existing obligations)
        if 'DebtToIncomeRatio' in df.columns:
            # Assuming existing debt utilization is 30% of DTI
            df['CreditUtilizationRatio'] = df['DebtToIncomeRatio'] * 0.3
            df['CreditUtilizationRatio'] = np.clip(df['CreditUtilizationRatio'], 0, 1)
        
        # Income Per Dependent
        if 'TotalIncome' in df.columns and 'Dependents' in df.columns:
            df['IncomePerDependent'] = np.where(
                df['Dependents'] > 0,
                df['TotalIncome'] / df['Dependents'],
                df['TotalIncome']
            )
        
        # Loan Amount Per Dependent
        if 'LoanAmount' in df.columns and 'Dependents' in df.columns:
            df['LoanAmountPerDependent'] = np.where(
                df['Dependents'] > 0,
                df['LoanAmount'] / df['Dependents'],
                df['LoanAmount']
            )
        
        # Income to Loan Term Ratio
        if 'TotalIncome' in df.columns and 'Loan_Amount_Term' in df.columns:
            df['IncomeToLoanTermRatio'] = df['TotalIncome'] / df['Loan_Amount_Term']
        
        # Advanced Financial Ratios
        if 'TotalIncome' in df.columns:
            # Income Stability Score (based on income range)
            income_stability = np.where(
                df['TotalIncome'] < 2000, 0.2,  # Low income - less stable
                np.where(
                    df['TotalIncome'] < 5000, 0.5,  # Medium income
                    np.where(
                        df['TotalIncome'] < 10000, 0.8,  # High income
                        1.0  # Very high income - most stable
                    )
                )
            )
            df['IncomeStabilityScore'] = income_stability
        
        # Financial Burden Ratio
        if 'LoanAmount' in df.columns and 'TotalIncome' in df.columns and 'Loan_Amount_Term' in df.columns:
            # Total payment over loan term as percentage of annual income
            total_payment = df['LoanAmount'] * 1000 * (1 + 0.10 * df['Loan_Amount_Term'] / 12)
            annual_income = df['TotalIncome'] * 12
            df['FinancialBurdenRatio'] = np.where(
                annual_income > 0,
                total_payment / annual_income,
                1.0  # Maximum burden if income is 0
            )
            df['FinancialBurdenRatio'] = np.clip(df['FinancialBurdenRatio'], 0, 1)
        
        return df
    
    def _create_risk_assessment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create risk assessment features."""
        
        # Credit Score Proxy (0-850 scale)
        if 'Credit_History' in df.columns:
            base_score = df['Credit_History'] * 850
            
            # Adjust based on income stability
            if 'TotalIncome' in df.columns:
                income_factor = np.where(df['TotalIncome'] > 5000, 1.2, 1.0)
                base_score *= income_factor
            
            # Adjust based on employment
            if 'Self_Employed' in df.columns:
                employment_factor = np.where(df['Self_Employed'] == 0, 1.1, 0.9)
                base_score *= employment_factor
            
            df['CreditScoreProxy'] = np.clip(base_score, 300, 850)
        
        # Risk Category (based on credit score)
        if 'CreditScoreProxy' in df.columns:
            def categorize_risk(score):
                if score >= 750:
                    return 4  # Excellent
                elif score >= 700:
                    return 3  # Good
                elif score >= 650:
                    return 2  # Fair
                elif score >= 600:
                    return 1  # Poor
                else:
                    return 0  # Very Poor
            
            df['RiskCategory'] = df['CreditScoreProxy'].apply(categorize_risk)
        
        # DTI Risk Level
        if 'DebtToIncomeRatio' in df.columns:
            def dti_risk_level(dti):
                if dti <= 0.28:
                    return 0  # Low risk
                elif dti <= 0.36:
                    return 1  # Moderate risk
                elif dti <= 0.43:
                    return 2  # High risk
                else:
                    return 3  # Very high risk
            
            df['DTIRiskLevel'] = df['DebtToIncomeRatio'].apply(dti_risk_level)
        
        # Employment Stability Score
        employment_score = 0.5  # Base score
        
        # Employment type factor
        if 'Self_Employed' in df.columns:
            employment_score = np.where(
                df['Self_Employed'] == 0,  # Salaried employees
                employment_score + 0.3,   # More stable
                employment_score - 0.1    # Less stable
            )
        
        # Education factor (higher education = better stability)
        if 'Education' in df.columns:
            education_factor = np.where(
                df['Education'] == 1,  # Graduate
                0.2,
                0.0
            )
            employment_score += education_factor
        
        # Income stability factor
        if 'IncomeStabilityScore' in df.columns:
            employment_score += df['IncomeStabilityScore'] * 0.3
        
        # Dependents factor (moderate number of dependents indicates stability)
        if 'Dependents' in df.columns:
            dependents_factor = np.where(
                df['Dependents'] == 0, 0.1,  # No dependents might indicate less stability
                np.where(
                    df['Dependents'] <= 3, 0.2,  # 1-3 dependents = stable
                    0.0  # Too many dependents = financial pressure
                )
            )
            employment_score += dependents_factor
        
        df['EmploymentStabilityScore'] = np.clip(employment_score, 0, 1)
        
        # Financial Stability Index (comprehensive stability measure)
        stability_components = []
        
        # Credit history component (30% weight)
        if 'Credit_History' in df.columns:
            stability_components.append(df['Credit_History'] * 0.3)
        
        # Income stability component (25% weight)
        if 'IncomeStabilityScore' in df.columns:
            stability_components.append(df['IncomeStabilityScore'] * 0.25)
        
        # Employment stability component (20% weight)
        if 'EmploymentStabilityScore' in df.columns:
            stability_components.append(df['EmploymentStabilityScore'] * 0.2)
        
        # DTI component (15% weight) - lower DTI = higher stability
        if 'DebtToIncomeRatio' in df.columns:
            dti_stability = np.where(
                df['DebtToIncomeRatio'] <= 0.28, 1.0,
                np.where(
                    df['DebtToIncomeRatio'] <= 0.36, 0.7,
                    np.where(
                        df['DebtToIncomeRatio'] <= 0.43, 0.4,
                        0.1
                    )
                )
            )
            stability_components.append(dti_stability * 0.15)
        
        # Loan to income component (10% weight)
        if 'LoanToIncomeRatio' in df.columns:
            lti_stability = np.where(
                df['LoanToIncomeRatio'] <= 2.0, 1.0,
                np.where(
                    df['LoanToIncomeRatio'] <= 4.0, 0.6,
                    0.2
                )
            )
            stability_components.append(lti_stability * 0.1)
        
        # Calculate Financial Stability Index
        if stability_components:
            df['FinancialStabilityIndex'] = sum(stability_components)
        else:
            df['FinancialStabilityIndex'] = 0.5  # Default neutral value
        
        df['FinancialStabilityIndex'] = np.clip(df['FinancialStabilityIndex'], 0, 1)
        
        # Stability Category
        def categorize_stability(index):
            if index >= 0.8:
                return "Excellent"
            elif index >= 0.6:
                return "Good"
            elif index >= 0.4:
                return "Fair"
            elif index >= 0.2:
                return "Poor"
            else:
                return "Very Poor"
        
        df['StabilityCategory'] = df['FinancialStabilityIndex'].apply(categorize_stability)
        
        # Loan Amount Risk (based on loan to income ratio)
        if 'LoanToIncomeRatio' in df.columns:
            def loan_amount_risk(ratio):
                if ratio <= 0.2:
                    return 0  # Low risk
                elif ratio <= 0.4:
                    return 1  # Moderate risk
                elif ratio <= 0.6:
                    return 2  # High risk
                else:
                    return 3  # Very high risk
            
            df['LoanAmountRisk'] = df['LoanToIncomeRatio'].apply(loan_amount_risk)
        
        # Combined Risk Score
        risk_features = []
        if 'RiskCategory' in df.columns:
            risk_features.append('RiskCategory')
        if 'DTIRiskLevel' in df.columns:
            risk_features.append('DTIRiskLevel')
        if 'LoanAmountRisk' in df.columns:
            risk_features.append('LoanAmountRisk')
        
        if risk_features:
            df['CombinedRiskScore'] = df[risk_features].sum(axis=1)
        
        return df
    
    def _create_stability_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create stability and reliability features."""
        
        # Employment Stability Score
        if 'Self_Employed' in df.columns and 'ApplicantIncome' in df.columns:
            def employment_stability(self_employed, income):
                if self_employed == 0:  # Not self-employed
                    if income > 5000:
                        return 1.0  # Very stable
                    elif income > 3000:
                        return 0.8  # Stable
                    else:
                        return 0.6  # Less stable
                else:  # Self-employed
                    if income > 8000:
                        return 0.9  # Very stable business
                    elif income > 5000:
                        return 0.7  # Stable business
                    else:
                        return 0.5  # Less stable business
            
            df['EmploymentStability'] = df.apply(
                lambda row: employment_stability(row['Self_Employed'], row['ApplicantIncome']),
                axis=1
            )
        
        # Income Stability (based on coapplicant)
        if 'CoapplicantIncome' in df.columns and 'ApplicantIncome' in df.columns:
            # Having a coapplicant indicates more stable household income
            df['HasCoapplicant'] = (df['CoapplicantIncome'] > 0).astype(int)
            
            # Income diversity (multiple income sources)
            df['IncomeDiversity'] = np.where(
                (df['ApplicantIncome'] > 0) & (df['CoapplicantIncome'] > 0),
                1.0,
                0.5
            )
        
        # Property Stability (based on property area)
        if 'Property_Area' in df.columns:
            # Assuming encoding: 0=Rural, 1=Semiurban, 2=Urban
            def property_stability(area):
                if area == 2:  # Urban
                    return 0.8
                elif area == 1:  # Semiurban
                    return 1.0
                else:  # Rural
                    return 0.6
            
            df['PropertyStability'] = df['Property_Area'].apply(property_stability)
        
        # Education Stability (graduate vs non-graduate)
        if 'Education' in df.columns:
            # Assuming encoding: 0=Not Graduate, 1=Graduate
            df['EducationStability'] = df['Education']
        
        return df
    
    def _create_banking_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create banking-specific features."""
        
        # Monthly EMI calculation
        if 'LoanAmount' in df.columns and 'Loan_Amount_Term' in df.columns:
            # Assuming 10% annual interest rate
            annual_rate = 0.10
            monthly_rate = annual_rate / 12
            
            # EMI calculation using standard formula
            loan_amount_principal = df['LoanAmount'] * 1000
            n_months = df['Loan_Amount_Term']
            
            emi = (loan_amount_principal * monthly_rate * (1 + monthly_rate)**n_months) / \
                  ((1 + monthly_rate)**n_months - 1)
            
            df['MonthlyEMI'] = emi
        
        # Total Interest Payable
        if 'MonthlyEMI' in df.columns and 'Loan_Amount_Term' in df.columns:
            total_payment = df['MonthlyEMI'] * df['Loan_Amount_Term']
            principal_amount = df['LoanAmount'] * 1000
            df['TotalInterest'] = total_payment - principal_amount
        
        # Interest Burden Ratio
        if 'MonthlyEMI' in df.columns and 'TotalIncome' in df.columns:
            df['InterestBurdenRatio'] = np.where(
                df['TotalIncome'] > 0,
                df['MonthlyEMI'] / df['TotalIncome'],
                0
            )
        
        # Loan Affordability Score
        if 'TotalIncome' in df.columns and 'MonthlyEMI' in df.columns:
            # Higher score is better (more affordable)
            affordability = np.where(
                df['TotalIncome'] > 0,
                1 - (df['MonthlyEMI'] / df['TotalIncome']),
                0
            )
            df['LoanAffordabilityScore'] = np.clip(affordability, 0, 1)
        
        # Credit Utilization (if we had credit limit data)
        # For now, we'll use loan amount as a proxy
        if 'LoanAmount' in df.columns and 'TotalIncome' in df.columns:
            # Higher loan amount relative to income might indicate higher utilization
            df['CreditUtilizationProxy'] = np.where(
                df['TotalIncome'] > 0,
                df['LoanAmount'] / df['TotalIncome'],
                0
            )
        
        return df
    
    def _create_interaction_features_custom(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create custom interaction features."""
        
        if not self.create_interaction_features:
            return df
        
        # Income * Credit History interaction
        if 'TotalIncome' in df.columns and 'Credit_History' in df.columns:
            df['Income_CreditHistory_Interaction'] = df['TotalIncome'] * df['Credit_History']
        
        # Loan Amount * Property Area interaction
        if 'LoanAmount' in df.columns and 'Property_Area' in df.columns:
            df['LoanAmount_PropertyArea_Interaction'] = df['LoanAmount'] * df['Property_Area']
        
        # Education * Income interaction
        if 'Education' in df.columns and 'TotalIncome' in df.columns:
            df['Education_Income_Interaction'] = df['Education'] * df['TotalIncome']
        
        # Dependents * Income interaction
        if 'Dependents' in df.columns and 'TotalIncome' in df.columns:
            df['Dependents_Income_Interaction'] = df['Dependents'] * df['TotalIncome']
        
        # Self Employed * Income interaction
        if 'Self_Employed' in df.columns and 'TotalIncome' in df.columns:
            df['SelfEmployed_Income_Interaction'] = df['Self_Employed'] * df['TotalIncome']
        
        return df
    
    def _create_polynomial_features_custom(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create polynomial features for numeric columns."""
        
        if self.polynomial_features is None:
            return df
        
        numeric_features = df.select_dtypes(include=[np.number]).columns
        if len(numeric_features) == 0:
            return df
        
        # Generate polynomial features
        poly_features_array = self.polynomial_features.transform(df[numeric_features])
        
        # Get feature names
        poly_feature_names = self.polynomial_features.get_feature_names_out(numeric_features)
        
        # Create DataFrame with polynomial features
        poly_df = pd.DataFrame(
            poly_features_array,
            columns=poly_feature_names,
            index=df.index
        )
        
        # Remove original features that were used for polynomial features
        # (to avoid duplication)
        poly_df = poly_df.drop(columns=numeric_features, errors='ignore')
        
        # Combine with original DataFrame
        df_combined = pd.concat([df, poly_df], axis=1)
        
        logger.info(
            "Polynomial features created",
            original_features=len(numeric_features),
            polynomial_features=len(poly_df.columns)
        )
        
        return df_combined
    
    def get_feature_importance_groups(self) -> Dict[str, List[str]]:
        """
        Get feature groups for importance analysis.
        
        Returns:
            Dictionary mapping feature groups to feature names
        """
        groups = {
            "financial_ratios": [
                'TotalIncome', 'LoanToIncomeRatio', 'DebtToIncomeRatio',
                'IncomePerDependent', 'LoanAmountPerDependent', 'IncomeToLoanTermRatio'
            ],
            "risk_assessment": [
                'CreditScoreProxy', 'RiskCategory', 'DTIRiskLevel',
                'LoanAmountRisk', 'CombinedRiskScore'
            ],
            "stability_features": [
                'EmploymentStability', 'HasCoapplicant', 'IncomeDiversity',
                'PropertyStability', 'EducationStability'
            ],
            "banking_features": [
                'MonthlyEMI', 'TotalInterest', 'InterestBurdenRatio',
                'LoanAffordabilityScore', 'CreditUtilizationProxy'
            ],
            "interaction_features": [
                'Income_CreditHistory_Interaction', 'LoanAmount_PropertyArea_Interaction',
                'Education_Income_Interaction', 'Dependents_Income_Interaction',
                'SelfEmployed_Income_Interaction'
            ]
        }
        
        # Filter to only include features that actually exist
        available_features = set(self.feature_names)
        filtered_groups = {}
        
        for group_name, features in groups.items():
            existing_features = [f for f in features if f in available_features]
            if existing_features:
                filtered_groups[group_name] = existing_features
        
        return filtered_groups
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """
        Get descriptions of engineered features.
        
        Returns:
            Dictionary mapping feature names to descriptions
        """
        descriptions = {
            # Financial Ratios
            'TotalIncome': 'Combined income of applicant and coapplicant',
            'LoanToIncomeRatio': 'Ratio of loan amount to total income',
            'DebtToIncomeRatio': 'Ratio of monthly EMI to monthly income',
            'IncomePerDependent': 'Income available per dependent',
            'LoanAmountPerDependent': 'Loan amount per dependent',
            'IncomeToLoanTermRatio': 'Income relative to loan term',
            
            # Risk Assessment
            'CreditScoreProxy': 'Proxy credit score (300-850 scale)',
            'RiskCategory': 'Risk category (0=Very Poor, 4=Excellent)',
            'DTIRiskLevel': 'DTI risk level (0=Low, 3=Very High)',
            'LoanAmountRisk': 'Loan amount risk level (0=Low, 3=Very High)',
            'CombinedRiskScore': 'Combined risk assessment score',
            
            # Stability Features
            'EmploymentStability': 'Employment stability score (0-1)',
            'HasCoapplicant': 'Binary indicator for coapplicant presence',
            'IncomeDiversity': 'Income diversity score',
            'PropertyStability': 'Property stability score',
            'EducationStability': 'Education stability indicator',
            
            # Banking Features
            'MonthlyEMI': 'Calculated monthly EMI amount',
            'TotalInterest': 'Total interest payable over loan term',
            'InterestBurdenRatio': 'Ratio of EMI to total income',
            'LoanAffordabilityScore': 'Loan affordability score (0-1)',
            'CreditUtilizationProxy': 'Proxy for credit utilization ratio',
        }
        
        return descriptions


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Feature selection based on importance and correlation.
    """
    
    def __init__(self, max_features: int = 50, correlation_threshold: float = 0.95):
        self.max_features = max_features
        self.correlation_threshold = correlation_threshold
        self.selected_features = []
        self.feature_importance = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FeatureSelector':
        """
        Fit feature selector.
        
        Args:
            X: Input features
            y: Target variable
            
        Returns:
            Self
        """
        logger.info("Fitting feature selector", input_features=X.shape[1])
        
        # Remove highly correlated features
        self._remove_correlated_features(X)
        
        # If target is provided, calculate feature importance
        if y is not None:
            self._calculate_feature_importance(X, y)
            self._select_top_features()
        else:
            # If no target, use all remaining features (up to max_features)
            self.selected_features = list(X.columns)[:self.max_features]
        
        logger.info(
            "Feature selection completed",
            input_features=X.shape[1],
            selected_features=len(self.selected_features)
        )
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using selected features.
        
        Args:
            X: Input features
            
        Returns:
            DataFrame with selected features
        """
        return X[self.selected_features]
    
    def _remove_correlated_features(self, X: pd.DataFrame) -> None:
        """Remove highly correlated features."""
        corr_matrix = X.corr().abs()
        
        # Select upper triangle of correlation matrix
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Find features with correlation greater than threshold
        to_drop = [column for column in upper.columns if any(upper[column] > self.correlation_threshold)]
        
        # Keep features that are not highly correlated
        self.selected_features = [col for col in X.columns if col not in to_drop]
        
        logger.info(
            "Removed correlated features",
            removed_count=len(to_drop),
            remaining_count=len(self.selected_features)
        )
    
    def _calculate_feature_importance(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Calculate feature importance using correlation with target."""
        feature_importance = {}
        
        for column in X.columns:
            if X[column].dtype in ['int64', 'float64']:
                correlation = abs(X[column].corr(y))
                feature_importance[column] = correlation
        
        self.feature_importance = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        )
    
    def _select_top_features(self) -> None:
        """Select top features based on importance."""
        if self.feature_importance:
            self.selected_features = list(self.feature_importance.keys())[:self.max_features]


# Global feature engineer instance
feature_engineer = LoanFeatureEngineer()
