"""
Feature Engineering Module for Loan Approval Predictor
Creates new features and transforms existing ones
"""

import pandas as pd
import numpy as np
import logging
import yaml
from pathlib import Path


class FeatureEngineer:
    """Handles feature engineering for loan approval prediction"""
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize FeatureEngineer with configuration
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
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
    
    def create_interaction_features(self, df):
        """
        Create interaction features between existing variables
        
        Args:
            df (pd.DataFrame): Input dataset
            
        Returns:
            pd.DataFrame: Dataset with interaction features
        """
        self.logger.info("Creating interaction features")
        
        df_featured = df.copy()
        
        # Total income (applicant + coapplicant)
        if 'ApplicantIncome' in df.columns and 'CoapplicantIncome' in df.columns:
            df_featured['TotalIncome'] = df_featured['ApplicantIncome'] + df_featured['CoapplicantIncome']
            self.logger.info("Created TotalIncome feature")
        
        # Income to loan amount ratio
        if 'TotalIncome' in df_featured.columns and 'LoanAmount' in df.columns:
            df_featured['IncomeToLoanRatio'] = df_featured['TotalIncome'] / (df_featured['LoanAmount'] + 1)
            self.logger.info("Created IncomeToLoanRatio feature")
        
        # Loan amount per term (monthly payment approximation)
        if 'LoanAmount' in df.columns and 'Loan_Amount_Term' in df.columns:
            df_featured['LoanAmountPerTerm'] = df_featured['LoanAmount'] / (df_featured['Loan_Amount_Term'] / 12)
            self.logger.info("Created LoanAmountPerTerm feature")
        
        # Income per dependent
        if 'TotalIncome' in df_featured.columns and 'Dependents' in df.columns:
            # Convert dependents to numeric (handle '3+' case)
            dependents_numeric = df_featured['Dependents'].replace('3+', 3).astype(float)
            # Handle any NaN values by replacing with 0
            dependents_numeric = dependents_numeric.fillna(0)
            df_featured['IncomePerDependent'] = df_featured['TotalIncome'] / (dependents_numeric + 1)
            self.logger.info("Created IncomePerDependent feature")
        
        # Credit history weighted income
        if 'Credit_History' in df.columns and 'TotalIncome' in df_featured.columns:
            df_featured['CreditWeightedIncome'] = df_featured['TotalIncome'] * df_featured['Credit_History']
            self.logger.info("Created CreditWeightedIncome feature")
        
        return df_featured
    
    def create_binned_features(self, df):
        """
        Create binned/categorical features from numerical variables
        
        Args:
            df (pd.DataFrame): Input dataset
            
        Returns:
            pd.DataFrame: Dataset with binned features
        """
        self.logger.info("Creating binned features")
        
        df_featured = df.copy()
        
        # Income bins - use numerical encoding
        if 'ApplicantIncome' in df.columns:
            df_featured['IncomeBin'] = pd.cut(df_featured['ApplicantIncome'], 
                                            bins=[0, 2500, 5000, 7500, 10000, np.inf],
                                            labels=[0, 1, 2, 3, 4])
            df_featured['IncomeBin'] = df_featured['IncomeBin'].astype(float)
            self.logger.info("Created IncomeBin feature")
        
        # Loan amount bins - use numerical encoding
        if 'LoanAmount' in df.columns:
            df_featured['LoanAmountBin'] = pd.cut(df_featured['LoanAmount'],
                                                bins=[0, 100, 200, 300, 500, np.inf],
                                                labels=[0, 1, 2, 3, 4])
            df_featured['LoanAmountBin'] = df_featured['LoanAmountBin'].astype(float)
            self.logger.info("Created LoanAmountBin feature")
        
        # Term bins - use numerical encoding
        if 'Loan_Amount_Term' in df.columns:
            df_featured['TermBin'] = pd.cut(df_featured['Loan_Amount_Term'],
                                          bins=[0, 120, 240, 360, np.inf],
                                          labels=[0, 1, 2, 3])
            df_featured['TermBin'] = df_featured['TermBin'].astype(float)
            self.logger.info("Created TermBin feature")
        
        return df_featured
    
    def create_risk_features(self, df):
        """
        Create risk assessment features
        
        Args:
            df (pd.DataFrame): Input dataset
            
        Returns:
            pd.DataFrame: Dataset with risk features
        """
        self.logger.info("Creating risk features")
        
        df_featured = df.copy()
        
        # Risk score based on multiple factors
        risk_score = 0
        
        # Credit history impact
        if 'Credit_History' in df.columns:
            risk_score += df_featured['Credit_History'] * 0.4
        
        # Education impact
        if 'Education' in df.columns:
            # Assuming 0=Not Graduate, 1=Graduate after encoding
            risk_score += df_featured['Education'] * 0.2
        
        # Property area impact (assuming 0=Rural, 1=Semiurban, 2=Urban after encoding)
        if 'Property_Area' in df.columns:
            risk_score += df_featured['Property_Area'] * 0.1
        
        # Income stability (self-employed is riskier)
        if 'Self_Employed' in df.columns:
            # Assuming 0=No, 1=Yes after encoding
            risk_score -= df_featured['Self_Employed'] * 0.1
        
        # Dependents impact
        if 'Dependents' in df.columns:
            # Convert to numeric and normalize
            dependents_numeric = df_featured['Dependents'].replace('3+', 3).astype(float)
            risk_score -= (dependents_numeric / 3) * 0.1
        
        df_featured['RiskScore'] = risk_score
        self.logger.info("Created RiskScore feature")
        
        # High income indicator
        if 'ApplicantIncome' in df.columns:
            median_income = df_featured['ApplicantIncome'].median()
            df_featured['HighIncome'] = (df_featured['ApplicantIncome'] > median_income).astype(int)
            self.logger.info("Created HighIncome feature")
        
        # Large loan indicator
        if 'LoanAmount' in df.columns:
            median_loan = df_featured['LoanAmount'].median()
            df_featured['LargeLoan'] = (df_featured['LoanAmount'] > median_loan).astype(int)
            self.logger.info("Created LargeLoan feature")
        
        return df_featured
    
    def create_polynomial_features(self, df, degree=2):
        """
        Create polynomial features for numerical variables
        
        Args:
            df (pd.DataFrame): Input dataset
            degree (int): Polynomial degree
            
        Returns:
            pd.DataFrame: Dataset with polynomial features
        """
        self.logger.info(f"Creating polynomial features of degree {degree}")
        
        df_featured = df.copy()
        numerical_cols = self.config['features']['numerical_features']
        
        # Filter columns that exist in the dataframe
        num_cols = [col for col in numerical_cols if col in df.columns]
        
        for col in num_cols:
            if degree >= 2:
                df_featured[f'{col}_squared'] = df_featured[col] ** 2
                self.logger.info(f"Created {col}_squared feature")
            
            if degree >= 3:
                df_featured[f'{col}_cubed'] = df_featured[col] ** 3
                self.logger.info(f"Created {col}_cubed feature")
        
        return df_featured
    
    def create_log_features(self, df):
        """
        Create log-transformed features for skewed numerical variables
        
        Args:
            df (pd.DataFrame): Input dataset
            
        Returns:
            pd.DataFrame: Dataset with log-transformed features
        """
        self.logger.info("Creating log-transformed features")
        
        df_featured = df.copy()
        numerical_cols = self.config['features']['numerical_features']
        
        # Filter columns that exist in the dataframe
        num_cols = [col for col in numerical_cols if col in df.columns]
        
        for col in num_cols:
            # Only apply log transformation to positive values
            if (df_featured[col] > 0).all():
                df_featured[f'{col}_log'] = np.log1p(df_featured[col])
                self.logger.info(f"Created {col}_log feature")
            else:
                self.logger.warning(f"Skipping log transformation for {col} - contains non-positive values")
        
        return df_featured
    
    def create_domain_specific_features(self, df):
        """
        Create domain-specific features based on loan industry knowledge
        
        Args:
            df (pd.DataFrame): Input dataset
            
        Returns:
            pd.DataFrame: Dataset with domain-specific features
        """
        self.logger.info("Creating domain-specific features")
        
        df_featured = df.copy()
        
        # Debt-to-income ratio (approximation)
        if 'LoanAmount' in df.columns and 'ApplicantIncome' in df.columns:
            # Assuming loan amount is in thousands and monthly income approximation
            monthly_income = df_featured['ApplicantIncome'] / 12
            monthly_payment = df_featured['LoanAmount'] * 1000 / (df_featured.get('Loan_Amount_Term', 360) / 12)
            df_featured['DebtToIncomeRatio'] = monthly_payment / (monthly_income + 1)
            self.logger.info("Created DebtToIncomeRatio feature")
        
        # Loan to income ratio
        if 'LoanAmount' in df.columns and 'ApplicantIncome' in df.columns:
            df_featured['LoanToIncomeRatio'] = df_featured['LoanAmount'] / (df_featured['ApplicantIncome'] / 1000 + 1)
            self.logger.info("Created LoanToIncomeRatio feature")
        
        # Credit history and education interaction
        if 'Credit_History' in df.columns and 'Education' in df.columns:
            df_featured['CreditEducation'] = df_featured['Credit_History'] * df_featured['Education']
            self.logger.info("Created CreditEducation feature")
        
        # Married and dependents interaction
        if 'Married' in df.columns and 'Dependents' in df.columns:
            # Convert dependents to numeric
            dependents_numeric = df_featured['Dependents'].replace('3+', 3).astype(float)
            # Handle any NaN values by replacing with 0
            dependents_numeric = dependents_numeric.fillna(0)
            df_featured['MarriedDependents'] = df_featured['Married'] * dependents_numeric
            self.logger.info("Created MarriedDependents feature")
        
        return df_featured
    
    def engineer_features(self, df, include_polynomial=False, include_log=False):
        """
        Complete feature engineering pipeline
        
        Args:
            df (pd.DataFrame): Input dataset
            include_polynomial (bool): Whether to include polynomial features
            include_log (bool): Whether to include log-transformed features
            
        Returns:
            pd.DataFrame: Dataset with engineered features
        """
        self.logger.info("Starting complete feature engineering pipeline")
        
        # Start with original features
        df_featured = df.copy()
        
        # Create interaction features
        df_featured = self.create_interaction_features(df_featured)
        
        # Create binned features
        df_featured = self.create_binned_features(df_featured)
        
        # Create risk features
        df_featured = self.create_risk_features(df_featured)
        
        # Create domain-specific features
        df_featured = self.create_domain_specific_features(df_featured)
        
        # Create polynomial features if requested
        if include_polynomial:
            df_featured = self.create_polynomial_features(df_featured)
        
        # Create log features if requested
        if include_log:
            df_featured = self.create_log_features(df_featured)
        
        self.logger.info(f"Feature engineering completed. New shape: {df_featured.shape}")
        return df_featured
    
    def get_feature_importance_groups(self, df):
        """
        Group features by importance category
        
        Args:
            df (pd.DataFrame): Dataset with engineered features
            
        Returns:
            dict: Dictionary of feature groups
        """
        feature_groups = {
            'original_features': [],
            'interaction_features': [],
            'binned_features': [],
            'risk_features': [],
            'domain_features': [],
            'polynomial_features': [],
            'log_features': []
        }
        
        for col in df.columns:
            if any(suffix in col for suffix in ['_squared', '_cubed']):
                feature_groups['polynomial_features'].append(col)
            elif '_log' in col:
                feature_groups['log_features'].append(col)
            elif 'Bin' in col:
                feature_groups['binned_features'].append(col)
            elif any(keyword in col for keyword in ['Total', 'Ratio', 'Per', 'Weighted']):
                feature_groups['interaction_features'].append(col)
            elif any(keyword in col for keyword in ['Risk', 'High', 'Large']):
                feature_groups['risk_features'].append(col)
            elif any(keyword in col for keyword in ['DebtToIncome', 'LoanToIncome', 'CreditEducation', 'MarriedDependents']):
                feature_groups['domain_features'].append(col)
            else:
                feature_groups['original_features'].append(col)
        
        return feature_groups


if __name__ == "__main__":
    # Example usage
    from data_loader import DataLoader
    from preprocessing import DataPreprocessor
    
    loader = DataLoader()
    preprocessor = DataPreprocessor()
    engineer = FeatureEngineer()
    
    # Load, preprocess, and engineer features
    df = loader.load_data()
    df_processed = preprocessor.preprocess_data(df)
    df_featured = engineer.engineer_features(df_processed)
    
    print("Original features:", len(df_processed.columns))
    print("Engineered features:", len(df_featured.columns))
    print("\nNew features created:")
    new_features = set(df_featured.columns) - set(df_processed.columns)
    for feature in new_features:
        print(f"- {feature}")
    
    # Show feature groups
    feature_groups = engineer.get_feature_importance_groups(df_featured)
    print("\nFeature groups:")
    for group, features in feature_groups.items():
        if features:
            print(f"{group}: {len(features)} features")
