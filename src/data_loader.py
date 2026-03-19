"""
Data Loader Module for Loan Approval Predictor
Handles loading and initial data inspection
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import yaml


class DataLoader:
    """Handles loading and basic validation of loan dataset"""
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize DataLoader with configuration
        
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
    
    def load_data(self, data_path=None):
        """
        Load loan dataset from CSV file
        
        Args:
            data_path (str): Path to CSV file. If None, uses config path
            
        Returns:
            pd.DataFrame: Loaded dataset
        """
        if data_path is None:
            data_path = self.config['data']['raw_data_path']
            
        try:
            self.logger.info(f"Loading data from {data_path}")
            
            # Create sample data if file doesn't exist
            if not Path(data_path).exists():
                self.logger.warning(f"Data file {data_path} not found. Creating sample data.")
                df = self._create_sample_data(data_path)
            else:
                df = pd.read_csv(data_path)
            
            self.logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading data: {e}")
            raise
    
    def _create_sample_data(self, save_path):
        """
        Create sample loan data for demonstration
        
        Args:
            save_path (str): Path to save the sample data
            
        Returns:
            pd.DataFrame: Sample dataset
        """
        np.random.seed(42)
        n_samples = 614
        
        data = {
            'Loan_ID': [f'LP{i:04d}' for i in range(1, n_samples + 1)],
            'Gender': np.random.choice(['Male', 'Female'], n_samples, p=[0.8, 0.2]),
            'Married': np.random.choice(['Yes', 'No'], n_samples, p=[0.65, 0.35]),
            'Dependents': np.random.choice(['0', '1', '2', '3+'], n_samples, p=[0.4, 0.25, 0.2, 0.15]),
            'Education': np.random.choice(['Graduate', 'Not Graduate'], n_samples, p=[0.7, 0.3]),
            'Self_Employed': np.random.choice(['Yes', 'No'], n_samples, p=[0.15, 0.85]),
            'ApplicantIncome': np.random.normal(5000, 2000, n_samples).astype(int),
            'CoapplicantIncome': np.random.normal(2000, 1500, n_samples).astype(int),
            'LoanAmount': np.random.normal(150, 70, n_samples).astype(int),
            'Loan_Amount_Term': np.random.choice([360, 180, 240, 120], n_samples, p=[0.8, 0.1, 0.07, 0.03]),
            'Credit_History': np.random.choice([1, 0], n_samples, p=[0.85, 0.15]),
            'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], n_samples, p=[0.35, 0.35, 0.3]),
        }
        
        # Create target variable with some correlation to features
        loan_status = []
        for i in range(n_samples):
            prob = 0.3  # Base probability
            
            # Increase probability based on positive factors
            if data['Credit_History'][i] == 1:
                prob += 0.4
            if data['Education'][i] == 'Graduate':
                prob += 0.1
            if data['Property_Area'][i] == 'Urban':
                prob += 0.1
            if data['ApplicantIncome'][i] > 5000:
                prob += 0.1
                
            prob = min(prob, 0.95)  # Cap at 95%
            loan_status.append('Y' if np.random.random() < prob else 'N')
        
        data['Loan_Status'] = loan_status
        
        df = pd.DataFrame(data)
        
        # Add some missing values to make it realistic
        missing_indices = np.random.choice(n_samples, size=int(0.05 * n_samples), replace=False)
        for col in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'LoanAmount']:
            df.loc[missing_indices[:len(missing_indices)//2], col] = np.nan
        
        # Create directory if it doesn't exist
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        
        self.logger.info(f"Sample data created and saved to {save_path}")
        return df
    
    def get_data_info(self, df):
        """
        Get basic information about the dataset
        
        Args:
            df (pd.DataFrame): Dataset to analyze
            
        Returns:
            dict: Dataset information
        """
        info = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_columns': list(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': list(df.select_dtypes(include=['object']).columns)
        }
        
        return info
    
    def display_summary(self, df):
        """
        Display summary statistics of the dataset
        
        Args:
            df (pd.DataFrame): Dataset to summarize
        """
        print("=" * 50)
        print("DATASET SUMMARY")
        print("=" * 50)
        print(f"Shape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        print("\nFirst 5 rows:")
        print(df.head())
        print("\nData types:")
        print(df.dtypes)
        print("\nMissing values:")
        print(df.isnull().sum())
        print("\nNumeric summary:")
        print(df.describe())
        print("\nTarget variable distribution:")
        if 'Loan_Status' in df.columns:
            print(df['Loan_Status'].value_counts())


if __name__ == "__main__":
    # Example usage
    loader = DataLoader()
    df = loader.load_data()
    loader.display_summary(df)
