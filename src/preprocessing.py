"""
Data Preprocessing Module for Loan Approval Predictor
Handles data cleaning, missing value imputation, and encoding
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import logging
import yaml
from pathlib import Path


class DataPreprocessor:
    """Handles data preprocessing for loan approval prediction"""
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize DataPreprocessor with configuration
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.numerical_imputer = SimpleImputer(strategy='median')
        self.categorical_imputer = SimpleImputer(strategy='most_frequent')
        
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
    
    def clean_data(self, df):
        """
        Clean the dataset by handling basic data quality issues
        
        Args:
            df (pd.DataFrame): Raw dataset
            
        Returns:
            pd.DataFrame: Cleaned dataset
        """
        self.logger.info("Starting data cleaning")
        
        # Make a copy to avoid modifying original data
        df_clean = df.copy()
        
        # Remove duplicate rows
        initial_shape = df_clean.shape[0]
        df_clean = df_clean.drop_duplicates()
        duplicates_removed = initial_shape - df_clean.shape[0]
        
        if duplicates_removed > 0:
            self.logger.info(f"Removed {duplicates_removed} duplicate rows")
        
        # Handle obvious outliers in numerical columns
        numerical_cols = self.config['features']['numerical_features']
        for col in numerical_cols:
            if col in df_clean.columns:
                # Cap extreme values at 99th percentile
                upper_bound = df_clean[col].quantile(0.99)
                lower_bound = df_clean[col].quantile(0.01)
                
                outliers_high = (df_clean[col] > upper_bound).sum()
                outliers_low = (df_clean[col] < lower_bound).sum()
                
                if outliers_high > 0 or outliers_low > 0:
                    df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
                    self.logger.info(f"Capped {outliers_high + outliers_low} outliers in {col}")
        
        self.logger.info("Data cleaning completed")
        return df_clean
    
    def handle_missing_values(self, df, fit=True):
        """
        Handle missing values in the dataset
        
        Args:
            df (pd.DataFrame): Dataset with missing values
            
        Returns:
            pd.DataFrame: Dataset without missing values
        """
        self.logger.info("Handling missing values")
        
        df_filled = df.copy()
        
        # Separate numerical and categorical columns
        numerical_cols = self.config['features']['numerical_features']
        categorical_cols = self.config['features']['categorical_features']
        
        # Filter columns that exist in the dataframe
        num_cols = [col for col in numerical_cols if col in df_filled.columns]
        cat_cols = [col for col in categorical_cols if col in df_filled.columns]
        
        # Handle numerical missing values
        if num_cols:
            if fit:
                df_filled[num_cols] = self.numerical_imputer.fit_transform(df_filled[num_cols])
                self.logger.info(f"Imputed missing values in numerical columns: {num_cols}")
            else:
                df_filled[num_cols] = self.numerical_imputer.transform(df_filled[num_cols])
                self.logger.info(f"Transformed numerical columns with existing imputer: {num_cols}")
        
        # Handle categorical missing values
        if cat_cols:
            if fit:
                df_filled[cat_cols] = self.categorical_imputer.fit_transform(df_filled[cat_cols])
                self.logger.info(f"Imputed missing values in categorical columns: {cat_cols}")
            else:
                df_filled[cat_cols] = self.categorical_imputer.transform(df_filled[cat_cols])
                self.logger.info(f"Transformed categorical columns with existing imputer: {cat_cols}")
        
        # Handle target variable missing values
        target_col = self.config['features']['target_column']
        if target_col in df_filled.columns:
            # Remove rows with missing target values
            initial_rows = len(df_filled)
            df_filled = df_filled.dropna(subset=[target_col])
            removed_rows = initial_rows - len(df_filled)
            if removed_rows > 0:
                self.logger.info(f"Removed {removed_rows} rows with missing target values")
        
        self.logger.info("Missing value handling completed")
        return df_filled
    
    def encode_categorical_variables(self, df, fit=True):
        """
        Encode categorical variables using label encoding
        
        Args:
            df (pd.DataFrame): Dataset with categorical variables
            
        Returns:
            pd.DataFrame: Dataset with encoded categorical variables
        """
        self.logger.info("Encoding categorical variables")
        
        df_encoded = df.copy()
        categorical_cols = self.config['features']['categorical_features']
        
        # Filter columns that exist in the dataframe
        cat_cols = [col for col in categorical_cols if col in df_encoded.columns]
        
        for col in cat_cols:
            if df_encoded[col].dtype == 'object':
                if fit or col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df_encoded[col] = self.label_encoders[col].fit_transform(df_encoded[col])
                    self.logger.info(f"Encoded categorical variable (fit): {col}")
                else:
                    df_encoded[col] = self.label_encoders[col].transform(df_encoded[col])
                    self.logger.info(f"Encoded categorical variable (transform): {col}")
        
        # Encode target variable if it's categorical
        target_col = self.config['features']['target_column']
        if target_col in df_encoded.columns and df_encoded[target_col].dtype == 'object':
            if fit or target_col not in self.label_encoders:
                self.label_encoders[target_col] = LabelEncoder()
                df_encoded[target_col] = self.label_encoders[target_col].fit_transform(df_encoded[target_col])
                self.logger.info(f"Encoded target variable (fit): {target_col}")
            else:
                df_encoded[target_col] = self.label_encoders[target_col].transform(df_encoded[target_col])
                self.logger.info(f"Encoded target variable (transform): {target_col}")
        
        self.logger.info("Categorical encoding completed")
        return df_encoded
    
    def scale_numerical_features(self, df, fit=True):
        """
        Scale numerical features using StandardScaler
        
        Args:
            df (pd.DataFrame): Dataset with numerical features
            fit (bool): Whether to fit the scaler or just transform
            
        Returns:
            pd.DataFrame: Dataset with scaled numerical features
        """
        numerical_cols = self.config['features']['numerical_features']
        num_cols = [col for col in numerical_cols if col in df.columns]
        
        if not num_cols:
            return df
        
        if fit:
            df_scaled = df.copy()
            df_scaled[num_cols] = self.scaler.fit_transform(df_scaled[num_cols])
            self.logger.info(f"Fitted and scaled numerical features: {num_cols}")
        else:
            df_scaled = df.copy()
            df_scaled[num_cols] = self.scaler.transform(df_scaled[num_cols])
            self.logger.info(f"Transformed numerical features: {num_cols}")
        
        return df_scaled
    
    def preprocess_data(self, df, fit_encoders=True, fit_scaler=True, fit_imputers=True):
        """
        Complete preprocessing pipeline
        
        Args:
            df (pd.DataFrame): Raw dataset
            fit_encoders (bool): Whether to fit encoders
            fit_scaler (bool): Whether to fit scaler
            
        Returns:
            pd.DataFrame: Fully preprocessed dataset
        """
        self.logger.info("Starting complete preprocessing pipeline")
        
        # Step 1: Clean data
        df_clean = self.clean_data(df)
        
        # Step 2: Handle missing values
        df_filled = self.handle_missing_values(df_clean, fit=fit_imputers)
        
        # Step 3: Encode categorical variables
        df_encoded = self.encode_categorical_variables(df_filled, fit=fit_encoders)
        
        # Step 4: Scale numerical features
        df_processed = self.scale_numerical_features(df_encoded, fit=fit_scaler)
        
        self.logger.info(f"Preprocessing completed. Final shape: {df_processed.shape}")
        return df_processed
    
    def get_feature_columns(self, df):
        """
        Get feature columns (all columns except target and ID columns)
        
        Args:
            df (pd.DataFrame): Dataset
            
        Returns:
            list: List of feature column names
        """
        target_col = self.config['features']['target_column']
        
        # Exclude target column and ID columns
        exclude_cols = [target_col, 'Loan_ID']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        return feature_cols
    
    def inverse_transform_target(self, y_encoded):
        """
        Convert encoded target values back to original labels
        
        Args:
            y_encoded (array-like): Encoded target values
            
        Returns:
            array-like: Original target labels
        """
        target_col = self.config['features']['target_column']
        if target_col in self.label_encoders:
            return self.label_encoders[target_col].inverse_transform(y_encoded)
        return y_encoded
    
    def save_preprocessors(self, save_dir="models/"):
        """
        Save fitted preprocessors for later use
        
        Args:
            save_dir (str): Directory to save preprocessors
        """
        import joblib
        
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save label encoders
        joblib.dump(self.label_encoders, f"{save_dir}/label_encoders.pkl")
        
        # Save scaler
        joblib.dump(self.scaler, f"{save_dir}/scaler.pkl")
        
        # Save imputers
        joblib.dump(self.numerical_imputer, f"{save_dir}/numerical_imputer.pkl")
        joblib.dump(self.categorical_imputer, f"{save_dir}/categorical_imputer.pkl")
        
        self.logger.info(f"Preprocessors saved to {save_dir}")
    
    def load_preprocessors(self, save_dir="models/"):
        """
        Load fitted preprocessors
        
        Args:
            save_dir (str): Directory to load preprocessors from
        """
        import joblib
        
        try:
            self.label_encoders = joblib.load(f"{save_dir}/label_encoders.pkl")
            self.scaler = joblib.load(f"{save_dir}/scaler.pkl")
            self.numerical_imputer = joblib.load(f"{save_dir}/numerical_imputer.pkl")
            self.categorical_imputer = joblib.load(f"{save_dir}/categorical_imputer.pkl")
            
            self.logger.info(f"Preprocessors loaded from {save_dir}")
        except FileNotFoundError:
            self.logger.warning("Preprocessors not found. Make sure to train the model first.")


if __name__ == "__main__":
    # Example usage
    from data_loader import DataLoader
    
    loader = DataLoader()
    preprocessor = DataPreprocessor()
    
    # Load and preprocess data
    df = loader.load_data()
    df_processed = preprocessor.preprocess_data(df)
    
    print("Original data shape:", df.shape)
    print("Processed data shape:", df_processed.shape)
    print("\nProcessed data sample:")
    print(df_processed.head())
