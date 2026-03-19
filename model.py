#!/usr/bin/env python3
"""
Basic Model Definition and Training Script

This module contains the core model definition and training logic
for the Loan Approval Predictor system.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class LoanApprovalModel:
    """
    Loan Approval Prediction Model
    
    A Random Forest classifier for predicting loan approval decisions
    based on applicant financial and demographic information.
    """
    
    def __init__(self, n_estimators=100, random_state=42):
        """
        Initialize the loan approval model
        
        Args:
            n_estimators (int): Number of trees in the random forest
            random_state (int): Random seed for reproducibility
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2
        )
        
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.numerical_imputer = SimpleImputer(strategy='median')
        self.categorical_imputer = SimpleImputer(strategy='most_frequent')
        
        self.feature_names = None
        self.is_fitted = False
        
    def _preprocess_data(self, X, fit_encoders=False):
        """
        Preprocess the input data
        
        Args:
            X (pd.DataFrame): Input features
            fit_encoders (bool): Whether to fit encoders on this data
            
        Returns:
            pd.DataFrame: Preprocessed features
        """
        X_processed = X.copy()
        
        # Define column types
        numerical_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
                          'Loan_Amount_Term', 'Credit_History']
        categorical_cols = ['Property_Area', 'Married', 'Education', 'Dependents', 
                           'Gender', 'Self_Employed']
        
        # Handle missing values
        if numerical_cols:
            if fit_encoders:
                X_processed[numerical_cols] = self.numerical_imputer.fit_transform(X_processed[numerical_cols])
            else:
                X_processed[numerical_cols] = self.numerical_imputer.transform(X_processed[numerical_cols])
        
        if categorical_cols:
            if fit_encoders:
                X_processed[categorical_cols] = self.categorical_imputer.fit_transform(X_processed[categorical_cols])
            else:
                X_processed[categorical_cols] = self.categorical_imputer.transform(X_processed[categorical_cols])
        
        # Encode categorical variables
        for col in categorical_cols:
            if col in X_processed.columns:
                if fit_encoders:
                    le = LabelEncoder()
                    X_processed[col] = le.fit_transform(X_processed[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    if col in self.label_encoders:
                        X_processed[col] = self.label_encoders[col].transform(X_processed[col].astype(str))
        
        # Scale numerical features
        if numerical_cols:
            if fit_encoders:
                X_processed[numerical_cols] = self.scaler.fit_transform(X_processed[numerical_cols])
            else:
                X_processed[numerical_cols] = self.scaler.transform(X_processed[numerical_cols])
        
        self.feature_names = list(X_processed.columns)
        return X_processed
    
    def fit(self, X, y):
        """
        Train the loan approval model
        
        Args:
            X (pd.DataFrame): Training features
            y (pd.Series): Target variable (1=Approved, 0=Rejected)
            
        Returns:
            self: Fitted model instance
        """
        # Preprocess training data
        X_processed = self._preprocess_data(X, fit_encoders=True)
        
        # Train the model
        self.model.fit(X_processed, y)
        self.is_fitted = True
        
        return self
    
    def predict(self, X):
        """
        Make predictions on new data
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            np.ndarray: Predictions (1=Approved, 0=Rejected)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X_processed = self._preprocess_data(X, fit_encoders=False)
        return self.model.predict(X_processed)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            np.ndarray: Prediction probabilities [P(reject), P(approve)]
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X_processed = self._preprocess_data(X, fit_encoders=False)
        return self.model.predict_proba(X_processed)
    
    def evaluate(self, X, y):
        """
        Evaluate model performance
        
        Args:
            X (pd.DataFrame): Test features
            y (pd.Series): True labels
            
        Returns:
            dict: Performance metrics
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'f1_score': f1_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'roc_auc': None  # Would need y_proba for this
        }
        
        return metrics
    
    def save_model(self, model_path='models/loan_model.pkl'):
        """
        Save the trained model and preprocessing objects
        
        Args:
            model_path (str): Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save model components
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'numerical_imputer': self.numerical_imputer,
            'categorical_imputer': self.categorical_imputer,
            'feature_names': self.feature_names
        }
        
        joblib.dump(model_data, model_path)
        print(f"✅ Model saved to {model_path}")
    
    def load_model(self, model_path='models/loan_model.pkl'):
        """
        Load a trained model and preprocessing objects
        
        Args:
            model_path (str): Path to the saved model
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model_data = joblib.load(model_path)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.numerical_imputer = model_data['numerical_imputer']
        self.categorical_imputer = model_data['categorical_imputer']
        self.feature_names = model_data['feature_names']
        self.is_fitted = True
        
        print(f"✅ Model loaded from {model_path}")
    
    def get_feature_importance(self):
        """
        Get feature importance scores
        
        Returns:
            dict: Feature names and their importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")
        
        importance_scores = self.model.feature_importances_
        feature_importance = dict(zip(self.feature_names, importance_scores))
        
        # Sort by importance
        feature_importance = dict(sorted(feature_importance.items(), 
                                      key=lambda x: x[1], reverse=True))
        
        return feature_importance


def create_sample_data(n_samples=1000):
    """
    Create sample loan application data for testing
    
    Args:
        n_samples (int): Number of samples to generate
        
    Returns:
        tuple: (X, y) features and target
    """
    np.random.seed(42)
    
    data = {
        'ApplicantIncome': np.random.normal(50000, 20000, n_samples),
        'CoapplicantIncome': np.random.normal(5000, 8000, n_samples),
        'LoanAmount': np.random.normal(150, 80, n_samples),
        'Loan_Amount_Term': np.random.choice([180, 240, 360], n_samples),
        'Credit_History': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        'Property_Area': np.random.choice(['Urban', 'Rural', 'Semiurban'], n_samples),
        'Married': np.random.choice(['Yes', 'No'], n_samples),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], n_samples),
        'Dependents': np.random.choice(['0', '1', '2', '3+'], n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Self_Employed': np.random.choice(['Yes', 'No'], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable (simple rule-based logic)
    df['Loan_Status'] = ((df['Credit_History'] == 1) & 
                         (df['ApplicantIncome'] > 30000) & 
                         (df['LoanAmount'] < 300)).astype(int)
    
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status']
    
    return X, y


def main():
    """
    Main function to train and save the model
    """
    print("🚀 Starting Loan Approval Model Training...")
    
    # Create sample data
    X, y = create_sample_data(n_samples=1000)
    print(f"📊 Generated {len(X)} samples with {len(y[y==1])} approvals")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Initialize and train model
    model = LoanApprovalModel()
    print("🤖 Training model...")
    model.fit(X_train, y_train)
    
    # Evaluate model
    print("📈 Evaluating model...")
    metrics = model.evaluate(X_test, y_test)
    
    print(f"✅ Model Performance:")
    print(f"   Accuracy: {metrics['accuracy']:.3f}")
    print(f"   F1 Score: {metrics['f1_score']:.3f}")
    print(f"   Precision: {metrics['precision']:.3f}")
    print(f"   Recall: {metrics['recall']:.3f}")
    
    # Show feature importance
    print("\n🎯 Top 5 Important Features:")
    importance = model.get_feature_importance()
    for i, (feature, score) in enumerate(list(importance.items())[:5]):
        print(f"   {i+1}. {feature}: {score:.3f}")
    
    # Save model
    model.save_model()
    
    print("\n🎉 Model training completed successfully!")
    return model


if __name__ == "__main__":
    model = main()
