"""
Advanced Feature Engineering - Phase 7
Implements AutoML feature discovery, automated feature selection, and advanced transformations
"""

import pandas as pd
import numpy as np
import joblib
import yaml
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer, QuantileTransformer
from sklearn.feature_selection import (
    SelectKBest, SelectPercentile, RFE, RFECV, 
    f_classif, chi2, mutual_info_classif,
    VarianceThreshold
)
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class AdvancedFeatureEngineering:
    """
    Advanced feature engineering system with AutoML capabilities
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize advanced feature engineering system"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=8000)
        
        # Feature engineering configuration
        self.feature_config = {
            'auto_discovery': True,
            'polynomial_features': True,
            'interaction_features': True,
            'statistical_features': True,
            'time_series_features': False,
            'text_features': False,
            'max_polynomial_degree': 3,
            'feature_selection_methods': ['univariate', 'rfe', 'ensemble', 'correlation'],
            'target_feature_count': 50
        }
        
        # Storage for engineered features
        self.original_features = None
        self.engineered_features = None
        self.feature_importance = None
        self.feature_transformations = {}
        self.feature_scores = {}
        
        self.logger.info("🔧 Advanced Feature Engineering System initialized")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        try:
            if not os.path.isabs(config_path):
                config_path = os.path.join(os.path.dirname(__file__), '..', config_path)
            
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            print(f"Error loading config: {e}")
            return {}
    
    def _setup_logger(self):
        """Setup logging configuration"""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        logging.basicConfig(level=log_level, format=log_format)
        return logging.getLogger(__name__)
    
    def load_and_prepare_data(self, use_realistic_data=True):
        """Load and prepare data for advanced feature engineering"""
        self.logger.info("🔄 Loading and preparing data...")
        
        if use_realistic_data:
            self.logger.info("📊 Generating training dataset...")
            df = self.data_generator.generate_realistic_dataset()
            df.to_csv('data/advanced_feature_engineering_data.csv', index=False)
        else:
            data_path = self.config['data']['raw_data_path']
            df = pd.read_csv(data_path)
        
        self.logger.info(f"📈 Dataset shape: {df.shape}")
        
        # Preprocess data
        df_processed = self.preprocessor.preprocess_data(df)
        
        # Remove non-numeric columns
        if 'Loan_ID' in df_processed.columns:
            df_processed = df_processed.drop('Loan_ID', axis=1)
        
        # Store original features
        self.original_features = df_processed.drop('Loan_Status', axis=1).columns.tolist()
        
        # Basic feature engineering first
        df_featured = self.engineer.engineer_features(df_processed)
        
        # Prepare features and target
        X = df_featured.drop('Loan_Status', axis=1)
        y = df_featured['Loan_Status']
        
        # Clean data
        X = X.fillna(X.median())
        
        # Remove any remaining NaN rows
        mask = ~X.isna().any(axis=1)
        X = X[mask]
        y = y[mask]
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.logger.info(f"📊 Train: {self.X_train.shape}, Test: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def create_polynomial_features(self, X, degree=2, max_features=100):
        """Create polynomial features"""
        self.logger.info(f"🔢 Creating polynomial features (degree {degree})...")
        
        from sklearn.preprocessing import PolynomialFeatures
        
        # Select numeric features only
        numeric_features = X.select_dtypes(include=[np.number]).columns
        
        if len(numeric_features) > 10:
            # Select top 10 most important numeric features
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            rf.fit(X[numeric_features], self.y_train)
            importances = pd.Series(rf.feature_importances_, index=numeric_features)
            top_features = importances.nlargest(10).index.tolist()
        else:
            top_features = numeric_features.tolist()
        
        # Create polynomial features
        poly = PolynomialFeatures(degree=degree, include_bias=False, interaction_only=False)
        poly_features = poly.fit_transform(X[top_features])
        
        # Create feature names
        poly_feature_names = poly.get_feature_names_out(top_features)
        
        # Create DataFrame
        poly_df = pd.DataFrame(poly_features, columns=poly_feature_names, index=X.index)
        
        # Remove original features to avoid duplication
        poly_df = poly_df.drop(columns=top_features, errors='ignore')
        
        # Limit number of features
        if len(poly_df.columns) > max_features:
            # Select features based on variance
            variance_selector = VarianceThreshold(threshold=0.01)
            poly_df = pd.DataFrame(
                variance_selector.fit_transform(poly_df),
                columns=poly_df.columns[variance_selector.get_support()],
                index=X.index
            )
        
        self.logger.info(f"✅ Created {len(poly_df.columns)} polynomial features")
        
        # Store transformation
        self.feature_transformations['polynomial'] = {
            'features': top_features,
            'degree': degree,
            'output_features': poly_df.columns.tolist()
        }
        
        return poly_df
    
    def create_interaction_features(self, X):
        """Create interaction features between important variables"""
        self.logger.info("🔄 Creating interaction features...")
        
        interaction_features = pd.DataFrame(index=X.index)
        
        # Financial interactions
        if 'ApplicantIncome' in X.columns and 'LoanAmount' in X.columns:
            interaction_features['Income_Loan_Interaction'] = X['ApplicantIncome'] * X['LoanAmount']
            interaction_features['Income_to_Loan_Ratio_2'] = X['ApplicantIncome'] / (X['LoanAmount'] + 1)
        
        if 'TotalIncome' in X.columns and 'Loan_Amount_Term' in X.columns:
            interaction_features['Income_Term_Interaction'] = X['TotalIncome'] * X['Loan_Amount_Term']
        
        # Credit interactions
        if 'Credit_History' in X.columns:
            credit_cols = [col for col in X.columns if 'Credit' in col or 'credit' in col.lower()]
            for col in credit_cols:
                if col != 'Credit_History':
                    interaction_features[f'Credit_History_{col}_Interaction'] = X['Credit_History'] * X[col]
        
        # Demographic interactions
        if 'Married' in X.columns and 'Dependents' in X.columns:
            interaction_features['Married_Dependents_Interaction'] = X['Married'] * X['Dependents']
        
        if 'Education' in X.columns and 'Self_Employed' in X.columns:
            interaction_features['Education_SelfEmployed_Interaction'] = X['Education'] * X['Self_Employed']
        
        # Risk-based interactions
        if 'RiskScore' in X.columns:
            risk_cols = [col for col in X.columns if any(keyword in col.lower() for keyword in ['income', 'loan', 'debt', 'credit'])]
            for col in risk_cols[:5]:  # Limit to top 5
                interaction_features[f'RiskScore_{col}_Interaction'] = X['RiskScore'] * X[col]
        
        # Property-based interactions
        if 'Property_Area' in X.columns:
            area_cols = [col for col in X.columns if any(keyword in col.lower() for keyword in ['income', 'loan', 'amount'])]
            for col in area_cols[:3]:  # Limit to top 3
                interaction_features[f'Property_{col}_Interaction'] = X['Property_Area'] * X[col]
        
        self.logger.info(f"✅ Created {len(interaction_features.columns)} interaction features")
        
        # Store transformation
        self.feature_transformations['interactions'] = {
            'output_features': interaction_features.columns.tolist()
        }
        
        return interaction_features
    
    def create_statistical_features(self, X):
        """Create statistical features"""
        self.logger.info("📊 Creating statistical features...")
        
        stat_features = pd.DataFrame(index=X.index)
        
        # Income statistics
        income_cols = [col for col in X.columns if 'income' in col.lower()]
        if len(income_cols) > 1:
            stat_features['Income_Mean'] = X[income_cols].mean(axis=1)
            stat_features['Income_Std'] = X[income_cols].std(axis=1)
            stat_features['Income_Max'] = X[income_cols].max(axis=1)
            stat_features['Income_Min'] = X[income_cols].min(axis=1)
            stat_features['Income_Range'] = stat_features['Income_Max'] - stat_features['Income_Min']
        
        # Loan statistics
        loan_cols = [col for col in X.columns if 'loan' in col.lower()]
        if len(loan_cols) > 1:
            stat_features['Loan_Mean'] = X[loan_cols].mean(axis=1)
            stat_features['Loan_Std'] = X[loan_cols].std(axis=1)
            stat_features['Loan_Range'] = X[loan_cols].max(axis=1) - X[loan_cols].min(axis=1)
        
        # Risk statistics
        risk_cols = [col for col in X.columns if 'risk' in col.lower() or 'score' in col.lower()]
        if len(risk_cols) > 1:
            stat_features['Risk_Mean'] = X[risk_cols].mean(axis=1)
            stat_features['Risk_Max'] = X[risk_cols].max(axis=1)
        
        # Binary feature combinations
        binary_cols = X.select_dtypes(include=[np.int64, np.float64]).nunique()
        binary_features = binary_cols[binary_cols <= 2].index.tolist()
        
        if len(binary_features) > 2:
            stat_features['Binary_Features_Sum'] = X[binary_features].sum(axis=1)
            stat_features['Binary_Features_Ratio'] = X[binary_features].sum(axis=1) / len(binary_features)
        
        # Ratio features
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 2:
            # Create ratios between top correlated features
            correlation_matrix = X[numeric_cols].corr()
            high_corr_pairs = []
            
            for i in range(len(correlation_matrix.columns)):
                for j in range(i+1, len(correlation_matrix.columns)):
                    if abs(correlation_matrix.iloc[i, j]) > 0.7:
                        high_corr_pairs.append((correlation_matrix.columns[i], correlation_matrix.columns[j]))
            
            for col1, col2 in high_corr_pairs[:5]:  # Limit to top 5
                ratio_name = f'{col1}_to_{col2}_Ratio'
                stat_features[ratio_name] = X[col1] / (X[col2] + 1e-8)
        
        # Normalization features
        for col in numeric_cols:
            if X[col].std() > 0:
                stat_features[f'{col}_ZScore'] = (X[col] - X[col].mean()) / X[col].std()
                stat_features[f'{col}_Percentile'] = X[col].rank(pct=True)
        
        self.logger.info(f"✅ Created {len(stat_features.columns)} statistical features")
        
        # Store transformation
        self.feature_transformations['statistical'] = {
            'output_features': stat_features.columns.tolist()
        }
        
        return stat_features
    
    def create_domain_specific_features(self, X):
        """Create domain-specific financial features"""
        self.logger.info("🏦 Creating domain-specific features...")
        
        domain_features = pd.DataFrame(index=X.index)
        
        # Banking-specific ratios
        if 'ApplicantIncome' in X.columns and 'LoanAmount' in X.columns:
            # Monthly payment estimation (assuming 10% annual interest)
            monthly_rate = 0.10 / 12
            if 'Loan_Amount_Term' in X.columns:
                months = X['Loan_Amount_Term']
            else:
                months = 360  # Default 30 years
            
            loan_amount = X['LoanAmount'] * 1000  # Convert to actual amount
            monthly_payment = loan_amount * (monthly_rate * (1 + monthly_rate)**months) / ((1 + monthly_rate)**months - 1)
            
            domain_features['Estimated_Monthly_Payment'] = monthly_payment
            domain_features['Payment_to_Income_Ratio'] = monthly_payment / (X['ApplicantIncome'] + 1)
        
        # Credit utilization features
        if 'TotalIncome' in X.columns:
            # Assume average credit limit based on income
            domain_features['Estimated_Credit_Limit'] = X['TotalIncome'] * 0.3
            domain_features['Credit_Utilization_Estimate'] = X['LoanAmount'] * 1000 / (domain_features['Estimated_Credit_Limit'] + 1)
        
        # Risk-based features
        if 'RiskScore' in X.columns:
            # Risk categories
            domain_features['Risk_Category_Low'] = (X['RiskScore'] >= 750).astype(int)
            domain_features['Risk_Category_Medium'] = ((X['RiskScore'] >= 600) & (X['RiskScore'] < 750)).astype(int)
            domain_features['Risk_Category_High'] = (X['RiskScore'] < 600).astype(int)
        
        # Employment stability features
        if 'Self_Employed' in X.columns and 'TotalIncome' in X.columns:
            domain_features['Self_Employed_Income_Stability'] = X['Self_Employed'] * np.log(X['TotalIncome'] + 1)
        
        # Property-related features
        if 'Property_Area' in X.columns and 'LoanAmount' in X.columns:
            # Loan-to-value ratio assumptions
            property_values = {'Urban': 500000, 'Semiurban': 300000, 'Rural': 200000}
            domain_features['Estimated_Property_Value'] = X['Property_Area'].map(property_values)
            domain_features['Loan_to_Value_Ratio'] = (X['LoanAmount'] * 1000) / domain_features['Estimated_Property_Value']
        
        # Debt burden features
        debt_cols = [col for col in X.columns if 'debt' in col.lower() or 'dti' in col.lower() or 'ratio' in col.lower()]
        if debt_cols:
            domain_features['Total_Debt_Burden'] = X[debt_cols].sum(axis=1)
            domain_features['High_Debt_Burden'] = (domain_features['Total_Debt_Burden'] > 0.5).astype(int)
        
        # Time-based features
        if 'Loan_Amount_Term' in X.columns:
            domain_features['Long_Term_Loan'] = (X['Loan_Amount_Term'] > 300).astype(int)
            domain_features['Short_Term_Loan'] = (X['Loan_Amount_Term'] < 180).astype(int)
            domain_features['Loan_Years'] = X['Loan_Amount_Term'] / 12
        
        self.logger.info(f"✅ Created {len(domain_features.columns)} domain-specific features")
        
        # Store transformation
        self.feature_transformations['domain_specific'] = {
            'output_features': domain_features.columns.tolist()
        }
        
        return domain_features
    
    def apply_feature_transformations(self, X):
        """Apply various feature transformations"""
        self.logger.info("🔄 Applying feature transformations...")
        
        transformed_features = pd.DataFrame(index=X.index)
        
        # Power transformations for skewed features
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if X[col].skew() > 2:  # Highly skewed
                # Log transformation
                if (X[col] > 0).all():
                    transformed_features[f'{col}_Log'] = np.log(X[col])
                
                # Square root transformation
                if (X[col] >= 0).all():
                    transformed_features[f'{col}_Sqrt'] = np.sqrt(X[col])
                
                # Box-Cox like transformation
                transformed_features[f'{col}_YeoJohnson'] = np.sign(X[col]) * np.power(np.abs(X[col]) + 1, 0.5) - 1
        
        # Binning features
        for col in numeric_cols[:10]:  # Limit to first 10 numeric features
            if X[col].nunique() > 10:  # Only bin continuous features
                # Equal-width binning
                transformed_features[f'{col}_Binned_EqualWidth'] = pd.cut(X[col], bins=5, labels=False)
                
                # Equal-frequency binning
                transformed_features[f'{col}_Binned_EqualFreq'] = pd.qcut(X[col], q=5, labels=False, duplicates='drop')
                
                # Custom binning based on percentiles
                percentiles = [0, 25, 50, 75, 100]
                bin_edges = [X[col].quantile(p/100) for p in percentiles]
                transformed_features[f'{col}_Binned_Custom'] = pd.cut(X[col], bins=bin_edges, labels=False, include_lowest=True)
        
        # Scaling transformations
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(X[numeric_cols])
        scaled_df = pd.DataFrame(scaled_data, columns=[f'{col}_Scaled' for col in numeric_cols], index=X.index)
        
        # Robust scaling (less sensitive to outliers)
        robust_scaler = RobustScaler()
        robust_data = robust_scaler.fit_transform(X[numeric_cols])
        robust_df = pd.DataFrame(robust_data, columns=[f'{col}_Robust' for col in numeric_cols], index=X.index)
        
        # Combine all transformations
        all_transformed = pd.concat([transformed_features, scaled_df, robust_df], axis=1)
        
        self.logger.info(f"✅ Created {len(all_transformed.columns)} transformed features")
        
        # Store transformations
        self.feature_transformations['scaling'] = {
            'standard_scaler': scaler,
            'robust_scaler': robust_scaler,
            'output_features': all_transformed.columns.tolist()
        }
        
        return all_transformed
    
    def perform_feature_selection(self, X, y, methods=['univariate', 'rfe', 'ensemble', 'correlation']):
        """Perform comprehensive feature selection"""
        self.logger.info("🎯 Performing comprehensive feature selection...")
        
        selected_features = set()
        feature_scores = {}
        
        # Method 1: Univariate selection
        if 'univariate' in methods:
            self.logger.info("   📊 Univariate feature selection...")
            selector = SelectKBest(score_func=f_classif, k=min(50, X.shape[1]))
            selector.fit(X, y)
            
            univariate_scores = pd.Series(selector.scores_, index=X.columns)
            top_features = univariate_scores.nlargest(30).index.tolist()
            selected_features.update(top_features)
            feature_scores['univariate'] = univariate_scores.to_dict()
        
        # Method 2: Recursive Feature Elimination
        if 'rfe' in methods:
            self.logger.info("   🔄 Recursive Feature Elimination...")
            estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            rfe = RFE(estimator=estimator, n_features_to_select=min(30, X.shape[1]))
            rfe.fit(X, y)
            
            rfe_selected = X.columns[rfe.support_].tolist()
            selected_features.update(rfe_selected)
            feature_scores['rfe'] = dict(zip(X.columns, rfe.ranking_))
        
        # Method 3: Ensemble-based selection
        if 'ensemble' in methods:
            self.logger.info("   🌳 Ensemble feature selection...")
            rf = RandomForestClassifier(n_estimators=200, random_state=42)
            rf.fit(X, y)
            
            ensemble_scores = pd.Series(rf.feature_importances_, index=X.columns)
            top_features = ensemble_scores.nlargest(30).index.tolist()
            selected_features.update(top_features)
            feature_scores['ensemble'] = ensemble_scores.to_dict()
        
        # Method 4: Correlation-based selection
        if 'correlation' in methods:
            self.logger.info("   🔗 Correlation-based selection...")
            # Remove highly correlated features
            correlation_matrix = X.corr().abs()
            upper_triangle = correlation_matrix.where(
                np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
            )
            
            # Find features to remove
            to_remove = [column for column in upper_triangle.columns if any(upper_triangle[column] > 0.95)]
            correlation_selected = [col for col in X.columns if col not in to_remove]
            selected_features.update(correlation_selected)
            
            # Store correlation scores
            correlation_scores = X.corrwith(pd.Series(y)).abs()
            feature_scores['correlation'] = correlation_scores.to_dict()
        
        # Combine all selected features
        final_selected = list(selected_features)
        
        # Limit to target feature count
        if len(final_selected) > self.feature_config['target_feature_count']:
            # Use ensemble scores to select top features
            if 'ensemble' in feature_scores:
                ensemble_scores = pd.Series(feature_scores['ensemble'])
                final_selected = ensemble_scores.nlargest(self.feature_config['target_feature_count']).index.tolist()
            else:
                final_selected = final_selected[:self.feature_config['target_feature_count']]
        
        self.feature_scores = feature_scores
        self.logger.info(f"✅ Selected {len(final_selected)} features from {X.shape[1]} candidates")
        
        return final_selected
    
    def engineer_advanced_features(self, X):
        """Perform complete advanced feature engineering"""
        self.logger.info("🚀 STARTING ADVANCED FEATURE ENGINEERING...")
        
        all_features = [X.copy()]
        
        # 1. Polynomial features
        if self.feature_config['polynomial_features']:
            poly_features = self.create_polynomial_features(X, degree=self.feature_config['max_polynomial_degree'])
            all_features.append(poly_features)
        
        # 2. Interaction features
        if self.feature_config['interaction_features']:
            interaction_features = self.create_interaction_features(X)
            all_features.append(interaction_features)
        
        # 3. Statistical features
        if self.feature_config['statistical_features']:
            stat_features = self.create_statistical_features(X)
            all_features.append(stat_features)
        
        # 4. Domain-specific features
        domain_features = self.create_domain_specific_features(X)
        all_features.append(domain_features)
        
        # 5. Feature transformations
        transformed_features = self.apply_feature_transformations(X)
        all_features.append(transformed_features)
        
        # Combine all features
        combined_features = pd.concat(all_features, axis=1)
        
        # Remove duplicate columns
        combined_features = combined_features.loc[:, ~combined_features.columns.duplicated()]
        
        # Clean infinite values
        combined_features = combined_features.replace([np.inf, -np.inf], np.nan)
        combined_features = combined_features.fillna(combined_features.median())
        
        self.logger.info(f"📊 Combined features shape: {combined_features.shape}")
        
        return combined_features
    
    def evaluate_feature_importance(self, X, y):
        """Evaluate feature importance using multiple methods"""
        self.logger.info("📊 Evaluating feature importance...")
        
        importance_scores = {}
        
        # Random Forest importance
        rf = RandomForestClassifier(n_estimators=200, random_state=42)
        rf.fit(X, y)
        importance_scores['random_forest'] = dict(zip(X.columns, rf.feature_importances_))
        
        # Extra Trees importance
        et = ExtraTreesClassifier(n_estimators=200, random_state=42)
        et.fit(X, y)
        importance_scores['extra_trees'] = dict(zip(X.columns, et.feature_importances_))
        
        # Logistic Regression coefficients (absolute)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X, y)
        if hasattr(lr, 'coef_'):
            importance_scores['logistic_regression'] = dict(zip(X.columns, np.abs(lr.coef_[0])))
        
        # Mutual information
        mi_scores = mutual_info_classif(X, y)
        importance_scores['mutual_information'] = dict(zip(X.columns, mi_scores))
        
        # Combine importance scores
        combined_importance = {}
        for feature in X.columns:
            scores = []
            for method, scores_dict in importance_scores.items():
                if feature in scores_dict:
                    scores.append(scores_dict[feature])
            combined_importance[feature] = np.mean(scores) if scores else 0
        
        # Sort by importance
        sorted_importance = dict(sorted(combined_importance.items(), key=lambda x: x[1], reverse=True))
        
        self.feature_importance = sorted_importance
        
        self.logger.info(f"✅ Feature importance evaluated for {len(sorted_importance)} features")
        
        return sorted_importance
    
    def run_advanced_feature_engineering_pipeline(self):
        """Run complete advanced feature engineering pipeline"""
        self.logger.info("🚀 STARTING ADVANCED FEATURE ENGINEERING PIPELINE...")
        total_start_time = time.time()
        
        # Load and prepare data
        self.load_and_prepare_data(use_realistic_data=True)
        
        # Original feature count
        original_count = self.X_train.shape[1]
        self.logger.info(f"📊 Original feature count: {original_count}")
        
        # Advanced feature engineering
        X_train_engineered = self.engineer_advanced_features(self.X_train)
        X_test_engineered = self.engineer_advanced_features(self.X_test)
        
        engineered_count = X_train_engineered.shape[1]
        self.logger.info(f"📊 Engineered feature count: {engineered_count}")
        
        # Feature selection
        selected_features = self.perform_feature_selection(X_train_engineered, self.y_train)
        
        X_train_selected = X_train_engineered[selected_features]
        X_test_selected = X_test_engineered[selected_features]
        
        final_count = len(selected_features)
        self.logger.info(f"📊 Final feature count: {final_count}")
        
        # Feature importance evaluation
        importance_scores = self.evaluate_feature_importance(X_train_selected, self.y_train)
        
        # Test model performance with new features
        rf = RandomForestClassifier(n_estimators=200, random_state=42)
        rf.fit(X_train_selected, self.y_train)
        
        y_pred = rf.predict(X_test_selected)
        y_proba = rf.predict_proba(X_test_selected)[:, 1]
        
        performance_metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred),
            'recall': recall_score(self.y_test, y_pred),
            'f1_score': f1_score(self.y_test, y_pred),
            'roc_auc': roc_auc_score(self.y_test, y_proba)
        }
        
        total_time = time.time() - total_start_time
        
        # Create summary
        summary = {
            'feature_engineering_results': {
                'original_features': original_count,
                'engineered_features': engineered_count,
                'selected_features': final_count,
                'feature_expansion_ratio': engineered_count / original_count,
                'feature_reduction_ratio': final_count / engineered_count,
                'processing_time_seconds': total_time,
                'performance_metrics': performance_metrics,
                'top_features': dict(list(importance_scores.items())[:10]),
                'feature_transformations': self.feature_transformations,
                'feature_selection_methods': self.feature_config['feature_selection_methods']
            }
        }
        
        self.logger.info(f"\n🎊 ADVANCED FEATURE ENGINEERING COMPLETED!")
        self.logger.info(f"📊 Original: {original_count} → Engineered: {engineered_count} → Selected: {final_count}")
        self.logger.info(f"🎯 Performance: F1={performance_metrics['f1_score']:.4f}, ROC AUC={performance_metrics['roc_auc']:.4f}")
        self.logger.info(f"⏱️ Processing time: {total_time:.2f} seconds")
        
        # Save engineered features and results
        self.save_feature_engineering_results(summary, X_train_selected, X_test_selected)
        
        return summary, X_train_selected, X_test_selected
    
    def save_feature_engineering_results(self, summary, X_train, X_test):
        """Save feature engineering results"""
        # Create directories
        os.makedirs('models/feature_engineering', exist_ok=True)
        os.makedirs('data/feature_engineered', exist_ok=True)
        
        # Save summary
        with open('models/feature_engineering/feature_engineering_summary.json', 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        # Save feature importance
        if self.feature_importance:
            importance_df = pd.DataFrame.from_dict(self.feature_importance, orient='index', columns=['importance'])
            importance_df.to_csv('models/feature_engineering/feature_importance.csv')
        
        # Save engineered datasets
        X_train.to_csv('data/feature_engineered/X_train_engineered.csv', index=False)
        X_test.to_csv('data/feature_engineered/X_test_engineered.csv', index=False)
        
        # Save feature transformations
        joblib.dump(self.feature_transformations, 'models/feature_engineering/feature_transformations.pkl')
        
        self.logger.info("💾 Feature engineering results saved")
    
    def generate_feature_report(self):
        """Generate comprehensive feature engineering report"""
        if not self.feature_importance:
            self.logger.warning("⚠️ No feature importance data available")
            return None
        
        report = {
            'feature_engineering_report': {
                'generated_at': datetime.now().isoformat(),
                'top_20_features': dict(list(self.feature_importance.items())[:20]),
                'feature_categories': {
                    'polynomial_features': len(self.feature_transformations.get('polynomial', {}).get('output_features', [])),
                    'interaction_features': len(self.feature_transformations.get('interactions', {}).get('output_features', [])),
                    'statistical_features': len(self.feature_transformations.get('statistical', {}).get('output_features', [])),
                    'domain_features': len(self.feature_transformations.get('domain_specific', {}).get('output_features', [])),
                    'transformed_features': len(self.feature_transformations.get('scaling', {}).get('output_features', []))
                },
                'feature_selection_summary': {
                    'methods_used': self.feature_config['feature_selection_methods'],
                    'total_methods': len(self.feature_config['feature_selection_methods'])
                }
            }
        }
        
        # Save report
        with open('reports/feature_engineering_report.json', 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info("📊 Feature engineering report generated")
        
        return report


if __name__ == "__main__":
    # Run advanced feature engineering
    feature_engineer = AdvancedFeatureEngineering()
    
    print("🚀 STARTING ADVANCED FEATURE ENGINEERING!")
    
    # Run complete pipeline
    summary, X_train, X_test = feature_engineer.run_advanced_feature_engineering_pipeline()
    
    # Generate report
    report = feature_engineer.generate_feature_report()
    
    print(f"\n🎊 ADVANCED FEATURE ENGINEERING COMPLETED!")
    
    results = summary['feature_engineering_results']
    print(f"📊 Feature Expansion: {results['original_features']} → {results['engineered_features']} → {results['selected_features']}")
    print(f"🎯 Performance: F1={results['performance_metrics']['f1_score']:.4f}")
    print(f"📈 ROC AUC: {results['performance_metrics']['roc_auc']:.4f}")
    print(f"⏱️ Processing Time: {results['processing_time_seconds']:.2f}s")
    
    print(f"\n🏆 TOP 10 FEATURES:")
    for i, (feature, importance) in enumerate(list(results['top_features'].items())[:10], 1):
        print(f"   {i}. {feature}: {importance:.4f}")
    
    print(f"\n💾 Results saved to models/feature_engineering/ and data/feature_engineered/")
    print(f"🚀 Ready for model training with advanced features!")
