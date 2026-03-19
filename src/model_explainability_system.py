"""
Model Explainability System - Phase 7
Implements SHAP, LIME, and comprehensive model interpretation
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

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
import json

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


@dataclass
class ExplanationResult:
    """Explanation result data structure"""
    method: str
    explanation_data: Dict
    interpretation: str
    confidence: float
    created_at: str


class ModelExplainabilitySystem:
    """
    Model explainability system with SHAP and LIME integration
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize model explainability system"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=2000)
        
        # Load model
        self.model = None
        self.feature_names = None
        self.load_model()
        
        # Explanation configuration
        self.explanation_config = {
            'shap_enabled': True,
            'lime_enabled': True,
            'feature_importance_enabled': True,
            'partial_dependence_enabled': True,
            'permutation_importance_enabled': True,
            'local_explanations': True,
            'global_explanations': True,
            'visualization_enabled': True
        }
        
        # Storage for explanations
        self.explanations = {}
        self.global_explanations = {}
        self.local_explanations = {}
        
        self.logger.info("🔍 Model Explainability System initialized")
    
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
    
    def load_model(self, model_path="models/focused_best_model.pkl"):
        """Load model for explanation"""
        try:
            self.model = joblib.load(model_path)
            self.logger.info(f"✅ Loaded model from {model_path}")
            return True
        except Exception as e:
            self.logger.error(f"❌ Error loading model: {e}")
            return False
    
    def prepare_explanation_data(self, use_realistic_data=True):
        """Prepare data for explanation"""
        self.logger.info("🔄 Preparing explanation data...")
        
        if use_realistic_data:
            self.logger.info("📊 Generating explanation dataset...")
            df = self.data_generator.generate_realistic_dataset()
        else:
            data_path = self.config['data']['raw_data_path']
            df = pd.read_csv(data_path)
        
        # Preprocess data
        df_processed = self.preprocessor.preprocess_data(df)
        
        # Remove non-numeric columns
        if 'Loan_ID' in df_processed.columns:
            df_processed = df_processed.drop('Loan_ID', axis=1)
        
        # Feature engineering
        df_featured = self.engineer.engineer_features(df_processed)
        
        # Prepare features and target
        X = df_featured.drop('Loan_Status', axis=1)
        y = df_featured['Loan_Status']
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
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
    
    def calculate_feature_importance(self):
        """Calculate comprehensive feature importance"""
        self.logger.info("📊 Calculating feature importance...")
        
        importance_results = {}
        
        # 1. Model-based importance (if available)
        if hasattr(self.model, 'feature_importances_'):
            model_importance = dict(zip(self.feature_names, self.model.feature_importances_))
            importance_results['model_importance'] = model_importance
        
        # 2. Permutation importance
        if self.explanation_config['permutation_importance_enabled']:
            try:
                from sklearn.inspection import permutation_importance
                
                perm_importance = permutation_importance(
                    self.model, self.X_test, self.y_test, 
                    n_repeats=10, random_state=42, n_jobs=-1
                )
                
                perm_importance_dict = dict(zip(self.feature_names, perm_importance.importances_mean))
                importance_results['permutation_importance'] = perm_importance_dict
                
            except Exception as e:
                self.logger.warning(f"⚠️ Permutation importance failed: {e}")
        
        # 3. Correlation-based importance
        correlation_importance = {}
        for feature in self.feature_names:
            correlation = abs(self.X_test[feature].corr(self.y_test))
            correlation_importance[feature] = correlation
        
        importance_results['correlation_importance'] = correlation_importance
        
        # 4. Combined importance score
        if importance_results:
            combined_importance = {}
            for feature in self.feature_names:
                scores = []
                for method, scores_dict in importance_results.items():
                    if feature in scores_dict:
                        scores.append(scores_dict[feature])
                combined_importance[feature] = np.mean(scores) if scores else 0
            
            # Sort by importance
            sorted_importance = dict(sorted(combined_importance.items(), key=lambda x: x[1], reverse=True))
            importance_results['combined_importance'] = sorted_importance
        
        self.global_explanations['feature_importance'] = importance_results
        
        self.logger.info(f"✅ Feature importance calculated using {len(importance_results)} methods")
        
        return importance_results
    
    def create_shap_explanations(self, sample_size=100):
        """Create SHAP explanations"""
        if not self.explanation_config['shap_enabled']:
            return None
        
        self.logger.info("🔍 Creating SHAP explanations...")
        
        try:
            import shap
            
            # Sample data for SHAP (to speed up computation)
            if len(self.X_train) > sample_size:
                X_sample = self.X_train.sample(n=sample_size, random_state=42)
            else:
                X_sample = self.X_train
            
            # Create SHAP explainer based on model type
            if hasattr(self.model, 'predict_proba'):
                # Tree-based models
                if hasattr(self.model, 'feature_importances_'):
                    explainer = shap.TreeExplainer(self.model)
                else:
                    # Kernel explainer for other models
                    explainer = shap.KernelExplainer(self.model.predict_proba, X_sample)
            else:
                explainer = shap.KernelExplainer(self.model.predict, X_sample)
            
            # Calculate SHAP values
            shap_values = explainer.shap_values(X_sample)
            
            # For binary classification, get positive class SHAP values
            if isinstance(shap_values, list):
                shap_values_positive = shap_values[1]  # Positive class
            else:
                shap_values_positive = shap_values
            
            # Global SHAP explanation
            global_shap = {
                'mean_abs_shap': dict(zip(X_sample.columns, np.mean(np.abs(shap_values_positive), axis=0))),
                'shap_values': shap_values_positive.tolist(),
                'feature_values': X_sample.values.tolist(),
                'feature_names': X_sample.columns.tolist(),
                'base_value': explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value
            }
            
            # Local SHAP explanations for a few samples
            local_shap = {}
            for i in range(min(5, len(X_sample))):
                local_shap[f'sample_{i}'] = {
                    'shap_values': shap_values_positive[i].tolist(),
                    'feature_values': X_sample.iloc[i].values.tolist(),
                    'prediction': self.model.predict_proba(X_sample.iloc[i:i+1])[0, 1],
                    'feature_names': X_sample.columns.tolist()
                }
            
            shap_explanations = {
                'global': global_shap,
                'local': local_shap,
                'explainer_type': type(explainer).__name__
            }
            
            self.global_explanations['shap'] = shap_explanations['global']
            self.local_explanations['shap'] = shap_explanations['local']
            
            self.logger.info("✅ SHAP explanations created successfully")
            
            return shap_explanations
            
        except ImportError:
            self.logger.warning("⚠️ SHAP not installed. Install with: pip install shap")
            return None
        except Exception as e:
            self.logger.error(f"❌ SHAP explanation failed: {e}")
            return None
    
    def create_lime_explanations(self, sample_size=50):
        """Create LIME explanations"""
        if not self.explanation_config['lime_enabled']:
            return None
        
        self.logger.info("🔍 Creating LIME explanations...")
        
        try:
            import lime
            import lime.lime_tabular
            
            # Sample data for LIME
            if len(self.X_train) > sample_size:
                X_train_sample = self.X_train.sample(n=sample_size, random_state=42)
            else:
                X_train_sample = self.X_train
            
            # Create LIME explainer
            explainer = lime.lime_tabular.LimeTabularExplainer(
                X_train_sample.values,
                feature_names=X_train_sample.columns,
                mode='classification',
                discretize_continuous=True,
                random_state=42
            )
            
            # Local explanations for test samples
            local_lime = {}
            
            for i in range(min(5, len(self.X_test))):
                # Get explanation
                explanation = explainer.explain_instance(
                    self.X_test.iloc[i].values,
                    self.model.predict_proba,
                    num_features=10,
                    num_samples=5000
                )
                
                # Extract explanation data
                exp_list = explanation.as_list()
                
                local_lime[f'sample_{i}'] = {
                    'explanation_list': exp_list,
                    'prediction': self.model.predict_proba(self.X_test.iloc[i:i+1])[0, 1],
                    'intercept': explanation.intercept[1],
                    'score': explanation.score,
                    'local_pred': explanation.local_pred[1],
                    'feature_names': self.X_test.columns.tolist()
                }
            
            lime_explanations = {
                'local': local_lime,
                'explainer_type': 'LimeTabularExplainer'
            }
            
            self.local_explanations['lime'] = lime_explanations['local']
            
            self.logger.info("✅ LIME explanations created successfully")
            
            return lime_explanations
            
        except ImportError:
            self.logger.warning("⚠️ LIME not installed. Install with: pip install lime")
            return None
        except Exception as e:
            self.logger.error(f"❌ LIME explanation failed: {e}")
            return None
    
    def create_partial_dependence_plots(self, top_features=10):
        """Create partial dependence analysis"""
        if not self.explanation_config['partial_dependence_enabled']:
            return None
        
        self.logger.info("📈 Creating partial dependence analysis...")
        
        try:
            from sklearn.inspection import PartialDependenceDisplay
            
            # Get top features
            if 'combined_importance' in self.global_explanations.get('feature_importance', {}):
                top_feature_names = list(self.global_explanations['feature_importance']['combined_importance'].keys())[:top_features]
            else:
                top_feature_names = self.feature_names[:top_features]
            
            # Create partial dependence data
            pdp_results = {}
            
            for feature in top_feature_names:
                try:
                    # Calculate partial dependence
                    pdp_display = PartialDependenceDisplay.from_estimator(
                        self.model, self.X_test, [feature], kind='average'
                    )
                    
                    # Extract data
                    pdp_values = pdp_display.pdp_[0].values
                    feature_values = pdp_display.pdp_[0].feature_values
                    
                    pdp_results[feature] = {
                        'feature_values': feature_values.tolist(),
                        'pdp_values': pdp_values.tolist(),
                        'feature_name': feature
                    }
                    
                except Exception as e:
                    self.logger.warning(f"⚠️ PDP failed for {feature}: {e}")
                    continue
            
            self.global_explanations['partial_dependence'] = pdp_results
            
            self.logger.info(f"✅ Partial dependence analysis for {len(pdp_results)} features")
            
            return pdp_results
            
        except Exception as e:
            self.logger.error(f"❌ Partial dependence analysis failed: {e}")
            return None
    
    def explain_single_prediction(self, input_data, methods=['shap', 'lime']):
        """Explain a single prediction"""
        self.logger.info("🔍 Explaining single prediction...")
        
        # Convert input to DataFrame if needed
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data
        
        # Preprocess input
        input_processed = self.preprocessor.preprocess_data(input_df)
        if 'Loan_ID' in input_processed.columns:
            input_processed = input_processed.drop('Loan_ID', axis=1)
        
        input_featured = self.engineer.engineer_features(input_processed)
        X_input = input_featured.drop('Loan_Status', axis=1)
        X_input = X_input.fillna(X_input.median())
        
        # Make prediction
        prediction = self.model.predict(X_input)[0]
        probability = self.model.predict_proba(X_input)[0, 1]
        
        explanations = {}
        
        # SHAP explanation
        if 'shap' in methods and 'shap' in self.global_explanations:
            try:
                import shap
                
                if hasattr(self.model, 'feature_importances_'):
                    explainer = shap.TreeExplainer(self.model)
                else:
                    explainer = shap.KernelExplainer(self.model.predict_proba, self.X_train.sample(50))
                
                shap_values = explainer.shap_values(X_input)
                
                if isinstance(shap_values, list):
                    shap_values_positive = shap_values[1]
                else:
                    shap_values_positive = shap_values
                
                explanations['shap'] = {
                    'shap_values': shap_values_positive[0].tolist(),
                    'feature_values': X_input.iloc[0].values.tolist(),
                    'feature_names': X_input.columns.tolist(),
                    'base_value': explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value
                }
                
            except Exception as e:
                self.logger.warning(f"⚠️ Single SHAP explanation failed: {e}")
        
        # LIME explanation
        if 'lime' in methods:
            try:
                import lime.lime_tabular
                
                explainer = lime.lime_tabular.LimeTabularExplainer(
                    self.X_train.values,
                    feature_names=self.X_train.columns,
                    mode='classification',
                    discretize_continuous=True
                )
                
                explanation = explainer.explain_instance(
                    X_input.iloc[0].values,
                    self.model.predict_proba,
                    num_features=10
                )
                
                explanations['lime'] = {
                    'explanation_list': explanation.as_list(),
                    'score': explanation.score,
                    'intercept': explanation.intercept[1],
                    'feature_names': X_input.columns.tolist()
                }
                
            except Exception as e:
                self.logger.warning(f"⚠️ Single LIME explanation failed: {e}")
        
        # Feature contribution based on global importance
        if 'combined_importance' in self.global_explanations.get('feature_importance', {}):
            feature_importance = self.global_explanations['feature_importance']['combined_importance']
            
            contributions = {}
            for feature in X_input.columns:
                if feature in feature_importance:
                    contributions[feature] = feature_importance[feature] * X_input[feature].iloc[0]
            
            explanations['feature_contribution'] = contributions
        
        result = {
            'prediction': prediction,
            'probability': probability,
            'input_features': X_input.iloc[0].to_dict(),
            'explanations': explanations,
            'timestamp': time.time()
        }
        
        return result
    
    def generate_explanation_summary(self):
        """Generate comprehensive explanation summary"""
        self.logger.info("📊 Generating explanation summary...")
        
        summary = {
            'explainability_summary': {
                'model_type': type(self.model).__name__,
                'feature_count': len(self.feature_names),
                'explanation_methods': list(self.explanations.keys()),
                'global_explanations': list(self.global_explanations.keys()),
                'local_explanations': list(self.local_explanations.keys()),
                'top_features': {},
                'key_insights': [],
                'recommendations': []
            }
        }
        
        # Top features from different methods
        if 'feature_importance' in self.global_explanations:
            fi = self.global_explanations['feature_importance']
            
            if 'combined_importance' in fi:
                top_10 = dict(list(fi['combined_importance'].items())[:10])
                summary['explainability_summary']['top_features']['combined'] = top_10
            
            if 'model_importance' in fi:
                top_10 = dict(list(fi['model_importance'].items())[:10])
                summary['explainability_summary']['top_features']['model'] = top_10
        
        # SHAP insights
        if 'shap' in self.global_explanations:
            shap_mean_abs = self.global_explanations['shap']['mean_abs_shap']
            top_shap = dict(list(shap_mean_abs.items())[:10])
            summary['explainability_summary']['top_features']['shap'] = top_shap
            summary['explainability_summary']['key_insights'].append("SHAP analysis shows feature contributions to predictions")
        
        # Generate insights
        if 'feature_importance' in self.global_explanations:
            fi = self.global_explanations['feature_importance']
            if 'combined_importance' in fi:
                top_feature = max(fi['combined_importance'].items(), key=lambda x: x[1])
                summary['explainability_summary']['key_insights'].append(
                    f"Most important feature: {top_feature[0]} (importance: {top_feature[1]:.4f})"
                )
        
        # Recommendations
        summary['explainability_summary']['recommendations'].extend([
            "Focus on top 10 features for model improvement",
            "Monitor feature importance drift over time",
            "Use local explanations for individual decision audits",
            "Consider feature engineering for low-importance variables"
        ])
        
        return summary
    
    def save_explanations(self, output_dir="explanations/"):
        """Save all explanations"""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Save global explanations
        with open(f"{output_dir}/global_explanations.json", 'w') as f:
            json.dump(self.global_explanations, f, indent=2, default=str)
        
        # Save local explanations
        with open(f"{output_dir}/local_explanations.json", 'w') as f:
            json.dump(self.local_explanations, f, indent=2, default=str)
        
        # Save summary
        summary = self.generate_explanation_summary()
        with open(f"{output_dir}/explanation_summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        self.logger.info(f"💾 Explanations saved to {output_dir}")
        
        return output_dir
    
    def run_explainability_pipeline(self):
        """Run complete explainability pipeline"""
        self.logger.info("🚀 STARTING MODEL EXPLAINABILITY PIPELINE...")
        total_start_time = time.time()
        
        # Prepare data
        self.prepare_explanation_data(use_realistic_data=True)
        
        # Calculate feature importance
        self.calculate_feature_importance()
        
        # Create SHAP explanations
        shap_results = self.create_shap_explanations()
        
        # Create LIME explanations
        lime_results = self.create_lime_explanations()
        
        # Create partial dependence analysis
        pdp_results = self.create_partial_dependence_plots()
        
        # Test single prediction explanation
        sample_input = self.X_test.iloc[0].to_dict()
        single_explanation = self.explain_single_prediction(sample_input)
        
        # Generate summary
        summary = self.generate_explanation_summary()
        
        # Save results
        output_dir = self.save_explanations()
        
        total_time = time.time() - total_start_time
        
        self.logger.info(f"\n🎊 MODEL EXPLAINABILITY PIPELINE COMPLETED!")
        self.logger.info(f"⏱️ Total time: {total_time:.2f} seconds")
        self.logger.info(f"🔍 Explanations created: {len(self.global_explanations)} global, {len(self.local_explanations)} local")
        
        # Display results
        print(f"\n🎊 MODEL EXPLAINABILITY RESULTS:")
        print(f"🔍 Model Type: {summary['explainability_summary']['model_type']}")
        print(f"📊 Feature Count: {summary['explainability_summary']['feature_count']}")
        
        if 'top_features' in summary['explainability_summary'] and 'combined' in summary['explainability_summary']['top_features']:
            print(f"\n🏆 TOP 5 FEATURES:")
            top_features = summary['explainability_summary']['top_features']['combined']
            for i, (feature, importance) in enumerate(list(top_features.items())[:5], 1):
                print(f"   {i}. {feature}: {importance:.4f}")
        
        if summary['explainability_summary']['key_insights']:
            print(f"\n💡 KEY INSIGHTS:")
            for insight in summary['explainability_summary']['key_insights']:
                print(f"   • {insight}")
        
        print(f"\n💾 Explanations saved to: {output_dir}")
        
        return summary, self.global_explanations, self.local_explanations


if __name__ == "__main__":
    # Run model explainability system
    explainability = ModelExplainabilitySystem()
    
    print("🚀 STARTING MODEL EXPLAINABILITY SYSTEM!")
    
    # Run complete pipeline
    summary, global_explanations, local_explanations = explainability.run_explainability_pipeline()
    
    print(f"\n🎊 MODEL EXPLAINABILITY SYSTEM COMPLETED!")
    print(f"🔍 Explanations generated for model interpretability")
    print(f"📊 Global explanations: {len(global_explanations)} methods")
    print(f"🎯 Local explanations: {len(local_explanations)} methods")
    print(f"💾 Results saved to explanations/ directory")
    print(f"🚀 Model is now fully explainable!")
