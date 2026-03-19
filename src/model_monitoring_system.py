"""
Model Monitoring & Drift Detection System - Phase 6
Implements comprehensive model monitoring, drift detection, and performance tracking
"""

import pandas as pd
import numpy as np
import joblib
import yaml
import logging
import os
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class ModelMonitoringSystem:
    """
    Comprehensive model monitoring and drift detection system
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the monitoring system"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=5000)
        
        # Monitoring data storage
        self.monitoring_data = {
            'performance_history': [],
            'drift_alerts': [],
            'data_quality_metrics': [],
            'model_health': {}
        }
        
        # Baseline data
        self.baseline_data = None
        self.baseline_predictions = None
        self.baseline_metrics = None
        
        # Current model
        self.current_model = None
        self.model_metadata = None
        
        # Monitoring thresholds
        self.thresholds = {
            'performance_drop': 0.05,  # 5% drop in F1 score
            'data_drift_threshold': 0.1,  # 10% drift in feature distributions
            'prediction_drift_threshold': 0.15,  # 15% drift in predictions
            'missing_data_threshold': 0.05,  # 5% missing data threshold
            'outlier_threshold': 0.1  # 10% outlier threshold
        }
        
        self.logger.info("🔍 Model Monitoring System initialized")
    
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
        log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message}s')
        
        logging.basicConfig(level=log_level, format=log_format)
        return logging.getLogger(__name__)
    
    def load_current_model(self, model_path="models/focused_best_model.pkl"):
        """Load the current model for monitoring"""
        try:
            self.current_model = joblib.load(model_path)
            
            # Load metadata if available
            metadata_path = model_path.replace('.pkl', '_metadata.pkl')
            if os.path.exists(metadata_path):
                self.model_metadata = joblib.load(metadata_path)
            
            self.logger.info(f"✅ Loaded model from {model_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Error loading model: {e}")
            return False
    
    def establish_baseline(self, data_samples=5000):
        """Establish baseline metrics for comparison"""
        self.logger.info("📊 Establishing baseline metrics...")
        
        # Generate baseline data
        baseline_df = self.data_generator.generate_realistic_dataset()
        
        # Preprocess and engineer features
        baseline_processed = self.preprocessor.preprocess_data(baseline_df)
        if 'Loan_ID' in baseline_processed.columns:
            baseline_processed = baseline_processed.drop('Loan_ID', axis=1)
        
        baseline_featured = self.engineer.engineer_features(baseline_processed)
        
        # Store baseline data
        self.baseline_data = baseline_featured
        
        # Make baseline predictions
        X_baseline = baseline_featured.drop('Loan_Status', axis=1)
        y_baseline = baseline_featured['Loan_Status']
        
        # Clean data
        X_baseline = X_baseline.fillna(X_baseline.median())
        mask = ~X_baseline.isna().any(axis=1)
        X_baseline = X_baseline[mask]
        y_baseline = y_baseline[mask]
        
        # Get predictions
        baseline_predictions = self.current_model.predict(X_baseline)
        baseline_probabilities = self.current_model.predict_proba(X_baseline)[:, 1]
        
        # Calculate baseline metrics
        self.baseline_metrics = {
            'accuracy': accuracy_score(y_baseline, baseline_predictions),
            'precision': precision_score(y_baseline, baseline_predictions),
            'recall': recall_score(y_baseline, baseline_predictions),
            'f1_score': f1_score(y_baseline, baseline_predictions),
            'roc_auc': roc_auc_score(y_baseline, baseline_probabilities),
            'approval_rate': np.mean(baseline_predictions),
            'avg_confidence': np.mean(np.max(self.current_model.predict_proba(X_baseline), axis=1))
        }
        
        # Store baseline predictions
        self.baseline_predictions = {
            'predictions': baseline_predictions,
            'probabilities': baseline_probabilities,
            'features': X_baseline,
            'targets': y_baseline
        }
        
        # Calculate baseline feature statistics
        self.baseline_feature_stats = {
            'means': X_baseline.mean(),
            'stds': X_baseline.std(),
            'min_values': X_baseline.min(),
            'max_values': X_baseline.max(),
            'missing_rates': X_baseline.isnull().sum() / len(X_baseline)
        }
        
        self.logger.info("✅ Baseline established successfully")
        self.logger.info(f"📊 Baseline F1: {self.baseline_metrics['f1_score']:.4f}")
        self.logger.info(f"📊 Baseline ROC AUC: {self.baseline_metrics['roc_auc']:.4f}")
        
        return True
    
    def detect_data_drift(self, current_data: pd.DataFrame) -> Dict:
        """Detect data drift using statistical tests"""
        drift_results = {}
        
        if self.baseline_data is None:
            self.logger.warning("⚠️ No baseline data available for drift detection")
            return drift_results
        
        # Get common features
        baseline_features = self.baseline_data.drop('Loan_Status', axis=1)
        current_features = current_data.drop('Loan_Status', axis=1) if 'Loan_Status' in current_data.columns else current_data
        
        common_features = list(set(baseline_features.columns) & set(current_features.columns))
        
        if not common_features:
            self.logger.warning("⚠️ No common features for drift detection")
            return drift_results
        
        drift_detected = False
        
        for feature in common_features:
            baseline_values = baseline_features[feature].dropna()
            current_values = current_features[feature].dropna()
            
            if len(baseline_values) == 0 or len(current_values) == 0:
                continue
            
            # Kolmogorov-Smirnov test for numerical features
            if baseline_values.dtype in ['int64', 'float64']:
                try:
                    ks_statistic, p_value = stats.ks_2samp(baseline_values, current_values)
                    
                    drift_results[feature] = {
                        'ks_statistic': ks_statistic,
                        'p_value': p_value,
                        'drift_detected': p_value < 0.05,
                        'baseline_mean': baseline_values.mean(),
                        'current_mean': current_values.mean(),
                        'baseline_std': baseline_values.std(),
                        'current_std': current_values.std()
                    }
                    
                    if drift_results[feature]['drift_detected']:
                        drift_detected = True
                        self.logger.warning(f"🚨 Data drift detected in {feature}: KS={ks_statistic:.4f}, p={p_value:.4f}")
                        
                except Exception as e:
                    self.logger.warning(f"⚠️ Error testing drift for {feature}: {e}")
        
        # Overall drift assessment
        drift_results['overall_drift'] = drift_detected
        drift_results['drift_summary'] = f"Drift detected in {sum(1 for r in drift_results.values() if isinstance(r, dict) and r.get('drift_detected', False))} features"
        
        return drift_results
    
    def detect_prediction_drift(self, current_data: pd.DataFrame) -> Dict:
        """Detect prediction drift"""
        if self.baseline_predictions is None:
            self.logger.warning("⚠️ No baseline predictions available")
            return {}
        
        # Prepare current data
        if 'Loan_Status' in current_data.columns:
            X_current = current_data.drop('Loan_Status', axis=1)
        else:
            X_current = current_data.copy()
        
        # Clean data
        X_current = X_current.fillna(self.baseline_feature_stats['means'])
        
        # Get current predictions
        try:
            current_predictions = self.current_model.predict(X_current)
            current_probabilities = self.current_model.predict_proba(X_current)[:, 1]
            
            # Compare with baseline
            baseline_approval_rate = self.baseline_metrics['approval_rate']
            current_approval_rate = np.mean(current_predictions)
            
            baseline_confidence = self.baseline_metrics['avg_confidence']
            current_confidence = np.mean(np.max(self.current_model.predict_proba(X_current), axis=1))
            
            # Calculate drift
            approval_drift = abs(current_approval_rate - baseline_approval_rate)
            confidence_drift = abs(current_confidence - baseline_confidence)
            
            prediction_drift = {
                'approval_rate_drift': approval_drift,
                'confidence_drift': confidence_drift,
                'baseline_approval_rate': baseline_approval_rate,
                'current_approval_rate': current_approval_rate,
                'baseline_confidence': baseline_confidence,
                'current_confidence': current_confidence,
                'drift_detected': (approval_drift > self.thresholds['prediction_drift_threshold'] or 
                                 confidence_drift > self.thresholds['prediction_drift_threshold'])
            }
            
            if prediction_drift['drift_detected']:
                self.logger.warning(f"🚨 Prediction drift detected: Approval rate drift={approval_drift:.4f}")
            
            return prediction_drift
            
        except Exception as e:
            self.logger.error(f"❌ Error detecting prediction drift: {e}")
            return {}
    
    def monitor_performance(self, current_data: pd.DataFrame) -> Dict:
        """Monitor model performance"""
        if 'Loan_Status' not in current_data.columns:
            self.logger.warning("⚠️ No target variable available for performance monitoring")
            return {}
        
        # Prepare data
        X_current = current_data.drop('Loan_Status', axis=1)
        y_current = current_data['Loan_Status']
        
        # Clean data
        X_current = X_current.fillna(self.baseline_feature_stats['means'])
        mask = ~X_current.isna().any(axis=1)
        X_current = X_current[mask]
        y_current = y_current[mask]
        
        try:
            # Get predictions
            current_predictions = self.current_model.predict(X_current)
            current_probabilities = self.current_model.predict_proba(X_current)[:, 1]
            
            # Calculate current metrics
            current_metrics = {
                'accuracy': accuracy_score(y_current, current_predictions),
                'precision': precision_score(y_current, current_predictions),
                'recall': recall_score(y_current, current_predictions),
                'f1_score': f1_score(y_current, current_predictions),
                'roc_auc': roc_auc_score(y_current, current_probabilities)
            }
            
            # Calculate performance drop
            performance_drop = {}
            for metric in current_metrics:
                baseline_value = self.baseline_metrics.get(metric, 0)
                drop = baseline_value - current_metrics[metric]
                performance_drop[metric] = {
                    'baseline': baseline_value,
                    'current': current_metrics[metric],
                    'drop': drop,
                    'drop_percentage': (drop / baseline_value) if baseline_value > 0 else 0,
                    'significant_drop': drop > self.thresholds['performance_drop']
                }
            
            # Check for significant drops
            significant_drops = [metric for metric, data in performance_drop.items() if data['significant_drop']]
            
            performance_monitoring = {
                'current_metrics': current_metrics,
                'performance_drop': performance_drop,
                'significant_drops': significant_drops,
                'performance_degradation': len(significant_drops) > 0
            }
            
            if performance_monitoring['performance_degradation']:
                self.logger.warning(f"🚨 Significant performance drop detected in: {significant_drops}")
            
            return performance_monitoring
            
        except Exception as e:
            self.logger.error(f"❌ Error monitoring performance: {e}")
            return {}
    
    def check_data_quality(self, data: pd.DataFrame) -> Dict:
        """Check data quality metrics"""
        quality_metrics = {}
        
        # Missing data analysis
        missing_rates = data.isnull().sum() / len(data)
        quality_metrics['missing_data'] = {
            'overall_missing_rate': missing_rates.mean(),
            'max_missing_rate': missing_rates.max(),
            'features_with_missing': missing_rates[missing_rates > 0].to_dict(),
            'high_missing_features': missing_rates[missing_rates > self.thresholds['missing_data_threshold']].to_dict()
        }
        
        # Outlier detection (using IQR method)
        numeric_features = data.select_dtypes(include=[np.number]).columns
        outlier_counts = {}
        
        for feature in numeric_features:
            if data[feature].dtype in ['int64', 'float64']:
                Q1 = data[feature].quantile(0.25)
                Q3 = data[feature].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = data[(data[feature] < lower_bound) | (data[feature] > upper_bound)]
                outlier_counts[feature] = len(outliers) / len(data)
        
        quality_metrics['outliers'] = {
            'outlier_rates': outlier_counts,
            'high_outlier_features': {k: v for k, v in outlier_counts.items() if v > self.thresholds['outlier_threshold']},
            'max_outlier_rate': max(outlier_counts.values()) if outlier_counts else 0
        }
        
        # Data consistency checks
        quality_metrics['consistency'] = {
            'duplicate_rows': data.duplicated().sum(),
            'duplicate_rate': data.duplicated().sum() / len(data),
            'total_samples': len(data),
            'feature_count': len(data.columns)
        }
        
        # Overall quality score
        quality_issues = 0
        if quality_metrics['missing_data']['max_missing_rate'] > self.thresholds['missing_data_threshold']:
            quality_issues += 1
        if quality_metrics['outliers']['max_outlier_rate'] > self.thresholds['outlier_threshold']:
            quality_issues += 1
        if quality_metrics['consistency']['duplicate_rate'] > 0.01:
            quality_issues += 1
        
        quality_metrics['overall_quality_score'] = max(0, 10 - quality_issues * 2)
        quality_metrics['quality_issues'] = quality_issues
        
        return quality_metrics
    
    def generate_monitoring_report(self, current_data: pd.DataFrame) -> Dict:
        """Generate comprehensive monitoring report"""
        self.logger.info("📊 Generating monitoring report...")
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'model_info': {
                'model_type': type(self.current_model).__name__ if self.current_model else 'Unknown',
                'model_metadata': self.model_metadata
            }
        }
        
        # Data quality check
        report['data_quality'] = self.check_data_quality(current_data)
        
        # Data drift detection
        report['data_drift'] = self.detect_data_drift(current_data)
        
        # Prediction drift detection
        report['prediction_drift'] = self.detect_prediction_drift(current_data)
        
        # Performance monitoring
        report['performance_monitoring'] = self.monitor_performance(current_data)
        
        # Overall health assessment
        health_score = 10
        alerts = []
        
        # Check data quality
        if report['data_quality']['quality_issues'] > 0:
            health_score -= report['data_quality']['quality_issues']
            alerts.append(f"Data quality issues detected: {report['data_quality']['quality_issues']}")
        
        # Check data drift
        if report['data_drift'].get('overall_drift', False):
            health_score -= 2
            alerts.append("Data drift detected")
        
        # Check prediction drift
        if report['prediction_drift'].get('drift_detected', False):
            health_score -= 2
            alerts.append("Prediction drift detected")
        
        # Check performance degradation
        if report['performance_monitoring'].get('performance_degradation', False):
            health_score -= 3
            alerts.append("Performance degradation detected")
        
        report['model_health'] = {
            'health_score': max(0, health_score),
            'health_status': 'Excellent' if health_score >= 8 else 'Good' if health_score >= 6 else 'Fair' if health_score >= 4 else 'Poor',
            'alerts': alerts,
            'recommendations': self._generate_recommendations(report)
        }
        
        # Store monitoring data
        self.monitoring_data['performance_history'].append({
            'timestamp': report['timestamp'],
            'health_score': report['model_health']['health_score'],
            'f1_score': report['performance_monitoring'].get('current_metrics', {}).get('f1_score', 0),
            'data_drift': report['data_drift'].get('overall_drift', False),
            'prediction_drift': report['prediction_drift'].get('drift_detected', False)
        })
        
        self.logger.info(f"📊 Monitoring report generated - Health Score: {report['model_health']['health_score']}/10")
        
        return report
    
    def _generate_recommendations(self, report: Dict) -> List[str]:
        """Generate recommendations based on monitoring results"""
        recommendations = []
        
        # Data quality recommendations
        if report['data_quality']['quality_issues'] > 0:
            recommendations.append("Review data quality - consider data cleaning and validation")
        
        # Data drift recommendations
        if report['data_drift'].get('overall_drift', False):
            recommendations.append("Data drift detected - consider retraining with recent data")
        
        # Prediction drift recommendations
        if report['prediction_drift'].get('drift_detected', False):
            recommendations.append("Prediction patterns changing - investigate model calibration")
        
        # Performance recommendations
        if report['performance_monitoring'].get('performance_degradation', False):
            recommendations.append("Performance degradation detected - schedule model retraining")
        
        if not recommendations:
            recommendations.append("Model performing well - continue monitoring")
        
        return recommendations
    
    def save_monitoring_report(self, report: Dict, save_dir="monitoring/"):
        """Save monitoring report"""
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Save detailed report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = f"{save_dir}/monitoring_report_{timestamp}.json"
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Save monitoring history
        history_path = f"{save_dir}/monitoring_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.monitoring_data, f, indent=2, default=str)
        
        self.logger.info(f"💾 Monitoring report saved to {report_path}")
        
        return report_path
    
    def run_monitoring_cycle(self, data_samples=2000):
        """Run a complete monitoring cycle"""
        self.logger.info("🔍 Starting monitoring cycle...")
        
        # Load model if not already loaded
        if self.current_model is None:
            if not self.load_current_model():
                return None
        
        # Establish baseline if not done
        if self.baseline_data is None:
            if not self.establish_baseline():
                return None
        
        # Generate current data for monitoring
        current_data = self.data_generator.generate_realistic_dataset()
        
        # Generate monitoring report
        report = self.generate_monitoring_report(current_data)
        
        # Save report
        report_path = self.save_monitoring_report(report)
        
        # Print summary
        print(f"\n🎊 MONITORING CYCLE COMPLETED!")
        print(f"📊 Health Score: {report['model_health']['health_score']}/10 ({report['model_health']['health_status']})")
        print(f"📊 Data Quality Score: {report['data_quality']['overall_quality_score']}/10")
        print(f"🚨 Alerts: {len(report['model_health']['alerts'])}")
        
        if report['model_health']['alerts']:
            print("\n⚠️ ALERTS:")
            for alert in report['model_health']['alerts']:
                print(f"   • {alert}")
        
        print(f"\n💡 RECOMMENDATIONS:")
        for rec in report['model_health']['recommendations']:
            print(f"   • {rec}")
        
        print(f"\n💾 Report saved to: {report_path}")
        
        return report


if __name__ == "__main__":
    # Run monitoring system
    monitor = ModelMonitoringSystem()
    
    # Run monitoring cycle
    report = monitor.run_monitoring_cycle()
    
    if report:
        print(f"\n🎯 Model Health: {report['model_health']['health_status']}")
        print(f"📈 Next monitoring recommended in 24 hours")
