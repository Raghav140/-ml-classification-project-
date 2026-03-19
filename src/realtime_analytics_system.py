"""
Real-time Performance Analytics System - Phase 7
Implements real-time analytics, performance monitoring, and insights generation
"""

import pandas as pd
import numpy as np
import joblib
import yaml
import logging
import os
import time
import json
import threading
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
from datetime import datetime, timedelta
from collections import deque
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
from enum import Enum

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from realistic_data_generator import RealisticDataGenerator


class AlertLevel(Enum):
    """Alert severity levels"""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class PerformanceMetric:
    """Performance metric data structure"""
    timestamp: datetime
    metric_name: str
    value: float
    threshold: float
    status: str


@dataclass
class AnalyticsAlert:
    """Analytics alert data structure"""
    timestamp: datetime
    level: AlertLevel
    message: str
    metric_name: str
    current_value: float
    threshold: float
    recommendations: List[str]


class RealtimeAnalyticsSystem:
    """
    Real-time analytics system for loan approval predictions
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize the real-time analytics system"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(config_path)
        self.engineer = FeatureEngineer()
        self.data_generator = RealisticDataGenerator(num_samples=1000)
        
        # Load current model
        self.current_model = None
        self.load_model()
        
        # Real-time data storage
        self.metrics_history = deque(maxlen=1000)  # Last 1000 metrics
        self.prediction_log = deque(maxlen=5000)    # Last 5000 predictions
        self.alerts_history = deque(maxlen=100)     # Last 100 alerts
        
        # Performance thresholds
        self.thresholds = {
            'accuracy': 0.70,
            'precision': 0.65,
            'recall': 0.60,
            'f1_score': 0.60,
            'roc_auc': 0.70,
            'approval_rate_min': 0.20,
            'approval_rate_max': 0.80,
            'response_time_ms': 1000,
            'error_rate': 0.05
        }
        
        # Analytics state
        self.is_monitoring = False
        self.monitoring_thread = None
        self.analytics_dashboard = {
            'current_metrics': {},
            'trend_analysis': {},
            'anomaly_detection': {},
            'performance_insights': {},
            'active_alerts': []
        }
        
        # Real-time counters
        self.prediction_count = 0
        self.error_count = 0
        self.total_response_time = 0
        
        self.logger.info("📊 Real-time Analytics System initialized")
    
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
        """Load the current model for analytics"""
        try:
            self.current_model = joblib.load(model_path)
            self.logger.info(f"✅ Loaded model from {model_path}")
            return True
        except Exception as e:
            self.logger.error(f"❌ Error loading model: {e}")
            return False
    
    def log_prediction(self, input_data: Dict, prediction: str, probability: float, 
                      response_time_ms: float, timestamp: datetime = None):
        """Log a prediction for real-time analytics"""
        if timestamp is None:
            timestamp = datetime.now()
        
        prediction_record = {
            'timestamp': timestamp,
            'input_data': input_data,
            'prediction': prediction,
            'probability': probability,
            'response_time_ms': response_time_ms,
            'prediction_id': self.prediction_count
        }
        
        self.prediction_log.append(prediction_record)
        self.prediction_count += 1
        self.total_response_time += response_time_ms
        
        # Check for performance anomalies
        self._check_prediction_anomalies(prediction_record)
    
    def _check_prediction_anomalies(self, prediction_record: Dict):
        """Check for anomalies in individual predictions"""
        # Check response time
        if prediction_record['response_time_ms'] > self.thresholds['response_time_ms']:
            alert = AnalyticsAlert(
                timestamp=prediction_record['timestamp'],
                level=AlertLevel.WARNING,
                message=f"High response time detected: {prediction_record['response_time_ms']:.2f}ms",
                metric_name="response_time_ms",
                current_value=prediction_record['response_time_ms'],
                threshold=self.thresholds['response_time_ms'],
                recommendations=["Check system resources", "Optimize model inference"]
            )
            self._add_alert(alert)
        
        # Check for extreme probabilities
        if prediction_record['probability'] > 0.95 or prediction_record['probability'] < 0.05:
            alert = AnalyticsAlert(
                timestamp=prediction_record['timestamp'],
                level=AlertLevel.INFO,
                message=f"Extreme probability detected: {prediction_record['probability']:.4f}",
                metric_name="prediction_probability",
                current_value=prediction_record['probability'],
                threshold=0.95,
                recommendations=["Review input data quality", "Check model calibration"]
            )
            self._add_alert(alert)
    
    def calculate_real_time_metrics(self, time_window_minutes: int = 5) -> Dict:
        """Calculate real-time performance metrics"""
        current_time = datetime.now()
        window_start = current_time - timedelta(minutes=time_window_minutes)
        
        # Filter predictions within time window
        recent_predictions = [
            p for p in self.prediction_log 
            if p['timestamp'] >= window_start
        ]
        
        if not recent_predictions:
            return self._get_empty_metrics()
        
        # Calculate basic metrics
        total_predictions = len(recent_predictions)
        approval_count = sum(1 for p in recent_predictions if p['prediction'] == 'Y')
        approval_rate = approval_count / total_predictions
        
        avg_response_time = np.mean([p['response_time_ms'] for p in recent_predictions])
        avg_probability = np.mean([p['probability'] for p in recent_predictions])
        
        # Calculate probability distribution
        probabilities = [p['probability'] for p in recent_predictions]
        prob_std = np.std(probabilities)
        prob_min = np.min(probabilities)
        prob_max = np.max(probabilities)
        
        # Calculate prediction trend
        if len(recent_predictions) >= 10:
            recent_half = recent_predictions[len(recent_predictions)//2:]
            early_half = recent_predictions[:len(recent_predictions)//2]
            
            recent_approval_rate = sum(1 for p in recent_half if p['prediction'] == 'Y') / len(recent_half)
            early_approval_rate = sum(1 for p in early_half if p['prediction'] == 'Y') / len(early_half)
            
            approval_trend = recent_approval_rate - early_approval_rate
        else:
            approval_trend = 0
        
        metrics = {
            'timestamp': current_time,
            'time_window_minutes': time_window_minutes,
            'total_predictions': total_predictions,
            'approval_rate': approval_rate,
            'avg_response_time_ms': avg_response_time,
            'avg_probability': avg_probability,
            'probability_std': prob_std,
            'probability_range': (prob_min, prob_max),
            'approval_trend': approval_trend,
            'predictions_per_minute': total_predictions / time_window_minutes
        }
        
        # Store metrics
        self.metrics_history.append(metrics)
        
        # Update dashboard
        self.analytics_dashboard['current_metrics'] = metrics
        
        # Check for metric anomalies
        self._check_metric_anomalies(metrics)
        
        return metrics
    
    def _check_metric_anomalies(self, metrics: Dict):
        """Check for anomalies in metrics"""
        # Check approval rate
        if metrics['approval_rate'] < self.thresholds['approval_rate_min']:
            alert = AnalyticsAlert(
                timestamp=metrics['timestamp'],
                level=AlertLevel.WARNING,
                message=f"Low approval rate: {metrics['approval_rate']:.4f}",
                metric_name="approval_rate",
                current_value=metrics['approval_rate'],
                threshold=self.thresholds['approval_rate_min'],
                recommendations=["Review model performance", "Check data quality"]
            )
            self._add_alert(alert)
        elif metrics['approval_rate'] > self.thresholds['approval_rate_max']:
            alert = AnalyticsAlert(
                timestamp=metrics['timestamp'],
                level=AlertLevel.WARNING,
                message=f"High approval rate: {metrics['approval_rate']:.4f}",
                metric_name="approval_rate",
                current_value=metrics['approval_rate'],
                threshold=self.thresholds['approval_rate_max'],
                recommendations=["Review model calibration", "Check for bias"]
            )
            self._add_alert(alert)
        
        # Check response time
        if metrics['avg_response_time_ms'] > self.thresholds['response_time_ms']:
            alert = AnalyticsAlert(
                timestamp=metrics['timestamp'],
                level=AlertLevel.CRITICAL,
                message=f"High average response time: {metrics['avg_response_time_ms']:.2f}ms",
                metric_name="avg_response_time_ms",
                current_value=metrics['avg_response_time_ms'],
                threshold=self.thresholds['response_time_ms'],
                recommendations=["Scale infrastructure", "Optimize model"]
            )
            self._add_alert(alert)
    
    def _add_alert(self, alert: AnalyticsAlert):
        """Add alert to history and dashboard"""
        self.alerts_history.append(alert)
        self.analytics_dashboard['active_alerts'].append(alert)
        
        # Keep only recent active alerts (last hour)
        one_hour_ago = datetime.now() - timedelta(hours=1)
        self.analytics_dashboard['active_alerts'] = [
            a for a in self.analytics_dashboard['active_alerts'] 
            if a.timestamp >= one_hour_ago
        ]
        
        self.logger.warning(f"🚨 ALERT [{alert.level.value.upper()}]: {alert.message}")
    
    def analyze_trends(self, time_window_hours: int = 1) -> Dict:
        """Analyze performance trends over time"""
        current_time = datetime.now()
        window_start = current_time - timedelta(hours=time_window_hours)
        
        # Filter metrics within time window
        recent_metrics = [
            m for m in self.metrics_history 
            if m['timestamp'] >= window_start
        ]
        
        if len(recent_metrics) < 2:
            return {"status": "insufficient_data"}
        
        # Calculate trends
        approval_rates = [m['approval_rate'] for m in recent_metrics]
        response_times = [m['avg_response_time_ms'] for m in recent_metrics]
        prediction_volumes = [m['predictions_per_minute'] for m in recent_metrics]
        
        # Linear trend analysis
        def calculate_trend(values):
            if len(values) < 2:
                return 0
            x = np.arange(len(values))
            slope = np.polyfit(x, values, 1)[0]
            return slope
        
        trends = {
            'approval_rate_trend': calculate_trend(approval_rates),
            'response_time_trend': calculate_trend(response_times),
            'prediction_volume_trend': calculate_trend(prediction_volumes),
            'data_points': len(recent_metrics),
            'time_window_hours': time_window_hours,
            'analysis_timestamp': current_time
        }
        
        # Interpret trends
        trends['approval_rate_trend_interpretation'] = (
            "increasing" if trends['approval_rate_trend'] > 0.001 else
            "decreasing" if trends['approval_rate_trend'] < -0.001 else
            "stable"
        )
        
        trends['response_time_trend_interpretation'] = (
            "improving" if trends['response_time_trend'] < -0.1 else
            "degrading" if trends['response_time_trend'] > 0.1 else
            "stable"
        )
        
        # Update dashboard
        self.analytics_dashboard['trend_analysis'] = trends
        
        return trends
    
    def detect_anomalies(self, z_threshold: float = 2.0) -> Dict:
        """Detect anomalies in recent metrics using statistical methods"""
        if len(self.metrics_history) < 10:
            return {"status": "insufficient_data"}
        
        recent_metrics = list(self.metrics_history)[-20:]  # Last 20 metrics
        
        anomalies = []
        
        # Check each metric for anomalies
        metric_fields = ['approval_rate', 'avg_response_time_ms', 'avg_probability', 'predictions_per_minute']
        
        for field in metric_fields:
            values = [m[field] for m in recent_metrics]
            
            if len(values) < 5:
                continue
            
            # Calculate Z-scores
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            if std_val == 0:
                continue
            
            z_scores = [(v - mean_val) / std_val for v in values]
            
            # Find anomalies
            for i, (metric, z_score) in enumerate(zip(recent_metrics, z_scores)):
                if abs(z_score) > z_threshold:
                    anomaly = {
                        'timestamp': metric['timestamp'],
                        'metric_name': field,
                        'value': metric[field],
                        'z_score': z_score,
                        'severity': 'high' if abs(z_score) > 3 else 'medium',
                        'direction': 'high' if z_score > 0 else 'low'
                    }
                    anomalies.append(anomaly)
        
        anomaly_analysis = {
            'anomalies_detected': len(anomalies),
            'anomalies': anomalies,
            'analysis_timestamp': datetime.now(),
            'z_threshold': z_threshold,
            'metrics_analyzed': len(recent_metrics)
        }
        
        # Update dashboard
        self.analytics_dashboard['anomaly_detection'] = anomaly_analysis
        
        return anomaly_analysis
    
    def generate_insights(self) -> Dict:
        """Generate actionable insights from analytics data"""
        insights = {
            'performance_summary': {},
            'recommendations': [],
            'key_findings': [],
            'health_score': 0,
            'generated_at': datetime.now()
        }
        
        # Get current metrics
        current_metrics = self.analytics_dashboard.get('current_metrics', {})
        
        if not current_metrics:
            insights['performance_summary'] = {'status': 'no_data'}
            return insights
        
        # Performance summary
        insights['performance_summary'] = {
            'approval_rate': current_metrics.get('approval_rate', 0),
            'avg_response_time': current_metrics.get('avg_response_time_ms', 0),
            'predictions_per_minute': current_metrics.get('predictions_per_minute', 0),
            'approval_trend': current_metrics.get('approval_trend', 0)
        }
        
        # Generate recommendations
        if current_metrics.get('avg_response_time_ms', 0) > 500:
            insights['recommendations'].append("Consider optimizing model for faster inference")
        
        if current_metrics.get('approval_rate', 0) < 0.3:
            insights['recommendations'].append("Review model calibration - approval rate seems low")
        
        if current_metrics.get('approval_rate', 0) > 0.7:
            insights['recommendations'].append("Model may be too lenient - review decision thresholds")
        
        if len(self.analytics_dashboard.get('active_alerts', [])) > 5:
            insights['recommendations'].append("Multiple active alerts - consider system maintenance")
        
        # Key findings
        if current_metrics.get('approval_trend', 0) > 0.05:
            insights['key_findings'].append("Approval rate is increasing significantly")
        elif current_metrics.get('approval_trend', 0) < -0.05:
            insights['key_findings'].append("Approval rate is decreasing significantly")
        
        if current_metrics.get('predictions_per_minute', 0) > 10:
            insights['key_findings'].append("High prediction volume detected")
        
        # Calculate health score
        health_score = 10
        
        # Response time impact
        if current_metrics.get('avg_response_time_ms', 0) > 1000:
            health_score -= 3
        elif current_metrics.get('avg_response_time_ms', 0) > 500:
            health_score -= 1
        
        # Approval rate impact
        approval_rate = current_metrics.get('approval_rate', 0)
        if approval_rate < 0.2 or approval_rate > 0.8:
            health_score -= 2
        elif approval_rate < 0.3 or approval_rate > 0.7:
            health_score -= 1
        
        # Alerts impact
        active_alerts = len(self.analytics_dashboard.get('active_alerts', []))
        health_score -= min(active_alerts, 3)
        
        insights['health_score'] = max(0, health_score)
        
        # Update dashboard
        self.analytics_dashboard['performance_insights'] = insights
        
        return insights
    
    def start_realtime_monitoring(self, interval_seconds: int = 30):
        """Start real-time monitoring in background thread"""
        if self.is_monitoring:
            self.logger.warning("⚠️ Monitoring is already running")
            return
        
        self.is_monitoring = True
        
        def monitoring_loop():
            while self.is_monitoring:
                try:
                    # Calculate real-time metrics
                    self.calculate_real_time_metrics()
                    
                    # Analyze trends every 5 minutes
                    if int(time.time()) % 300 == 0:
                        self.analyze_trends()
                    
                    # Detect anomalies every 2 minutes
                    if int(time.time()) % 120 == 0:
                        self.detect_anomalies()
                    
                    # Generate insights every 10 minutes
                    if int(time.time()) % 600 == 0:
                        self.generate_insights()
                    
                    time.sleep(interval_seconds)
                    
                except Exception as e:
                    self.logger.error(f"❌ Error in monitoring loop: {e}")
                    time.sleep(interval_seconds)
        
        self.monitoring_thread = threading.Thread(target=monitoring_loop, daemon=True)
        self.monitoring_thread.start()
        
        self.logger.info(f"🔄 Started real-time monitoring (interval: {interval_seconds}s)")
    
    def stop_realtime_monitoring(self):
        """Stop real-time monitoring"""
        if not self.is_monitoring:
            self.logger.warning("⚠️ Monitoring is not running")
            return
        
        self.is_monitoring = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5)
        
        self.logger.info("⏹️ Stopped real-time monitoring")
    
    def get_dashboard_data(self) -> Dict:
        """Get complete dashboard data"""
        return {
            'current_metrics': self.analytics_dashboard.get('current_metrics', {}),
            'trend_analysis': self.analytics_dashboard.get('trend_analysis', {}),
            'anomaly_detection': self.analytics_dashboard.get('anomaly_detection', {}),
            'performance_insights': self.analytics_dashboard.get('performance_insights', {}),
            'active_alerts': self.analytics_dashboard.get('active_alerts', []),
            'system_status': {
                'is_monitoring': self.is_monitoring,
                'total_predictions': self.prediction_count,
                'total_errors': self.error_count,
                'avg_response_time': self.total_response_time / max(1, self.prediction_count),
                'uptime': datetime.now().isoformat()
            }
        }
    
    def simulate_real_time_predictions(self, duration_minutes: int = 5, predictions_per_minute: int = 10):
        """Simulate real-time predictions for testing"""
        self.logger.info(f"🎭 Simulating {duration_minutes} minutes of predictions...")
        
        for minute in range(duration_minutes):
            for prediction in range(predictions_per_minute):
                # Generate sample input
                sample_input = self.data_generator.generate_single_applicant()
                
                # Make prediction
                start_time = time.time()
                
                # Process input
                input_df = pd.DataFrame([sample_input])
                processed_input = self.preprocessor.preprocess_data(input_df)
                
                if 'Loan_ID' in processed_input.columns:
                    processed_input = processed_input.drop('Loan_ID', axis=1)
                
                engineered_input = self.engineer.engineer_features(processed_input)
                X = engineered_input.drop('Loan_Status', axis=1)
                X = X.fillna(X.median())
                
                # Get prediction
                prediction = self.current_model.predict(X)[0]
                probability = self.current_model.predict_proba(X)[0, 1]
                
                response_time = (time.time() - start_time) * 1000
                
                # Log prediction
                self.log_prediction(sample_input, prediction, probability, response_time)
            
            # Wait for next minute
            time.sleep(60)
        
        self.logger.info(f"✅ Simulation completed - {duration_minutes * predictions_per_minute} predictions logged")
    
    def export_analytics_report(self, output_path: str = "analytics_report.json"):
        """Export comprehensive analytics report"""
        report = {
            'export_timestamp': datetime.now().isoformat(),
            'dashboard_data': self.get_dashboard_data(),
            'metrics_history': list(self.metrics_history),
            'recent_predictions': list(self.prediction_log)[-100:],  # Last 100 predictions
            'alerts_history': list(self.alerts_history)
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"📊 Analytics report exported to {output_path}")
        return output_path


if __name__ == "__main__":
    # Run real-time analytics system
    analytics = RealtimeAnalyticsSystem()
    
    print("🚀 STARTING REAL-TIME ANALYTICS SYSTEM!")
    
    # Start monitoring
    analytics.start_realtime_monitoring(interval_seconds=10)
    
    # Simulate some predictions
    analytics.simulate_real_time_predictions(duration_minutes=2, predictions_per_minute=5)
    
    # Wait for analytics to process
    time.sleep(30)
    
    # Get dashboard data
    dashboard = analytics.get_dashboard_data()
    
    print(f"\n📊 REAL-TIME ANALYTICS DASHBOARD:")
    print(f"   Total Predictions: {dashboard['system_status']['total_predictions']}")
    print(f"   Monitoring Status: {'Active' if dashboard['system_status']['is_monitoring'] else 'Inactive'}")
    print(f"   Active Alerts: {len(dashboard['active_alerts'])}")
    
    if dashboard['current_metrics']:
        metrics = dashboard['current_metrics']
        print(f"\n📈 CURRENT METRICS:")
        print(f"   Approval Rate: {metrics.get('approval_rate', 0):.4f}")
        print(f"   Avg Response Time: {metrics.get('avg_response_time_ms', 0):.2f}ms")
        print(f"   Predictions/Minute: {metrics.get('predictions_per_minute', 0):.2f}")
    
    if dashboard['active_alerts']:
        print(f"\n🚨 ACTIVE ALERTS:")
        for alert in dashboard['active_alerts'][-3:]:  # Last 3 alerts
            print(f"   [{alert.level.value.upper()}] {alert.message}")
    
    # Generate insights
    insights = analytics.generate_insights()
    print(f"\n💡 PERFORMANCE INSIGHTS:")
    print(f"   Health Score: {insights['health_score']}/10")
    if insights['recommendations']:
        print(f"   Recommendations:")
        for rec in insights['recommendations']:
            print(f"      • {rec}")
    
    # Export report
    report_path = analytics.export_analytics_report()
    
    # Stop monitoring
    analytics.stop_realtime_monitoring()
    
    print(f"\n🎊 REAL-TIME ANALYTICS SYSTEM DEMO COMPLETED!")
    print(f"📊 Report saved to: {report_path}")
    print(f"🚀 Ready for production deployment!")
