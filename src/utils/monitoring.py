"""
Monitoring and metrics collection for the Loan Approval Predictor system.
"""
import time
import psutil
import threading
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

from .logging import get_logger
from .config_loader import config

logger = get_logger(__name__)


@dataclass
class PredictionMetrics:
    """Metrics for individual predictions."""
    prediction_id: str
    model_version: str
    timestamp: datetime
    latency_ms: float
    prediction: Any
    probability: Optional[float] = None
    user_id: Optional[str] = None


@dataclass
class SystemMetrics:
    """System resource metrics."""
    timestamp: datetime
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    disk_usage_percent: float


@dataclass
class ErrorMetrics:
    """Error tracking metrics."""
    timestamp: datetime
    error_type: str
    error_message: str
    endpoint: Optional[str] = None
    user_id: Optional[str] = None


class ModelMonitor:
    """
    Monitor model performance and system health.
    """
    
    def __init__(self, max_predictions: int = 1000):
        self.max_predictions = max_predictions
        
        # Metrics storage
        self.predictions: deque = deque(maxlen=max_predictions)
        self.errors: deque = deque(maxlen=1000)
        self.system_metrics: deque = deque(maxlen=100)
        
        # Aggregated metrics
        self.prediction_count = 0
        self.error_count = 0
        self.total_latency = 0.0
        
        # Performance counters
        self.hourly_predictions = defaultdict(int)
        self.hourly_errors = defaultdict(int)
        
        # Lock for thread safety
        self._lock = threading.Lock()
        
        # Start system monitoring
        self._start_system_monitoring()
        
        logger.info("Model monitor initialized", max_predictions=max_predictions)
    
    def _start_system_monitoring(self):
        """Start background system monitoring thread."""
        def monitor_system():
            while True:
                try:
                    metrics = self._collect_system_metrics()
                    with self._lock:
                        self.system_metrics.append(metrics)
                    time.sleep(60)  # Collect every minute
                except Exception as e:
                    logger.error("System monitoring error", error=str(e))
                    time.sleep(60)
        
        thread = threading.Thread(target=monitor_system, daemon=True)
        thread.start()
    
    def _collect_system_metrics(self) -> SystemMetrics:
        """Collect current system metrics."""
        return SystemMetrics(
            timestamp=datetime.utcnow(),
            cpu_percent=psutil.cpu_percent(),
            memory_percent=psutil.virtual_memory().percent,
            memory_used_mb=psutil.virtual_memory().used / (1024 * 1024),
            disk_usage_percent=psutil.disk_usage('/').percent
        )
    
    def log_prediction(
        self,
        prediction_id: str,
        model_version: str,
        prediction: Any,
        latency_ms: float,
        probability: Optional[float] = None,
        user_id: Optional[str] = None
    ):
        """
        Log a prediction for monitoring.
        
        Args:
            prediction_id: Unique prediction identifier
            model_version: Model version used
            prediction: Prediction result
            latency_ms: Prediction latency in milliseconds
            probability: Prediction probability
            user_id: Optional user identifier
        """
        metrics = PredictionMetrics(
            prediction_id=prediction_id,
            model_version=model_version,
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
            prediction=prediction,
            probability=probability,
            user_id=user_id
        )
        
        with self._lock:
            self.predictions.append(metrics)
            self.prediction_count += 1
            self.total_latency += latency_ms
            
            # Update hourly counters
            hour_key = metrics.timestamp.strftime("%Y-%m-%d %H:00")
            self.hourly_predictions[hour_key] += 1
        
        logger.info(
            "Prediction logged",
            prediction_id=prediction_id,
            model_version=model_version,
            latency_ms=latency_ms
        )
    
    def log_error(
        self,
        error: Exception,
        endpoint: Optional[str] = None,
        user_id: Optional[str] = None
    ):
        """
        Log an error for monitoring.
        
        Args:
            error: Exception that occurred
            endpoint: API endpoint where error occurred
            user_id: Optional user identifier
        """
        metrics = ErrorMetrics(
            timestamp=datetime.utcnow(),
            error_type=type(error).__name__,
            error_message=str(error),
            endpoint=endpoint,
            user_id=user_id
        )
        
        with self._lock:
            self.errors.append(metrics)
            self.error_count += 1
            
            # Update hourly counters
            hour_key = metrics.timestamp.strftime("%Y-%m-%d %H:00")
            self.hourly_errors[hour_key] += 1
        
        logger.error(
            "Error logged",
            error_type=metrics.error_type,
            error_message=metrics.error_message,
            endpoint=endpoint
        )
    
    def get_prediction_metrics(self) -> Dict[str, Any]:
        """Get aggregated prediction metrics."""
        with self._lock:
            if not self.predictions:
                return {
                    "total_predictions": 0,
                    "avg_latency_ms": 0.0,
                    "predictions_per_hour": 0.0,
                    "error_rate": 0.0
                }
            
            recent_predictions = list(self.predictions)[-100:]  # Last 100 predictions
            avg_latency = sum(p.latency_ms for p in recent_predictions) / len(recent_predictions)
            
            # Calculate predictions per hour (last 24 hours)
            now = datetime.utcnow()
            hours_ago = now - timedelta(hours=24)
            recent_hourly = {
                hour: count for hour, count in self.hourly_predictions.items()
                if datetime.strptime(hour, "%Y-%m-%d %H:00") > hours_ago
            }
            predictions_per_hour = sum(recent_hourly.values()) / max(len(recent_hourly), 1)
            
            # Calculate error rate
            total_requests = self.prediction_count + self.error_count
            error_rate = (self.error_count / max(total_requests, 1)) * 100
            
            return {
                "total_predictions": self.prediction_count,
                "avg_latency_ms": round(avg_latency, 2),
                "predictions_per_hour": round(predictions_per_hour, 2),
                "error_rate": round(error_rate, 2)
            }
    
    def get_system_metrics(self) -> Dict[str, Any]:
        """Get current system metrics."""
        with self._lock:
            if not self.system_metrics:
                return {}
            
            latest = self.system_metrics[-1]
            return {
                "cpu_percent": latest.cpu_percent,
                "memory_percent": latest.memory_percent,
                "memory_used_mb": round(latest.memory_used_mb, 2),
                "disk_usage_percent": latest.disk_usage_percent,
                "timestamp": latest.timestamp.isoformat()
            }
    
    def get_error_metrics(self) -> Dict[str, Any]:
        """Get error metrics."""
        with self._lock:
            if not self.errors:
                return {
                    "total_errors": 0,
                    "recent_errors": [],
                    "error_types": {}
                }
            
            # Count error types
            error_types = defaultdict(int)
            for error in self.errors:
                error_types[error.error_type] += 1
            
            # Get recent errors (last 10)
            recent_errors = [
                {
                    "timestamp": error.timestamp.isoformat(),
                    "error_type": error.error_type,
                    "error_message": error.error_message[:100],  # Truncate
                    "endpoint": error.endpoint
                }
                for error in list(self.errors)[-10:]
            ]
            
            return {
                "total_errors": self.error_count,
                "recent_errors": recent_errors,
                "error_types": dict(error_types)
            }
    
    def get_hourly_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get hourly statistics for the specified period."""
        with self._lock:
            cutoff_time = datetime.utcnow() - timedelta(hours=hours)
            
            # Filter hourly data
            hourly_predictions = {
                hour: count for hour, count in self.hourly_predictions.items()
                if datetime.strptime(hour, "%Y-%m-%d %H:00") > cutoff_time
            }
            
            hourly_errors = {
                hour: count for hour, count in self.hourly_errors.items()
                if datetime.strptime(hour, "%Y-%m-%d %H:00") > cutoff_time
            }
            
            return {
                "hourly_predictions": hourly_predictions,
                "hourly_errors": hourly_errors,
                "period_hours": hours
            }
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get overall system health status."""
        prediction_metrics = self.get_prediction_metrics()
        system_metrics = self.get_system_metrics()
        error_metrics = self.get_error_metrics()
        
        # Determine health status
        status = "healthy"
        issues = []
        
        if prediction_metrics["error_rate"] > 5.0:
            status = "degraded"
            issues.append("High error rate")
        
        if prediction_metrics["avg_latency_ms"] > 1000:
            status = "degraded"
            issues.append("High latency")
        
        if system_metrics.get("cpu_percent", 0) > 80:
            status = "degraded"
            issues.append("High CPU usage")
        
        if system_metrics.get("memory_percent", 0) > 85:
            status = "degraded"
            issues.append("High memory usage")
        
        if error_metrics["total_errors"] > 100:
            status = "unhealthy"
            issues.append("Too many errors")
        
        return {
            "status": status,
            "issues": issues,
            "timestamp": datetime.utcnow().isoformat(),
            "prediction_metrics": prediction_metrics,
            "system_metrics": system_metrics,
            "error_metrics": error_metrics
        }


# Global monitor instance
monitor = ModelMonitor()
