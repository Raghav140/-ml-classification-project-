"""
Comprehensive Model Evaluation Module
Provides detailed evaluation metrics and visualizations for loan approval models
"""

import json
import logging
import os
import sys
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics"""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    average_precision: float
    specificity: float
    sensitivity: float
    balanced_accuracy: float


class ModelEvaluator:
    """
    Comprehensive model evaluation with metrics and visualizations
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """Initialize model evaluator"""
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        
        # Create output directory
        self.output_dir = Path("evaluations")
        self.output_dir.mkdir(exist_ok=True)
        
        self.logger.info("📊 Model Evaluator initialized")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        try:
            import yaml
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
    
    def calculate_metrics(self, y_true, y_pred, y_proba=None) -> EvaluationMetrics:
        """Calculate comprehensive evaluation metrics"""
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='binary')
        recall = recall_score(y_true, y_pred, average='binary')
        f1 = f1_score(y_true, y_pred, average='binary')
        
        # Confusion matrix based metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        balanced_accuracy = (sensitivity + specificity) / 2
        
        # ROC AUC (if probabilities provided)
        roc_auc = 0
        average_precision = 0
        
        if y_proba is not None:
            try:
                roc_auc = roc_auc_score(y_true, y_proba)
                average_precision = average_precision_score(y_true, y_proba)
            except Exception as e:
                self.logger.warning(f"Could not calculate ROC AUC: {e}")
        
        return EvaluationMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            roc_auc=roc_auc,
            average_precision=average_precision,
            specificity=specificity,
            sensitivity=sensitivity,
            balanced_accuracy=balanced_accuracy
        )
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name="Model", save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Rejected', 'Approved'],
                   yticklabels=['Rejected', 'Approved'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / f'confusion_matrix_{model_name.replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_roc_curve(self, y_true, y_proba, model_name="Model", save_path=None):
        """Plot ROC curve"""
        if y_proba is None:
            self.logger.warning("No probabilities provided for ROC curve")
            return
        
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = roc_auc_score(y_true, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / f'roc_curve_{model_name.replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_precision_recall_curve(self, y_true, y_proba, model_name="Model", save_path=None):
        """Plot Precision-Recall curve"""
        if y_proba is None:
            self.logger.warning("No probabilities provided for PR curve")
            return
        
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        avg_precision = average_precision_score(y_true, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AP = {avg_precision:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.ylim([0.0, 1.05])
        plt.xlim([0.0, 1.0])
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.legend(loc="lower left")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / f'pr_curve_{model_name.replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_threshold_analysis(self, y_true, y_proba, model_name="Model", save_path=None):
        """Plot threshold analysis"""
        if y_proba is None:
            self.logger.warning("No probabilities provided for threshold analysis")
            return
        
        thresholds = np.arange(0.1, 0.9, 0.05)
        accuracies = []
        precisions = []
        recalls = []
        f1_scores = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            accuracies.append(accuracy_score(y_true, y_pred))
            precisions.append(precision_score(y_true, y_pred, zero_division=0))
            recalls.append(recall_score(y_true, y_pred, zero_division=0))
            f1_scores.append(f1_score(y_true, y_pred, zero_division=0))
        
        plt.figure(figsize=(10, 6))
        plt.plot(thresholds, accuracies, label='Accuracy', marker='o')
        plt.plot(thresholds, precisions, label='Precision', marker='s')
        plt.plot(thresholds, recalls, label='Recall', marker='^')
        plt.plot(thresholds, f1_scores, label='F1 Score', marker='d')
        
        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.title(f'Threshold Analysis - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / f'threshold_analysis_{model_name.replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
        plt.close()
        
        return {
            'thresholds': thresholds.tolist(),
            'accuracies': accuracies,
            'precisions': precisions,
            'recalls': recalls,
            'f1_scores': f1_scores
        }
    
    def evaluate_model(self, y_true, y_pred, y_proba=None, model_name="Model"):
        """Comprehensive model evaluation"""
        self.logger.info(f"📊 Evaluating model: {model_name}")
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_true, y_pred, y_proba)
        
        # Generate plots
        self.plot_confusion_matrix(y_true, y_pred, model_name)
        
        if y_proba is not None:
            self.plot_roc_curve(y_true, y_proba, model_name)
            self.plot_precision_recall_curve(y_true, y_proba, model_name)
            threshold_data = self.plot_threshold_analysis(y_true, y_proba, model_name)
        else:
            threshold_data = None
        
        # Generate classification report
        class_report = classification_report(y_true, y_pred, target_names=['Rejected', 'Approved'], 
                                          output_dict=True)
        
        # Compile results
        evaluation_results = {
            'model_name': model_name,
            'metrics': {
                'accuracy': metrics.accuracy,
                'precision': metrics.precision,
                'recall': metrics.recall,
                'f1_score': metrics.f1_score,
                'roc_auc': metrics.roc_auc,
                'average_precision': metrics.average_precision,
                'specificity': metrics.specificity,
                'sensitivity': metrics.sensitivity,
                'balanced_accuracy': metrics.balanced_accuracy
            },
            'classification_report': class_report,
            'threshold_analysis': threshold_data,
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'recommendations': self._generate_recommendations(metrics)
        }
        
        self.logger.info(f"✅ Evaluation completed for {model_name}")
        self.logger.info(f"   F1 Score: {metrics.f1_score:.4f}")
        self.logger.info(f"   ROC AUC: {metrics.roc_auc:.4f}")
        
        return evaluation_results
    
    def _generate_recommendations(self, metrics: EvaluationMetrics) -> List[str]:
        """Generate recommendations based on metrics"""
        recommendations = []
        
        # Accuracy recommendations
        if metrics.accuracy < 0.7:
            recommendations.append("Low accuracy detected - consider feature engineering or model selection")
        
        # Precision/Recall balance
        if metrics.precision < 0.6:
            recommendations.append("Low precision - many false positives, consider higher threshold")
        
        if metrics.recall < 0.6:
            recommendations.append("Low recall - many false negatives, consider lower threshold")
        
        # F1 Score
        if metrics.f1_score < 0.6:
            recommendations.append("Low F1 score - poor balance between precision and recall")
        
        # ROC AUC
        if metrics.roc_auc < 0.7:
            recommendations.append("Low ROC AUC - model has poor discriminative ability")
        
        # Specificity vs Sensitivity
        if abs(metrics.specificity - metrics.sensitivity) > 0.2:
            recommendations.append("Imbalanced specificity/sensitivity - consider class weighting")
        
        # Balanced accuracy
        if metrics.balanced_accuracy < 0.7:
            recommendations.append("Low balanced accuracy - consider addressing class imbalance")
        
        if not recommendations:
            recommendations.append("Model performance is acceptable - consider hyperparameter tuning for improvement")
        
        return recommendations
    
    def compare_models(self, evaluation_results: List[Dict]) -> Dict:
        """Compare multiple models"""
        if len(evaluation_results) < 2:
            self.logger.warning("Need at least 2 models for comparison")
            return {}
        
        self.logger.info("📊 Comparing multiple models...")
        
        # Create comparison table
        comparison = {
            'model_comparison': {},
            'best_models': {},
            'summary': {}
        }
        
        # Extract metrics for comparison
        metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        for metric in metrics_to_compare:
            comparison['model_comparison'][metric] = {}
            
            for result in evaluation_results:
                model_name = result['model_name']
                comparison['model_comparison'][metric][model_name] = result['metrics'][metric]
            
            # Find best model for this metric
            best_model = max(comparison['model_comparison'][metric].items(), key=lambda x: x[1])
            comparison['best_models'][metric] = {
                'model': best_model[0],
                'score': best_model[1]
            }
        
        # Overall best model (based on F1 score)
        best_f1 = comparison['best_models']['f1_score']['model']
        comparison['summary']['overall_best'] = best_f1
        
        # Generate comparison insights
        comparison['summary']['insights'] = []
        
        # Check for consistency
        best_models = [v['model'] for v in comparison['best_models'].values()]
        if len(set(best_models)) == 1:
            comparison['summary']['insights'].append(
                f"{best_models[0]} consistently performs best across all metrics"
            )
        else:
            comparison['summary']['insights'].append(
                "Different models excel at different metrics - consider use case priorities"
            )
        
        # Performance ranges
        for metric in metrics_to_compare:
            scores = list(comparison['model_comparison'][metric].values())
            range_val = max(scores) - min(scores)
            if range_val > 0.1:
                comparison['summary']['insights'].append(
                    f"Large performance variation in {metric} ({range_val:.3f})"
                )
        
        # Save comparison
        with open(self.output_dir / 'model_comparison.json', 'w') as f:
            json.dump(comparison, f, indent=2)
        
        self.logger.info("✅ Model comparison completed")
        
        return comparison
    
    def save_evaluation_report(self, evaluation_results: List[Dict], comparison=None):
        """Save comprehensive evaluation report"""
        report = {
            'evaluation_summary': {
                'timestamp': str(pd.Timestamp.now()),
                'models_evaluated': len(evaluation_results),
                'evaluation_metrics': ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'specificity', 'sensitivity']
            },
            'individual_results': evaluation_results,
            'model_comparison': comparison or {}
        }
        
        # Save detailed report
        with open(self.output_dir / 'evaluation_report.json', 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Generate summary text report
        self._generate_text_report(evaluation_results, comparison)
        
        self.logger.info(f"💾 Evaluation report saved to {self.output_dir}")
    
    def _generate_text_report(self, evaluation_results: List[Dict], comparison=None):
        """Generate human-readable text report"""
        report_path = self.output_dir / 'evaluation_summary.txt'
        
        with open(report_path, 'w') as f:
            f.write("MODEL EVALUATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            for result in evaluation_results:
                model_name = result['model_name']
                metrics = result['metrics']
                
                f.write(f"MODEL: {model_name}\n")
                f.write("-" * 30 + "\n")
                f.write(f"Accuracy:        {metrics['accuracy']:.4f}\n")
                f.write(f"Precision:       {metrics['precision']:.4f}\n")
                f.write(f"Recall:          {metrics['recall']:.4f}\n")
                f.write(f"F1 Score:        {metrics['f1_score']:.4f}\n")
                f.write(f"ROC AUC:         {metrics['roc_auc']:.4f}\n")
                f.write(f"Specificity:     {metrics['specificity']:.4f}\n")
                f.write(f"Sensitivity:     {metrics['sensitivity']:.4f}\n")
                f.write(f"Balanced Acc:    {metrics['balanced_accuracy']:.4f}\n\n")
                
                f.write("RECOMMENDATIONS:\n")
                for rec in result['recommendations']:
                    f.write(f"• {rec}\n")
                f.write("\n" + "=" * 50 + "\n\n")
            
            if comparison:
                f.write("MODEL COMPARISON\n")
                f.write("=" * 30 + "\n")
                
                if 'overall_best' in comparison.get('summary', {}):
                    f.write(f"Overall Best Model: {comparison['summary']['overall_best']}\n\n")
                
                for metric, best in comparison.get('best_models', {}).items():
                    f.write(f"Best {metric}: {best['model']} ({best['score']:.4f})\n")
                
                f.write("\nINSIGHTS:\n")
                for insight in comparison.get('summary', {}).get('insights', []):
                    f.write(f"• {insight}\n")
        
        self.logger.info(f"📄 Text report saved to {report_path}")


if __name__ == "__main__":
    # Example usage with synthetic data
    print("📊 TESTING MODEL EVALUATION")
    
    # Create synthetic data for testing
    np.random.seed(42)
    n_samples = 1000
    
    # True labels
    y_true = np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4])
    
    # Predictions with some noise
    y_pred = np.random.choice([0, 1], size=n_samples, p=[0.55, 0.45])
    y_proba = np.random.beta(2, 2, size=n_samples)  # Realistic probability distribution
    
    # Make predictions consistent with probabilities
    y_pred = (y_proba > 0.5).astype(int)
    
    # Create evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate model
    results = evaluator.evaluate_model(y_true, y_pred, y_proba, "Test Model")
    
    print(f"\n📊 EVALUATION RESULTS:")
    print(f"   Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"   Precision: {results['metrics']['precision']:.4f}")
    print(f"   Recall: {results['metrics']['recall']:.4f}")
    print(f"   F1 Score: {results['metrics']['f1_score']:.4f}")
    print(f"   ROC AUC: {results['metrics']['roc_auc']:.4f}")
    
    print(f"\n💡 RECOMMENDATIONS:")
    for rec in results['recommendations']:
        print(f"   • {rec}")
    
    print(f"\n💾 Evaluation artifacts saved to evaluations/ directory")
    print(f"🎊 MODEL EVALUATION TEST COMPLETED!")
