"""
Model Evaluation Module for Loan Approval Predictor
Comprehensive evaluation and visualization of model performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import joblib
import logging
import yaml
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from data_loader import DataLoader
from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer


class ModelEvaluator:
    """Comprehensive model evaluation and visualization"""
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize ModelEvaluator with configuration
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        self.model = None
        self.model_metadata = None
        self.feature_names = None
        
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
    
    def load_model(self, model_path=None):
        """
        Load trained model and metadata
        
        Args:
            model_path (str): Path to model file. If None, uses config path
        """
        if model_path is None:
            model_path = self.config['training']['model_save_path']
        
        try:
            self.logger.info(f"Loading model from {model_path}")
            
            # Load model
            self.model = joblib.load(model_path)
            
            # Load metadata
            metadata_path = model_path.replace('.pkl', '_metadata.pkl')
            self.model_metadata = joblib.load(metadata_path)
            self.feature_names = self.model_metadata['feature_names']
            
            self.logger.info(f"Model loaded successfully: {self.model_metadata['model_name']}")
            
        except FileNotFoundError:
            self.logger.error("Model file not found. Please train the model first.")
            raise
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise
    
    def prepare_evaluation_data(self):
        """
        Prepare data for evaluation
        
        Returns:
            tuple: (X_test, y_test)
        """
        self.logger.info("Preparing evaluation data")
        
        # Load and preprocess data
        loader = DataLoader()
        preprocessor = DataPreprocessor()
        engineer = FeatureEngineer()
        
        df = loader.load_data()
        df_processed = preprocessor.preprocess_data(df, fit_encoders=False, fit_scaler=False, fit_imputers=False)
        df_featured = engineer.engineer_features(df_processed)
        
        # Use the same features as training
        X = df_featured[self.feature_names]
        y = df_featured[self.config['features']['target_column']]
        
        # Split data (same split as training for consistency)
        from sklearn.model_selection import train_test_split
        _, X_test, _, y_test = train_test_split(
            X, y,
            test_size=self.config['data']['test_size'],
            random_state=self.config['data']['random_state'],
            stratify=y
        )
        
        self.logger.info(f"Evaluation data prepared - Test shape: {X_test.shape}")
        
        return X_test, y_test
    
    def evaluate_model_performance(self, X_test, y_test):
        """
        Comprehensive model evaluation
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            dict: Evaluation metrics
        """
        self.logger.info("Evaluating model performance")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = None
        
        # Get prediction probabilities if available
        if hasattr(self.model, 'predict_proba'):
            y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred),
            'predictions': y_pred,
            'predictions_proba': y_pred_proba
        }
        
        # Add ROC AUC if probabilities are available
        if y_pred_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            metrics['roc_auc'] = auc(fpr, tpr)
            metrics['roc_curve'] = (fpr, tpr)
            
            # Add Precision-Recall AUC
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            metrics['pr_auc'] = average_precision_score(y_test, y_pred_proba)
            metrics['pr_curve'] = (precision, recall)
        
        # Print results
        self._print_evaluation_results(metrics)
        
        return metrics
    
    def _print_evaluation_results(self, metrics):
        """Print evaluation results in a formatted way"""
        print("\n" + "="*80)
        print("MODEL EVALUATION RESULTS")
        print("="*80)
        
        print(f"Model: {self.model_metadata['model_name']}")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1_score']:.4f}")
        
        if 'roc_auc' in metrics:
            print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
            print(f"PR AUC:    {metrics['pr_auc']:.4f}")
        
        print("\nClassification Report:")
        print(metrics['classification_report'])
        
        print("\nConfusion Matrix:")
        print(metrics['confusion_matrix'])
        print("="*80)
    
    def plot_confusion_matrix(self, cm, save_path=None):
        """
        Plot confusion matrix
        
        Args:
            cm: Confusion matrix
            save_path: Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Rejected', 'Approved'],
                   yticklabels=['Rejected', 'Approved'])
        
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        try:
            plt.show()
        finally:
            plt.close()
    
    def plot_roc_curve(self, fpr, tpr, roc_auc, save_path=None):
        """
        Plot ROC curve
        
        Args:
            fpr: False positive rates
            tpr: True positive rates
            roc_auc: ROC AUC score
            save_path: Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve', 
                 fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        try:
            plt.show()
        finally:
            plt.close()
    
    def plot_precision_recall_curve(self, precision, recall, pr_auc, save_path=None):
        """
        Plot Precision-Recall curve
        
        Args:
            precision: Precision values
            recall: Recall values
            pr_auc: PR AUC score
            save_path: Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.2f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        try:
            plt.show()
        finally:
            plt.close()
    
    def plot_feature_importance(self, save_path=None):
        """
        Plot feature importance (if available)
        
        Args:
            save_path: Path to save the plot
        """
        if not hasattr(self.model, 'feature_importances_'):
            print("Feature importance not available for this model")
            return
        
        # Get feature importances
        importances = self.model.feature_importances_
        
        # Create DataFrame for better visualization
        feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Plot top 20 features
        top_features = feature_importance_df.head(20)
        
        plt.figure(figsize=(12, 8))
        
        bars = plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title('Top 20 Feature Importance', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{width:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return feature_importance_df
    
    def create_evaluation_dashboard(self, metrics):
        """
        Create comprehensive evaluation dashboard
        
        Args:
            metrics: Evaluation metrics dictionary
        """
        self.logger.info("Creating evaluation dashboard")
        
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Evaluation Dashboard', fontsize=16, fontweight='bold')
        
        # Plot 1: Confusion Matrix
        ax1 = axes[0, 0]
        sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Rejected', 'Approved'],
                   yticklabels=['Rejected', 'Approved'], ax=ax1)
        ax1.set_title('Confusion Matrix')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')
        
        # Plot 2: Metrics Bar Chart
        ax2 = axes[0, 1]
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        metric_values = [metrics['accuracy'], metrics['precision'], 
                        metrics['recall'], metrics['f1_score']]
        
        bars = ax2.bar(metric_names, metric_values, color=['skyblue', 'lightgreen', 
                                                         'salmon', 'gold'])
        ax2.set_title('Performance Metrics')
        ax2.set_ylabel('Score')
        ax2.set_ylim(0, 1)
        
        # Add value labels
        for bar, value in zip(bars, metric_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Plot 3: ROC Curve (if available)
        if 'roc_curve' in metrics:
            ax3 = axes[1, 0]
            fpr, tpr = metrics['roc_curve']
            ax3.plot(fpr, tpr, color='darkorange', lw=2,
                    label=f'ROC curve (AUC = {metrics["roc_auc"]:.2f})')
            ax3.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax3.set_xlabel('False Positive Rate')
            ax3.set_ylabel('True Positive Rate')
            ax3.set_title('ROC Curve')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, 'ROC Curve\nNot Available', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('ROC Curve')
        
        # Plot 4: Precision-Recall Curve (if available)
        if 'pr_curve' in metrics:
            ax4 = axes[1, 1]
            precision, recall = metrics['pr_curve']
            ax4.plot(recall, precision, color='blue', lw=2,
                    label=f'PR curve (AUC = {metrics["pr_auc"]:.2f})')
            ax4.set_xlabel('Recall')
            ax4.set_ylabel('Precision')
            ax4.set_title('Precision-Recall Curve')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'PR Curve\nNot Available',
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Precision-Recall Curve')
        
        plt.tight_layout()
        
        # Save dashboard
        dashboard_path = reports_dir / "evaluation_dashboard.png"
        plt.savefig(dashboard_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        self.logger.info(f"Evaluation dashboard saved to {dashboard_path}")
    
    def generate_evaluation_report(self, metrics):
        """
        Generate detailed evaluation report
        
        Args:
            metrics: Evaluation metrics dictionary
        """
        self.logger.info("Generating evaluation report")
        
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        
        # Create report content
        report = []
        report.append("="*80)
        report.append("LOAN APPROVAL PREDICTOR - MODEL EVALUATION REPORT")
        report.append("="*80)
        report.append(f"Model: {self.model_metadata['model_name']}")
        report.append(f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        report.append("PERFORMANCE METRICS")
        report.append("-" * 40)
        report.append(f"Accuracy:           {metrics['accuracy']:.4f}")
        report.append(f"Precision:          {metrics['precision']:.4f}")
        report.append(f"Recall:             {metrics['recall']:.4f}")
        report.append(f"F1 Score:           {metrics['f1_score']:.4f}")
        
        if 'roc_auc' in metrics:
            report.append(f"ROC AUC:            {metrics['roc_auc']:.4f}")
            report.append(f"PR AUC:             {metrics['pr_auc']:.4f}")
        
        report.append("")
        report.append("CLASSIFICATION REPORT")
        report.append("-" * 40)
        report.append(metrics['classification_report'])
        
        report.append("")
        report.append("CONFUSION MATRIX")
        report.append("-" * 40)
        cm = metrics['confusion_matrix']
        report.append(f"True Negatives:     {cm[0,0]}")
        report.append(f"False Positives:    {cm[0,1]}")
        report.append(f"False Negatives:    {cm[1,0]}")
        report.append(f"True Positives:     {cm[1,1]}")
        
        report.append("")
        report.append("MODEL INFORMATION")
        report.append("-" * 40)
        report.append(f"Number of Features: {len(self.feature_names)}")
        report.append(f"Training F1 Score:  {self.model_metadata['metrics']['f1_score']:.4f}")
        report.append(f"CV Mean F1 Score:   {self.model_metadata['cv_results']['cv_mean']:.4f}")
        report.append(f"CV Std F1 Score:    {self.model_metadata['cv_results']['cv_std']:.4f}")
        
        # Save report
        report_path = reports_dir / "evaluation_report.txt"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))
        
        self.logger.info(f"Evaluation report saved to {report_path}")
        
        # Print report
        print('\n'.join(report))
    
    def run_evaluation(self):
        """Run complete evaluation pipeline"""
        self.logger.info("Starting complete evaluation pipeline")
        
        try:
            # Load model
            self.load_model()
            
            # Prepare data
            X_test, y_test = self.prepare_evaluation_data()
            
            # Evaluate model
            metrics = self.evaluate_model_performance(X_test, y_test)
            
            # Create visualizations
            reports_dir = Path("reports")
            
            # Confusion Matrix
            self.plot_confusion_matrix(
                metrics['confusion_matrix'], 
                save_path=reports_dir / "confusion_matrix.png"
            )
            
            # ROC Curve
            if 'roc_curve' in metrics:
                self.plot_roc_curve(
                    metrics['roc_curve'][0], metrics['roc_curve'][1], 
                    metrics['roc_auc'],
                    save_path=reports_dir / "roc_curve.png"
                )
            
            # PR Curve
            if 'pr_curve' in metrics:
                self.plot_precision_recall_curve(
                    metrics['pr_curve'][0], metrics['pr_curve'][1],
                    metrics['pr_auc'],
                    save_path=reports_dir / "precision_recall_curve.png"
                )
            
            # Feature Importance
            feature_importance = self.plot_feature_importance(
                save_path=reports_dir / "feature_importance.png"
            )
            
            # Evaluation Dashboard
            self.create_evaluation_dashboard(metrics)
            
            # Generate Report
            self.generate_evaluation_report(metrics)
            
            self.logger.info("Evaluation pipeline completed successfully")
            
            return metrics, feature_importance
            
        except Exception as e:
            self.logger.error(f"Error in evaluation pipeline: {e}")
            raise


if __name__ == "__main__":
    # Example usage
    evaluator = ModelEvaluator()
    metrics, feature_importance = evaluator.run_evaluation()
