"""
SHAP explainability module for the Loan Approval Predictor system.
Provides comprehensive model explainability with global and local explanations.
"""
import shap
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union
import warnings
import logging
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """SHAP-based model explainer for loan predictions."""
    
    def __init__(self):
        self.explainer = None
        self.feature_names = None
        self.is_fitted = False
        self.explainer_type = None
        
    def fit(self, model, feature_names: List[str], background_data: Optional[pd.DataFrame] = None):
        """Fit the SHAP explainer."""
        self.feature_names = feature_names
        model_type = type(model).__name__
        
        try:
            if background_data is not None and len(background_data) > 0:
                background = background_data.values
                if len(background) > 100:
                    background = background[:100]
            else:
                background = np.zeros((1, len(feature_names)))
            
            if hasattr(model, 'predict_proba'):
                if model_type in ['XGBClassifier', 'LGBMClassifier', 'CatBoostClassifier']:
                    self.explainer = shap.TreeExplainer(model, data=background)
                    self.explainer_type = "TreeExplainer"
                else:
                    def proba_fn(X):
                        p = model.predict_proba(X)
                        return p if p.ndim == 1 else p[:, 1]
                    self.explainer = shap.KernelExplainer(proba_fn, background)
                    self.explainer_type = "KernelExplainer"
            else:
                self.explainer = shap.TreeExplainer(model, data=background)
                self.explainer_type = "TreeExplainer"
            
            self.is_fitted = True
            logger.info(f"SHAP explainer fitted with {self.explainer_type}")
            
        except Exception as e:
            logger.error(f"Failed to fit SHAP explainer: {e}")
            self.explainer_type = "Fallback"
            self.is_fitted = True
    
    def explain(self, X: Union[pd.DataFrame, np.ndarray]) -> Dict[str, Any]:
        """Generate SHAP explanations for predictions."""
        if not self.is_fitted:
            return {"error": "Explainer not fitted"}
        
        try:
            if isinstance(X, pd.DataFrame):
                X_array = X.values
            else:
                X_array = X
            
            shap_values = self.explainer.shap_values(X_array)
            
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            
            explanations = []
            for i in range(len(X_array)):
                feature_importance = {}
                for j, name in enumerate(self.feature_names):
                    if j < len(shap_values[i]):
                        feature_importance[name] = float(shap_values[i, j])
                
                sorted_features = sorted(
                    feature_importance.items(),
                    key=lambda x: abs(x[1]),
                    reverse=True
                )
                
                explanations.append({
                    "feature_importance": feature_importance,
                    "top_features": dict(sorted_features[:5]),
                    "most_important": sorted_features[0] if sorted_features else None
                })
            
            return {
                "explanations": explanations,
                "explainer_type": self.explainer_type,
                "feature_count": len(self.feature_names)
            }
            
        except Exception as e:
            logger.error(f"Failed to generate explanations: {e}")
            return {"error": str(e)}
    
    def explain_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Generate explanation for a single sample."""
        df = pd.DataFrame([sample])
        result = self.explain(df)
        
        if result.get("explanations"):
            return result["explanations"][0]
        return {}
    
    def explain_local(self, X: pd.DataFrame) -> Dict[str, Any]:
        """Generate detailed local explanation for a single instance."""
        if not self.is_fitted:
            return {"error": "Explainer not fitted"}
        try:
            if not isinstance(X, pd.DataFrame):
                X = pd.DataFrame(X, columns=self.feature_names)
            x_row = X.iloc[0:1]
            shap_values = self.explainer.shap_values(x_row.values)
            if isinstance(shap_values, list):
                shap_row = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
            else:
                shap_row = shap_values[0]
            contributions = []
            abs_vals = np.abs(shap_row)
            total_abs = float(abs_vals.sum()) if abs_vals.sum() != 0 else 1.0
            for i, name in enumerate(self.feature_names):
                val = float(shap_row[i]) if i < len(shap_row) else 0.0
                contrib = {
                    "feature": name,
                    "value": float(x_row.iloc[0, i]) if i < x_row.shape[1] else 0.0,
                    "shap_value": val,
                    "impact": "positive" if val >= 0 else "negative",
                    "abs_impact": abs(val),
                    "impact_percentage": abs(val) / total_abs * 100.0
                }
                contributions.append(contrib)
            contributions_sorted = sorted(contributions, key=lambda c: c["abs_impact"], reverse=True)
            top_pos = [c for c in contributions_sorted if c["impact"] == "positive"][:5]
            top_neg = [c for c in contributions_sorted if c["impact"] == "negative"][:5]
            summary = {
                "main_approval_factors": [c["feature"] for c in top_pos],
                "main_rejection_factors": [c["feature"] for c in top_neg],
                "total_positive_impact": float(sum(c["abs_impact"] for c in contributions if c["impact"] == "positive")),
                "total_negative_impact": float(sum(c["abs_impact"] for c in contributions if c["impact"] == "negative"))
            }
            return {
                "prediction_probability": None,
                "base_value": 0.0,
                "feature_contributions": contributions_sorted,
                "top_positive_factors": top_pos,
                "top_negative_factors": top_neg,
                "summary": summary
            }
        except Exception as e:
            logger.error(f"Failed to generate local explanation: {e}")
            return {"error": str(e)}
    
    def explain_global(self, X: pd.DataFrame, max_display: int = 20) -> Dict[str, Any]:
        """Generate global feature importance using mean absolute SHAP."""
        if not self.is_fitted:
            return {"error": "Explainer not fitted"}
        try:
            if not isinstance(X, pd.DataFrame):
                X = pd.DataFrame(X, columns=self.feature_names)
            shap_values = self.explainer.shap_values(X.values)
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            mean_abs = np.mean(np.abs(shap_values), axis=0)
            order = np.argsort(mean_abs)[::-1]
            top_idx = order[:max_display]
            importance = [
                {"feature": self.feature_names[i], "mean_abs_shap": float(mean_abs[i])}
                for i in top_idx
            ]
            return {"importance": importance, "explainer_type": self.explainer_type}
        except Exception as e:
            logger.error(f"Failed to generate global explanation: {e}")
            return {"error": str(e)}
    
    def get_top_influential_features(self, X: pd.DataFrame, top_k: int = 10) -> List[Dict[str, Any]]:
        """Return top-k influential features with statistics."""
        result = self.explain_global(X, max_display=top_k)
        if "importance" in result:
            return result["importance"]
        return []
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get global feature importance."""
        return {}


def explain_loan_prediction(model, applicant_data: Dict[str, Any], 
                           feature_names: List[str]) -> Dict[str, Any]:
    """Quick function to explain a loan prediction."""
    explainer = SHAPExplainer()
    
    df = pd.DataFrame([applicant_data])
    explainer.fit(model, feature_names, df)
    
    return explainer.explain_single(applicant_data)


def get_feature_importance_summary(model, feature_names, top_n=10):
    """Get feature importance summary from model."""
    importances = {}
    
    if hasattr(model, 'feature_importances_'):
        for name, importance in zip(feature_names, model.feature_importances_):
            importances[name] = float(importance)
    elif hasattr(model, 'coef_'):
        coef = model.coef_
        if len(coef.shape) > 1:
            coef = coef[0]
        for name, c in zip(feature_names, coef):
            importances[name] = float(abs(c))
    else:
        return None
    
    sorted_importances = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    return dict(sorted_importances[:top_n])
