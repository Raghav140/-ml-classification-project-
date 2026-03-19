import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.explainability.shap_explainer import SHAPExplainer


def test_shap_explainer_local_and_global():
    X = pd.DataFrame(
        {
            "f1": [0, 1, 0, 1, 0, 1],
            "f2": [1, 0, 1, 0, 1, 0],
        }
    )
    y = np.array([0, 1, 0, 1, 0, 1])
    model = LogisticRegression()
    model.fit(X, y)

    explainer = SHAPExplainer()
    explainer.fit(model, feature_names=list(X.columns), background_data=X)

    local = explainer.explain_local(X.iloc[:1])
    assert "feature_contributions" in local
    assert isinstance(local["feature_contributions"], list)
    assert len(local["feature_contributions"]) > 0

    global_imp = explainer.explain_global(X, max_display=2)
    assert "importance" in global_imp
    assert len(global_imp["importance"]) > 0
