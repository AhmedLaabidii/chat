
# Utility functions for stroke project
import numpy as np
from sklearn.metrics import roc_curve
import joblib
import shap

def compute_optimal_threshold(y_true, y_pred):
    # Youden's J statistic for best threshold
    if len(y_true) == 0 or len(y_pred) == 0:
        print("Warning: empty input to threshold calc")
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    j_scores = tpr - fpr
    idx = np.argmax(j_scores)
    return thresholds[idx]

def get_class_weights(y):
    # Class weights for imbalanced data
    if len(y) == 0:
        return {0: 1, 1: 1}
    neg, pos = np.bincount(y)
    total = neg + pos
    if total == 0:
        return {0: 1, 1: 1}
    return {0: neg / total, 1: pos / total}

def explain_shap(model, X):
    # Get SHAP values for processed input
    if X is None or len(X) == 0:
        print("Warning: empty input to SHAP")
        return None
    explainer = shap.Explainer(model)
    return explainer(X)

def load_model(path):
    # Load pipeline from disk
    if not path:
        raise ValueError("Model path required")
    return joblib.load(path)
