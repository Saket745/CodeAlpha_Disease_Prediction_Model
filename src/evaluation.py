"""Evaluation module for Disease Prediction pipeline."""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)
from typing import Dict, Any, Optional

def evaluate_model(y_true: pd.Series, y_pred: pd.Series, y_prob: pd.Series) -> Dict[str, float]:
    """Calculates evaluation metrics."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

def plot_confusion_matrix(y_true: pd.Series, y_pred: pd.Series, title: str, save_path: Optional[str] = None):
    """Plots and optionally saves a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix: {title}')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    plt.show()

def plot_roc_curves(models_dict: Dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series, save_path: Optional[str] = None):
    """Plots ROC curves for multiple models on the same graph."""
    plt.figure(figsize=(10, 8))
    
    for name, model in models_dict.items():
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.decision_function(X_test)
            
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = roc_auc_score(y_test, y_prob)
        
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.3f})")
        
    plt.plot([0, 1], [0, 1], 'k--', label="Random Classifier")
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend(loc='lower right')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved ROC curves plot to {save_path}")
        
    plt.show()

def plot_feature_importance(model, feature_names: list, title: str, top_n: int = 15, save_path: Optional[str] = None):
    """Plots feature importance for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        print(f"Model {title} does not have feature_importances_ attribute.")
        return
        
    importances = model.feature_importances_
    top_n = min(top_n, len(importances))
    indices = importances.argsort()[::-1][:top_n]
    
    plt.figure(figsize=(10, 6))
    plt.title(f"Top {top_n} Feature Importances ({title})")
    plt.bar(range(top_n), importances[indices], align="center")
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.xlim([-1, top_n])
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved feature importance plot to {save_path}")
        
    plt.show()
