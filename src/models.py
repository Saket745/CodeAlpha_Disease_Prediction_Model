"""Models training module for Disease Prediction pipeline."""

import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import pandas as pd

def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> LogisticRegression:
    """Trains a Logistic Regression model."""
    print("Training Logistic Regression...")
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_train, y_train)
    return model

def train_svm(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> SVC:
    """Trains a Support Vector Machine classifier with probability estimates."""
    print("Training Support Vector Machine (SVM)...")
    model = SVC(kernel='rbf', probability=True, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> RandomForestClassifier:
    """Trains a Random Forest classifier."""
    print("Training Random Forest...")
    model = RandomForestClassifier(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> XGBClassifier:
    """Trains an XGBoost classifier."""
    print("Training XGBoost...")
    model = XGBClassifier(
        eval_metric='logloss', 
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model

def save_model(model, name: str, models_dir: str):
    """Saves a trained model to the models directory."""
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"{name}.joblib")
    joblib.dump(model, path)
    print(f"Model saved to {path}")
