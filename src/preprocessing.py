"""Preprocessing module for Disease Prediction pipeline."""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Tuple

def preprocess_data(
    df: pd.DataFrame, 
    test_size: float = 0.2, 
    random_state: int = 42,
    save_dir: str = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """
    Splits the data and applies standard scaling.

    Args:
        df (pd.DataFrame): The raw dataframe.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random state for reproducibility.
        save_dir (str, optional): Directory to save processed data and scaler.

    Returns:
        Tuple of X_train, X_test, y_train, y_test, and the fitted StandardScaler.
    """
    print(f"Original shape before split: {df.shape}")
    
    X = df.drop(columns=['target'])
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    
    # Fit only on training data, transform both
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), 
        columns=X_train.columns, 
        index=X_train.index
    )
    
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), 
        columns=X_test.columns, 
        index=X_test.index
    )
    
    print(f"X_train shape: {X_train_scaled.shape}")
    print(f"X_test shape: {X_test_scaled.shape}")
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        # Save processed sets
        train_set = pd.concat([X_train_scaled, y_train], axis=1)
        test_set = pd.concat([X_test_scaled, y_test], axis=1)
        
        train_set.to_csv(os.path.join(save_dir, "train.csv"), index=False)
        test_set.to_csv(os.path.join(save_dir, "test.csv"), index=False)
        print(f"Processed train and test data saved to {save_dir}")
        
        # Save scaler
        models_dir = os.path.join(os.path.dirname(save_dir), "..", "models")
        os.makedirs(models_dir, exist_ok=True)
        joblib.dump(scaler, os.path.join(models_dir, "scaler.joblib"))
        print(f"Scaler saved to {models_dir}")
        
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
