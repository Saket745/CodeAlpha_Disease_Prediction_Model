"""Data loader module for the Disease Prediction pipeline."""

import os
import pandas as pd
from sklearn.datasets import load_breast_cancer

def load_data(save_path: str = None) -> pd.DataFrame:
    """
    Loads the Breast Cancer dataset from sklearn and optionally saves it as CSV.

    Args:
        save_path (str, optional): Path to save the raw CSV file.

    Returns:
        pd.DataFrame: The loaded dataset containing features and target.
    """
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    print(f"Data loaded successfully. Shape: {df.shape}")
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"Raw data saved to {save_path}")
        
    return df

if __name__ == "__main__":
    raw_data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", "breast_cancer.csv")
    load_data(save_path=raw_data_path)
