# Task 2: Disease Prediction from Medical Data

## Project Overview
This project implements a robust machine learning pipeline for predicting breast cancer based on medical features. It follows a modular architecture to ensure reproducibility, scalability, and clean code standards.

## Architectural Diagram

```mermaid
graph TD
    A[Data Source: Scikit-Learn] --> B[Data Loader]
    B --> C[Raw Data: data/raw/breast_cancer.csv]
    C --> D[Preprocessing]
    D --> E[Processed Data: data/processed/]
    D --> F[Scaler: models/scaler.joblib]
    E --> G[Model Training]
    G --> H[Trained Models: models/*.joblib]
    H --> I[Evaluation & Visualizations]
    I --> J[Results: visualizations/*.png]
    I --> K[Metrics: Results DataFrame]
```

## Project Structure
- `data/`: Contains raw and processed datasets.
- `models/`: Stores serialized models and the feature scaler.
- `notebooks/`: Interactive Jupyter notebooks for EDA and model analysis.
- `src/`: Core Python modules for data loading, preprocessing, modeling, and evaluation.
- `visualizations/`: Generated plots (Confusion Matrices, ROC Curves, Feature Importance).
- `run_pipeline.py`: Main script to execute the end-to-end pipeline.

## Model Performance
The models were evaluated on a 20% held-out test set using Stratified Splitting.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 98.2% | 98.6% | 98.6% | 98.6% | 0.995 |
| **SVM** | 98.2% | 98.6% | 98.6% | 98.6% | 0.995 |
| **Random Forest** | 95.6% | 95.9% | 97.2% | 96.5% | 0.994 |
| **XGBoost** | 95.6% | 94.7% | 98.6% | 96.6% | 0.990 |

## Live Execution Recording
A live walkthrough of the notebook execution can be found in the repository (see `visualizations_review.md` or the `walkthrough` artifact).

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Execute the pipeline: `python run_pipeline.py`
