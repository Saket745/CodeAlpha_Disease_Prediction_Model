# Spec Document: Disease Prediction Pipeline

## 1. Overview
Implement a machine learning classification pipeline to predict breast cancer diagnosis using the Breast Cancer Wisconsin dataset. The pipeline must compare SVM, Logistic Regression, Random Forest, and XGBoost models.

## 2. Depends on
- `scikit-learn` for SVM, Logistic Regression, Random Forest, metrics.
- `xgboost` for XGBoost Classifier.
- `pandas`, `numpy`, `matplotlib`, `seaborn` for data manipulation and visualization.

## 3. Dataset
- **Source**: `sklearn.datasets.load_breast_cancer()`
- **Features**: 30 numerical features (mean, standard error, and "worst" or largest of these features computed for each cell nucleus).
- **Target**: 0 (Malignant) or 1 (Benign).

## 4. Models to Implement (`src/models.py`)
- `train_logistic_regression()`: Standard Logistic Regression.
- `train_svm()`: Support Vector Machine (RBF kernel, needs scaling).
- `train_random_forest()`: Random Forest Classifier.
- `train_xgboost()`: XGBoost Classifier.

## 5. Evaluation Metrics (`src/evaluation.py`)
- Accuracy, Precision, Recall, F1-Score.
- Confusion Matrix.
- ROC-AUC Curve.

## 6. Expected Behavior
- Data is loaded and split into training and testing sets (80/20).
- Numerical features must be scaled using `StandardScaler` (especially critical for SVM and Logistic Regression).
- All models are trained on the same training set.
- All models are evaluated on the same test set.
- A comparison summary is generated, identifying the best performing model.
- Feature importance is extracted from Tree-based models (Random Forest, XGBoost) and visualized.

## 7. Definition of Done
- [ ] `src/data_loader.py` can load the dataset and save it to `data/raw/`.
- [ ] `src/preprocessing.py` can split and scale the data, saving to `data/processed/`.
- [ ] `src/models.py` successfully trains and saves all 4 model types to `models/`.
- [ ] `src/evaluation.py` generates the required metrics and comparison plots in `visualizations/`.
- [ ] Jupyter notebooks provide an interactive, well-documented narrative of the process.
