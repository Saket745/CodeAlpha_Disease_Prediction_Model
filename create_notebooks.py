import json
import os

def create_notebook(filename, cells_data):
    cells = []
    for cell_type, source in cells_data:
        cell = {
            "cell_type": cell_type,
            "metadata": {},
            "source": [line + "\n" if i < len(source.split('\n')) - 1 else line for i, line in enumerate(source.split('\n'))]
        }
        if cell_type == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cells.append(cell)
        
    nb = {
        "cells": cells,
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 4
    }
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Created notebook: {filename}")

notebooks_dir = os.path.join(os.path.dirname(__file__), "notebooks")
os.makedirs(notebooks_dir, exist_ok=True)

# --- Notebook 1: EDA and Preprocessing ---
cells_1 = [
    ("markdown", "# 01 - Exploratory Data Analysis & Preprocessing\n\nIn this notebook, we load the Breast Cancer dataset, perform EDA, and prepare the data for modeling."),
    ("code", "import sys\nimport os\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\n# Add project root to path\nsys.path.append(os.path.abspath('..'))\n\nfrom src.data_loader import load_data\nfrom src.preprocessing import preprocess_data"),
    ("markdown", "## 1. Load Data"),
    ("code", "raw_data_path = os.path.join('..', 'data', 'raw', 'breast_cancer.csv')\ndf = load_data(save_path=raw_data_path)\ndf.head()"),
    ("markdown", "## 2. Basic EDA"),
    ("code", "df.info()"),
    ("code", "df.describe()"),
    ("code", "plt.figure(figsize=(6, 4))\nsns.countplot(data=df, x='target')\nplt.title('Target Distribution (0 = Malignant, 1 = Benign)')\nplt.show()"),
    ("markdown", "## 3. Preprocessing (Scaling & Splitting)"),
    ("code", "processed_data_dir = os.path.join('..', 'data', 'processed')\nX_train, X_test, y_train, y_test, scaler = preprocess_data(\n    df, \n    test_size=0.2, \n    random_state=42,\n    save_dir=processed_data_dir\n)\n\ndisplay(X_train.head())")
]
create_notebook(os.path.join(notebooks_dir, "01_EDA_and_Preprocessing.ipynb"), cells_1)

# --- Notebook 2: Model Training and Evaluation ---
cells_2 = [
    ("markdown", "# 02 - Model Training & Evaluation\n\nWe will train SVM, Logistic Regression, Random Forest, and XGBoost models, and compare their performance."),
    ("code", "import sys\nimport os\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\n# Add project root to path\nsys.path.append(os.path.abspath('..'))\n\nfrom src.models import train_logistic_regression, train_svm, train_random_forest, train_xgboost, save_model\nfrom src.evaluation import evaluate_model, plot_confusion_matrix, plot_roc_curves"),
    ("markdown", "## 1. Load Processed Data"),
    ("code", "train_df = pd.read_csv(os.path.join('..', 'data', 'processed', 'train.csv'))\ntest_df = pd.read_csv(os.path.join('..', 'data', 'processed', 'test.csv'))\n\nX_train = train_df.drop(columns=['target'])\ny_train = train_df['target']\nX_test = test_df.drop(columns=['target'])\ny_test = test_df['target']"),
    ("markdown", "## 2. Train Models"),
    ("code", "models = {\n    'Logistic Regression': train_logistic_regression(X_train, y_train),\n    'SVM': train_svm(X_train, y_train),\n    'Random Forest': train_random_forest(X_train, y_train),\n    'XGBoost': train_xgboost(X_train, y_train)\n}\n\nmodels_dir = os.path.join('..', 'models')\nfor name, model in models.items():\n    save_model(model, name.replace(' ', '_').lower(), models_dir)"),
    ("markdown", "## 3. Evaluate Models"),
    ("code", "results = []\n\nvisualizations_dir = os.path.join('..', 'visualizations')\nos.makedirs(visualizations_dir, exist_ok=True)\n\nfor name, model in models.items():\n    y_pred = model.predict(X_test)\n    if hasattr(model, 'predict_proba'):\n        y_prob = model.predict_proba(X_test)[:, 1]\n    else:\n        y_prob = model.decision_function(X_test)\n        \n    metrics = evaluate_model(y_test, y_pred, y_prob)\n    metrics['Model'] = name\n    results.append(metrics)\n    \n    # Plot confusion matrix\n    cm_path = os.path.join(visualizations_dir, f'cm_{name.replace(\" \", \"_\").lower()}.png')\n    plot_confusion_matrix(y_test, y_pred, name, save_path=cm_path)\n\nresults_df = pd.DataFrame(results).set_index('Model')\ndisplay(results_df)"),
    ("markdown", "## 4. Compare ROC Curves"),
    ("code", "roc_path = os.path.join(visualizations_dir, 'roc_curves_comparison.png')\nplot_roc_curves(models, X_test, y_test, save_path=roc_path)")
]
create_notebook(os.path.join(notebooks_dir, "02_Model_Training_and_Evaluation.ipynb"), cells_2)

# --- Notebook 3: Feature Importance ---
cells_3 = [
    ("markdown", "# 03 - Feature Importance\n\nWe will analyze which features are most important for making predictions using our tree-based models."),
    ("code", "import sys\nimport os\nimport pandas as pd\nimport joblib\nimport matplotlib.pyplot as plt\n\n# Add project root to path\nsys.path.append(os.path.abspath('..'))\n\nfrom src.evaluation import plot_feature_importance"),
    ("markdown", "## 1. Load Data and Models"),
    ("code", "train_df = pd.read_csv(os.path.join('..', 'data', 'processed', 'train.csv'))\nfeature_names = train_df.drop(columns=['target']).columns.tolist()\n\nrf_model = joblib.load(os.path.join('..', 'models', 'random_forest.joblib'))\nxgboost_model = joblib.load(os.path.join('..', 'models', 'xgboost.joblib'))"),
    ("markdown", "## 2. Feature Importance Analysis"),
    ("code", "visualizations_dir = os.path.join('..', 'visualizations')\nos.makedirs(visualizations_dir, exist_ok=True)\n\n# Random Forest\nrf_path = os.path.join(visualizations_dir, 'feature_importance_rf.png')\nplot_feature_importance(rf_model, feature_names, 'Random Forest', top_n=15, save_path=rf_path)\n\n# XGBoost\nxgb_path = os.path.join(visualizations_dir, 'feature_importance_xgboost.png')\nplot_feature_importance(xgboost_model, feature_names, 'XGBoost', top_n=15, save_path=xgb_path)")
]
create_notebook(os.path.join(notebooks_dir, "03_Feature_Importance.ipynb"), cells_3)
