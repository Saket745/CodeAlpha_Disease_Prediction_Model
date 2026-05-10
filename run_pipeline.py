import sys
import os
import pandas as pd

# Add project root to path
sys.path.append(os.path.abspath('.'))

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.models import train_logistic_regression, train_svm, train_random_forest, train_xgboost, save_model
from src.evaluation import evaluate_model, plot_confusion_matrix, plot_roc_curves, plot_feature_importance

def main():
    print("--- Phase 1: Data Loading ---")
    raw_data_path = os.path.join('data', 'raw', 'breast_cancer.csv')
    df = load_data(save_path=raw_data_path)
    
    print("\\n--- Phase 2: Preprocessing ---")
    processed_data_dir = os.path.join('data', 'processed')
    X_train, X_test, y_train, y_test, scaler = preprocess_data(
        df, test_size=0.2, random_state=42, save_dir=processed_data_dir
    )
    
    print("\\n--- Phase 3: Model Training ---")
    models = {
        'Logistic Regression': train_logistic_regression(X_train, y_train),
        'SVM': train_svm(X_train, y_train),
        'Random Forest': train_random_forest(X_train, y_train),
        'XGBoost': train_xgboost(X_train, y_train)
    }
    
    models_dir = os.path.join('models')
    for name, model in models.items():
        save_model(model, name.replace(' ', '_').lower(), models_dir)
        
    print("\\n--- Phase 4: Evaluation & Visualizations ---")
    results = []
    visualizations_dir = os.path.join('visualizations')
    os.makedirs(visualizations_dir, exist_ok=True)
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.decision_function(X_test)
            
        metrics = evaluate_model(y_test, y_pred, y_prob)
        metrics['Model'] = name
        results.append(metrics)
        
        cm_path = os.path.join(visualizations_dir, f'cm_{name.replace(" ", "_").lower()}.png')
        plot_confusion_matrix(y_test, y_pred, name, save_path=cm_path)
        
    results_df = pd.DataFrame(results).set_index('Model')
    print("\\nEvaluation Results:")
    print(results_df)
    
    roc_path = os.path.join(visualizations_dir, 'roc_curves_comparison.png')
    plot_roc_curves(models, X_test, y_test, save_path=roc_path)
    
    # Feature Importance
    feature_names = X_train.columns.tolist()
    rf_path = os.path.join(visualizations_dir, 'feature_importance_rf.png')
    plot_feature_importance(models['Random Forest'], feature_names, 'Random Forest', top_n=15, save_path=rf_path)
    
    xgb_path = os.path.join(visualizations_dir, 'feature_importance_xgboost.png')
    plot_feature_importance(models['XGBoost'], feature_names, 'XGBoost', top_n=15, save_path=xgb_path)
    
    print("\\nPipeline executed successfully!")

if __name__ == "__main__":
    main()
