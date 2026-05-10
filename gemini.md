# Disease Prediction Model — CodeAlpha ML Internship (Task 2)

## Project
- **Goal:** Predict breast cancer diagnosis (Malignant/Benign) using ML classification.
- **Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset (UCI/OpenML) — 569 records, 30 features.
- **Target:** `target` column (0=Malignant, 1=Benign).
- **Stack:** Python, scikit-learn, xgboost, pandas, numpy, matplotlib, seaborn.

## Architecture
- `.gemini/specs/` → Spec-driven development documents.
- `notebooks/` → Jupyter .ipynb files.
- `src/` → Reusable Python modules (data_loader, preprocessing, models, evaluation).
- `data/raw/` → NEVER modify original CSV/data.
- `data/processed/` → Write all transformed data here.
- `models/` → Saved with joblib.
- `visualizations/` → All plots saved as PNG.

## Commands
- **Install:** `pip install -r requirements.txt`
- **Run notebook:** `jupyter notebook`
- **Activate venv:** `.\venv\Scripts\activate`

## Coding Rules
- `snake_case` for all functions and variables.
- Docstrings on every function (Google style).
- Type hints on function signatures.
- Print shapes before/after every transformation.
- Use `random_state=42` for all reproducibility.

## Anti-Patterns
- NEVER use `from sklearn import *` — always import specific modules.
- NEVER modify files in `data/raw/`.
- NEVER train on test data.
- NEVER skip the train/test split before scaling.
- NEVER hardcode file paths — use `os.path.join()`.
