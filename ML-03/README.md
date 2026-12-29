# ML-03 Classification — Telco Customer Churn

## Overview & Dataset
- Dataset: `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows, 21 columns)
- Target: `Churn` (Decision Tree with `max_depth=4`, `min_samples_leaf=20`, `class_weight="balanced"`)

## Project Structure
- `config.py`, `load_data.py`, `plot_data.py`, `train_model.py`, `run_proj.py`
- `data_`, `model`, `result_csv`, `result_plot`, `requirements.txt`

## How to Run
    pip install -r requirements.txt
    python run_proj.py

## Results Summary
- Accuracy: ~0.7346 | Precision: 0.5000 | Recall: ~0.8209 | F1-score: ~0.6215
- Rules: `model/decision_tree_rules.txt`
- Confusion Matrix: `result_plot/05_confusion_matrix.png`