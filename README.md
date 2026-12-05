# AI-Powered Student Performance Prediction System

A terminal-based machine-learning project that classifies student performance as **Good Performance**, **Average Performance**, or **Needs Improvement** using attendance, daily study hours, previous marks, assignment completion and classroom participation.

## Requirements
- Python 3.10+
- Packages in `requirements.txt`

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python create_sample_dataset.py
```

## Run
```bash
python main.py eda
python main.py train
python main.py predict
```
Or run the full EDA + training workflow:
```bash
python main.py all
```

## Methodology
1. Load CSV data with Pandas; remove duplicate records and coerce numeric fields.
2. Impute missing feature values with the median and scale numeric features.
3. Split data into 80% training and 20% testing (stratified).
4. Train Logistic Regression, Decision Tree and Random Forest.
5. Compare accuracy, weighted precision, weighted recall, weighted F1 and 5-fold CV weighted F1.
6. Save the model with the best test weighted F1 using Joblib.
7. Use the saved pipeline for terminal predictions and rule-based study suggestions.

## Dataset note
`create_sample_dataset.py` creates **synthetic demonstration data** so the application can be run immediately. It is not a public real-world student dataset and its evaluation scores are not evidence of real-world performance. Before final submission, replace it with a publicly available, appropriately licensed student performance CSV, document its exact source and usage terms, and rerun EDA/training. One possible source to investigate is the UCI Student Performance dataset.

## Outputs
- `reports/figures/`: EDA charts
- `reports/model_comparison.csv`: comparison metrics
- `reports/evaluation.json`: best model and metrics
- `models/best_student_model.joblib`: trained model

## Limitations
The demo labels are generated from a synthetic scoring rule. Predictions are educational demonstrations, not official academic decisions. The model should be validated on a representative real dataset before practical use.
