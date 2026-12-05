# Project Report: AI-Powered Student Performance Prediction System

## 1. Introduction
This project demonstrates a terminal-based machine-learning workflow for estimating student performance categories from academic and engagement indicators.

## 2. Problem Statement and Objectives
The system uses attendance, study hours, previous marks, assignment completion and classroom participation to classify a student as Good Performance, Average Performance or Needs Improvement.

Objectives:
- Prepare and validate structured CSV data.
- Explore patterns through visualizations.
- Compare three classification algorithms.
- Evaluate models with standard classification metrics.
- Save the selected model and provide terminal predictions with suggestions.

## 3. Methodology
Data is loaded using Pandas. Duplicate rows are removed; numeric inputs are converted safely. A scikit-learn pipeline imputes missing values using the median and scales numeric features. Data is split into 80% training and 20% testing with stratification. Logistic Regression, Decision Tree and Random Forest are compared. Five-fold cross-validation is also reported.

## 4. Dataset
The included generator creates synthetic demonstration data. Replace it with a public CSV dataset before claiming external-data validation. Record the dataset source, licence and preprocessing decisions in this section.

## 5. Implementation
- `src/preprocessing.py`: data loading, cleaning and preprocessing.
- `src/eda.py`: category and correlation visualizations.
- `src/train_model.py`: model training and evaluation.
- `src/prediction.py`: interactive terminal prediction.
- `main.py`: command-line entry point.

## 6. Model Evaluation
Run `python main.py train`. The actual metrics are written to `reports/model_comparison.csv` and `reports/evaluation.json`. Insert the measured results and discuss the confusion matrix here. Do not invent or pre-fill performance scores.

## 7. Sample Execution
Run `python main.py predict` after training. Enter attendance, study hours, previous marks, assignment completion and classroom participation when prompted. The program prints the predicted category and suggestions.

## 8. Limitations
Synthetic demonstration data cannot establish real-world predictive performance. The model is sensitive to the quality and representativeness of the dataset.

## 9. Conclusion and Future Enhancements
The project demonstrates a complete introductory classification pipeline. Future work can include a larger real-world dataset, fairness checks, richer features, and periodic model validation.
