from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from src.preprocessing import load_dataset, split_data, make_preprocessor

def train():
    df = load_dataset()
    X_train, X_test, y_train, y_test = split_data(df)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")
    }
    results, fitted = [], {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_weighted")
        row = {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision_weighted": precision_score(y_test, pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y_test, pred, average="weighted", zero_division=0),
            "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
            "cv_f1_mean": cv.mean()
        }
        results.append(row)
        fitted[name] = pipe
        print("\n", name, "\n", classification_report(y_test, pred, zero_division=0))
        print("Confusion matrix:\n", confusion_matrix(y_test, pred, labels=pipe.classes_))
    best = max(results, key=lambda x: x["f1_weighted"])
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    joblib.dump(fitted[best["model"]], "models/best_student_model.joblib")
    pd.DataFrame(results).to_csv("reports/model_comparison.csv", index=False)
    Path("reports/evaluation.json").write_text(json.dumps({"best_model": best, "all_models": results}, indent=2))
    print(f"\nBest model: {best['model']} (weighted F1={best['f1_weighted']:.3f})")
    print("Saved model to models/best_student_model.joblib")

if __name__ == "__main__":
    train()
