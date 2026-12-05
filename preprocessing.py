from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["attendance", "study_hours", "previous_marks",
            "assignment_completion", "classroom_participation"]
TARGET = "performance"

def load_dataset(path="dataset/student_performance.csv"):
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET] = df[TARGET].astype(str).str.strip()
    df = df.dropna(subset=[TARGET])
    return df

def split_data(df):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

def make_preprocessor():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    return ColumnTransformer([("numeric", numeric, FEATURES)])
