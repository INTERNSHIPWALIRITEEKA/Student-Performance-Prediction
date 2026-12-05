from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from src.preprocessing import load_dataset

def run_eda():
    df = load_dataset()
    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="performance", order=["Needs Improvement", "Average Performance", "Good Performance"])
    plt.title("Student Performance Categories")
    plt.tight_layout()
    plt.savefig(out / "performance_categories.png")
    plt.close()
    plt.figure(figsize=(8, 5))
    sns.heatmap(df.select_dtypes("number").corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation")
    plt.tight_layout()
    plt.savefig(out / "feature_correlation.png")
    plt.close()
    print(f"EDA charts saved in {out}")
