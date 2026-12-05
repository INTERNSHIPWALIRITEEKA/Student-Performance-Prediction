import argparse
from pathlib import Path
from src.train_model import train
from src.eda import run_eda
from src.prediction import predict_student

def main():
    parser = argparse.ArgumentParser(description="AI-Powered Student Performance Prediction System")
    parser.add_argument("action", choices=["setup-data", "eda", "train", "predict", "all"],
                        help="Choose an application action")
    args = parser.parse_args()
    if args.action in ("setup-data", "all") and not Path("dataset/student_performance.csv").exists():
        print("Dataset missing. Run: python create_sample_dataset.py")
        return
    if args.action in ("eda", "all"): run_eda()
    if args.action in ("train", "all"): train()
    if args.action == "predict":
        if not Path("models/best_student_model.joblib").exists():
            print("Model not found. First run: python main.py train")
        else: predict_student()

if __name__ == "__main__":
    main()
