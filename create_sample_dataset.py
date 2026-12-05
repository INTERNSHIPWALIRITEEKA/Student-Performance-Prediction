from pathlib import Path
import numpy as np
import pandas as pd

# Reproducible DEMONSTRATION data only; replace with a properly cited public dataset for final evaluation.
rng = np.random.default_rng(42)
n = 450
attendance = rng.uniform(35, 100, n)
study = rng.uniform(0, 8, n)
marks = rng.uniform(25, 95, n)
assignments = rng.uniform(20, 100, n)
participation = rng.uniform(10, 100, n)
score = 0.25*attendance + 5.0*study + 0.35*marks + 0.15*assignments + 0.10*participation + rng.normal(0, 8, n)
labels = np.where(score >= 75, "Good Performance",
         np.where(score >= 55, "Average Performance", "Needs Improvement"))
df = pd.DataFrame({
    "attendance": attendance.round(1), "study_hours": study.round(1),
    "previous_marks": marks.round(1), "assignment_completion": assignments.round(1),
    "classroom_participation": participation.round(1), "performance": labels
})
Path("dataset").mkdir(exist_ok=True)
df.to_csv("dataset/student_performance.csv", index=False)
print("Created 450-row synthetic demonstration dataset at dataset/student_performance.csv")
