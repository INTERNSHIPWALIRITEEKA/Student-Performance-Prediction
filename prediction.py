import joblib
import pandas as pd

def predict_student():
    model = joblib.load("models/best_student_model.joblib")
    print("\nEnter student details. Use values within the stated ranges.")
    prompts = [
        ("attendance", "Attendance percentage (0-100): ", 0, 100),
        ("study_hours", "Daily study hours (0-16): ", 0, 16),
        ("previous_marks", "Previous exam marks (0-100): ", 0, 100),
        ("assignment_completion", "Assignment completion percentage (0-100): ", 0, 100),
        ("classroom_participation", "Classroom participation (0-100): ", 0, 100)
    ]
    values = {}
    for key, prompt, low, high in prompts:
        while True:
            try:
                value = float(input(prompt))
                if not low <= value <= high:
                    raise ValueError
                values[key] = value
                break
            except ValueError:
                print(f"Please enter a number from {low} to {high}.")
    row = pd.DataFrame([values])
    prediction = model.predict(row)[0]
    print("\nPredicted academic category:", prediction)
    suggestions = []
    if values["attendance"] < 75: suggestions.append("Improve attendance and attend classes regularly.")
    if values["study_hours"] < 2: suggestions.append("Build a consistent daily study routine.")
    if values["previous_marks"] < 50: suggestions.append("Revise fundamentals and practise previous questions.")
    if values["assignment_completion"] < 80: suggestions.append("Complete and submit assignments on time.")
    if values["classroom_participation"] < 50: suggestions.append("Ask questions and participate in classroom activities.")
    if suggestions:
        print("Suggestions:")
        for item in suggestions: print("-", item)
    else:
        print("Keep maintaining these positive study habits.")
