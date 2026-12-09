
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib
from pathlib import Path

# Load the trained model
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "models" / "best_model.pkl")

# Create application window
root = tk.Tk()
root.title("AI Student Performance Predictor")
root.geometry("1000x720")
root.configure(bg="#F1F5F9")
root.minsize(850, 600)

# Configure style
style = ttk.Style()
style.theme_use("clam")
style.configure("TEntry", padding=6)
style.configure("TCombobox", padding=6)

# Application heading
tk.Label(
    root,
    text="Student Performance Predictor",
    font=("Segoe UI", 24, "bold"),
    bg="#F1F5F9",
    fg="#1E293B"
).pack(pady=(20, 5))

tk.Label(
    root,
    text="AI-Based Academic Performance Analysis",
    font=("Segoe UI", 12),
    bg="#F1F5F9",
    fg="#64748B"
).pack(pady=(0, 20))

# Main content frame
main_frame = tk.Frame(root, bg="#F1F5F9")
main_frame.pack(fill="both", expand=True, padx=25, pady=5)

main_frame.columnconfigure(0, weight=1, uniform="panel")
main_frame.columnconfigure(1, weight=1, uniform="panel")
main_frame.rowconfigure(0, weight=1)

# Student information frame
input_frame = tk.Frame(
    main_frame,
    bg="white",
    padx=15,
    pady=15
)

input_frame.grid(
    row=0,
    column=0,
    sticky="nsew",
    padx=(0, 8)
)

input_frame.columnconfigure(0, weight=1)
input_frame.columnconfigure(1, weight=1)

tk.Label(
    input_frame,
    text="Student Information",
    font=("Segoe UI", 15, "bold"),
    bg="white",
    fg="#1E293B"
).grid(
    row=0,
    column=0,
    columnspan=2,
    sticky="w",
    pady=(0, 15)
)

# Function to create input fields
def create_field(label, row, column, options=None):

    frame = tk.Frame(input_frame, bg="white")

    frame.grid(
        row=row,
        column=column,
        sticky="ew",
        padx=7,
        pady=8
    )

    tk.Label(
        frame,
        text=label,
        font=("Segoe UI", 10),
        bg="white",
        fg="#334155"
    ).pack(anchor="w", pady=(0, 5))

    if options:
        field = ttk.Combobox(
            frame,
            values=options,
            state="readonly",
            font=("Segoe UI", 10),
            width=16
        )
    else:
        field = ttk.Entry(
            frame,
            font=("Segoe UI", 10),
            width=16
        )

    field.pack(fill="x")

    return field


# Create student information fields
course_entry = create_field(
    "Course name (optional)", 1, 0
)

age_entry = create_field(
    "Student age", 1, 1
)

failures_entry = create_field(
    "Previous failures", 2, 0
)

absences_entry = create_field(
    "Number of absences", 2, 1
)

studytime_entry = create_field(
    "Weekly study time", 3, 0,
    [
        "Less than 2 hours",
        "2-5 hours",
        "5-10 hours",
        "More than 10 hours"
    ]
)

health_entry = create_field(
    "Health condition", 3, 1,
    [
        "Very Poor",
        "Poor",
        "Average",
        "Good",
        "Very Good"
    ]
)

support_entry = create_field(
    "Educational support", 4, 0,
    ["Yes", "No"]
)

internet_entry = create_field(
    "Internet access", 4, 1,
    ["Yes", "No"]
)

assessment1_entry = create_field(
    "Assessment 1 (%)", 5, 0
)

assessment2_entry = create_field(
    "Assessment 2 (%)", 5, 1
)


# Analyze predicted performance
def analyze_performance(percentage):

    if percentage >= 80:
        level = "Excellent"
        risk = "Low"

    elif percentage >= 70:
        level = "Very Good"
        risk = "Low"

    elif percentage >= 60:
        level = "Good"
        risk = "Low"

    elif percentage >= 50:
        level = "Satisfactory"
        risk = "Moderate"

    elif percentage >= 40:
        level = "Needs Improvement"
        risk = "Moderate"

    elif percentage >= 33:
        level = "Poor"
        risk = "High"

    else:
        level = "Unsatisfactory"
        risk = "High"

    outcome = "Pass" if percentage >= 33 else "Fail"

    return level, risk, outcome


# Generate personalized recommendations
def generate_recommendations(
        studytime, absences, failures, health,
        assessment1, assessment2, percentage):

    recommendations = []

    if studytime <= 2:
        recommendations.append(
            "Consider increasing your weekly study time."
        )

    if absences >= 5:
        recommendations.append(
            "Improve class attendance and reduce unnecessary absences."
        )

    if failures > 0:
        recommendations.append(
            "Review difficult topics and seek academic support."
        )

    if health <= 2:
        recommendations.append(
            "Prioritize your health and well-being."
        )

    if assessment2 < assessment1:
        recommendations.append(
            "Review the topics covered in your second assessment."
        )

    elif assessment2 > assessment1:
        recommendations.append(
            "Your assessment performance has improved. Keep it up!"
        )

    if percentage < 33:
        recommendations.append(
            "Seek additional academic support before the final assessment."
        )

    elif percentage < 40:
        recommendations.append(
            "Focus on improving your performance to reduce academic risk."
        )

    if not recommendations:
        recommendations.append(
            "Maintain your current study routine and academic performance."
        )

    return "\n\n".join(
        "- " + item for item in recommendations
    )


# Prediction function
def predict_performance():

    try:

        # Collect numerical inputs
        age = int(age_entry.get())
        failures = int(failures_entry.get())
        absences = int(absences_entry.get())

        assessment1 = float(assessment1_entry.get())
        assessment2 = float(assessment2_entry.get())

        # Validate inputs
        if not 15 <= age <= 50:
            raise ValueError(
                "Age must be between 15 and 50."
            )

        if failures < 0:
            raise ValueError(
                "Previous failures cannot be negative."
            )

        if not 0 <= absences <= 75:
            raise ValueError(
                "Absences must be between 0 and 75."
            )

        if not 0 <= assessment1 <= 100:
            raise ValueError(
                "Assessment 1 must be between 0 and 100."
            )

        if not 0 <= assessment2 <= 100:
            raise ValueError(
                "Assessment 2 must be between 0 and 100."
            )

        # Convert study time to numerical values
        studytime_map = {
            "Less than 2 hours": 1,
            "2-5 hours": 2,
            "5-10 hours": 3,
            "More than 10 hours": 4
        }

        # Convert health condition
        health_map = {
            "Very Poor": 1,
            "Poor": 2,
            "Average": 3,
            "Good": 4,
            "Very Good": 5
        }

        # Convert Yes/No values
        yes_no_map = {
            "Yes": 1,
            "No": 0
        }

        studytime = studytime_map[
            studytime_entry.get()
        ]

        health = health_map[
            health_entry.get()
        ]

        schoolsup = yes_no_map[
            support_entry.get()
        ]

        internet = yes_no_map[
            internet_entry.get()
        ]

        # Convert percentages to dataset scale
        G1 = assessment1 / 5
        G2 = assessment2 / 5

        # Prepare student data
        student_data = pd.DataFrame([{
            "age": age,
            "studytime": studytime,
            "failures": min(failures, 3),
            "absences": absences,
            "schoolsup": schoolsup,
            "internet": internet,
            "health": health,
            "G1": G1,
            "G2": G2
        }])

        # Generate AI prediction
        prediction = model.predict(student_data)[0]

        # Convert prediction to percentage
        final_percentage = round(
            max(0, min(100, prediction * 5)), 2
        )

        # Analyze performance
        level, risk, outcome = analyze_performance(
            final_percentage
        )

        # Select result color
        if risk == "Low":
            color = "#16A34A"

        elif risk == "Moderate":
            color = "#D97706"

        else:
            color = "#DC2626"

        # Display course name
        course_name = course_entry.get().strip()

        course_label.config(
            text=course_name if course_name else "Selected Course"
        )

        # Display predicted percentage
        result_label.config(
            text=f"{final_percentage:.2f}%",
            fg=color
        )

        # Update progress bar
        progress_bar["value"] = final_percentage

        # Display performance level
        level_label.config(
            text=f"Performance: {level}",
            fg=color
        )

        # Display outcome
        outcome_label.config(
            text=f"Predicted Outcome: {outcome}",
            fg="#16A34A" if outcome == "Pass" else "#DC2626"
        )

        # Display academic risk
        risk_label.config(
            text=f"Academic Risk: {risk}",
            fg=color
        )

        # Generate recommendations
        recommendations = generate_recommendations(
            studytime,
            absences,
            failures,
            health,
            assessment1,
            assessment2,
            final_percentage
        )

        recommendation_label.config(
            text=recommendations
        )

    except ValueError as error:

        messagebox.showerror(
            "Invalid Input",
            str(error)
        )

    except KeyError:

        messagebox.showerror(
            "Missing Information",
            "Please select an option from every dropdown."
        )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )


# Reset function
def reset_fields():

    entries = [
        course_entry,
        age_entry,
        failures_entry,
        absences_entry,
        assessment1_entry,
        assessment2_entry
    ]

    for entry in entries:
        entry.delete(0, tk.END)

    dropdowns = [
        studytime_entry,
        health_entry,
        support_entry,
        internet_entry
    ]

    for dropdown in dropdowns:
        dropdown.set("")

    course_label.config(
        text="Selected Course"
    )

    result_label.config(
        text="--%",
        fg="#2563EB"
    )

    progress_bar["value"] = 0

    level_label.config(
        text="Performance: --",
        fg="#334155"
    )

    outcome_label.config(
        text="Predicted Outcome: --",
        fg="#334155"
    )

    risk_label.config(
        text="Academic Risk: --",
        fg="#334155"
    )

    recommendation_label.config(
        text="Enter student information to receive recommendations."
    )


# Button frame
button_frame = tk.Frame(
    input_frame,
    bg="white"
)

button_frame.grid(
    row=6,
    column=0,
    columnspan=2,
    sticky="ew",
    pady=20
)

button_frame.columnconfigure(0, weight=1)
button_frame.columnconfigure(1, weight=1)

# Predict button
tk.Button(
    button_frame,
    text="Predict Performance",
    command=predict_performance,
    font=("Segoe UI", 10, "bold"),
    bg="#2563EB",
    fg="white",
    activebackground="#1D4ED8",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    pady=10
).grid(
    row=0,
    column=0,
    sticky="ew",
    padx=5
)

# Reset button
tk.Button(
    button_frame,
    text="Reset Fields",
    command=reset_fields,
    font=("Segoe UI", 10, "bold"),
    bg="#E2E8F0",
    fg="#334155",
    relief="flat",
    cursor="hand2",
    pady=10
).grid(
    row=0,
    column=1,
    sticky="ew",
    padx=5
)

# Input information
tk.Label(
    input_frame,
    text="Enter both assessment grades as percentages (0-100).",
    font=("Segoe UI", 9),
    bg="white",
    fg="#64748B",
    wraplength=380,
    justify="left"
).grid(
    row=7,
    column=0,
    columnspan=2,
    sticky="w",
    padx=7
)

# Prediction results frame
result_frame = tk.Frame(
    main_frame,
    bg="white",
    padx=20,
    pady=15
)

result_frame.grid(
    row=0,
    column=1,
    sticky="nsew",
    padx=(8, 0)
)

tk.Label(
    result_frame,
    text="Prediction Results",
    font=("Segoe UI", 15, "bold"),
    bg="white",
    fg="#1E293B"
).pack(pady=(0, 8))

# Display course name
course_label = tk.Label(
    result_frame,
    text="Selected Course",
    font=("Segoe UI", 11),
    bg="white",
    fg="#64748B",
    wraplength=350
)

course_label.pack(pady=3)

# Predicted percentage
result_label = tk.Label(
    result_frame,
    text="--%",
    font=("Segoe UI", 38, "bold"),
    bg="white",
    fg="#2563EB"
)

result_label.pack(pady=5)

# Progress bar
style.configure(
    "Prediction.Horizontal.TProgressbar",
    troughcolor="#E2E8F0",
    background="#2563EB",
    thickness=12
)

progress_bar = ttk.Progressbar(
    result_frame,
    style="Prediction.Horizontal.TProgressbar",
    orient="horizontal",
    mode="determinate",
    maximum=100
)

progress_bar.pack(
    fill="x",
    padx=15,
    pady=(0, 15)
)

# Performance level
level_label = tk.Label(
    result_frame,
    text="Performance: --",
    font=("Segoe UI", 12, "bold"),
    bg="white",
    fg="#334155"
)

level_label.pack(pady=3)

# Predicted outcome
outcome_label = tk.Label(
    result_frame,
    text="Predicted Outcome: --",
    font=("Segoe UI", 11),
    bg="white",
    fg="#334155"
)

outcome_label.pack(pady=3)

# Academic risk
risk_label = tk.Label(
    result_frame,
    text="Academic Risk: --",
    font=("Segoe UI", 11),
    bg="white",
    fg="#334155"
)

risk_label.pack(pady=3)

# Separator
ttk.Separator(
    result_frame,
    orient="horizontal"
).pack(fill="x", pady=15)

# Recommendations heading
tk.Label(
    result_frame,
    text="Personalized Recommendations",
    font=("Segoe UI", 12, "bold"),
    bg="white",
    fg="#1E293B"
).pack(pady=(0, 10))

# Recommendations text
recommendation_label = tk.Label(
    result_frame,
    text="Enter student information to receive recommendations.",
    font=("Segoe UI", 10),
    bg="white",
    fg="#475569",
    wraplength=350,
    justify="left"
)

recommendation_label.pack(
    fill="x",
    anchor="w",
    pady=5
)

# Model status
tk.Label(
    root,
    text="Random Forest Regressor | R2 Score: 0.8527 | Model Loaded",
    font=("Segoe UI", 10),
    bg="#F1F5F9",
    fg="#16A34A"
).pack(pady=8)

# Disclaimer
tk.Label(
    root,
    text="Educational prototype. Predictions are estimates, not guaranteed academic results.",
    font=("Segoe UI", 9),
    bg="#F1F5F9",
    fg="#64748B"
).pack(pady=(0, 8))

# Start application
root.mainloop()
