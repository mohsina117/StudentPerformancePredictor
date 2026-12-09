
from preprocessing import X_train, X_test, y_train, y_test
from sklearn.tree import DecisionTreeRegressor

# Create the Decision Tree model
dt_model = DecisionTreeRegressor(
    max_depth=5,
    random_state=42
)

# Train the model
dt_model.fit(X_train, y_train)

# Make predictions
dt_predictions = dt_model.predict(X_test)

# Display results in percentages
print("\nDecision Tree Model")
print("Training completed successfully!")

print("\nFirst 10 predicted grades (%):")
print(dt_predictions[:10] * 5)

print("\nFirst 10 actual grades (%):")
print(y_test.iloc[:10].values * 5)




from sklearn.ensemble import RandomForestRegressor

# Create the Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the model
rf_model.fit(X_train, y_train)

# Make predictions
rf_predictions = rf_model.predict(X_test)

# Display results
print("\nRandom Forest Model")
print("Training completed successfully!")

print("\nFirst 10 predicted grades (%):")
print(rf_predictions[:10] * 5)

print("\nFirst 10 actual grades (%):")
print(y_test.iloc[:10].values * 5)




from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Create the KNN model with feature scaling
knn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsRegressor(n_neighbors=5))
])

# Train the model
knn_model.fit(X_train, y_train)

# Make predictions
knn_predictions = knn_model.predict(X_test)

# Display results
print("\nKNN Model")
print("Training completed successfully!")

print("\nFirst 10 predicted grades (%):")
print(knn_predictions[:10] * 5)

print("\nFirst 10 actual grades (%):")
print(y_test.iloc[:10].values * 5)





from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np
import pandas as pd

# Function to evaluate a model
def evaluate_model(name, predictions):
    mae = mean_absolute_error(y_test, predictions) * 5
    rmse = np.sqrt(mean_squared_error(y_test, predictions)) * 5
    r2 = r2_score(y_test, predictions)

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }

# Evaluate all three models
results = [
    evaluate_model("Decision Tree", dt_predictions),
    evaluate_model("Random Forest", rf_predictions),
    evaluate_model("KNN", knn_predictions)
]

# Create comparison table
results_df = pd.DataFrame(results)

print("\nModel Performance Comparison:")
print(results_df.round(4).to_string(index=False))

# Identify the model with the lowest RMSE
best_model_name = results_df.loc[
    results_df["RMSE"].idxmin(), "Model"
]

print("\nBest Performing Model:", best_model_name)





import matplotlib.pyplot as plt

# Compare MAE and RMSE
results_df.plot(
    x="Model",
    y=["MAE", "RMSE"],
    kind="bar",
    color=["skyblue", "orange"],
    figsize=(9, 5)
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Error (Percentage Points)")
plt.xlabel("Machine Learning Models")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Compare R2 scores
plt.figure(figsize=(8, 5))
plt.bar(
    results_df["Model"],
    results_df["R2 Score"],
    color=["royalblue", "seagreen", "coral"]
)

plt.title("R2 Score Comparison")
plt.ylabel("R2 Score")
plt.xlabel("Machine Learning Models")
plt.tight_layout()
plt.show()






import joblib
import os

# Create models directory if it does not exist
os.makedirs("models", exist_ok=True)

# Store all trained models
trained_models = {
    "Decision Tree": dt_model,
    "Random Forest": rf_model,
    "KNN": knn_model
}

# Select the best-performing model
best_model = trained_models[best_model_name]

# Save the best model
joblib.dump(best_model, "models/best_model.pkl")

print("\nBest model:", best_model_name)
print("Model saved successfully!")
print("Location: models/best_model.pkl")



