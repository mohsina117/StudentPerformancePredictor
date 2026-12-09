import joblib
import pandas as pd
from pathlib import Path
from collections import Counter

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "models" / "best_model.pkl")

# Get feature names
features = model.feature_names_in_

# Find age-related conditions
age_index = list(features).index("age")
age_thresholds = []

for estimator in model.estimators_:
    tree = estimator.tree_

    for i in range(tree.node_count):
        if tree.feature[i] == age_index:
            age_thresholds.append(tree.threshold[i])

# Display age-related conditions
print("Age-related conditions in Random Forest:")

for threshold, count in sorted(Counter(age_thresholds).items()):
    print(f"Age <= {threshold}: {count} occurrences")

print("\nTotal age-related conditions:", len(age_thresholds))

# Display importance of all features
importance = pd.DataFrame({
    "Feature": features,
    "Importance (%)": model.feature_importances_ * 100
})

importance = importance.sort_values(
    by="Importance (%)",
    ascending=False
)

print("\nFeature Importance:")
print(importance.round(4).to_string(index=False))