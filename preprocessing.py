
import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# Select input features
features = [
    "age",
    "studytime",
    "failures",
    "absences",
    "schoolsup",
    "internet",
    "health",
    "G1",
    "G2"
]

# Separate input features and target
X = df[features].copy()
y = df["G3"]

# Convert categorical values into numbers
X["schoolsup"] = X["schoolsup"].map({"yes": 1, "no": 0})
X["internet"] = X["internet"].map({"yes": 1, "no": 0})

# Display processed data
print("Input features:")
print(X.head())

print("\nTarget variable:")
print(y.head())

# Check the processed dataset
print("\nInput shape:", X.shape)
print("Target shape:", y.shape)
print("Missing input values:", X.isnull().sum().sum())
print("Missing target values:", y.isnull().sum())




from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Display training and testing data sizes
print("\nTraining and Testing Data:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

