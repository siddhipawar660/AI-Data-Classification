
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
data = pd.read_csv("dataset/data.csv")

print("Dataset Loaded Successfully!")
print(data.head())

# Select target column
target_column = "category"

if target_column not in data.columns:
    raise ValueError("Dataset must contain 'category' column!")

# Separate features and target
X = data.drop(columns=[target_column])
y = data[target_column]

# Convert categorical features
X = pd.get_dummies(X)

# Handle missing values
imputer = SimpleImputer(strategy="median")
X = imputer.fit_transform(X)

# Encode target labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/classification_model.pkl")
joblib.dump(imputer, "models/imputer.pkl")
joblib.dump(encoder, "models/encoder.pkl")
joblib.dump(list(pd.get_dummies(
    data.drop(columns=[target_column])
).columns), "models/features.pkl")

print("\nModel Saved Successfully!")
