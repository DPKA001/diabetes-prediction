
# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("diabetes.csv")

# Display first 5 rows
print(data.head())

# Display dataset information
print(data.info())

# Display dataset shape
print("Dataset Shape:", data.shape)

# Check missing values
print("Missing Values:")
print(data.isnull().sum())

# Check duplicate rows
print("Duplicates:", data.duplicated().sum())

# Remove duplicate rows
data = data.drop_duplicates()

# Replace invalid zero values with median
cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in cols:
    data[col] = data[col].replace(0, data[col].median())

print("Data Cleaning Completed!")

# Dataset statistics
print(data.describe())

# Diabetes distribution
sns.countplot(x='Outcome', data=data)
plt.title("Diabetes Distribution")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation")
plt.show()

from sklearn.model_selection import train_test_split

X = data.drop('Outcome', axis=1)
y = data['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Model Training Completed!")

y_pred = model.predict(X_test)

print("Predictions:")
print(y_pred)

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))

# Example patient data
patient = [[2, 120, 70, 25, 80, 28.5, 0.5, 30]]

prediction = model.predict(patient)

if prediction[0] == 1:
    print("Prediction: Diabetes detected")
else:
    print("Prediction: No diabetes detected")
