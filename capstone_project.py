# Install libraries (run once in terminal)
# pip install pandas numpy matplotlib seaborn scikit-learn joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import joblib


# Load Dataset
df = pd.read_csv("HR_comma_sep.csv")

print(df.head())

stayed = df[df['left'] == 0].shape[0]
left_emp = df[df['left'] == 1].shape[0]

print("Employees Stayed:", stayed)
print("Employees Left:", left_emp)

sns.countplot(x='left', data=df)

plt.title("Employee Attrition")

plt.xlabel("Left (0 = Stayed, 1 = Left)")
plt.ylabel("Number of Employees")

plt.show()


# Dataset info
print(df.info())


# Encode categorical columns
le = LabelEncoder()

df['Department'] = le.fit_transform(df['Department'])
df['salary'] = le.fit_transform(df['salary'])


# Features and Target
X = df.drop('left', axis=1)
y = df['left']


# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Logistic Regression Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)


# Prediction
y_pred = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
plt.show()


# Classification Report
print(classification_report(y_test, y_pred))


# Save model
joblib.dump(model,"employee_attrition_model.pkl")

print("Model saved successfully")