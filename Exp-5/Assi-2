
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Create Dataset
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 5, 7, 9],
    "Attendance": [40, 45, 50, 55, 60, 65, 75, 85, 50, 70, 80, 90],
    "Result": [0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# 2. Separate Features and Target
X = df[["Study_Hours", "Attendance"]]
y = df["Result"]

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 4. Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# 6. Prediction
y_pred = model.predict(X_test)

# 7. Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))

# 8. Predict for a New Student
new_student = [[6, 75]]
new_student = scaler.transform(new_student)

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("Student Result: Pass")
else:
    print("Student Result: Fail")
