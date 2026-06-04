import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("student_data.csv")

# Features and Target
X = data[["StudyHours", "Attendance", "PreviousScore"]]
y = data["Result"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# Prediction
prediction = model.predict([[5, 80, 65]])
print("Prediction:", prediction[0])