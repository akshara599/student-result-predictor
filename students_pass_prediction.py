import pandas as pd

# Load dataset
df = pd.read_csv("students.csv")

print(df.head())

# Encoding Yes/No column
df['internet_access'] = df['internet_access'].map({
    'Yes': 1,
    'No': 0
})

# Encoding target column
df['result'] = df['result'].map({
    'Pass': 1,
    'Fail': 0
})

# Features and target
X = df.drop('result', axis=1)
y = df['result']

# Train-test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

# Training
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# Custom prediction
# new_student = [[10, 10, 2, 1]]
hours_studied=int(input("Enter the number of studied hours"))
attendance=int(input("Enter the attendance of student"))
assignments_completed=int(input("Enter the number of assignment completed by student"))
internet_access=int(input("Enter the student has internet access or not ?"))
new_student = [[
    hours_studied,
    attendance,
    assignments_completed,
    internet_access
]]

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("Student will Pass")
else:
    print("Student will Fail")