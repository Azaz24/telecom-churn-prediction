import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("churnguard_data.csv")

# -----------------------------
# Task 2 Cleaning Steps
# -----------------------------

# Drop customerID
df = df.drop(columns=["customerID"])

# Remove duplicates
df = df.drop_duplicates()

# Strip whitespace
df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()

# Standardize casing
df["Churn"] = df["Churn"].str.strip().str.title()
df["PhoneService"] = df["PhoneService"].str.strip().str.title()
df["PaperlessBilling"] = df["PaperlessBilling"].str.strip().str.title()

# Fix Contract
contract_map = {
    "Month-to-month": "Month-to-month",
    "month-to-month": "Month-to-month",
    "month to month": "Month-to-month",
    "Monthly": "Month-to-month",

    "One year": "One year",
    "One Year": "One year",
    "one year": "One year",
    "1 year": "One year",

    "Two year": "Two year",
    "Two Year": "Two year",
    "two year": "Two year",
    "2 year": "Two year"
}

df["Contract"] = df["Contract"].replace(contract_map)

# Fix InternetService
internet_map = {
    "DSL": "DSL",
    "DSl": "DSL",
    "dsl": "DSL",

    "Fiber optic": "Fiber optic",
    "FiberOptic": "Fiber optic",
    "Fibre optic": "Fiber optic",

    "No": "No",
    "None": "No",
    "none": "No"
}

df["InternetService"] = df["InternetService"].replace(internet_map)

# Fill missing InternetService values
df["InternetService"] = df["InternetService"].replace(r'^\s*$', pd.NA, regex=True)
df["InternetService"] = df["InternetService"].fillna("No")

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Remove invalid tenure
df = df[df["tenure"] > 0]

# Remove MonthlyCharges outliers
df = df[(df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200)]

# Fill missing values
df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df["MonthlyCharges"].mean())
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())
df["tenure"] = df["tenure"].fillna(round(df["tenure"].median()))

# -----------------------------
# Encode Target
# -----------------------------

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# -----------------------------
# Encode Categorical Columns
# -----------------------------

categorical_cols = [
    "gender",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# -----------------------------
# Features and Target
# -----------------------------

X = df.drop("Churn", axis=1)
y = df["Churn"]

# -----------------------------
# Train/Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------

print("Accuracy Score:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Stay", "Churn"]
))