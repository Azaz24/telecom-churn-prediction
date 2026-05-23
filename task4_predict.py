import pandas as pd
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("churnguard_data.csv")

# -----------------------------
# Task 2 Cleaning Steps
# -----------------------------

# Drop customerID
df = df.drop(columns=["customerID"])

#Remove duplicates
df = df.drop_duplicates()

# Strip whitespace
df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()

#Standardize casing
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
# Encode Churn
# -----------------------------

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# -----------------------------
# Encode Contract
# -----------------------------

contract_encoding = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}

df["Contract"] = df["Contract"].map(contract_encoding)

# -----------------------------
# Select Only Required Features
# -----------------------------

X = df[
    [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SeniorCitizen",
        "Contract"
    ]
]

y = df["Churn"]

# -----------------------------
# Train Model on Full Dataset
# -----------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X, y)

# -----------------------------
# User Inputs
# -----------------------------

tenure = int(input("Enter tenure (months): "))
monthly = float(input("Enter Monthly Charges: "))
total = float(input("Enter Total Charges: "))
senior = int(input("Senior Citizen? (1 = Yes, 0 = No): "))
contract = int(input("Contract type (0 = Month-to-month, 1 = One year, 2 = Two year): "))

# -----------------------------
# Predict
# -----------------------------

new_customer = pd.DataFrame(
    [[tenure, monthly, total, senior, contract]],
    columns=[
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SeniorCitizen",
        "Contract"
    ]
)

prediction = model.predict(new_customer)

# -----------------------------
# Output Result
# -----------------------------

if prediction[0] == 1:
    print("Prediction: This customer is likely to CHURN.")
else:
    print("Prediction: This customer is likely to STAY.")