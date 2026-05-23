import pandas as pd

# Load dataset
df = pd.read_csv("churnguard_data.csv")

# Drop customerID column
df = df.drop(columns=["customerID"])

# Remove duplicate rows
df = df.drop_duplicates()

# Strip whitespace
df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()

# Standardize casing
df["Churn"] = df["Churn"].str.strip().str.title()
df["PhoneService"] = df["PhoneService"].str.strip().str.title()
df["PaperlessBilling"] = df["PaperlessBilling"].str.strip().str.title()

# Fix Contract column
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

# Fix InternetService column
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

# Convert blanks to missing values
df["InternetService"] = df["InternetService"].replace(r'^\s*$', pd.NA, regex=True)

# Fill missing values
df["InternetService"] = df["InternetService"].fillna("No")

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Remove rows where tenure is zero or negative
df = df[df["tenure"] > 0]

# Remove MonthlyCharges outliers
df = df[(df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200)]

# Fill missing values
df["MonthlyCharges"] = df["MonthlyCharges"].fillna(
    df["MonthlyCharges"].mean()
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].mean()
)

df["tenure"] = df["tenure"].fillna(
    round(df["tenure"].median())
)

# Print cleaned dataset shape
print("Cleaned Dataset Shape:")
print(df.shape)

# Print missing values count
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())