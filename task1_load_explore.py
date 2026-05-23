import pandas as pd

# Load dataset
df = pd.read_csv("churnguard_data.csv")

# Print dataset shape
print("Dataset Shape:")
print(df.shape)

# Print first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Print column names and data types
print("\nDataset Info:")
df.info()

# Print missing values count
print("\nMissing Values:")
print(df.isnull().sum())

# Print duplicate rows count
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Print value counts of Churn column
print("\nChurn Value Counts:")
print(df["Churn"].value_counts(dropna=False))

# Print unique values in Contract column
print("\nUnique Contract Values:")
print(df["Contract"].unique())