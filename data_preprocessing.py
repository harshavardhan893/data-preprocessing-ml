import pandas as pd

# Step 1: Create a sample dataset
data = {
    "Name": ["Asha", "Rahul", "Priya", "Rahul", "Kiran"],
    "Age": [25, 30, None, 30, 28],
    "Salary": [30000, 45000, 50000, 45000, None],
    "Department": ["IT", "HR", "IT", "HR", "Finance"]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# Step 2: Identify missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 3: Fill missing numerical values
df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Salary"] = df["Salary"].fillna(df["Salary"].mean())

# Step 4: Remove duplicate records
df = df.drop_duplicates()

print("\nDataset After Cleaning:")
print(df)

# Step 5: Encode categorical data
df = pd.get_dummies(
    df,
    columns=["Department"],
    dtype=int
)

print("\nDataset After Encoding:")
print(df)

# Step 6: Scale numerical features
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

df[["Age", "Salary"]] = scaler.fit_transform(
    df[["Age", "Salary"]]
)

print("\nFinal Preprocessed Dataset:")
print(df)