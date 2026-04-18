import pandas as pd

# Load your existing test dataset
df = pd.read_csv("test_dataset.csv")

# Normalize Type → label
type_series = df["Type"].astype(str).str.strip().str.lower()
label_map = {
    "phishing": 1,
    "phish": 1,
    "malicious": 1,
    "legitimate": 0,
    "legit": 0,
    "benign": 0,
}

df["label"] = type_series.map(label_map)
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

# Separate phishing and legit
df_legit = df[df["label"] == 0]
df_phish = df[df["label"] == 1]

print("Legit count:", len(df_legit))
print("Phishing count:", len(df_phish))

# Choose equal number from each
n = min(len(df_legit), len(df_phish), 20000)

df_bal = pd.concat([
    df_legit.sample(n, random_state=42),
    df_phish.sample(n, random_state=42),
])

# Shuffle
df_bal = df_bal.sample(frac=1, random_state=42)

df_bal[["url", "Type"]].to_csv("test_dataset_balanced.csv", index=False)

print("\nBalanced dataset saved as test_dataset_balanced.csv")
print(df_bal["Type"].value_counts())
