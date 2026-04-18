import pandas as pd

df = pd.read_csv("dataset.csv", low_memory=False)

print("[*] Cleaning dataset...")

# Step 1: Convert label column to string and strip spaces
df["label"] = df["label"].astype(str).str.strip().str.lower()

# Step 2: Normalize all possible label formats
df["label"] = df["label"].replace({
    "phishing": "1",
    "phish": "1",
    "bad": "1",
    "malicious": "1",
    "true": "1",

    "legit": "0",
    "benign": "0",
    "good": "0",
    "false": "0"
})

# Step 3: Remove rows where label is not 0 or 1
df = df[df["label"].isin(["0", "1"])]

# Step 4: Convert to int
df["label"] = df["label"].astype(int)

print("[+] Cleaned rows:", len(df))

# Optional: remove duplicates
df = df.drop_duplicates(subset="url")

df.to_csv("dataset_clean.csv", index=False)
print("[+] Saved clean dataset as dataset_clean.csv")
