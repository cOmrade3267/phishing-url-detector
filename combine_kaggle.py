#!/usr/bin/env python3

import pandas as pd

# 1) Load your existing labeled dataset
df_main = pd.read_csv("dataset.csv", low_memory=False)

# Ensure df_main has url + label
if "url" not in df_main.columns or "label" not in df_main.columns:
    print("[!] WARNING: 'dataset.csv' does not have expected 'url' and 'label' columns.")
    print("    Columns found:", list(df_main.columns))
    # Try to auto-fix: pick columns that look like url/label
    possible_url_cols = [c for c in df_main.columns if "url" in c.lower()]
    possible_label_cols = [c for c in df_main.columns if "label" in c.lower()]
    if possible_url_cols and possible_label_cols:
        df_main = df_main[[possible_url_cols[0], possible_label_cols[0]]]
        df_main.columns = ["url", "label"]
        print(f"    Using '{possible_url_cols[0]}' as url and '{possible_label_cols[0]}' as label.")
    else:
        raise ValueError("Could not identify 'url' and 'label' columns in dataset.csv")

print("[*] Loaded main dataset rows:", len(df_main))

# 2) Load the top domains CSV (the file you showed)
# change filename here if your file is named differently
df_domains = pd.read_csv("popular_legitURL.csv")

print("[*] Loaded top domains rows:", len(df_domains))
print("    Columns:", list(df_domains.columns))

# 3) Build URL from 'Root Domain'
if "Root Domain" not in df_domains.columns:
    raise ValueError("Expected 'Root Domain' column in popular_legitURL.csv")

# strip quotes/spaces just in case, and prepend https://
df_domains["url"] = "https://" + df_domains["Root Domain"].astype(str).str.strip()

# 4) Mark them as legitimate (label = 0)
df_domains["label"] = 0

# Keep only url + label
df_domains = df_domains[["url", "label"]]

# 5) Combine with main dataset
df_final = pd.concat([df_main, df_domains], ignore_index=True)

# Optional: drop duplicate URLs to keep things clean
df_final = df_final.drop_duplicates(subset=["url"], keep="first")

# 6) Save back to dataset.csv
df_final.to_csv("dataset.csv", index=False)

print("[+] Merged dataset saved as dataset.csv")
print("    Total rows now:", len(df_final))
