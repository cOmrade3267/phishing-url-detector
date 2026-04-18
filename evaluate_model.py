#!/usr/bin/env python3

import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from features import extract_features  # use the same features as training


TEST_FILE = "test_dataset_balanced.csv"  # your test CSV


def main():
    print(f"[*] Loading test data from {TEST_FILE} ...")
    df = pd.read_csv(TEST_FILE)

    # Expect columns: 'url' and 'Type'
    if "url" not in df.columns or "Type" not in df.columns:
        raise ValueError("CSV must contain 'url' and 'Type' columns.")

    # Normalize Type to labels: 1 = phishing, 0 = legit
    # Accept a few common variants just in case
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

    # Drop rows where label could not be mapped
    before = len(df)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    after = len(df)

    print(f"[*] Valid labeled rows: {after} (dropped {before - after} unknown types)\n")

    # Extract features for each URL
    print("[*] Extracting features for test URLs ...")
    X = np.array([extract_features(u) for u in df["url"]])
    y_true = df["label"].values

    # Load model
    print("[*] Loading model from phishing_model.pkl ...")
    model = joblib.load("phishing_model.pkl")

    # Try to load scaler (if you used one in training)
    try:
        scaler = joblib.load("phishing_scaler.pkl")
        print("[*] Scaler loaded, applying to features ...")
        X = scaler.transform(X)
    except FileNotFoundError:
        print("[*] No scaler found, using raw features (must match training setup).")

    # Predict
    print("[*] Running predictions on test set ...")
    y_pred = model.predict(X)

    # Evaluate
    acc = accuracy_score(y_true, y_pred)
    print(f"\n=== Evaluation on Test Dataset ===")
    print(f"Accuracy: {acc * 100:.2f}%\n")

    print("Classification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["Legitimate (0)", "Phishing (1)"]
    ))

    print("Confusion Matrix [rows=true, cols=pred]:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
