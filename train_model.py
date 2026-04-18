
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib

from features import extract_features


def main():
    print("[*] Loading dataset from dataset_clean.csv ...")
    df = pd.read_csv("dataset_clean.csv", low_memory=False)

    if "url" not in df.columns or "label" not in df.columns:
        raise ValueError("dataset_clean.csv must contain 'url' and 'label' columns")

    # Separate classes
    df_phish = df[df["label"] == 1]
    df_legit = df[df["label"] == 0]

    print(f"[*] Original dataset:")
    print(f"    Phishing samples: {len(df_phish):,}")
    print(f"    Legit samples:    {len(df_legit):,}")
    print(f"    Imbalance ratio:  {len(df_phish)/len(df_legit):.1f}:1")

    if len(df_phish) == 0 or len(df_legit) == 0:
        raise ValueError("Need samples of both phishing (1) and legit (0).")

    # Balance dataset - use more samples than before
    # We'll use 50k of each if available
    n_samples = min(50000, len(df_phish), len(df_legit))
    
    df_phish_bal = df_phish.sample(n=n_samples, random_state=42)
    df_legit_bal = df_legit.sample(n=n_samples, random_state=42)

    df_balanced = pd.concat([df_phish_bal, df_legit_bal], ignore_index=True)
    df_balanced = df_balanced.sample(frac=1, random_state=42)  # shuffle

    print(f"\n[*] Balanced dataset: {len(df_balanced):,} samples")
    print(f"    ({n_samples:,} phishing + {n_samples:,} legit)")

    # Extract features
    print("\n[*] Extracting features...")
    X_list = []
    y_list = []
    
    for idx, row in df_balanced.iterrows():
        try:
            features = extract_features(row["url"])
            X_list.append(features)
            y_list.append(row["label"])
        except Exception as e:
            # Skip problematic URLs
            continue
        
        if (idx + 1) % 10000 == 0:
            print(f"    Processed {idx + 1:,} URLs...")
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    print(f"[*] Successfully extracted features from {len(X):,} URLs")

    # Feature scaling - important for logistic regression
    print("[*] Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )

    print(f"\n[*] Training set: {len(X_train):,} samples")
    print(f"[*] Test set:     {len(X_test):,} samples")

    # Train model with better regularization
    print("\n[*] Training Logistic Regression model...")
    model = LogisticRegression(
        max_iter=5000,
        solver="lbfgs",
        C=0.5,  # Regularization strength (smaller = stronger regularization)
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluation
    print("\n[*] Evaluating on test set...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["legit", "phishing"],
        digits=3
    ))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                Predicted")
    print(f"                Legit  Phishing")
    print(f"Actual Legit    {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"       Phishing {cm[1][0]:5d}  {cm[1][1]:5d}")
    
    # Calculate false positive rate
    fpr = cm[0][1] / (cm[0][0] + cm[0][1])
    print(f"\nFalse Positive Rate: {fpr*100:.2f}%")
    print(f"(Legitimate URLs incorrectly flagged as phishing)")

    # Feature importance
    print("\n[*] Top 10 most important features:")
    feature_names = [
        "length_url", "count_dot", "count_digits", "has_at",
        "has_hyphen_domain", "count_special", "ip_in_domain",
        "keyword_count", "typo_score", "uses_https",
        "domain_length", "subdomain_count", "is_suspicious_tld",
        "brand_in_subdomain", "is_typo"
    ]
    
    coef = model.coef_[0]
    feature_importance = list(zip(feature_names, coef))
    feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
    
    for feat, importance in feature_importance[:10]:
        direction = "↑ phishing" if importance > 0 else "↓ legit"
        print(f"    {feat:20s}: {importance:7.3f} {direction}")

    # Save both model and scaler
    print("\n[*] Saving model to phishing_model.pkl")
    joblib.dump(model, "phishing_model.pkl")
    
    print("[*] Saving scaler to phishing_scaler.pkl")
    joblib.dump(scaler, "phishing_scaler.pkl")
    
    print("\n[*] Training complete!")
    print("\n[IMPORTANT] Update phishing_detector.py to use the scaler:")
    print("    scaler = joblib.load('phishing_scaler.pkl')")
    print("    X = scaler.transform(X)")


if __name__ == "__main__":
    main()