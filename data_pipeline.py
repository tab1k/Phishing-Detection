import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import os
import ssl

ssl._create_default_https_context = ssl._create_unverified_context


def load_and_prepare_data():
    print("Fetching dataset from OpenML (ID: 4534 - Phishing Websites)...")
    # Fetching the Phishing Websites dataset
    data = fetch_openml(data_id=4534, as_frame=True, parser="auto")
    df = data.frame

    print(f"Dataset loaded. Shape: {df.shape}")

    # In this dataset, target is 'Result'.
    # Values are typically -1 (Phishing) and 1 (Legitimate).
    # We will map -1 to 1 (Phishing) and 1 to 0 (Legitimate) for standard binary classification.
    if "Result" in df.columns:
        # Convert to numeric if it's categorical
        df["Result"] = pd.to_numeric(df["Result"])
        df["target"] = df["Result"].apply(lambda x: 1 if x == -1 else 0)
        df = df.drop(columns=["Result"])
    elif "class" in df.columns:
        df["class"] = pd.to_numeric(df["class"])
        df["target"] = df["class"].apply(lambda x: 1 if x == -1 else 0)
        df = df.drop(columns=["class"])

    # Ensure all features are numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill any potential NaNs with mode (most frequent value)
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    print("Data preprocessing complete.")
    print(f"Target distribution:\n{df['target'].value_counts(normalize=True)}")

    # Split into features and target
    X = df.drop(columns=["target"])
    y = df["target"]

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")

    # Save processed data for later use
    os.makedirs("data", exist_ok=True)
    X_train.to_csv("data/X_train.csv", index=False)
    X_test.to_csv("data/X_test.csv", index=False)
    y_train.to_csv("data/y_train.csv", index=False)
    y_test.to_csv("data/y_test.csv", index=False)

    print("Data saved successfully in 'data/' directory.")


if __name__ == "__main__":
    load_and_prepare_data()
