import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns
import pickle


def train_and_evaluate():
    # Load data
    print("Loading prepared data...")
    X_train = pd.read_csv("data/X_train.csv")
    X_test = pd.read_csv("data/X_test.csv")
    y_train = pd.read_csv("data/y_train.csv")["target"]
    y_test = pd.read_csv("data/y_test.csv")["target"]

    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")

    os.makedirs("results", exist_ok=True)

    # 1. Random Forest Classifier
    print("\n--- Training Random Forest ---")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)

    rf_acc = accuracy_score(y_test, rf_preds)
    rf_f1 = f1_score(y_test, rf_preds, average="macro")
    print(f"Random Forest Accuracy: {rf_acc:.4f}")
    print(f"Random Forest F1-Score: {rf_f1:.4f}")

    # 2. CatBoost Classifier
    print("\n--- Training CatBoost ---")
    # CatBoost is great for tabular data and handles categoricals automatically, but here features are numeric
    cb_model = CatBoostClassifier(
        iterations=500, learning_rate=0.1, depth=6, verbose=100, random_seed=42
    )
    cb_model.fit(X_train, y_train)
    cb_preds = cb_model.predict(X_test)

    cb_acc = accuracy_score(y_test, cb_preds)
    cb_f1 = f1_score(y_test, cb_preds, average="macro")
    print(f"CatBoost Accuracy: {cb_acc:.4f}")
    print(f"CatBoost F1-Score: {cb_f1:.4f}")

    # Check which model performed better
    best_model = cb_model if cb_acc >= rf_acc else rf_model
    best_model_name = "CatBoost" if cb_acc >= rf_acc else "RandomForest"
    best_preds = cb_preds if cb_acc >= rf_acc else rf_preds
    print(f"\nBest Model selected: {best_model_name}")
    print(classification_report(y_test, best_preds))

    # Save Confusion Matrix plot
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Safe (0)", "Phishing (1)"],
        yticklabels=["Safe (0)", "Phishing (1)"],
    )
    plt.title(f"Confusion Matrix ({best_model_name})")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png")
    plt.close()

    # Save Feature Importances
    if best_model_name == "CatBoost":
        importances = cb_model.get_feature_importance()
    else:
        importances = rf_model.feature_importances_

    feat_imp = pd.DataFrame({"Feature": X_train.columns, "Importance": importances})
    feat_imp = feat_imp.sort_values(by="Importance", ascending=False).head(
        15
    )  # Top 15 features

    plt.figure(figsize=(10, 6))
    sns.barplot(x="Importance", y="Feature", data=feat_imp, palette="viridis")
    plt.title(f"Top 15 Feature Importances ({best_model_name})")
    plt.tight_layout()
    plt.savefig("results/feature_importance.png")
    plt.close()

    # Export the best model for Streamlit
    with open("model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    print(
        "\nTraining completed! Model saved as 'model.pkl'. Plots saved in 'results/'."
    )


if __name__ == "__main__":
    train_and_evaluate()
