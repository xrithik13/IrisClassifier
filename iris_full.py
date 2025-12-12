# iris_full.py
# Iris classification: compare models, evaluate, visualize, save best model
# Author: V Rithik Roshan

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA
import joblib

sns.set(style="whitegrid", font_scale=1.0)

OUT_DIR = "outputs"
MODEL_DIR = "models"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    data = load_iris()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    target_names = data.target_names
    return X, y, feature_names, target_names

def df_from_data(X, y, feature_names, target_names):
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    df["target_name"] = df["target"].apply(lambda t: target_names[t])
    return df

def train_and_compare(X_train, y_train, X_test, y_test):
    models = {
        "KNN": KNeighborsClassifier(n_neighbors=3),
        "LogisticRegression": LogisticRegression(max_iter=300),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = {"model": model, "accuracy": acc, "y_pred": y_pred}
        print(f"\n--- {name} ---")
        print("Accuracy:", round(acc,4))
        print(classification_report(y_test, y_pred, digits=4))
    return results

def plot_pca(X, y, target_names, model=None, filename="pca_scatter.png"):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    plt.figure(figsize=(7,6))
    palette = sns.color_palette("bright", len(target_names))
    for t, lab in enumerate(target_names):
        mask = (y == t)
        plt.scatter(X_pca[mask,0], X_pca[mask,1], label=lab, alpha=0.7, s=60)
    if model is not None:
        preds = model.predict(X)
        wrong = preds != y
        if wrong.any():
            plt.scatter(X_pca[wrong,0], X_pca[wrong,1], facecolors='none', edgecolors='k', s=120, linewidths=1.2, label='Misclassified')
    plt.xlabel("PCA component 1")
    plt.ylabel("PCA component 2")
    plt.title("Iris dataset - PCA projection")
    plt.legend()
    outpath = os.path.join(OUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"Saved PCA plot to {outpath}")

def plot_confusion(cm, target_names, title, filename):
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    outpath = os.path.join(OUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"Saved confusion matrix to {outpath}")

def main():
    # Load data
    X, y, feature_names, target_names = load_data()
    df = df_from_data(X, y, feature_names, target_names)
    print("Dataset preview:")
    print(df.head())

    # Train-test split (stratify keeps class balance)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train and compare models
    results = train_and_compare(X_train, y_train, X_test, y_test)

    # Pick best model by accuracy (tie-breaker: first encountered)
    best_name = max(results.keys(), key=lambda k: results[k]["accuracy"])
    best_model = results[best_name]["model"]
    best_acc = results[best_name]["accuracy"]
    print(f"\nBest model: {best_name} (accuracy={round(best_acc,4)})")

    # Save best model
    best_path = os.path.join(MODEL_DIR, f"best_model_{best_name}.joblib")
    joblib.dump(best_model, best_path)
    print(f"Saved best model to {best_path}")

    # Visualizations
    plot_pca(X, y, target_names, model=best_model, filename=f"pca_{best_name}.png")

    # Confusion matrices for each model
    for name, info in results.items():
        cm = confusion_matrix(y_test, info["y_pred"])
        plot_confusion(cm, target_names, f"{name} - Confusion Matrix", f"confusion_{name}.png")

    print("\nAll outputs saved in 'outputs/' and model saved in 'models/'.")

if __name__ == "__main__":
    main()
