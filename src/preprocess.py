"""
preprocess.py
=============
Handles all data loading, exploration, cleaning, and preprocessing steps.

Why this file exists:
  Separating data logic from model logic keeps the codebase modular.
  If the dataset changes, we only touch this file — not the training code.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# ─── 1. Load Dataset ──────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    """
    Load the Breast Cancer Wisconsin dataset (built into scikit-learn).

    Why Breast Cancer?
      - Real medical dataset (569 samples, 30 numeric features)
      - Binary classification: Malignant (0) vs. Benign (1)
      - No manual download needed — great for beginners
      - Balanced enough to learn from without heavy resampling

    Returns
    -------
    df : pd.DataFrame  — features + 'target' column
    """
    raw   = load_breast_cancer()
    df    = pd.DataFrame(raw.data, columns=raw.feature_names)
    df["target"] = raw.target          # 0 = malignant, 1 = benign
    df["target_name"] = df["target"].map({0: "malignant", 1: "benign"})

    # Persist raw CSV so you can inspect it in /data/
    csv_path = os.path.join(DATA_DIR, "breast_cancer.csv")
    df.to_csv(csv_path, index=False)
    print(f"[preprocess] Dataset saved → {csv_path}")
    return df


# ─── 2. Explore Dataset ───────────────────────────────────────────────────────
def explore_data(df: pd.DataFrame) -> None:
    """
    Print a structured summary of the dataset to the console.
    Think of this as the 'first look' every data scientist does.
    """
    print("\n" + "="*60)
    print("  DATASET OVERVIEW")
    print("="*60)
    print(f"  Shape            : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Target classes   : {df['target_name'].value_counts().to_dict()}")
    print(f"\n--- First 5 rows ---\n{df.head()}")
    print(f"\n--- Data types ---\n{df.dtypes.value_counts()}")
    print(f"\n--- Missing values ---\n{df.isnull().sum().sum()} total")
    print(f"\n--- Basic statistics ---\n{df.describe().round(2)}")
    print("="*60 + "\n")


# ─── 3. Visualise Dataset ─────────────────────────────────────────────────────
def visualize_data(df: pd.DataFrame) -> None:
    """
    Save exploratory plots into data/ so you can review them any time.

    Plots generated
    ---------------
    1. class_distribution.png  — bar chart of target balance
    2. feature_correlations.png — heatmap of top-20 feature correlations
    3. feature_distributions.png — KDE distributions for first 6 features
    """
    plot_dir = os.path.join(DATA_DIR, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # ── Plot 1: Class distribution ──
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["target_name"].value_counts()
    sns.barplot(x=counts.index, y=counts.values,
                palette=["#e74c3c", "#2ecc71"], ax=ax)
    ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Diagnosis"); ax.set_ylabel("Count")
    for bar, val in zip(ax.patches, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(val), ha="center", fontsize=11)
    plt.tight_layout()
    path1 = os.path.join(plot_dir, "class_distribution.png")
    plt.savefig(path1, dpi=150); plt.close()
    print(f"[preprocess] Saved → {path1}")

    # ── Plot 2: Correlation heatmap (top 20 features) ──
    numeric_df = df.drop(columns=["target", "target_name"])
    corr = numeric_df.corr()
    # Pick the 20 most correlated features with the target (by absolute value)
    target_corr = numeric_df.corrwith(df["target"]).abs().nlargest(20).index
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(numeric_df[target_corr].corr(),
                annot=True, fmt=".1f", cmap="coolwarm",
                linewidths=0.5, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Heatmap (Top 20)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path2 = os.path.join(plot_dir, "feature_correlations.png")
    plt.savefig(path2, dpi=150); plt.close()
    print(f"[preprocess] Saved → {path2}")

    # ── Plot 3: KDE distributions for first 6 features ──
    top6 = list(df.drop(columns=["target", "target_name"]).columns[:6])
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feat in zip(axes.flat, top6):
        for label, color in [("malignant", "#e74c3c"), ("benign", "#2ecc71")]:
            subset = df[df["target_name"] == label][feat]
            sns.kdeplot(subset, ax=ax, label=label, fill=True,
                        alpha=0.4, color=color)
        ax.set_title(feat, fontsize=9)
        ax.legend(fontsize=8)
    fig.suptitle("Feature Distributions by Diagnosis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path3 = os.path.join(plot_dir, "feature_distributions.png")
    plt.savefig(path3, dpi=150); plt.close()
    print(f"[preprocess] Saved → {path3}")


# ─── 4. Clean & Preprocess ────────────────────────────────────────────────────
def preprocess_data(df: pd.DataFrame,
                    test_size: float = 0.2,
                    random_state: int = 42):
    """
    Clean the data and prepare train/test splits ready for model training.

    Steps
    -----
    1. Drop non-numeric helper column ('target_name')
    2. Check and report missing values (none in this dataset, but good habit)
    3. Separate features (X) from labels (y)
    4. Stratified train/test split — preserves class ratios in both sets
    5. StandardScaler — zero mean, unit variance (critical for Logistic Regression)

    Returns
    -------
    X_train, X_test, y_train, y_test : scaled numpy arrays
    scaler                            : fitted StandardScaler (needed for prediction)
    feature_names                     : list[str]
    """
    # Step 1 – drop helper column
    df = df.drop(columns=["target_name"])

    # Step 2 – missing value report
    missing = df.isnull().sum()
    if missing.any():
        print("[preprocess] ⚠ Missing values detected — filling with column median")
        df = df.fillna(df.median(numeric_only=True))
    else:
        print("[preprocess] ✓ No missing values found")

    # Step 3 – split features / target
    X = df.drop(columns=["target"])
    y = df["target"]
    feature_names = list(X.columns)

    # Step 4 – stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y          # ensures both sets keep the same class ratio
    )
    print(f"[preprocess] Train: {X_train.shape[0]} samples | "
          f"Test: {X_test.shape[0]} samples")

    # Step 5 – feature scaling
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)   # fit on train ONLY
    X_test  = scaler.transform(X_test)         # apply same transform to test

    return X_train, X_test, y_train, y_test, scaler, feature_names
