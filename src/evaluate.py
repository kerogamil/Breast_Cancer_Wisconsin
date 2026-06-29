"""
evaluate.py
===========
Evaluates trained models with multiple metrics and produces comparison charts.

Why this file exists:
  Accuracy alone is misleading (especially on imbalanced data).
  This module computes Precision, Recall, F1, and Confusion Matrix for every
  model, then ranks them so we can select the best one to save.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


# ─── Metric Definitions (for beginners) ───────────────────────────────────────
# Accuracy  = (TP + TN) / total          — overall correctness
# Precision = TP / (TP + FP)             — of predicted positives, how many are real?
# Recall    = TP / (TP + FN)             — of real positives, how many did we catch?
# F1 Score  = 2 * (P * R) / (P + R)     — harmonic mean; balances P and R


# ─── Single-model Evaluation ──────────────────────────────────────────────────
def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   model_name: str) -> dict:
    """
    Compute all classification metrics for one model.

    Parameters
    ----------
    model      : fitted sklearn estimator
    X_test     : scaled test features
    y_test     : true labels
    model_name : string label for printing

    Returns
    -------
    results : dict with keys accuracy, precision, recall, f1, confusion_matrix
    """
    y_pred = model.predict(X_test)

    results = {
        "model_name"      : model_name,
        "accuracy"        : accuracy_score(y_test, y_pred),
        "precision"       : precision_score(y_test, y_pred, zero_division=0),
        "recall"          : recall_score(y_test, y_pred, zero_division=0),
        "f1"              : f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred"          : y_pred,
    }

    # Pretty-print detailed report
    print(f"\n{'─'*50}")
    print(f"  {model_name}")
    print(f"{'─'*50}")
    print(f"  Accuracy  : {results['accuracy']:.4f}")
    print(f"  Precision : {results['precision']:.4f}")
    print(f"  Recall    : {results['recall']:.4f}")
    print(f"  F1 Score  : {results['f1']:.4f}")
    print(f"\n  Full Classification Report:\n")
    print(classification_report(y_test, y_pred,
                                target_names=["malignant", "benign"]))
    return results


# ─── Evaluate All Models ──────────────────────────────────────────────────────
def evaluate_all_models(trained_models: dict,
                        X_test: np.ndarray,
                        y_test: np.ndarray) -> list[dict]:
    """
    Run evaluate_model() on every trained model and return a sorted list.

    Returns
    -------
    results_list : list[dict], sorted by F1 Score descending
    """
    print("\n" + "="*60)
    print("  MODEL EVALUATION")
    print("="*60)

    results_list = []
    for name, model in trained_models.items():
        res = evaluate_model(model, X_test, y_test, name)
        results_list.append(res)

    # Sort best → worst by F1
    results_list.sort(key=lambda r: r["f1"], reverse=True)
    return results_list


# ─── Confusion Matrix Plot ────────────────────────────────────────────────────
def plot_confusion_matrices(results_list: list[dict]) -> None:
    """
    Save a side-by-side confusion matrix grid for all models.
    """
    n = len(results_list)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, results_list):
        cm = res["confusion_matrix"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["malignant", "benign"],
                    yticklabels=["malignant", "benign"])
        ax.set_title(res["model_name"], fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(DATA_DIR, "plots", "confusion_matrices.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n[evaluate] Saved → {path}")


# ─── Metric Comparison Bar Chart ──────────────────────────────────────────────
def plot_metric_comparison(results_list: list[dict]) -> None:
    """
    Save a grouped bar chart comparing Accuracy, Precision, Recall, F1.
    """
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels  = [r["model_name"] for r in results_list]
    x       = np.arange(len(labels))
    width   = 0.2
    colors  = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        values = [r[metric] for r in results_list]
        bars   = ax.bar(x + i * width, values, width,
                        label=metric.capitalize(), color=color, alpha=0.85)
        # Add value labels on top of bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    path = os.path.join(DATA_DIR, "plots", "model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[evaluate] Saved → {path}")


# ─── Summary Table ────────────────────────────────────────────────────────────
def print_summary_table(results_list: list[dict]) -> pd.DataFrame:
    """
    Print a ranked summary table and return a DataFrame.
    """
    rows = [{
        "Rank"     : i + 1,
        "Model"    : r["model_name"],
        "Accuracy" : f"{r['accuracy']:.4f}",
        "Precision": f"{r['precision']:.4f}",
        "Recall"   : f"{r['recall']:.4f}",
        "F1 Score" : f"{r['f1']:.4f}",
    } for i, r in enumerate(results_list)]

    df = pd.DataFrame(rows).set_index("Rank")

    print("\n" + "="*60)
    print("  FINAL RANKINGS  (sorted by F1 Score, best first)")
    print("="*60)
    print(df.to_string())
    print("="*60 + "\n")
    return df


# ─── Pick Best Model ──────────────────────────────────────────────────────────
def get_best_model_name(results_list: list[dict]) -> str:
    """Return the name of the highest-F1 model."""
    best = results_list[0]   # already sorted descending
    print(f"[evaluate] 🏆 Best model: {best['model_name']} "
          f"(F1 = {best['f1']:.4f})")
    return best["model_name"]
