"""
train.py
========
Defines and trains three classification algorithms.

Why this file exists:
  Isolating training logic means you can swap in new models (e.g., SVM, XGBoost)
  without touching preprocessing or evaluation code.  Clean separation of concerns.
"""

import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ─── Model Registry ───────────────────────────────────────────────────────────
def get_models() -> dict:
    """
    Return a dictionary of model name → untrained sklearn estimator.

    Why these three algorithms?
    ---------------------------
    Logistic Regression  — Simple linear baseline; fast, interpretable.
    Decision Tree        — Non-linear, rule-based; easy to visualise/explain.
    Random Forest        — Ensemble of trees; typically the strongest performer
                           with minimal hyperparameter effort.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,      # Breast Cancer needs more iterations to converge
            random_state=42,
            C=1.0               # regularisation strength (inverse); 1.0 is the default
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,        # limit depth to avoid over-fitting
            random_state=42,
            criterion="gini"    # Gini impurity — standard split criterion
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,   # 100 trees — good balance of speed vs accuracy
            max_depth=5,
            random_state=42,
            n_jobs=-1           # use all available CPU cores
        ),
    }


# ─── Training Loop ────────────────────────────────────────────────────────────
def train_models(X_train: np.ndarray,
                 y_train: np.ndarray) -> dict:
    """
    Fit every model on the training data and return a dict of trained models.

    Parameters
    ----------
    X_train : scaled feature matrix (from StandardScaler)
    y_train : target labels

    Returns
    -------
    trained : dict {model_name: fitted_estimator}
    """
    models   = get_models()
    trained  = {}

    print("\n" + "="*60)
    print("  TRAINING MODELS")
    print("="*60)

    for name, model in models.items():
        print(f"  ▸ Training {name} ...", end=" ", flush=True)
        model.fit(X_train, y_train)
        trained[name] = model
        print("done ✓")

    print("="*60 + "\n")
    return trained


# ─── Save / Load ──────────────────────────────────────────────────────────────
def save_model(model, model_name: str, extra: dict | None = None) -> str:
    """
    Persist a trained model (and optional metadata) to disk using Pickle.

    Why Pickle?
      It's the standard Python serialisation format for sklearn objects.
      For production you might prefer joblib (faster for large arrays) or ONNX.

    Parameters
    ----------
    model       : fitted sklearn estimator
    model_name  : human-readable name (used to build the filename)
    extra       : optional dict — e.g. {"scaler": scaler, "features": [...]}

    Returns
    -------
    path : str  — absolute path of the saved file
    """
    filename = model_name.lower().replace(" ", "_") + ".pkl"
    path     = os.path.join(MODELS_DIR, filename)

    payload = {"model": model}
    if extra:
        payload.update(extra)

    with open(path, "wb") as f:
        pickle.dump(payload, f)

    print(f"[train] Model saved → {path}")
    return path


def load_model(model_name: str) -> dict:
    """
    Load a previously saved model payload from disk.

    Parameters
    ----------
    model_name : same string used during save_model()

    Returns
    -------
    payload : dict with keys 'model', and optionally 'scaler', 'features', etc.
    """
    filename = model_name.lower().replace(" ", "_") + ".pkl"
    path     = os.path.join(MODELS_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No saved model found at {path}.\n"
            "Run main.py first to train and save models."
        )

    with open(path, "rb") as f:
        payload = pickle.load(f)

    print(f"[train] Model loaded ← {path}")
    return payload
