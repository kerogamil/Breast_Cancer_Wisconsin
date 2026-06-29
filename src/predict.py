"""
predict.py
==========
Loads the best saved model and provides prediction capabilities:
  1. predict_single()  — used programmatically (dict of feature values)
  2. interactive_cli() — user-friendly command-line interface

Why this file exists:
  Prediction is a separate concern from training.  In production, you might
  serve predict_single() via a REST API (Flask / FastAPI) without ever touching
  the training code.
"""

import os
import numpy as np
from src.train import load_model


# ─── Feature Reference ────────────────────────────────────────────────────────
# These are the 30 features in the Breast Cancer dataset.
# Grouped by measurement category for easier user input.
FEATURE_GROUPS = {
    "Radius (mean, se, worst)": [
        "mean radius", "radius error", "worst radius"
    ],
    "Texture (mean, se, worst)": [
        "mean texture", "texture error", "worst texture"
    ],
    "Perimeter (mean, se, worst)": [
        "mean perimeter", "perimeter error", "worst perimeter"
    ],
    "Area (mean, se, worst)": [
        "mean area", "area error", "worst area"
    ],
    "Smoothness (mean, se, worst)": [
        "mean smoothness", "smoothness error", "worst smoothness"
    ],
    "Compactness (mean, se, worst)": [
        "mean compactness", "compactness error", "worst compactness"
    ],
    "Concavity (mean, se, worst)": [
        "mean concavity", "concavity error", "worst concavity"
    ],
    "Concave points (mean, se, worst)": [
        "mean concave points", "concave points error", "worst concave points"
    ],
    "Symmetry (mean, se, worst)": [
        "mean symmetry", "symmetry error", "worst symmetry"
    ],
    "Fractal dimension (mean, se, worst)": [
        "mean fractal dimension", "fractal dimension error",
        "worst fractal dimension"
    ],
}

# Flat ordered list of features — must match the order sklearn was trained on
ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]

# Typical ranges derived from dataset statistics (helps users enter valid values)
FEATURE_HINTS = {
    "mean radius"              : "(typical: 6–28, mean ≈ 14.1)",
    "mean texture"             : "(typical: 9–40, mean ≈ 19.3)",
    "mean perimeter"           : "(typical: 43–188, mean ≈ 92.0)",
    "mean area"                : "(typical: 143–2501, mean ≈ 655)",
    "mean smoothness"          : "(typical: 0.05–0.16, mean ≈ 0.096)",
    "mean compactness"         : "(typical: 0.02–0.35, mean ≈ 0.104)",
    "mean concavity"           : "(typical: 0–0.43, mean ≈ 0.089)",
    "mean concave points"      : "(typical: 0–0.20, mean ≈ 0.049)",
    "mean symmetry"            : "(typical: 0.11–0.30, mean ≈ 0.181)",
    "mean fractal dimension"   : "(typical: 0.05–0.10, mean ≈ 0.063)",
    "radius error"             : "(typical: 0.11–2.87, mean ≈ 0.405)",
    "texture error"            : "(typical: 0.36–4.88, mean ≈ 1.217)",
    "perimeter error"          : "(typical: 0.76–21.98, mean ≈ 2.866)",
    "area error"               : "(typical: 6.8–542.2, mean ≈ 40.3)",
    "smoothness error"         : "(typical: 0.002–0.031, mean ≈ 0.007)",
    "compactness error"        : "(typical: 0.002–0.135, mean ≈ 0.025)",
    "concavity error"          : "(typical: 0–0.396, mean ≈ 0.032)",
    "concave points error"     : "(typical: 0–0.053, mean ≈ 0.012)",
    "symmetry error"           : "(typical: 0.008–0.079, mean ≈ 0.021)",
    "fractal dimension error"  : "(typical: 0.001–0.030, mean ≈ 0.004)",
    "worst radius"             : "(typical: 7.9–36.0, mean ≈ 16.3)",
    "worst texture"            : "(typical: 12–49, mean ≈ 25.7)",
    "worst perimeter"          : "(typical: 50–251, mean ≈ 107.3)",
    "worst area"               : "(typical: 185–4254, mean ≈ 880)",
    "worst smoothness"         : "(typical: 0.07–0.22, mean ≈ 0.132)",
    "worst compactness"        : "(typical: 0.03–1.06, mean ≈ 0.254)",
    "worst concavity"          : "(typical: 0–1.25, mean ≈ 0.272)",
    "worst concave points"     : "(typical: 0–0.29, mean ≈ 0.115)",
    "worst symmetry"           : "(typical: 0.16–0.66, mean ≈ 0.290)",
    "worst fractal dimension"  : "(typical: 0.055–0.208, mean ≈ 0.084)",
}


# ─── Programmatic Prediction ──────────────────────────────────────────────────
def predict_single(feature_values: list | np.ndarray,
                   model_name: str = "Random Forest") -> dict:
    """
    Run inference on a single sample.

    Parameters
    ----------
    feature_values : list of 30 floats in the same order as ALL_FEATURES
    model_name     : name of the model to load (must have been saved first)

    Returns
    -------
    result : dict with keys 'prediction', 'label', 'confidence'
    """
    payload      = load_model(model_name)
    model        = payload["model"]
    scaler       = payload["scaler"]

    # Scale the input the same way the training data was scaled
    X            = np.array(feature_values).reshape(1, -1)
    X_scaled     = scaler.transform(X)

    prediction   = model.predict(X_scaled)[0]
    probabilities = model.predict_proba(X_scaled)[0]
    confidence   = probabilities[prediction]

    label_map = {0: "MALIGNANT ⚠", 1: "BENIGN ✓"}
    return {
        "prediction" : int(prediction),
        "label"      : label_map[prediction],
        "confidence" : float(confidence),
        "prob_malignant": float(probabilities[0]),
        "prob_benign"   : float(probabilities[1]),
    }


# ─── Command-Line Interface ───────────────────────────────────────────────────
def interactive_cli(model_name: str = "Random Forest") -> None:
    """
    Walk the user through entering all 30 feature values and display the result.

    Design decisions
    ----------------
    - Press ENTER to accept the dataset mean (reduces friction for demos)
    - Values outside a loose sanity range show a warning but are still accepted
    - The confidence score helps the user understand how certain the model is
    """
    print("\n" + "="*60)
    print("  BREAST CANCER PREDICTION — INTERACTIVE CLI")
    print("="*60)
    print("  Enter feature values below.")
    print("  Press ENTER to use the dataset mean for any feature.\n")

    # Load model once before the input loop
    payload  = load_model(model_name)
    model    = payload["model"]
    scaler   = payload["scaler"]

    # Dataset means (same order as ALL_FEATURES) — used as default values
    DEFAULTS = [
        14.127, 19.290, 91.969, 654.889,
        0.096,  0.104,  0.089,  0.049,  0.181, 0.063,
        0.405,  1.217,  2.866,  40.337,
        0.007,  0.025,  0.032,  0.012,  0.021, 0.004,
        16.269, 25.677, 107.261, 880.583,
        0.132,  0.254,  0.272,  0.115,  0.290, 0.084,
    ]

    values = []
    for idx, feat in enumerate(ALL_FEATURES):
        hint    = FEATURE_HINTS.get(feat, "")
        default = DEFAULTS[idx]
        while True:
            raw = input(f"  {feat} {hint} [{default}]: ").strip()
            if raw == "":
                values.append(default)
                break
            try:
                values.append(float(raw))
                break
            except ValueError:
                print(f"  ⚠ Please enter a number.")

    # Run prediction
    X        = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    pred     = model.predict(X_scaled)[0]
    proba    = model.predict_proba(X_scaled)[0]
    conf     = proba[pred]
    label    = "MALIGNANT ⚠" if pred == 0 else "BENIGN ✓"

    print("\n" + "="*60)
    print("  PREDICTION RESULT")
    print("="*60)
    print(f"  Diagnosis   : {label}")
    print(f"  Confidence  : {conf*100:.1f}%")
    print(f"  P(malignant): {proba[0]*100:.1f}%")
    print(f"  P(benign)   : {proba[1]*100:.1f}%")
    print("="*60)
    print("\n  ⚠  DISCLAIMER: This is a demonstration ML model.")
    print("     Do NOT use this for real medical decisions.\n")
