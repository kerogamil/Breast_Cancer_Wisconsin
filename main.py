"""
main.py
=======
Orchestrator for the Machine Learning Fundamentals Project.

Why this file exists:
  main.py is the single entry point.  It ties together preprocess → train →
  evaluate → save without holding any logic itself.  This mirrors how
  real ML pipelines are structured in production (think: Airflow DAGs,
  Makefile targets, or CI/CD steps).

Usage
-----
  # Full pipeline (train + evaluate + save best model)
  python main.py

  # Predict on new data via the interactive CLI
  python main.py --predict

  # Predict without the full interactive form (use dataset means as demo)
  python main.py --predict --demo
"""

import argparse
import sys
import os

# ── Make sure we can always import from src/ regardless of cwd ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocess import load_data, explore_data, visualize_data, preprocess_data
from src.train      import train_models, save_model
from src.evaluate   import (evaluate_all_models, plot_confusion_matrices,
                            plot_metric_comparison, print_summary_table,
                            get_best_model_name)
from src.predict    import interactive_cli, predict_single, ALL_FEATURES


# ─── Pipeline ─────────────────────────────────────────────────────────────────
def run_pipeline() -> None:
    """Execute the full end-to-end ML pipeline."""

    print("\n╔══════════════════════════════════════════════════════╗")
    print("║   MACHINE LEARNING FUNDAMENTALS PROJECT              ║")
    print("║   Dataset: Breast Cancer Wisconsin                   ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    # ── Step 1: Load ──────────────────────────────────────────────
    print("▸ Step 1/6 — Loading data …")
    df = load_data()

    # ── Step 2: Explore ───────────────────────────────────────────
    print("▸ Step 2/6 — Exploring data …")
    explore_data(df)

    # ── Step 3: Visualise ─────────────────────────────────────────
    print("▸ Step 3/6 — Generating visualisations …")
    visualize_data(df)

    # ── Step 4: Preprocess ────────────────────────────────────────
    print("▸ Step 4/6 — Preprocessing …")
    X_train, X_test, y_train, y_test, scaler, features = preprocess_data(df)

    # ── Step 5: Train ─────────────────────────────────────────────
    print("▸ Step 5/6 — Training models …")
    trained_models = train_models(X_train, y_train)

    # ── Step 6: Evaluate ──────────────────────────────────────────
    print("▸ Step 6/6 — Evaluating models …")
    results   = evaluate_all_models(trained_models, X_test, y_test)
    plot_confusion_matrices(results)
    plot_metric_comparison(results)
    summary   = print_summary_table(results)

    # ── Save every model (best model is labelled clearly) ─────────
    best_name = get_best_model_name(results)
    for name, model in trained_models.items():
        save_model(model, name,
                   extra={"scaler": scaler, "features": features})

    print(f"\n✅ Pipeline complete!")
    print(f"   Best model : {best_name}")
    print(f"   Models saved in : ./models/")
    print(f"   Plots saved in  : ./data/plots/")
    print(f"\n   Run  python main.py --predict  to test the model interactively.\n")


# ─── Predict Mode ─────────────────────────────────────────────────────────────
def run_predict(demo: bool = False) -> None:
    """Load the best model and accept user input for prediction."""
    if demo:
        # Use dataset mean values — great for a quick demo without typing 30 numbers
        print("\n[main] Demo mode: using dataset mean values for all features.")
        DEMO_VALUES = [
            14.127, 19.290, 91.969, 654.889,
            0.096,  0.104,  0.089,  0.049,  0.181, 0.063,
            0.405,  1.217,  2.866,  40.337,
            0.007,  0.025,  0.032,  0.012,  0.021, 0.004,
            16.269, 25.677, 107.261, 880.583,
            0.132,  0.254,  0.272,  0.115,  0.290, 0.084,
        ]
        result = predict_single(DEMO_VALUES, model_name="Random Forest")
        print("\n╔══════════════════════════════════╗")
        print("║  DEMO PREDICTION RESULT          ║")
        print("╚══════════════════════════════════╝")
        print(f"  Diagnosis   : {result['label']}")
        print(f"  Confidence  : {result['confidence']*100:.1f}%")
        print(f"  P(malignant): {result['prob_malignant']*100:.1f}%")
        print(f"  P(benign)   : {result['prob_benign']*100:.1f}%\n")
    else:
        interactive_cli(model_name="Random Forest")


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ML Fundamentals Project — Breast Cancer Classifier"
    )
    parser.add_argument(
        "--predict", action="store_true",
        help="Skip training; load saved model and predict on new input."
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Use with --predict: auto-fill feature values with dataset means."
    )
    args = parser.parse_args()

    if args.predict:
        run_predict(demo=args.demo)
    else:
        run_pipeline()
