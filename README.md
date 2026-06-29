# 🔬 Machine Learning Fundamentals Project

A complete, beginner-friendly end-to-end machine learning pipeline built with
Python and scikit-learn, using the **Breast Cancer Wisconsin** dataset to
classify tumours as *malignant* or *benign*.

---

## 📋 Project Overview

This project walks through every stage of a real ML workflow:

| Stage | What happens |
|---|---|
| **Load** | Pull the Breast Cancer dataset from scikit-learn |
| **Explore** | Summarise shape, class balance, data types, missing values |
| **Visualise** | Class distribution, feature correlations, KDE distributions |
| **Preprocess** | Handle missing values, stratified split, StandardScaler |
| **Train** | Logistic Regression, Decision Tree, Random Forest |
| **Evaluate** | Accuracy, Precision, Recall, F1, Confusion Matrix |
| **Compare** | Ranked summary table + grouped bar chart |
| **Save** | Best model persisted to `models/` via Pickle |
| **Predict** | Interactive CLI for new patient data |

---

## 📊 Dataset

**Breast Cancer Wisconsin (Diagnostic)**  
Source: UCI Machine Learning Repository (available via `sklearn.datasets`)

| Property | Value |
|---|---|
| Samples | 569 |
| Features | 30 numeric (radius, texture, perimeter, area, …) |
| Classes | Malignant (212) · Benign (357) |
| Missing values | None |

Each feature is computed from a digitised image of a fine needle aspirate (FNA)
of a breast mass and describes characteristics of the cell nuclei present.

---

## 📁 Project Structure

```
MachineLearningFundamentals/
│
├── data/
│   ├── breast_cancer.csv          # Raw dataset saved as CSV
│   └── plots/
│       ├── class_distribution.png
│       ├── feature_correlations.png
│       ├── feature_distributions.png
│       ├── confusion_matrices.png
│       └── model_comparison.png
│
├── models/
│   ├── logistic_regression.pkl    # Trained + scaler bundled
│   ├── decision_tree.pkl
│   └── random_forest.pkl
│
├── notebooks/
│   └── exploration.ipynb          # Step-by-step Jupyter walkthrough
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py              # Data loading, cleaning, scaling
│   ├── train.py                   # Model definitions + save/load
│   ├── evaluate.py                # Metrics, plots, rankings
│   └── predict.py                 # Inference + interactive CLI
│
├── main.py                        # Orchestrator + argparse entry point
├── requirements.txt
└── README.md
```

### Why each file exists

| File | Purpose |
|---|---|
| `src/preprocess.py` | All data logic in one place — swap datasets by editing only this file |
| `src/train.py` | Model definitions separated from data — add new models without touching preprocessing |
| `src/evaluate.py` | Evaluation isolated from training — change metrics without retraining |
| `src/predict.py` | Prediction separated — can be wrapped in a REST API independently |
| `main.py` | Thin orchestrator; ties steps together without containing logic |

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourname/MachineLearningFundamentals.git
cd MachineLearningFundamentals

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run the full pipeline (train → evaluate → save)

```bash
python main.py
```

This will:
- Download and save the dataset to `data/`
- Generate 5 exploratory plots in `data/plots/`
- Train 3 models and print a ranked comparison
- Save all trained models to `models/`

### Interactive prediction CLI

```bash
python main.py --predict
```

You'll be prompted to enter each of the 30 features (press **Enter** to use the
dataset mean for any field).

### Quick demo (uses dataset mean values automatically)

```bash
python main.py --predict --demo
```

---

## 📈 Results

All results from the trained pipeline (on a fixed `random_state=42` split):

| Rank | Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|---|
| 🥇 1 | **Logistic Regression** | **98.25%** | **98.61%** | **98.61%** | **98.61%** |
| 🥈 2 | Random Forest | 95.61% | 95.89% | 97.22% | 96.55% |
| 🥉 3 | Decision Tree | 92.11% | 95.65% | 91.67% | 93.62% |

**Key insight:** Logistic Regression outperformed tree-based models on this
dataset because the features are well-scaled and the decision boundary is
approximately linear after StandardScaler normalisation.

---

## 🔮 Future Enhancements

| Enhancement | Description |
|---|---|
| **Hyperparameter tuning** | `GridSearchCV` or `RandomizedSearchCV` to find optimal `C`, `max_depth`, `n_estimators` |
| **Cross-validation** | `cross_val_score` with k=5 or k=10 folds for more reliable estimates |
| **Flask API** | Wrap `predict_single()` in a `/predict` POST endpoint |
| **FastAPI** | Async REST API with automatic OpenAPI docs |
| **Streamlit dashboard** | Interactive web UI — no HTML/JS required |
| **Docker** | `Dockerfile` + `docker-compose.yml` for one-command deployment |
| **MLflow tracking** | Log metrics and artifacts for experiment comparison |
| **Feature importance** | SHAP values for model explainability |
| **More algorithms** | SVM, k-NN, Gradient Boosting, XGBoost |
| **ROC / AUC curves** | Better evaluation for imbalanced datasets |

---

## 🧠 Skills Demonstrated

- End-to-end ML pipeline design
- Exploratory Data Analysis (EDA) with Pandas
- Data visualisation with Matplotlib & Seaborn
- Feature scaling with StandardScaler
- Stratified train/test splitting
- Training and comparing multiple classification algorithms
- Model evaluation with Accuracy, Precision, Recall, F1, Confusion Matrix
- Model persistence with Pickle
- Modular, production-style Python project structure
- Argparse command-line interface

---

## 📄 License

MIT — free to use, modify, and distribute.
