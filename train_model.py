"""
Train the ShelfSense Decision Tree model.

Run:  python train_model.py

NOTE: The data used here is SYNTHETIC (made up by a random simulation).
It does not come from any real shop, so the scores say nothing about
real-world performance.
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts to files, without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

# Paths are relative to this file, so the script works from any folder
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "inventory_data.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
PLOT_PATH = BASE_DIR / "confusion_matrix.png"

RANDOM_STATE = 42  # fixed seed so results can be repeated
LABELS = ["LOW", "MEDIUM", "HIGH"]  # also the order used in reports
TARGET = "risk_level"
INPUT_COLUMNS = ["category", "days_to_expiry", "stock_quantity", "avg_daily_sales"]

# Made-up demand multiplier for each category (part of the simulation only)
CATEGORY_DEMAND = {
    "Bakery": 0.85,
    "Dairy": 1.00,
    "Fruits": 0.90,
    "Meat": 0.80,
    "Vegetables": 0.95,
}


def generate_synthetic_data(n_rows=1000):
    """Create the synthetic dataset by simulating how much stock sells."""
    rng = np.random.default_rng(RANDOM_STATE)
    data = pd.DataFrame({
        "category": rng.choice(list(CATEGORY_DEMAND), n_rows),
        "days_to_expiry": rng.integers(1, 16, n_rows),       # 1 to 15
        "stock_quantity": rng.integers(10, 301, n_rows),     # 10 to 300
        "avg_daily_sales": rng.uniform(1, 30, n_rows).round(1),
    })

    # Real demand is never exactly the average, so add random noise
    noise = rng.lognormal(mean=0.0, sigma=0.25, size=n_rows)
    demand = (data["avg_daily_sales"] * data["days_to_expiry"]
              * data["category"].map(CATEGORY_DEMAND) * noise)
    unsold_share = (data["stock_quantity"] - demand).clip(lower=0) / data["stock_quantity"]

    # Label: up to 10% unsold = LOW, up to 40% = MEDIUM, above that = HIGH.
    # 'demand' and 'unsold_share' are deliberately NOT saved: they describe the
    # future, and giving them to the model would be data leakage.
    data[TARGET] = np.select(
        [unsold_share <= 0.10, unsold_share <= 0.40], ["LOW", "MEDIUM"], default="HIGH"
    )
    return data


def add_features(data):
    """
    Feature engineering: build more useful columns from the raw inputs.

    Each row is calculated on its own (no dataset-wide averages), so nothing
    leaks from the test set. app.py imports this same function, which keeps
    training and prediction consistent.
    """
    features = data[INPUT_COLUMNS].copy()
    sales = features["avg_daily_sales"].clip(lower=0.1)  # avoid divide by zero

    # How many days the current stock would last
    features["days_of_stock"] = features["stock_quantity"] / sales
    # Share of stock expected to sell before expiry (above 1 = more than enough demand)
    features["sell_through_ratio"] = (
        features["avg_daily_sales"] * features["days_to_expiry"]
        / features["stock_quantity"]
    )
    # Units expected to be left over at the average sales rate
    features["expected_leftover"] = (
        features["stock_quantity"]
        - features["avg_daily_sales"] * features["days_to_expiry"]
    ).clip(lower=0)
    return features


def main():
    # 1. Load the data (create it first if the CSV is missing)
    if not DATA_PATH.exists():
        generate_synthetic_data().to_csv(DATA_PATH, index=False)
        print(f"Created synthetic dataset: {DATA_PATH.name}")
    data = pd.read_csv(DATA_PATH)

    # Basic cleaning
    data = data.dropna().drop_duplicates()
    print(f"Rows: {len(data)}")
    print(data[TARGET].value_counts().to_string(), "\n")

    # 2. Features (X) and target (y)
    X = add_features(data)
    y = data[TARGET]

    # 3. Train/test split. 'stratify' keeps the class mix equal in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # 4. Pipeline: encode the category, then train the tree.
    # The encoder learns from training data only, which prevents leakage.
    preprocess = ColumnTransformer(
        [("category", OneHotEncoder(handle_unknown="ignore"), ["category"])],
        remainder="passthrough",  # keep numeric columns unchanged
    )
    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("tree", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ])

    # 5. Choose tree settings by 5-fold cross-validation on TRAINING data only
    search = GridSearchCV(
        pipeline,
        {"tree__max_depth": [3, 4, 5, 6, 8], "tree__min_samples_leaf": [1, 5, 10]},
        cv=5,
        scoring="f1_macro",
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_

    # 6. Evaluate once on the unseen test set
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    # 'macro' = simple average over the three classes
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    matrix = confusion_matrix(y_test, y_pred, labels=LABELS)
    report = classification_report(y_test, y_pred, labels=LABELS, zero_division=0)

    # Baseline: always guess the most common class. The tree should beat this.
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_accuracy = accuracy_score(y_test, baseline.predict(X_test))

    # Second comparison: a hand-written rule with no machine learning at all.
    # It applies the same cut-offs to the leftover share at average sales.
    leftover_share = X_test["expected_leftover"] / X_test["stock_quantity"]
    rule_pred = np.select(
        [leftover_share <= 0.10, leftover_share <= 0.40], ["LOW", "MEDIUM"], default="HIGH"
    )
    rule_accuracy = accuracy_score(y_test, rule_pred)

    print(f"Best settings: {search.best_params_}")
    print(f"Cross-validation macro F1: {search.best_score_:.3f}")
    print(f"Train accuracy:    {model.score(X_train, y_train):.3f}")
    print(f"Test accuracy:     {accuracy:.3f}")
    print(f"Baseline accuracy: {baseline_accuracy:.3f}")
    print(f"Formula accuracy:  {rule_accuracy:.3f}")
    print(f"Macro precision:   {precision:.3f}")
    print(f"Macro recall:      {recall:.3f}")
    print(f"Macro F1-score:    {f1:.3f}\n")
    print(report)
    print("Confusion matrix (rows = actual, columns = predicted), order:", LABELS)
    print(matrix)

    # 7. Confusion matrix chart
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion matrix (synthetic test data)")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()

    # 8. Save the whole pipeline and its test results together
    joblib.dump({
        "model": model,
        "metrics": {
            "Accuracy": accuracy,
            "Precision (macro)": precision,
            "Recall (macro)": recall,
            "F1-score (macro)": f1,
        },
        "baseline_accuracy": baseline_accuracy,
        "rule_accuracy": rule_accuracy,
        "confusion_matrix": matrix,
        "report": report,
        "test_rows": len(y_test),
    }, MODEL_PATH)
    print(f"\nSaved {MODEL_PATH.name} and {PLOT_PATH.name}")


if __name__ == "__main__":
    main()
