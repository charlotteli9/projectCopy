"""
model/random_forest.py

Random Forest classifier for the temperature bucket distribution problem.
Uses the same training_data.jsonl and train/val/test split as train.py.

The model predicts the most likely bucket (classification), and also outputs
class probabilities for NLL loss comparison against the neural network.

Run: python random_forest.py
"""

import json
import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss

# ---------------------------------------------------------------------------
# Paths and split dates
# ---------------------------------------------------------------------------

TRAINING_DATA_PATH = Path("data/processed/training_data.jsonl")

TRAIN_END = "2025-09-30"
VAL_END   = "2025-11-30"

RANDOM_STATE = 67

# ---------------------------------------------------------------------------
# Feature extraction — identical ordering to train.py
# ---------------------------------------------------------------------------

def build_input_vector(row: dict) -> list[float]:
    """
    Flatten one training row into a 64-element input vector.
    Must match train.py exactly:
        prices          [7]
        hourly_temp     [24]
        hourly_precip   [24]
        forecast_max    [1]
        forecast_min    [1]
        hours_to_res    [1]
        bucket_width    [1]
        is_celsius      [1]
        q1,q2,q3,q4    [4]
    Total: 64
    """
    return (
        row["prices"]
        + row["hourly_temp"]
        + row["hourly_precip"]
        + [
            row["forecast_max_temp_c"],
            row["forecast_min_temp_c"],
            row["hours_to_resolution"],
            row["bucket_width_c"],
            float(row["is_celsius"]),
            float(row["q1"]),
            float(row["q2"]),
            float(row["q3"]),
            float(row["q4"]),
        ]
    )


def load_and_split():
    """
    Load training_data.jsonl and split chronologically.
    Returns X_train, y_train, X_val, y_val, X_test, y_test as numpy arrays.
    """
    X_train, y_train = [], []
    X_val,   y_val   = [], []
    X_test,  y_test  = [], []

    with open(TRAINING_DATA_PATH) as f:
        for line in f:
            row   = json.loads(line)
            x     = build_input_vector(row)
            label = row["label"].index(1)   # one-hot → class index
            td    = row["target_date"]

            if td <= TRAIN_END:
                X_train.append(x); y_train.append(label)
            elif td <= VAL_END:
                X_val.append(x);   y_val.append(label)
            else:
                X_test.append(x);  y_test.append(label)

    print(f"Split sizes — train: {len(X_train):,}  "
          f"val: {len(X_val):,}  test: {len(X_test):,}")

    return (
        np.array(X_train), np.array(y_train),
        np.array(X_val),   np.array(y_val),
        np.array(X_test),  np.array(y_test),
    )


# ---------------------------------------------------------------------------
# NLL from probabilities (matches Lightning's ce_loss for comparison)
# ---------------------------------------------------------------------------

def ce_loss(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean cross-entropy loss — comparable to Lightning val_loss."""
    n = len(labels)
    total = 0.0
    for i in range(n):
        p = max(probs[i, labels[i]], 1e-12)   # clip to avoid log(0)
        total -= math.log(p)
    return total / n


# ---------------------------------------------------------------------------
# Train and evaluate
# ---------------------------------------------------------------------------

def train_and_evaluate(
    n_estimators:  int   = 200,
    max_depth:     int   = None,
    min_samples_leaf: int = 1,
    max_features:  str   = "sqrt",
) -> dict:
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split()

    print(f"\nTraining Random Forest — "
          f"n_estimators={n_estimators}, max_depth={max_depth}, "
          f"min_samples_leaf={min_samples_leaf}, max_features={max_features}")

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=RANDOM_STATE,
        n_jobs=-1,      # use all CPU cores
    )

    clf.fit(X_train, y_train)

    # ── Train metrics ─────────────────────────────────────────────────────
    train_preds  = clf.predict(X_train)
    train_probs  = clf.predict_proba(X_train)
    train_acc    = accuracy_score(y_train, train_preds)
    train_ce    = ce_loss(train_probs, y_train)

    # ── Val metrics ───────────────────────────────────────────────────────
    val_preds    = clf.predict(X_val)
    val_probs    = clf.predict_proba(X_val)
    val_acc      = accuracy_score(y_val, val_preds)
    val_ce      = ce_loss(val_probs, y_val)

    # ── Test metrics ──────────────────────────────────────────────────────
    test_preds   = clf.predict(X_test)
    test_probs   = clf.predict_proba(X_test)
    test_acc     = accuracy_score(y_test, test_preds)
    test_ce     = ce_loss(test_probs, y_test)

    print(f"\nResults:")
    print(f"  {'':10}  {'loss (CE)':>12}  {'accuracy':>10}")
    print(f"  {'train':10}  {train_ce:>12.4f}  {train_acc:>10.3f}")
    print(f"  {'val':10}  {val_ce:>12.4f}  {val_acc:>10.3f}")
    print(f"  {'test':10}  {test_ce:>12.4f}  {test_acc:>10.3f}")

    # ── Feature importances (top 10) ──────────────────────────────────────
    feature_names = (
        [f"price_delta_{i-3}" for i in range(7)]
        + [f"hourly_temp_{i}"  for i in range(24)]
        + [f"hourly_precip_{i}" for i in range(24)]
        + ["forecast_max", "forecast_min",
           "hours_to_resolution", "bucket_width",
           "is_celsius", "q1", "q2", "q3", "q4"]
    )
    importances = clf.feature_importances_
    top10_idx   = np.argsort(importances)[::-1][:10]
    print(f"\nTop 10 feature importances:")
    for rank, idx in enumerate(top10_idx):
        print(f"  {rank+1:2}. {feature_names[idx]:30} {importances[idx]:.4f}")

    return {
        "train_ce": train_ce, "train_acc": train_acc,
        "val_ce":   val_ce,   "val_acc":   val_acc,
        "test_ce":  test_ce,  "test_acc":  test_acc,
        "model":     clf,
    }


# ---------------------------------------------------------------------------
# Best config — fill in after running sweep_rf.py
# ---------------------------------------------------------------------------

BEST_CONFIG = {
    "n_estimators":     500,
    "max_depth":        5,
    "min_samples_leaf": 20,
    "max_features":     "sqrt",
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_and_evaluate(**BEST_CONFIG)