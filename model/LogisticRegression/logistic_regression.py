"""
model/logistic_regression.py

Multinomial Logistic Regression classifier for the temperature bucket problem.
Uses the same training_data.jsonl and train/val/test split as train.py.

Run: python logistic_regression.py
"""

import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------------------------
# Paths and split dates
# ---------------------------------------------------------------------------

TRAINING_DATA_PATH = Path("data/processed/training_data.jsonl")

TRAIN_END = "2025-09-30"
VAL_END   = "2025-11-30"

RANDOM_STATE = 67

# ---------------------------------------------------------------------------
# Best config — fill in after running sweep_lr.py
# ---------------------------------------------------------------------------

BEST_CONFIG = {
    "C":       0.001,      # inverse regularization strength — smaller = stronger
    "penalty": "l2",     # "l1", "l2", or "elasticnet"
    "l1_ratio": None,    # only used when penalty="elasticnet", range 0.0–1.0
    "max_iter": 1000,
}

# ---------------------------------------------------------------------------
# Feature extraction — identical to train.py and random_forest.py
# ---------------------------------------------------------------------------

def build_input_vector(row: dict) -> list[float]:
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
    X_train, y_train = [], []
    X_val,   y_val   = [], []
    X_test,  y_test  = [], []

    with open(TRAINING_DATA_PATH) as f:
        for line in f:
            row   = json.loads(line)
            x     = build_input_vector(row)
            label = row["label"].index(1)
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
# CE loss
# ---------------------------------------------------------------------------

def ce_loss(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean cross-entropy loss — comparable to Lightning val_loss."""
    total = 0.0
    for i in range(len(labels)):
        p = max(probs[i, labels[i]], 1e-12)
        total -= math.log(p)
    return total / len(labels)


# ---------------------------------------------------------------------------
# Train and evaluate
# ---------------------------------------------------------------------------

def train_and_evaluate(
    C:         float = 1.0,
    penalty:   str   = "l2",
    l1_ratio:  float = None,
    max_iter:  int   = 1000,
) -> dict:
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split()

    # sklearn 1.5+: penalty parameter deprecated.
    # Use solver + l1_ratio to control regularization type:
    #   l2         → lbfgs, no l1_ratio
    #   l1         → saga,  no l1_ratio
    #   elasticnet → saga,  l1_ratio between 0.0 and 1.0
    if penalty == "elasticnet":
        solver = "saga"
    elif penalty == "l1":
        solver = "saga"
    else:
        solver = "lbfgs"

    kwargs = dict(
        C=C,
        solver=solver,
        max_iter=max_iter,
        random_state=RANDOM_STATE,
    )
    if penalty == "elasticnet":
        kwargs["l1_ratio"] = l1_ratio if l1_ratio is not None else 0.5
    elif penalty == "l1":
        kwargs["l1_ratio"] = 0.0   # pure L1 in elasticnet terms

    print(f"\nTraining Logistic Regression — "
          f"penalty={penalty}, C={C}, "
          f"l1_ratio={l1_ratio if penalty == 'elasticnet' else 'N/A'}, "
          f"solver={solver}")

    clf = LogisticRegression(**kwargs)
    clf.fit(X_train, y_train)

    # ── Train metrics ─────────────────────────────────────────────────────
    train_probs = clf.predict_proba(X_train)
    train_acc   = accuracy_score(y_train, clf.predict(X_train))
    train_ce    = ce_loss(train_probs, y_train)

    # ── Val metrics ───────────────────────────────────────────────────────
    val_probs   = clf.predict_proba(X_val)
    val_acc     = accuracy_score(y_val, clf.predict(X_val))
    val_ce      = ce_loss(val_probs, y_val)

    # ── Test metrics ──────────────────────────────────────────────────────
    test_probs  = clf.predict_proba(X_test)
    test_acc    = accuracy_score(y_test, clf.predict(X_test))
    test_ce     = ce_loss(test_probs, y_test)

    print(f"\nResults:")
    print(f"  {'':10}  {'loss (CE)':>12}  {'accuracy':>10}")
    print(f"  {'train':10}  {train_ce:>12.4f}  {train_acc:>10.3f}")
    print(f"  {'val':10}  {val_ce:>12.4f}  {val_acc:>10.3f}")
    print(f"  {'test':10}  {test_ce:>12.4f}  {test_acc:>10.3f}")

    return {
        "train_ce": train_ce, "train_acc": train_acc,
        "val_ce":   val_ce,   "val_acc":   val_acc,
        "test_ce":  test_ce,  "test_acc":  test_acc,
        "model":    clf,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_and_evaluate(**{k: v for k, v in BEST_CONFIG.items()
                          if k != "max_iter" or True})
