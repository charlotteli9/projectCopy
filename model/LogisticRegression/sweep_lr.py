"""

Grid search over Logistic Regression hyperparameters.
Results saved incrementally to lr_sweep_results.jsonl.

"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from temp.model.LogisticRegression.logistic_regression import load_and_split, ce_loss, RANDOM_STATE

# ---------------------------------------------------------------------------
# Grid definition
# ---------------------------------------------------------------------------

# Each entry is (penalty, C, l1_ratio)
# l1_ratio is only relevant for elasticnet — set to None for l1/l2
GRID = [
    ("l2",         0.001, None),
    ("l2",         0.01,  None),
    ("l2",         0.1,   None),
    ("l2",         1.0,   None),
    ("l2",         10.0,  None),
    ("l2",         100.0, None),
    ("l1",         0.001, None),
    ("l1",         0.01,  None),
    ("l1",         0.1,   None),
    ("l1",         1.0,   None),
    ("l1",         10.0,  None),
    ("l1",         100.0, None),
    ("elasticnet", 0.1,   0.25),
    ("elasticnet", 0.1,   0.5),
    ("elasticnet", 0.1,   0.75),
    ("elasticnet", 1.0,   0.25),
    ("elasticnet", 1.0,   0.5),
    ("elasticnet", 1.0,   0.75),
    ("elasticnet", 10.0,  0.25),
    ("elasticnet", 10.0,  0.5),
    ("elasticnet", 10.0,  0.75),
]

MAX_ITER     = 1000
RESULTS_PATH = Path("lr_sweep_results.jsonl")

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def run_sweep():
    total = len(GRID)
    print(f"Loading data...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split()

    print(f"\nStarting LR sweep: {total} combinations\n")

    best_val_ce = float("inf")
    best_config = None

    for i, (penalty, C, l1_ratio) in enumerate(GRID):
        if penalty == "elasticnet":
            solver = "saga"
        elif penalty == "l1":
            solver = "saga"
        else:
            solver = "lbfgs"

        kwargs = dict(
            C=C,
            solver=solver,
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
        )
        if penalty == "elasticnet":
            kwargs["l1_ratio"] = l1_ratio
        elif penalty == "l1":
            kwargs["l1_ratio"] = 0.0  

        clf = LogisticRegression(**kwargs)
        clf.fit(X_train, y_train)

        train_probs = clf.predict_proba(X_train)
        train_ce    = ce_loss(train_probs, y_train)
        train_acc   = accuracy_score(y_train, clf.predict(X_train))

        val_probs   = clf.predict_proba(X_val)
        val_ce      = ce_loss(val_probs, y_val)
        val_acc     = accuracy_score(y_val, clf.predict(X_val))

        result = {
            "penalty":  penalty,
            "C":        C,
            "l1_ratio": l1_ratio,
            "train_ce": round(train_ce, 4),
            "train_acc": round(train_acc, 4),
            "val_ce":   round(val_ce,   4),
            "val_acc":  round(val_acc,  4),
        }

        with open(RESULTS_PATH, "a") as f:
            f.write(json.dumps(result) + "\n")

        print(f"[{i+1:2}/{total}] "
              f"penalty={penalty:11}  C={C:7}  "
              f"l1_ratio={str(l1_ratio):4}  "
              f"→  train_ce={train_ce:.4f}  train_acc={train_acc:.3f}  "
              f"val_ce={val_ce:.4f}  val_acc={val_acc:.3f}")

        if val_ce < best_val_ce:
            best_val_ce = val_ce
            best_config = result

    print(f"\n{'='*60}")
    print(f"Sweep complete. Results saved to {RESULTS_PATH}")
    print(f"\nAll results sorted by val_ce:")
    print(f"{'='*60}")

    all_results = []
    with open(RESULTS_PATH) as f:
        for line in f:
            all_results.append(json.loads(line))

    all_results.sort(key=lambda x: x["val_ce"])
    for r in all_results[:10]:
        print(f"  penalty={r['penalty']:11}  C={r['C']:7}  "
              f"l1_ratio={str(r['l1_ratio']):4}  "
              f"→  val_ce={r['val_ce']:.4f}  val_acc={r['val_acc']:.3f}  "
              f"train_ce={r['train_ce']:.4f}  train_acc={r['train_acc']:.3f}")

    print(f"\nBest config: {best_config}")


if __name__ == "__main__":
    run_sweep()
