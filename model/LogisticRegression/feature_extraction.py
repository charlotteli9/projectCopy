"""
tune_logistic.py — Hyperparameter search for the Logistic Regression classifier.

Searches over both L1 and L2 regularization penalties and their strengths (C),
then re-evaluates the best model on val and test.
Results are saved to logistic_tuning_results.json.
"""

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import loguniform
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report

from train import load_and_split, NUM_CLASSES

# ---------------------------------------------------------------------------
# Tuning config
# ---------------------------------------------------------------------------

N_ITER       = 60
CV_FOLDS     = 5
SCORING      = "accuracy"
RANDOM_STATE = 67
N_JOBS       = -1

RESULTS_PATH = Path("LogisticRegression/logistic_tuning_results.json")
MODEL_DIR    = Path("LogisticRegression/logistic_checkpoints")

# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------
# C is the inverse regularization strength — smaller = stronger regularization.
# We sample it on a log scale because the effect of going from C=0.001 to
# C=0.01 is just as meaningful as going from C=1 to C=10.
#
# loguniform(a, b) samples floats uniformly on the log scale between a and b.
#
# Note: saga is the only solver that supports both l1 and l2, so it is fixed.

MAX_ITER = 1000   # fixed; not a model parameter worth tuning

PARAM_DIST = {
    "logistic__penalty":      ["l1", "l2"],
    "logistic__C":            loguniform(1e-4, 1e2),   # search from 0.0001 to 100
    "logistic__class_weight": [None, "balanced"],
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split()

    # Wrap scaler + model in a Pipeline so the scaler is fitted only on the
    # training fold during cross-validation, preventing data leakage
    pipeline = Pipeline([
        ("scaler",   StandardScaler()),
        ("logistic", LogisticRegression(
            solver="saga",
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
            n_jobs=1,                   # parallelism handled at the CV level
        )),
    ])

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=PARAM_DIST,
        n_iter=N_ITER,
        scoring=SCORING,
        cv=cv,
        refit=True,
        verbose=2,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        return_train_score=True,
    )

    print(f"Starting randomized search ({N_ITER} iterations × {CV_FOLDS} folds)…\n")
    search.fit(X_train, y_train)

    best = search.best_estimator_
    print("\n" + "="*60)
    print("Best params:")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")
    print(f"\nBest CV {SCORING}: {search.best_score_:.4f}")

    # Evaluate on all splits
    for name, X, y in [("Train", X_train, y_train),
                        ("Val",   X_val,   y_val),
                        ("Test",  X_test,  y_test)]:
        preds = best.predict(X)
        acc   = accuracy_score(y, preds)
        print(f"{name} accuracy: {acc:.4f}")

    print("\nTest classification report:")
    print(classification_report(
        y_test,
        best.predict(X_test),
        labels=list(range(NUM_CLASSES)),
        target_names=[f"bucket_{i}" for i in range(NUM_CLASSES)],
    ))

    # Save best pipeline (scaler + model together)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "logistic_regression_tuned.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(best, f)
    print(f"\nBest pipeline saved to {model_path}")

    # Save full results for later analysis
    cv_results = []
    for i, params in enumerate(search.cv_results_["params"]):
        cv_results.append({
            "rank":             int(search.cv_results_["rank_test_score"][i]),
            "mean_cv_score":    float(search.cv_results_["mean_test_score"][i]),
            "std_cv_score":     float(search.cv_results_["std_test_score"][i]),
            "mean_train_score": float(search.cv_results_["mean_train_score"][i]),
            "params":           {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                 for k, v in params.items()},
        })

    cv_results.sort(key=lambda r: r["rank"])

    with open(RESULTS_PATH, "w") as f:
        json.dump({
            "best_params":   search.best_params_,
            "best_cv_score": search.best_score_,
            "all_results":   cv_results,
        }, f, indent=2, default=str)

    print(f"Full results saved to {RESULTS_PATH}")
    print("\nTop 5 configurations:")
    for r in cv_results[:5]:
        p = r["params"]
        print(f"  #{r['rank']}  cv={r['mean_cv_score']:.4f} ± {r['std_cv_score']:.4f}  "
              f"penalty={p['logistic__penalty']}  C={p['logistic__C']:.5f}  "
              f"train={r['mean_train_score']:.4f}")


if __name__ == "__main__":
    main()