"""
tune.py — Randomized hyperparameter search for the Random Forest classifier.

Runs RandomizedSearchCV over the training split, then re-evaluates the best
model on val and test.  Results are saved to tuning_results.json so you can
inspect the full run later.
"""

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report

# Reuse data-loading logic from train.py
from train import load_and_split, PLOT_DIR, NUM_CLASSES

# ---------------------------------------------------------------------------
# Tuning config
# ---------------------------------------------------------------------------

N_ITER       = 60    # number of random configs to try; raise for more thorough search
CV_FOLDS     = 5     # stratified k-fold splits inside the training set
SCORING      = "accuracy"
RANDOM_STATE = 67
N_JOBS       = -1    # use all CPU cores

RESULTS_PATH = Path("DecisionForest/tuning_results.json")
MODEL_DIR = Path("DecisionForest/forest_checkpoints")

# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------
# randint(a, b) samples integers from [a, b)
# uniform(a, b) samples floats from [a, a+b]

PARAM_DIST = {
    "n_estimators":      randint(100, 600),
    "max_depth":         [None, 5, 8, 10, 15, 20],
    "min_samples_split": randint(2, 50),
    "min_samples_leaf":  randint(1, 20),
    "max_features":      ["sqrt", "log2", 0.3, 0.5],
    "criterion":         ["gini", "entropy"],
    "bootstrap":         [True],          # keep True so OOB scores remain valid
    "class_weight":      [None, "balanced"],
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split()

    base_model = RandomForestClassifier(
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=PARAM_DIST,
        n_iter=N_ITER,
        scoring=SCORING,
        cv=cv,
        refit=True,           # refit best params on full X_train at the end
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
    print(f"OOB score of best model: {best.oob_score_:.4f}")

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

    # Save best model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "random_forest_tuned.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(best, f)
    print(f"\nBest model saved to {model_path}")

    # Save full results for later analysis
    cv_results = []
    for i, params in enumerate(search.cv_results_["params"]):
        cv_results.append({
            "rank":            int(search.cv_results_["rank_test_score"][i]),
            "mean_cv_score":   float(search.cv_results_["mean_test_score"][i]),
            "std_cv_score":    float(search.cv_results_["std_test_score"][i]),
            "mean_train_score":float(search.cv_results_["mean_train_score"][i]),
            "params":          {k: (v if not isinstance(v, np.integer) else int(v))
                                for k, v in params.items()},
        })

    # Sort by rank for readability
    cv_results.sort(key=lambda r: r["rank"])

    with open(RESULTS_PATH, "w") as f:
        json.dump({
            "best_params":    search.best_params_,
            "best_cv_score":  search.best_score_,
            "all_results":    cv_results,
        }, f, indent=2, default=str)

    print(f"Full results saved to {RESULTS_PATH}")
    print("\nTop 5 configurations:")
    for r in cv_results[:5]:
        print(f"  #{r['rank']}  cv={r['mean_cv_score']:.4f} ± {r['std_cv_score']:.4f}  "
              f"train={r['mean_train_score']:.4f}  params={r['params']}")


if __name__ == "__main__":
    main()