import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------------
# Paths and split dates
# ---------------------------------------------------------------------------

TRAINING_DATA_PATH = Path("data/processed/training_data.jsonl")
MODEL_DIR = Path("forest_checkpoints")
PLOT_DIR = Path("forest_plots")

TRAIN_END = "2025-09-30"
VAL_END   = "2025-11-30"

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

N_ESTIMATORS      = 450   # number of trees; more = better but slower
MAX_DEPTH         = None    # None = fully grown; tune to control overfitting
MIN_SAMPLES_SPLIT = 14
MAX_FEATURES      = "log2"  # features considered per split ("sqrt" is standard for classification)
RANDOM_STATE      = 67
NUM_CLASSES       = 7

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def build_input_vector(row: dict) -> list[float]:
    """
    Flatten one training row into a 64-element input vector.

    Order:
        prices          [7]   bucket prices delta -3..+3
        hourly_temp     [24]  centered hourly forecast temps
        hourly_precip   [24]  hourly forecast precipitation
        forecast_max    [1]   centered daily max temp
        forecast_min    [1]   centered daily min temp
        hours_to_res    [1]   hours until resolution
        bucket_width    [1]   bucket width in Celsius
        is_celsius      [1]   regime flag
        q1,q2,q3,q4    [4]   season one-hot
    Total: 7+24+24+1+1+1+1+1+4 = 64
    """
    vec = (
        row["prices"]           +   # 7
        row["hourly_temp"]      +   # 24
        row["hourly_precip"]    +   # 24
        [row["forecast_max_temp_c"],
         row["forecast_min_temp_c"],
         row["hours_to_resolution"],
         row["bucket_width_c"],
         float(row["is_celsius"]),
         float(row["q1"]),
         float(row["q2"]),
         float(row["q3"]),
         float(row["q4"])]         # 9
    )
    assert len(vec) == 64, f"Expected 64 features, got {len(vec)}"
    return vec


def load_and_split():
    """
    Load training_data.jsonl and split chronologically by target_date.
    Returns X_train, y_train, X_val, y_val, X_test, y_test as numpy arrays.
    """
    X_train, y_train = [], []
    X_val,   y_val   = [], []
    X_test,  y_test  = [], []

    with open(TRAINING_DATA_PATH) as f:
        for line in f:
            row = json.loads(line)
            x   = build_input_vector(row)
            y   = row["label"].index(1)
            td  = row["target_date"]

            if td <= TRAIN_END:
                X_train.append(x); y_train.append(y)
            elif td <= VAL_END:
                X_val.append(x);   y_val.append(y)
            else:
                X_test.append(x);  y_test.append(y)

    return (np.array(X_train), np.array(y_train),
            np.array(X_val),   np.array(y_val),
            np.array(X_test),  np.array(y_test))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def save_oob_curve(model: RandomForestClassifier) -> None:
    """
    Plot OOB error as a function of the number of trees.
    Requires oob_score=True and warm_start bookkeeping — here we compute it
    post-hoc by iterating over the per-tree OOB predictions stored in the
    fitted estimator via the staged approach below.

    Because sklearn's RandomForestClassifier doesn't expose staged OOB scores
    directly, we re-train incrementally using warm_start to collect the curve.
    This function is intentionally called *instead* of re-using the already-
    fitted model, so it does duplicate some work — remove it if training time
    is a concern.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # We need the training data to refit; caller passes the model which
    # already has the fitted attributes we need for feature count, so we
    # just read n_features from it.  The curve data is passed in separately.
    oob_errors = getattr(model, "_oob_error_curve", None)
    if oob_errors is None:
        print("No OOB curve data found; skipping OOB plot.")
        return

    steps, errors = zip(*oob_errors)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, errors, linewidth=1.5)
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("OOB error rate")
    ax.set_title("Random Forest — OOB error vs. number of trees")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "oob_curve.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"OOB curve saved to {PLOT_DIR / 'oob_curve.png'}")


def save_feature_importance_plot(model: RandomForestClassifier) -> None:
    """Bar chart of the top 20 most important features (mean decrease in impurity)."""
    importances = model.feature_importances_
    std         = np.std([t.feature_importances_ for t in model.estimators_], axis=0)
    indices     = np.argsort(importances)[::-1][:20]

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        range(len(indices)),
        importances[indices],
        yerr=std[indices],
        capsize=3,
    )
    ax.set_xticks(range(len(indices)))
    ax.set_xticklabels([f"f{i}" for i in indices], rotation=45, ha="right")
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Importance (mean decrease in Gini ± std)")
    ax.set_title("Top 20 feature importances across all trees")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Feature importance plot saved to {PLOT_DIR / 'feature_importance.png'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split()

    # ------------------------------------------------------------------
    # Build the OOB error curve by growing the forest incrementally.
    # We double the tree count at each step for a quick logarithmic sweep.
    # ------------------------------------------------------------------
    oob_error_curve = []
    checkpoints = sorted(set(
        [1] + [2**i for i in range(1, 20) if 2**i <= N_ESTIMATORS] + [N_ESTIMATORS]
    ))

    forest = RandomForestClassifier(
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=2, 
        n_estimators =450,
        criterion="entropy",
        max_features=MAX_FEATURES,
        oob_score=True,
        warm_start=True,       # lets us add trees without refitting from scratch
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("Growing forest…")
    for n in checkpoints:
        forest.set_params(n_estimators=n)
        forest.fit(X_train, y_train)
        oob_err = 1.0 - forest.oob_score_
        oob_error_curve.append((n, oob_err))
        print(f"  {n:>4} trees  OOB error: {oob_err:.4f}")

    # Attach curve data so the plotting helper can find it
    forest._oob_error_curve = oob_error_curve

    # Evaluate on all splits
    for name, X, y in [("Train", X_train, y_train),
                        ("Val",   X_val,   y_val),
                        ("Test",  X_test,  y_test)]:
        preds = forest.predict(X)
        acc   = accuracy_score(y, preds)
        print(f"\n{name} accuracy: {acc:.4f}")

    print(f"\nFinal OOB accuracy: {forest.oob_score_:.4f}")

    print("\nTest classification report:")
    print(classification_report(
        y_test,
        forest.predict(X_test),
        labels=list(range(NUM_CLASSES)),
        target_names=[f"bucket_{i}" for i in range(NUM_CLASSES)],
    ))

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "random_forest.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(forest, f)
    print(f"\nModel saved to {model_path}")

    # Save plots
    save_oob_curve(forest)
    save_feature_importance_plot(forest)


if __name__ == "__main__":
    main()