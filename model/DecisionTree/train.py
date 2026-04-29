import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------------
# Paths and split dates
# ---------------------------------------------------------------------------

TRAINING_DATA_PATH = Path("data/processed/training_data.jsonl")
MODEL_DIR = Path("decision_checkpoints")
PLOT_DIR = Path("decision_plots")

TRAIN_END = "2025-09-30"
VAL_END   = "2025-11-30"

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

MAX_DEPTH = 10    # None = fully grown; tune this to control overfitting
MIN_SAMPLES_SPLIT = 20
NUM_CLASSES  = 7
RANDOM_STATE = 67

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

def save_tree_plot(model: DecisionTreeClassifier, max_display_depth: int = 4) -> None:
    """Save a visual of the top levels of the decision tree."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(24, 8))
    plot_tree(
        model,
        max_depth=max_display_depth,
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(f"Decision Tree (showing top {max_display_depth} levels)")
    fig.savefig(PLOT_DIR / "decision_tree.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Tree plot saved to {PLOT_DIR / 'decision_tree.png'}")


def save_feature_importance_plot(model: DecisionTreeClassifier) -> None:
    """Bar chart of the top 20 most important features."""
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1][:20]

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(indices)), importances[indices])
    ax.set_xticks(range(len(indices)))
    ax.set_xticklabels([f"f{i}" for i in indices], rotation=45, ha="right")
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Importance (Gini)")
    ax.set_title("Top 20 feature importances")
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

    model = DecisionTreeClassifier(
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    # Evaluate on all splits
    for name, X, y in [("Train", X_train, y_train),
                        ("Val",   X_val,   y_val),
                        ("Test",  X_test,  y_test)]:
        preds = model.predict(X)
        acc   = accuracy_score(y, preds)
        print(f"\n{name} accuracy: {acc:.4f}")

    print("\nTest classification report:")
    print(classification_report(y_test, model.predict(X_test),
                                 labels=[f"bucket_{i}" for i in range(NUM_CLASSES)]))

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "decision_tree.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {model_path}")

    # Save plots
    save_tree_plot(model)
    save_feature_importance_plot(model)


if __name__ == "__main__":
    main()