import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------------
# Paths and split dates
# ---------------------------------------------------------------------------

TRAINING_DATA_PATH = Path("data/processed/training_data.jsonl")
MODEL_DIR = Path("logistic_checkpoints")
PLOT_DIR = Path("logistic_plots")

TRAIN_END = "2025-09-30"
VAL_END   = "2025-11-30"

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

C = 1.7444777119716253 # inverse regularization strength; smaller = more regularized
PENALTY = "l2"     # "l1" for sparsity, "l2" for general, "elasticnet" for both
SOLVER = "lbfgs"  # lbfgs works well for l2 + multiclass; use "saga" for l1/elasticnet
MAX_ITER = 1000     # increase if model warns it didn't converge
NUM_CLASSES = 7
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

def save_coefficient_plot(model: LogisticRegression) -> None:
    """
    Heatmap of coefficients — one row per class, one column per feature.
    Shows which features push the model toward each bucket.
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    coefs = model.coef_                        # shape: (NUM_CLASSES, 64)
    fig, ax = plt.subplots(figsize=(18, 5))
    im = ax.imshow(coefs, aspect="auto", cmap="RdBu_r",
                   vmin=-np.abs(coefs).max(), vmax=np.abs(coefs).max())
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels([f"bucket_{i}" for i in range(NUM_CLASSES)])
    ax.set_xlabel("Feature index")
    ax.set_title("Logistic Regression coefficients (red = positive, blue = negative)")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "coefficients.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Coefficient plot saved to {PLOT_DIR / 'coefficients.png'}")


def save_feature_importance_plot(model: LogisticRegression) -> None:
    """
    Bar chart of the top 20 features by mean absolute coefficient across all classes.
    Mirrors the feature importance plot from the tree models.
    """
    importances = np.abs(model.coef_).mean(axis=0)   # mean |coef| across 7 classes
    indices     = np.argsort(importances)[::-1][:20]

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(indices)), importances[indices])
    ax.set_xticks(range(len(indices)))
    ax.set_xticklabels([f"f{i}" for i in indices], rotation=45, ha="right")
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Mean |coefficient| across classes")
    ax.set_title("Top 20 features by mean absolute coefficient")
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

    # Logistic regression is sensitive to feature scale — always standardize
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    model = LogisticRegression(
        C=C,
        penalty=PENALTY,
        solver=SOLVER,
        max_iter=MAX_ITER,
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
                                 labels=list(range(NUM_CLASSES)),
                                 target_names=[f"bucket_{i}" for i in range(NUM_CLASSES)]))

    # Save model and scaler together so inference always uses the same scaling
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "logistic_regression.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler}, f)
    print(f"\nModel saved to {model_path}")

    # Save plots
    save_coefficient_plot(model)
    save_feature_importance_plot(model)


if __name__ == "__main__":
    main()