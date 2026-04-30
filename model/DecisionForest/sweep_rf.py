"""

Grid search over Random Forest hyperparameters.
Results saved incrementally to rf_sweep_results.jsonl.

"""

import json
from itertools import product
from pathlib import Path

import numpy as np

from temp.model.DecisionForest.random_forest import load_and_split, ce_loss, RANDOM_STATE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------------------------
# Grid definition
# ---------------------------------------------------------------------------

GRID = {
    "n_estimators":     [100, 200, 500],
    "max_depth":        [5, 10, 20, None], 
    "min_samples_leaf": [1, 5, 20],
    "max_features":     ["sqrt", "log2"],
}

RESULTS_PATH = Path("rf_sweep_results.jsonl")

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def run_sweep():
    keys   = list(GRID.keys())
    combos = list(product(*[GRID[k] for k in keys]))
    total  = len(combos)

    print(f"Loading data...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split()

    print(f"\nStarting RF sweep: {total} combinations\n")

    best_val_ce = float("inf")
    best_config  = None

    for i, values in enumerate(combos):
        config = dict(zip(keys, values))

        clf = RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
            max_features=config["max_features"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        clf.fit(X_train, y_train)

        val_probs  = clf.predict_proba(X_val)
        val_preds  = clf.predict(X_val)
        val_ce    = ce_loss(val_probs, y_val)
        val_acc    = accuracy_score(y_val, val_preds)

        train_probs = clf.predict_proba(X_train)
        train_preds = clf.predict(X_train)
        train_ce   = ce_loss(train_probs, y_train)
        train_acc   = accuracy_score(y_train, train_preds)

        result = {
            **{k: (v if v is not None else "None") for k, v in config.items()},
            "train_ce": round(train_ce, 4),
            "train_acc": round(train_acc, 4),
            "val_ce":   round(val_ce,   4),
            "val_acc":   round(val_acc,   4),
        }

        with open(RESULTS_PATH, "a") as f:
            f.write(json.dumps(result) + "\n")

        print(f"[{i+1:3}/{total}] "
              f"n={config['n_estimators']:3}  "
              f"depth={str(config['max_depth']):4}  "
              f"leaf={config['min_samples_leaf']:2}  "
              f"feat={config['max_features']:4}  "
              f"→  train_ce={train_ce:.4f}  train_acc={train_acc:.3f}  "
              f"val_ce={val_ce:.4f}  val_acc={val_acc:.3f}")

        if val_ce < best_val_ce:
            best_val_ce = val_ce
            best_config  = result

    print(f"\n{'='*60}")
    print(f"Sweep complete. Results saved to {RESULTS_PATH}")
    print(f"\nAll results sorted by val_ce:")
    print(f"{'='*60}")

    all_results = []
    with open(RESULTS_PATH) as f:
        for line in f:
            r = json.loads(line)
            if "val_nll" in r and "val_ce" not in r:
                r["val_ce"]   = r.pop("val_nll")
                r["train_ce"] = r.pop("train_nll")
            all_results.append(r)

    all_results.sort(key=lambda x: x["val_ce"])
    for r in all_results[:10]:
        print(f"  n={r['n_estimators']:3}  depth={str(r['max_depth']):4}  "
              f"leaf={r['min_samples_leaf']:2}  feat={r['max_features']:4}  "
              f"→  val_ce={r['val_ce']:.4f}  val_acc={r['val_acc']:.3f}  "
              f"train_ce={r['train_ce']:.4f}  train_acc={r['train_acc']:.3f}")

    print(f"\nBest config: {best_config}")


if __name__ == "__main__":
    run_sweep()