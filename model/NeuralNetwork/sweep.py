"""
model/sweep.py

Grid search over hyperparameters, importing model and data from train.py.
Results are saved incrementally to sweep_results.jsonl.

Run: python sweep.py
"""

import json
from itertools import product
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping

from model.NeuralNetwork.train import (
    BucketDataModule,
    BucketModel,
    SEED,
    MAX_EPOCHS,
    ES_PATIENCE,
)

# ---------------------------------------------------------------------------
# Grid definition — add or remove values freely
# ---------------------------------------------------------------------------

GRID = {
    "lr":           [1e-4, 1e-5],
    "weight_decay": [0.3, 0.5, 0.7],
    "temperature":  [0.5, 1.0, 1.5],
}

RESULTS_PATH = Path("sweep_results.jsonl")

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def run_sweep():
    keys   = list(GRID.keys())
    combos = list(product(*[GRID[k] for k in keys]))
    total  = len(combos)

    print(f"Starting sweep: {total} combinations\n")

    # Load data once — reused across all runs
    dm = BucketDataModule()

    best_val_loss = float("inf")
    best_config   = None

    for i, values in enumerate(combos):
        config = dict(zip(keys, values))

        print(f"[{i+1}/{total}] lr={config['lr']}, "
              f"wd={config['weight_decay']}, "
              f"T={config['temperature']}")

        pl.seed_everything(SEED, workers=True)

        model = BucketModel(
            lr=config["lr"],
            weight_decay=config["weight_decay"],
            temperature=config["temperature"],
        )

        trainer = pl.Trainer(
            max_epochs=MAX_EPOCHS,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss",
                    patience=ES_PATIENCE,
                    mode="min",
                    verbose=False,
                ),
            ],
            enable_progress_bar=False,  # suppress per-epoch bars
            logger=False,               # suppress tensorboard folders
            enable_checkpointing=False, # no checkpoints during sweep
            accelerator="cpu",
        )

        trainer.fit(model, dm)

        val_loss = trainer.callback_metrics.get("val_loss")
        val_acc  = trainer.callback_metrics.get("val_acc")
        epochs_run = trainer.current_epoch + 1

        val_loss_f = float(val_loss) if val_loss is not None else None
        val_acc_f  = float(val_acc)  if val_acc  is not None else None

        result = {
            **config,
            "val_loss":  val_loss_f,
            "val_acc":   val_acc_f,
            "epochs":    epochs_run,
        }

        # Save incrementally so a crash doesn't lose completed runs
        with open(RESULTS_PATH, "a") as f:
            f.write(json.dumps(result) + "\n")

        print(f"         → val_loss={val_loss_f:.4f}, "
              f"val_acc={val_acc_f:.3f}, "
              f"epochs={epochs_run}")

        if val_loss_f is not None and val_loss_f < best_val_loss:
            best_val_loss = val_loss_f
            best_config   = result

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------
    print(f"\n{'='*50}")
    print(f"Sweep complete. Results saved to {RESULTS_PATH}")
    print(f"\nAll results sorted by val_loss:")
    print(f"{'='*50}")

    all_results = []
    with open(RESULTS_PATH) as f:
        for line in f:
            all_results.append(json.loads(line))

    all_results.sort(key=lambda x: x["val_loss"] if x["val_loss"] else float("inf"))
    for r in all_results:
        print(f"  lr={r['lr']:.0e}  wd={r['weight_decay']}  T={r['temperature']}  "
              f"→  val_loss={r['val_loss']:.4f}  val_acc={r['val_acc']:.3f}  "
              f"epochs={r['epochs']}")

    print(f"\nBest config:")
    print(f"  {best_config}")


if __name__ == "__main__":
    run_sweep()