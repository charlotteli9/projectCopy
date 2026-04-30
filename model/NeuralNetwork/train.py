"""
PyTorch Lightning training for the temperature bucket distribution model.

Architecture:
    Input (64) → Linear(64, 64) → ReLU → Linear(64, 32) → ReLU → Linear(32, 7)

Loss:    Cross-entropy against one-hot true bucket
Split:   Train: Jan 22 – Sep 30 2025
         Val:   Oct 1  – Nov 30 2025
         Test:  Dec 1  2025 – Apr 13 2026
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

SEED = 67
pl.seed_everything(SEED, workers=True)

# ---------------------------------------------------------------------------
# Paths and split dates
# ---------------------------------------------------------------------------

TRAINING_DATA_PATH = Path("data/processed/training_data.jsonl")
CHECKPOINT_DIR     = Path("nn_checkpoints")
PLOT_DIR           = Path("nn_plots")
PLOT_EVERY         = 10

TRAIN_END = "2025-09-30"
VAL_END   = "2025-11-30"

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

BATCH_SIZE    = 128
MAX_EPOCHS    = 200
LEARNING_RATE = 1e-5
WEIGHT_DECAY  = 0.7
ES_PATIENCE   = 20 
TEMPERATURE   = 1.5

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def build_input_vector(row: dict) -> torch.Tensor:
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
        row["prices"]           +   
        row["hourly_temp"]      +   
        row["hourly_precip"]    +  
        [row["forecast_max_temp_c"],
         row["forecast_min_temp_c"],
         row["hours_to_resolution"],
         row["bucket_width_c"],
         float(row["is_celsius"]),
         float(row["q1"]),
         float(row["q2"]),
         float(row["q3"]),
         float(row["q4"])]        
    )
    assert len(vec) == 64, f"Expected 64 features, got {len(vec)}"
    return torch.tensor(vec, dtype=torch.float32)


class BucketDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.inputs  = [build_input_vector(r) for r in rows]
        self.labels  = [torch.tensor(r["label"].index(1), dtype=torch.long)
                        for r in rows]

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx]


def load_and_split() -> tuple[list[dict], list[dict], list[dict]]:
    """
    Load training_data.jsonl and split chronologically by target_date.
    Returns (train_rows, val_rows, test_rows).
    """
    rows = []
    with open(TRAINING_DATA_PATH) as f:
        for line in f:
            rows.append(json.loads(line))

    train, val, test = [], [], []
    for row in rows:
        td = row["target_date"]
        if td <= TRAIN_END:
            train.append(row)
        elif td <= VAL_END:
            val.append(row)
        else:
            test.append(row)

    print(f"Split sizes — train: {len(train):,}  val: {len(val):,}  test: {len(test):,}")
    return train, val, test


# ---------------------------------------------------------------------------
# Lightning DataModule
# ---------------------------------------------------------------------------

class BucketDataModule(pl.LightningDataModule):
    def __init__(self, batch_size: int = BATCH_SIZE):
        super().__init__()
        self.batch_size = batch_size

    def setup(self, stage=None):
        train_rows, val_rows, test_rows = load_and_split()
        self.train_ds = BucketDataset(train_rows)
        self.val_ds   = BucketDataset(val_rows)
        self.test_ds  = BucketDataset(test_rows)

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size,
                          shuffle=True, num_workers=0)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size,
                          shuffle=False, num_workers=0)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size,
                          shuffle=False, num_workers=0)


# ---------------------------------------------------------------------------
# Lightning Model
# ---------------------------------------------------------------------------

class BucketModel(pl.LightningModule):
    """
    Feedforward network: 64 → 64 → 32 → 7 → temperature softmax

    forward() returns a proper probability distribution over 7 buckets.
    Temperature scales the logits before softmax:
        T < 1.0  →  sharper / more confident output
        T = 1.0  →  standard softmax
        T > 1.0  →  flatter / more uniform output

    Loss: NLL loss on log-probabilities (mathematically equivalent to
    cross-entropy but correct when the model outputs probabilities directly).
    F.log_softmax is used internally for numerical stability.
    """
    def __init__(self, lr: float = LEARNING_RATE,
                 weight_decay: float = WEIGHT_DECAY,
                 temperature: float = TEMPERATURE):
        super().__init__()
        self.save_hyperparameters()

        self.net = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 7),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns probability distribution over 7 buckets."""
        logits = self.net(x)
        return F.softmax(logits / self.hparams.temperature, dim=-1)

    def _step(self, batch, stage: str) -> torch.Tensor:
        x, y       = batch
        logits     = self.net(x)
        log_probs  = F.log_softmax(logits / self.hparams.temperature, dim=-1)
        loss       = F.nll_loss(log_probs, y)
        acc        = (log_probs.argmax(dim=1) == y).float().mean()
        self.log(f"{stage}_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log(f"{stage}_acc",  acc,  prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )


# ---------------------------------------------------------------------------
# Loss plot callback
# ---------------------------------------------------------------------------

class LossPlotCallback(Callback):
    """
    Saves a train/val loss curve to plots/loss_epoch_NNN.png every PLOT_EVERY epochs
    and a final plot at the end of training.
    """
    def __init__(self, plot_every: int = PLOT_EVERY):
        self.plot_every = plot_every
        self.train_losses: list[float] = []
        self.val_losses:   list[float] = []

    def on_train_epoch_end(self, trainer, pl_module):
        # Lightning stores epoch-level metrics in callback_metrics
        train_loss = trainer.callback_metrics.get("train_loss")
        val_loss   = trainer.callback_metrics.get("val_loss")
        if train_loss is not None:
            self.train_losses.append(float(train_loss))
        if val_loss is not None:
            self.val_losses.append(float(val_loss))

        epoch = trainer.current_epoch + 1
        if epoch % self.plot_every == 0:
            self._save_plot(epoch)

    def on_train_end(self, trainer, pl_module):
        self._save_plot(trainer.current_epoch + 1, final=True)

    def _save_plot(self, epoch: int, final: bool = False) -> None:
        if not self.train_losses:
            return
        PLOT_DIR.mkdir(parents=True, exist_ok=True)
        epochs = list(range(1, len(self.train_losses) + 1))

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, self.train_losses, label="Train loss", linewidth=1.5)
        if self.val_losses:
            # val_losses may be one entry per epoch too; align lengths
            val_epochs = list(range(1, len(self.val_losses) + 1))
            ax.plot(val_epochs, self.val_losses, label="Val loss", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy loss")
        ax.set_title(f"{'Final' if final else f'Epoch {epoch}'} loss curve")
        ax.legend()
        ax.grid(True, alpha=0.3)

        fname = "loss_final.png" if final else f"loss_epoch_{epoch:03d}.png"
        fig.savefig(PLOT_DIR / fname, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  [plot] saved → {PLOT_DIR / fname}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    dm    = BucketDataModule()
    model = BucketModel(temperature=TEMPERATURE)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=ES_PATIENCE,
            mode="min",
            verbose=True,
        ),
        ModelCheckpoint(
            dirpath=CHECKPOINT_DIR,
            filename="best-{epoch:03d}-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            verbose=True,
        ),
        LossPlotCallback(plot_every=PLOT_EVERY),
    ]

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        callbacks=callbacks,
        deterministic=True,        # enforces reproducibility with SEED=67
        log_every_n_steps=10,
        enable_progress_bar=True,
    )

    print(f"\nModel parameters: "
          f"{sum(p.numel() for p in model.parameters()):,}")
    trainer.fit(model, dm)

    print("\nEvaluating on test set...")
    trainer.test(model, dm, ckpt_path="best")


if __name__ == "__main__":
    main()