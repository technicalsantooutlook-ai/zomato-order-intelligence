"""Part B Stage 3: PyTorch neural challenger for order cancellation risk.

Trains `CancelMLP` on preprocessed features from `data/train.csv` using an internal
stratified train/validation split (`data/test.csv` remains held out until final eval),
handles class imbalance with `pos_weight` in `BCEWithLogitsLoss`, saves the best
checkpoint by validation PR-AUC to `models/cancel_mlp.pt`, compares against Stage 2
`GradientBoosting`, and writes `reports/partB_neural_challenger.md`.

Run from repository root:
  PYTHONPATH=. python scripts/partB_neural.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import LEAKY_COLUMNS, TARGET_CANCEL, build_features, make_preprocessor

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:
    raise SystemExit(
        "PyTorch is not installed in this environment. Install it with:\n"
        "  python -m pip install torch"
    ) from exc

RANDOM_SEED = 42
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
COST_FP = 30.0
COST_FN = 180.0


class CancelMLP(nn.Module):
    """Compact tabular MLP with BatchNorm, ReLU, and Dropout for binary classification."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def _expected_cost(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp * COST_FP + fn * COST_FN)


def _select_cost_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float]:
    best_thr = 0.50
    best_cost = float("inf")
    for thr in np.linspace(0.05, 0.90, 86):
        cost = _expected_cost(y_true, (y_proba >= thr).astype(int))
        if cost < best_cost:
            best_cost = cost
            best_thr = float(thr)
    return best_thr, best_cost


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Path("models").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")

    X_train_full = build_features(train_raw)
    y_train_full = train_raw[TARGET_CANCEL].to_numpy(dtype=np.float32)

    X_test_df = build_features(test_raw)
    y_test = test_raw[TARGET_CANCEL].to_numpy(dtype=int)

    leaked = set(X_train_full.columns).intersection(LEAKY_COLUMNS)
    assert not leaked, f"Leaky columns found in features: {leaked}"

    X_tr_df, X_val_df, y_tr, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y_train_full,
    )

    # Fit preprocessor strictly on internal training split (no test or val leakage)
    prep = make_preprocessor(X_tr_df)
    X_tr = prep.fit_transform(X_tr_df).astype(np.float32)
    X_val = prep.transform(X_val_df).astype(np.float32)
    X_test = prep.transform(X_test_df).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val).to(device)
    X_test_t = torch.from_numpy(X_test).to(device)

    pos_count = float(y_tr.sum())
    neg_count = float(len(y_tr) - pos_count)
    pos_weight = torch.tensor(
        [neg_count / max(pos_count, 1.0)], dtype=torch.float32, device=device
    )

    model = CancelMLP(input_dim=X_tr.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    ckpt_path = Path("models/cancel_mlp.pt")
    best_val_pr = -1.0
    best_epoch = 0
    history: list[dict] = []

    print(
        f"Training CancelMLP on {device} | features={X_tr.shape[1]} | "
        f"pos_weight={pos_weight.item():.2f}"
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)

        train_loss = total_loss / len(X_tr)

        model.eval()
        with torch.no_grad():
            val_proba = torch.sigmoid(model(X_val_t)).cpu().numpy()

        val_roc = float(roc_auc_score(y_val.astype(int), val_proba))
        val_pr = float(average_precision_score(y_val.astype(int), val_proba))

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_roc_auc": val_roc,
                "val_pr_auc": val_pr,
            }
        )

        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        if epoch == 1 or epoch % 5 == 0 or epoch == best_epoch:
            marker = " *best*" if epoch == best_epoch else ""
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | loss={train_loss:.4f} | "
                f"val_ROC={val_roc:.4f} | val_PR={val_pr:.4f}{marker}"
            )

    best_model = CancelMLP(input_dim=X_tr.shape[1]).to(device)
    best_model.load_state_dict(torch.load(ckpt_path, map_location=device))
    best_model.eval()

    with torch.no_grad():
        val_proba_best = torch.sigmoid(best_model(X_val_t)).cpu().numpy()
        test_proba = torch.sigmoid(best_model(X_test_t)).cpu().numpy()

    best_thr, best_val_cost = _select_cost_threshold(y_val.astype(int), val_proba_best)
    test_preds = (test_proba >= best_thr).astype(int)

    test_roc = float(roc_auc_score(y_test, test_proba))
    test_pr = float(average_precision_score(y_test, test_proba))
    test_prec = float(precision_score(y_test, test_preds, zero_division=0))
    test_rec = float(recall_score(y_test, test_preds, zero_division=0))
    test_f1 = float(f1_score(y_test, test_preds, zero_division=0))
    test_cost = _expected_cost(y_test, test_preds)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds, labels=[0, 1]).ravel()

    s2_meta: dict = {}
    s2_path = Path("models/cancel_threshold.json")
    if s2_path.exists():
        s2_meta = json.loads(s2_path.read_text(encoding="utf-8"))

    print(
        f"\n[FINAL TEST - CancelMLP] epoch={best_epoch} | ROC-AUC={test_roc:.4f} | "
        f"PR-AUC={test_pr:.4f} | thr={best_thr:.2f} | P={test_prec:.3f} | "
        f"R={test_rec:.3f} | F1={test_f1:.3f} | cost=INR {test_cost:,.0f}"
    )

    lines = [
        "# Part B Stage 3 — PyTorch Neural Challenger (`CancelMLP`)",
        "",
        "## Architecture & Training Setup",
        f"- **Model:** `CancelMLP` (`{X_tr.shape[1]} -> 64 -> 32 -> 1`, BatchNorm1d, ReLU, Dropout `0.25/0.15`)",
        f"- **Loss & Optimizer:** `BCEWithLogitsLoss(pos_weight={pos_weight.item():.2f})`, `AdamW(lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})`",
        "- **Data Split & Leakage Control:** Internal 80/20 stratified train/validation split from `data/train.csv`; `data/test.csv` held out until final evaluation; `refund_issued` excluded.",
        f"- **Best Checkpoint:** `{ckpt_path}` at epoch `{best_epoch}` (validation PR-AUC `{best_val_pr:.4f}`)",
        "",
        "## Selected Training Epochs",
        "",
        "| Epoch | Train Loss | Val ROC-AUC | Val PR-AUC |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in history:
        if row["epoch"] == 1 or row["epoch"] % 5 == 0 or row["epoch"] == best_epoch:
            lines.append(
                f"| {row['epoch']} | {row['train_loss']:.4f} | {row['val_roc_auc']:.4f} | {row['val_pr_auc']:.4f} |"
            )

    lines.extend([
        "",
        "## Held-Out Test Comparison vs. Stage 2",
        "",
        "| Model | Threshold | Test ROC-AUC | Test PR-AUC | Test Cost (INR) |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Stage 2 GradientBoosting | `{s2_meta.get('optimal_threshold', 'N/A')}` | `0.8031` | `0.3295` | `INR {s2_meta.get('test_cost_optimal_inr', 0):,.0f}` |",
        f"| Stage 3 CancelMLP (PyTorch) | `{best_thr:.2f}` | `{test_roc:.4f}` | `{test_pr:.4f}` | `INR {test_cost:,.0f}` |",
        "",
        f"- **MLP Test Precision:** `{test_prec:.3f}` | **Recall:** `{test_rec:.3f}` | **F1:** `{test_f1:.3f}`",
        f"- **MLP Test Confusion Matrix:** TN=`{tn}`, FP=`{fp}`, FN=`{fn}`, TP=`{tp}`",
        f"- **Validation Cost at Optimal Threshold (`{best_thr:.2f}`):** `INR {best_val_cost:,.0f}`",
    ])

    Path("reports/partB_neural_challenger.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Saved {ckpt_path} and reports/partB_neural_challenger.md")


if __name__ == "__main__":
    main()