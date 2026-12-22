"""Train and evaluate the ChurnPulse 2-layer PyTorch LSTM model.

Usage:
    python backend/scripts/train_lstm.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.lstm_model import ChurnLSTM, prior_odds_offset, save_checkpoint  # noqa: E402
from app.ml.preprocessing import (  # noqa: E402
    FEATURE_COLUMNS,
    build_customer_windows,
    fit_scaler,
    save_scaler,
    transform_windows,
)

DEFAULT_DATA_DIR = BACKEND_DIR / "data"
DEFAULT_ARTIFACTS_DIR = BACKEND_DIR / "artifacts"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_probs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, object]:
    y_pred = (y_prob >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, y_prob))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "threshold": round(threshold, 3),
        "roc_auc": round(auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
    }


def train_pipeline(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    seq_len: int = 30,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 10,
    seed: int = 42,
) -> dict[str, object]:
    set_seed(seed)
    device = torch.device("cpu")

    events_df = pd.read_csv(data_dir / "customer_events.csv")
    labels_df = pd.read_csv(data_dir / "customer_labels.csv")

    customer_ids = labels_df["customer_id"].tolist()
    y_customers = labels_df["churned"].astype(int).to_numpy()

    # Customer-level stratified split (70% train / 15% val / 15% test) — zero leakage
    train_ids, temp_ids, _, temp_y = train_test_split(
        customer_ids,
        y_customers,
        test_size=0.30,
        stratify=y_customers,
        random_state=seed,
    )
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        stratify=temp_y,
        random_state=seed,
    )

    # Train uses slight recent-window augmentation; val/test use exact latest window
    X_train_raw, y_train, _ = build_customer_windows(
        events_df, labels_df, train_ids, seq_len=seq_len, augment_offsets=(0, 4, 8)
    )
    X_val_raw, y_val, _ = build_customer_windows(
        events_df, labels_df, val_ids, seq_len=seq_len, augment_offsets=(0,)
    )
    X_test_raw, y_test, test_window_ids = build_customer_windows(
        events_df, labels_df, test_ids, seq_len=seq_len, augment_offsets=(0,)
    )

    scaler = fit_scaler(X_train_raw)
    X_train = transform_windows(X_train_raw, scaler)
    X_val = transform_windows(X_val_raw, scaler)
    X_test = transform_windows(X_test_raw, scaler)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.from_numpy(X_val).to(device)
    X_test_t = torch.from_numpy(X_test).to(device)

    # Positive class weighting prioritizes recall during training;
    # prior_odds_offset restores calibrated probabilities at inference.
    n_pos = float(y_train.sum())
    n_neg = float(len(y_train) - n_pos)
    pos_weight_val = n_neg / max(n_pos, 1.0)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    calib_offset = prior_odds_offset(pos_weight_val)

    model = ChurnLSTM(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        calibration_logit_offset=calib_offset,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    val_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    y_val_t = torch.from_numpy(y_val).to(device)
    best_val_loss = float("inf")
    best_val_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)

        avg_loss = total_loss / len(train_ds)
        model.eval()
        with torch.no_grad():
            val_cal_logits = model(X_val_t) + calib_offset
            val_loss = float(val_criterion(val_cal_logits, y_val_t).item())
            val_probs = torch.sigmoid(val_cal_logits).cpu().numpy()
        val_auc = float(roc_auc_score(y_val, val_probs))
        scheduler.step(val_loss)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_auc": round(val_auc, 4),
            }
        )

        # Pick lowest calibrated val_loss so ties at val_auc=1.0 still improve confidence
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_probs = model.predict_proba(X_val_t).cpu().numpy()
    test_probs = model.predict_proba(X_test_t).cpu().numpy()

    val_metrics = evaluate_probs(y_val, val_probs, threshold=0.5)
    test_metrics = evaluate_probs(y_test, test_probs, threshold=0.5)

    # Save artifacts
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "lstm_churn.pt"
    scaler_path = artifacts_dir / "feature_scaler.joblib"
    metrics_path = artifacts_dir / "lstm_metrics.json"

    save_scaler(scaler, scaler_path)
    save_checkpoint(
        model,
        model_path,
        seq_len=seq_len,
        feature_columns=FEATURE_COLUMNS,
        extra_metadata={"best_epoch": best_epoch, "test_metrics": test_metrics},
    )

    report = {
        "architecture": {
            "model": "ChurnLSTM",
            "input_size": len(FEATURE_COLUMNS),
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "seq_len": seq_len,
            "pos_weight": round(float(pos_weight.item()), 4),
            "calibration_logit_offset": round(calib_offset, 4),
        },
        "splits": {
            "train_customers": len(train_ids),
            "train_windows": int(len(X_train)),
            "val_customers": len(val_ids),
            "test_customers": len(test_window_ids),
        },
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_auc": round(best_val_auc, 4),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ChurnPulse 2-layer PyTorch LSTM.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = train_pipeline(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
