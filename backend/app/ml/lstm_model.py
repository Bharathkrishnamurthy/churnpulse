"""PyTorch 2-layer LSTM model definition and checkpoint persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from app.ml.preprocessing import FEATURE_COLUMNS


class ChurnLSTM(nn.Module):
    """2-layer LSTM sequence classifier with Dropout and sigmoid output head.

    Forward returns raw logits for numerically stable `BCEWithLogitsLoss`.
    Use `predict_proba` for calibrated churn probabilities in [0, 1].
    """

    def __init__(
        self,
        input_size: int = len(FEATURE_COLUMNS),
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accepts (batch, seq_len, input_size), returns (batch,) logits."""
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        dropped = self.head_dropout(last_hidden)
        logits = self.fc(dropped).squeeze(-1)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return churn probabilities in [0, 1] using sigmoid head."""
        self.eval()
        logits = self.forward(x)
        return torch.sigmoid(logits)


def save_checkpoint(
    model: ChurnLSTM,
    path: Path,
    seq_len: int,
    feature_columns: list[str] = FEATURE_COLUMNS,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """Save model weights and architecture metadata for safe reloading."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "config": {
            "input_size": model.input_size,
            "hidden_size": model.hidden_size,
            "num_layers": model.num_layers,
            "dropout": model.dropout,
            "seq_len": seq_len,
            "feature_columns": list(feature_columns),
        },
    }
    if extra_metadata:
        payload["metadata"] = extra_metadata
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    device: str | torch.device = "cpu",
) -> tuple[ChurnLSTM, dict[str, Any]]:
    """Restore a ChurnLSTM model and its config from disk."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = checkpoint["config"]
    model = ChurnLSTM(
        input_size=int(cfg["input_size"]),
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, cfg
