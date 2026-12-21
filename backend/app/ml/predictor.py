"""Serving wrapper for the trained ChurnLSTM model and feature scaler."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from app.config import get_settings
from app.ml.lstm_model import ChurnLSTM, load_checkpoint
from app.ml.preprocessing import (
    FEATURE_COLUMNS,
    assign_risk_tier,
    build_customer_window,
    load_scaler,
    summarize_behavior_drivers,
    transform_windows,
)


class ChurnPredictor:
    """Loads saved LSTM checkpoint + scaler and performs single-account inference."""

    def __init__(
        self,
        model_path: Path | None = None,
        scaler_path: Path | None = None,
        device: str = "cpu",
    ) -> None:
        settings = get_settings()
        self.model_path = model_path or settings.resolved_model_path
        self.scaler_path = scaler_path or settings.resolved_scaler_path
        self.device = torch.device(device)
        self.model: ChurnLSTM | None = None
        self.scaler: StandardScaler | None = None
        self.config: dict[str, Any] = {}
        self._try_load()

    def _try_load(self) -> None:
        if self.model_path.exists() and self.scaler_path.exists():
            self.model, self.config = load_checkpoint(self.model_path, device=self.device)
            self.scaler = load_scaler(self.scaler_path)

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.scaler is not None

    @property
    def seq_len(self) -> int:
        return int(self.config.get("seq_len", 30))

    @property
    def feature_columns(self) -> list[str]:
        return list(self.config.get("feature_columns", FEATURE_COLUMNS))

    def predict_events(self, events_df: pd.DataFrame) -> dict[str, Any]:
        """Predict churn probability, risk tier, and behavior trend summary."""
        if not self.is_ready or self.model is None or self.scaler is None:
            raise RuntimeError(
                f"LSTM model artifacts not found at {self.model_path} / {self.scaler_path}. "
                "Run backend/scripts/train_lstm.py first."
            )

        raw_window = build_customer_window(
            events_df,
            seq_len=self.seq_len,
            feature_columns=self.feature_columns,
        )
        scaled = transform_windows(raw_window[None, ...], self.scaler)
        tensor = torch.from_numpy(scaled).to(self.device)
        prob = float(self.model.predict_proba(tensor).item())

        return {
            "churn_probability": round(prob, 4),
            "risk_tier": assign_risk_tier(prob),
            "window_days": self.seq_len,
            "events_used": int(min(len(events_df), self.seq_len)),
            "behavior_drivers": summarize_behavior_drivers(events_df, seq_len=self.seq_len),
        }
