"""Phase 2 tests: sliding-window preprocessing, ChurnLSTM model, and serving wrapper."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.lstm_model import ChurnLSTM, load_checkpoint, prior_odds_offset, save_checkpoint  # noqa: E402
from app.ml.predictor import ChurnPredictor  # noqa: E402
from app.ml.preprocessing import (  # noqa: E402
    FEATURE_COLUMNS,
    assign_risk_tier,
    build_customer_window,
    fit_scaler,
    save_scaler,
    summarize_behavior_drivers,
    transform_windows,
)


def _sample_events(n_days: int = 12) -> pd.DataFrame:
    dates = pd.date_range("2026-12-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "customer_id": ["CUST-0001"] * n_days,
            "event_date": dates.strftime("%Y-%m-%d"),
            "logins": np.linspace(10, 2, n_days).astype(int),
            "session_duration": np.linspace(25.0, 6.0, n_days),
            "orders": np.linspace(3, 0, n_days).astype(int),
            "cart_drops": np.linspace(0, 4, n_days).astype(int),
            "tickets_opened": [0] * (n_days - 2) + [1, 1],
        }
    )


def test_build_customer_window_pads_and_truncates() -> None:
    short = _sample_events(n_days=10)
    win = build_customer_window(short, seq_len=30)
    assert win.shape == (30, len(FEATURE_COLUMNS))
    assert np.all(win[:20] == 0.0)
    assert np.any(win[20:] != 0.0)

    long_df = _sample_events(n_days=45)
    win_long = build_customer_window(long_df, seq_len=30)
    assert win_long.shape == (30, len(FEATURE_COLUMNS))
    assert win_long[-1, 0] == pytest.approx(long_df.iloc[-1]["logins"])


def test_assign_risk_tier_boundaries() -> None:
    assert assign_risk_tier(0.0) == "Low"
    assert assign_risk_tier(0.349) == "Low"
    assert assign_risk_tier(0.35) == "Medium"
    assert assign_risk_tier(0.649) == "Medium"
    assert assign_risk_tier(0.65) == "High"
    assert assign_risk_tier(0.99) == "High"


def test_lstm_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = ChurnLSTM(input_size=len(FEATURE_COLUMNS), hidden_size=32, num_layers=2, dropout=0.3)
    x = torch.randn(4, 30, len(FEATURE_COLUMNS))
    logits = model(x)
    assert logits.shape == (4,)

    probs = model.predict_proba(x)
    assert probs.shape == (4,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(model, ckpt_path, seq_len=30)
    restored, cfg = load_checkpoint(ckpt_path)
    assert cfg["seq_len"] == 30
    assert cfg["num_layers"] == 2
    assert torch.allclose(probs, restored.predict_proba(x), atol=1e-6)


def test_prior_odds_calibration_roundtrip(tmp_path: Path) -> None:
    offset = prior_odds_offset(3.0)
    assert offset < 0.0

    raw_model = ChurnLSTM(input_size=len(FEATURE_COLUMNS), hidden_size=16, num_layers=2, dropout=0.2)
    cal_model = ChurnLSTM(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=16,
        num_layers=2,
        dropout=0.2,
        calibration_logit_offset=offset,
    )
    cal_model.load_state_dict(raw_model.state_dict())

    x = torch.randn(3, 30, len(FEATURE_COLUMNS))
    p_raw = raw_model.predict_proba(x)
    p_cal = cal_model.predict_proba(x)
    # Subtracting ln(pos_weight) strictly lowers over-boosted weighted probabilities
    assert torch.all(p_cal < p_raw)

    ckpt_path = tmp_path / "cal_model.pt"
    save_checkpoint(cal_model, ckpt_path, seq_len=30)
    restored, cfg = load_checkpoint(ckpt_path)
    assert cfg["calibration_logit_offset"] == pytest.approx(offset)
    assert torch.allclose(p_cal, restored.predict_proba(x), atol=1e-6)


def test_predictor_end_to_end(tmp_path: Path) -> None:
    events = _sample_events(n_days=35)
    raw = build_customer_window(events, seq_len=30)
    scaler = fit_scaler(np.stack([raw, raw * 0.5], axis=0))
    scaled = transform_windows(raw[None, ...], scaler)
    assert scaled.shape == (1, 30, len(FEATURE_COLUMNS))

    model = ChurnLSTM(input_size=len(FEATURE_COLUMNS), hidden_size=16, num_layers=2, dropout=0.2)
    model_path = tmp_path / "lstm.pt"
    scaler_path = tmp_path / "scaler.joblib"
    save_checkpoint(model, model_path, seq_len=30)
    save_scaler(scaler, scaler_path)

    predictor = ChurnPredictor(model_path=model_path, scaler_path=scaler_path)
    assert predictor.is_ready
    result = predictor.predict_events(events)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_tier"] in {"Low", "Medium", "High"}
    assert result["window_days"] == 30
    assert "logins" in result["behavior_drivers"]
    assert summarize_behavior_drivers(events, seq_len=30)["logins"]["pct_change"] < 0
