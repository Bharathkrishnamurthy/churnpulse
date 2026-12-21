"""Sliding-window preprocessing, feature scaling, and risk tiering for ChurnPulse."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: list[str] = [
    "logins",
    "session_duration",
    "orders",
    "cart_drops",
    "tickets_opened",
]


def assign_risk_tier(
    probability: float,
    low_threshold: float = 0.35,
    high_threshold: float = 0.65,
) -> str:
    """Map calibrated churn probability in [0, 1] to Low / Medium / High tier."""
    if probability < low_threshold:
        return "Low"
    if probability < high_threshold:
        return "Medium"
    return "High"


def build_customer_window(
    events_df: pd.DataFrame,
    seq_len: int = 30,
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> np.ndarray:
    """Extract a single (seq_len, n_features) float32 tensor from one customer's logs.

    Events are sorted chronologically by event_date. If fewer than `seq_len` days
    exist, the front of the sequence is left-padded with zeros.
    """
    if events_df.empty:
        return np.zeros((seq_len, len(feature_columns)), dtype=np.float32)

    ordered = events_df.sort_values("event_date")
    values = ordered[feature_columns].to_numpy(dtype=np.float32)

    if len(values) >= seq_len:
        return values[-seq_len:]

    padded = np.zeros((seq_len, len(feature_columns)), dtype=np.float32)
    padded[-len(values) :] = values
    return padded


def build_customer_windows(
    events_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    customer_ids: list[str],
    seq_len: int = 30,
    augment_offsets: tuple[int, ...] = (0,),
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (N, seq_len, n_features) windows strictly for the given customer_ids.

    `augment_offsets` specifies how many days before the final event each window ends.
    Using `(0,)` produces the exact latest window per account (for val/test/serving).
    Using e.g. `(0, 5, 10)` augments training with recent overlapping windows.
    """
    label_map = dict(zip(labels_df["customer_id"], labels_df["churned"].astype(int)))
    subset = events_df[events_df["customer_id"].isin(customer_ids)].sort_values(
        ["customer_id", "event_date"]
    )
    grouped = {cid: grp for cid, grp in subset.groupby("customer_id", sort=False)}

    windows: list[np.ndarray] = []
    targets: list[int] = []
    ids_out: list[str] = []

    for cid in customer_ids:
        grp = grouped.get(cid)
        if grp is None or cid not in label_map:
            continue
        arr = grp[feature_columns].to_numpy(dtype=np.float32)
        total_len = len(arr)
        for offset in augment_offsets:
            end_idx = total_len - offset
            if end_idx <= 0:
                continue
            start_idx = max(0, end_idx - seq_len)
            slice_arr = arr[start_idx:end_idx]
            if len(slice_arr) < seq_len:
                padded = np.zeros((seq_len, len(feature_columns)), dtype=np.float32)
                padded[-len(slice_arr) :] = slice_arr
                slice_arr = padded
            windows.append(slice_arr)
            targets.append(label_map[cid])
            ids_out.append(cid)

    if not windows:
        return (
            np.empty((0, seq_len, len(feature_columns)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            [],
        )

    return (
        np.stack(windows, axis=0).astype(np.float32),
        np.asarray(targets, dtype=np.float32),
        ids_out,
    )


def fit_scaler(train_windows: np.ndarray) -> StandardScaler:
    """Fit a StandardScaler strictly on training window timesteps."""
    n_features = train_windows.shape[-1]
    scaler = StandardScaler()
    scaler.fit(train_windows.reshape(-1, n_features))
    return scaler


def transform_windows(windows: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Apply a fitted StandardScaler to (N, seq_len, n_features) windows."""
    if windows.size == 0:
        return windows.astype(np.float32)
    shape = windows.shape
    scaled = scaler.transform(windows.reshape(-1, shape[-1]))
    return scaled.reshape(shape).astype(np.float32)


def save_scaler(scaler: StandardScaler, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: Path) -> StandardScaler:
    return joblib.load(path)


def summarize_behavior_drivers(
    events_df: pd.DataFrame,
    seq_len: int = 30,
) -> dict[str, dict[str, float]]:
    """Compare the latest 7 days against the earlier part of the window.

    Produces interpretable numerical risk drivers for playbooks and UI charts.
    """
    if events_df.empty:
        return {}

    ordered = events_df.sort_values("event_date").tail(seq_len)
    split = max(1, len(ordered) - 7)
    prior = ordered.iloc[:split]
    recent = ordered.iloc[split:]

    summary: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        prior_mean = float(prior[col].mean()) if len(prior) > 0 else 0.0
        recent_mean = float(recent[col].mean()) if len(recent) > 0 else 0.0
        if prior_mean > 1e-6:
            pct_change = ((recent_mean - prior_mean) / prior_mean) * 100.0
        else:
            pct_change = 100.0 if recent_mean > 0 else 0.0
        summary[col] = {
            "prior_avg": round(prior_mean, 2),
            "recent_7d_avg": round(recent_mean, 2),
            "pct_change": round(pct_change, 1),
        }
    return summary
