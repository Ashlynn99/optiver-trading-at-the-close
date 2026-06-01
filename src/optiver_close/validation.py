"""Validation splitting, post-processing, and error analysis."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd

from optiver_close.config import DEFAULT_CONFIG, EPS, PipelineConfig
from optiver_close.features import get_time_group_cols


def make_date_folds(
    dates: Iterable[int],
    n_folds: int = DEFAULT_CONFIG.n_folds,
    valid_size: int = DEFAULT_CONFIG.valid_size,
    min_train_size: int = DEFAULT_CONFIG.min_train_size,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create forward-chaining folds split by date_id."""

    dates = np.array(sorted(pd.Series(dates).dropna().unique()))
    folds = []

    for fold in range(n_folds):
        valid_end = len(dates) - (n_folds - 1 - fold) * valid_size
        valid_start = valid_end - valid_size

        if valid_start < min_train_size:
            continue

        train_dates = dates[:valid_start]
        valid_dates = dates[valid_start:valid_end]
        folds.append((train_dates, valid_dates))

    if not folds:
        raise ValueError(
            "No folds were created. Reduce n_folds, valid_size, or min_train_size."
        )

    return folds


def zero_sum_adjust(pred: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """Shift predictions so their sum is zero, weighted by liquidity."""

    pred = np.asarray(pred, dtype="float64")
    volumes = np.asarray(volumes, dtype="float64")
    volumes = np.nan_to_num(volumes, nan=1.0, posinf=1.0, neginf=1.0)
    volumes = np.clip(volumes, 1.0, None)

    std_error = np.sqrt(volumes)
    step = np.sum(pred) / (np.sum(std_error) + EPS)
    adjusted = pred - std_error * step
    return adjusted.astype("float32")


def apply_zero_sum_by_time(df: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    group_cols = get_time_group_cols(df)
    if not group_cols:
        volumes = (df["bid_size"].values + df["ask_size"].values).astype("float32")
        return zero_sum_adjust(pred, volumes)

    tmp = df[group_cols + ["bid_size", "ask_size"]].reset_index(drop=True).copy()
    tmp["volume"] = tmp["bid_size"] + tmp["ask_size"]
    adjusted = np.asarray(pred, dtype="float32").copy()

    for _, positions in tmp.groupby(group_cols, sort=False).indices.items():
        volumes = tmp.loc[positions, "volume"].values
        adjusted[positions] = zero_sum_adjust(adjusted[positions], volumes)

    return adjusted


def write_error_analysis(
    oof_path: str | Path,
    output_dir: str | Path,
    cfg: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if not os.path.exists(oof_path):
        return

    oof = pd.read_csv(oof_path)
    pred_col = "oof_pred_zero_sum" if cfg.apply_zero_sum else "oof_pred"
    valid = oof[oof[pred_col].notna()].copy()
    if valid.empty:
        return

    valid["abs_error"] = (valid["target"] - valid[pred_col]).abs()
    by_second = (
        valid.groupby("seconds_in_bucket")["abs_error"]
        .mean()
        .reset_index(name="mae")
        .sort_values("seconds_in_bucket")
    )
    by_stock = (
        valid.groupby("stock_id")["abs_error"]
        .mean()
        .reset_index(name="mae")
        .sort_values("mae", ascending=False)
    )

    output_dir = Path(output_dir)
    by_second_path = output_dir / "error_by_seconds.csv"
    by_stock_path = output_dir / "error_by_stock.csv"
    by_second.to_csv(by_second_path, index=False)
    by_stock.to_csv(by_stock_path, index=False)

    print(f"Saved error by seconds to: {by_second_path}")
    print(f"Saved error by stock to: {by_stock_path}")
