"""Shared configuration and column definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


def _default_output_dir() -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working")
    return Path(os.getenv("OPTIVER_OUTPUT_DIR", "outputs"))


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime settings for training and inference."""

    fast_debug: bool = False
    debug_n_dates: int = 30

    run_cv: bool = True
    n_folds: int = 3
    valid_size: int = 60
    min_train_size: int = 180

    run_submission: bool = True

    seeds: Tuple[int, ...] = (42,)
    lags: Tuple[int, ...] = (1, 2, 3)
    apply_zero_sum: bool = True

    n_estimators_cv: int = 2500
    fallback_final_estimators: int = 900
    early_stopping_rounds: int = 100
    log_every: int = 100

    output_dir: Path = _default_output_dir()


DEFAULT_CONFIG = PipelineConfig()

EPS = 1e-8

TRAIN_COLS = [
    "stock_id",
    "date_id",
    "seconds_in_bucket",
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
    "target",
    "time_id",
]

DTYPES = {
    "stock_id": "int16",
    "date_id": "int16",
    "seconds_in_bucket": "int16",
    "imbalance_buy_sell_flag": "int8",
    "time_id": "int32",
    "imbalance_size": "float32",
    "reference_price": "float32",
    "matched_size": "float32",
    "far_price": "float32",
    "near_price": "float32",
    "bid_price": "float32",
    "bid_size": "float32",
    "ask_price": "float32",
    "ask_size": "float32",
    "wap": "float32",
    "target": "float32",
}

NON_FEATURE_COLS = {"target", "date_id", "time_id", "row_id"}

LAG_COLS = [
    "wap",
    "reference_price",
    "matched_size",
    "imbalance_size",
    "price_spread",
    "bid_size",
    "ask_size",
    "liquidity_imbalance",
    "matched_imbalance",
    "imbalance_direction",
    "micro_price",
]

CS_COLS = [
    "wap",
    "reference_price",
    "matched_size",
    "imbalance_size",
    "bid_size",
    "ask_size",
    "price_spread",
    "liquidity_imbalance",
    "matched_imbalance",
    "imbalance_direction",
    "micro_price",
]

STOCK_STAT_COLS = [
    "wap",
    "reference_price",
    "matched_size",
    "imbalance_size",
    "bid_size",
    "ask_size",
    "price_spread",
    "liquidity_imbalance",
    "matched_imbalance",
    "imbalance_direction",
    "micro_price",
]
