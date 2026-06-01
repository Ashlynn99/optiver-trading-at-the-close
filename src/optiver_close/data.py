"""Data loading utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pandas as pd

from optiver_close.config import DTYPES, TRAIN_COLS


def find_data_path(data_dir: Optional[str | Path] = None) -> Path:
    """Find a directory that contains the Optiver competition train.csv file."""

    candidates = []
    if data_dir is not None:
        candidates.append(Path(data_dir))

    env_dir = os.getenv("OPTIVER_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    candidates.extend(
        [
            Path("/kaggle/input/optiver-trading-at-the-close"),
            Path("/kaggle/input/competitions/optiver-trading-at-the-close"),
            Path("data/optiver-trading-at-the-close"),
            Path("optiver-trading-at-the-close"),
        ]
    )

    for path in candidates:
        if (path / "train.csv").exists():
            return path

    raise FileNotFoundError(
        "Could not find train.csv. Download the Kaggle competition data and pass "
        "--data-dir, or set OPTIVER_DATA_DIR."
    )


def load_train(data_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """Load the training file with memory-conscious dtypes."""

    train_path = find_data_path(data_dir) / "train.csv"
    print(f"Reading train data from: {train_path}")
    train = pd.read_csv(train_path, usecols=TRAIN_COLS, dtype=DTYPES)
    print("Raw train shape:", train.shape)
    return train
