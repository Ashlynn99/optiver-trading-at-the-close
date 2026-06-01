"""Feature engineering for offline training and online Kaggle inference."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from optiver_close.config import (
    CS_COLS,
    DEFAULT_CONFIG,
    EPS,
    LAG_COLS,
    NON_FEATURE_COLS,
    STOCK_STAT_COLS,
)


def reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64 columns produced by pandas operations."""

    float64_cols = df.select_dtypes(include=["float64"]).columns
    for col in float64_cols:
        df[col] = df[col].astype("float32")
    return df


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / (denominator + EPS)


def get_time_group_cols(df: pd.DataFrame) -> List[str]:
    """Use the most precise available time grouping for cross-sectional features."""

    if "time_id" in df.columns:
        return ["time_id"]
    if {"date_id", "seconds_in_bucket"}.issubset(df.columns):
        return ["date_id", "seconds_in_bucket"]
    if "seconds_in_bucket" in df.columns:
        return ["seconds_in_bucket"]
    return []


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["is_far_price_missing"] = df["far_price"].isna().astype("int8")
    df["is_near_price_missing"] = df["near_price"].isna().astype("int8")
    df["is_first_bucket"] = (df["seconds_in_bucket"] == 0).astype("int8")

    df["price_spread"] = df["ask_price"] - df["bid_price"]
    df["mid_price"] = (df["ask_price"] + df["bid_price"]) / 2.0
    df["spread_pct"] = safe_divide(df["price_spread"], df["mid_price"])
    df["ref_wap_diff"] = df["reference_price"] - df["wap"]
    df["wap_mid_diff"] = df["wap"] - df["mid_price"]
    df["near_far_diff"] = df["near_price"] - df["far_price"]
    df["near_wap_diff"] = df["near_price"] - df["wap"]
    df["far_wap_diff"] = df["far_price"] - df["wap"]

    df["bid_ask_size_sum"] = df["bid_size"] + df["ask_size"]
    df["bid_ask_size_diff"] = df["bid_size"] - df["ask_size"]
    df["ask_bid_ratio"] = safe_divide(df["ask_size"], df["bid_size"])
    df["bid_ask_ratio"] = safe_divide(df["bid_size"], df["ask_size"])

    df["liquidity_imbalance"] = safe_divide(
        df["bid_size"] - df["ask_size"],
        df["bid_size"] + df["ask_size"],
    )
    df["matched_imbalance"] = safe_divide(
        df["imbalance_size"] - df["matched_size"],
        df["imbalance_size"] + df["matched_size"],
    )
    df["auction_size"] = df["imbalance_size"] + df["matched_size"]
    df["imbalance_ratio"] = safe_divide(df["imbalance_size"], df["auction_size"])
    df["matched_ratio"] = safe_divide(df["matched_size"], df["auction_size"])
    df["imbalance_direction"] = (
        df["imbalance_size"] * df["imbalance_buy_sell_flag"]
    )
    df["signed_imbalance_ratio"] = (
        df["imbalance_ratio"] * df["imbalance_buy_sell_flag"]
    )
    df["market_urgency"] = df["price_spread"] * df["liquidity_imbalance"]
    df["imbalance_pressure"] = safe_divide(
        df["imbalance_direction"],
        df["matched_size"],
    )

    df["micro_price"] = safe_divide(
        df["bid_price"] * df["ask_size"] + df["ask_price"] * df["bid_size"],
        df["bid_size"] + df["ask_size"],
    )
    df["micro_price_diff"] = df["micro_price"] - df["wap"]
    df["micro_mid_diff"] = df["micro_price"] - df["mid_price"]

    for col in [
        "imbalance_size",
        "matched_size",
        "bid_size",
        "ask_size",
        "auction_size",
    ]:
        df[f"log1p_{col}"] = np.log1p(df[col].clip(lower=0))

    return reduce_mem_usage(df)


def add_cross_sectional_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    group_cols = get_time_group_cols(df)
    if not group_cols:
        return df

    grouped = df.groupby(group_cols, sort=False)
    for col in CS_COLS:
        if col not in df.columns:
            continue

        mean_col = f"{col}_cs_mean"
        std_col = f"{col}_cs_std"
        z_col = f"{col}_cs_z"
        rank_col = f"{col}_cs_rank"

        df[mean_col] = grouped[col].transform("mean")
        df[std_col] = grouped[col].transform("std")
        df[z_col] = safe_divide(df[col] - df[mean_col], df[std_col])
        df[rank_col] = grouped[col].rank(pct=True)

    return reduce_mem_usage(df)


def add_lag_features_offline(
    df: pd.DataFrame,
    lag_cols: Sequence[str] = LAG_COLS,
    lags: Sequence[int] = DEFAULT_CONFIG.lags,
) -> pd.DataFrame:
    df = df.copy()
    sort_cols = ["stock_id", "date_id", "seconds_in_bucket"]
    df = df.sort_values(sort_cols).reset_index(drop=True)
    group_cols = ["stock_id", "date_id"]

    available_cols = [col for col in lag_cols if col in df.columns]
    if not available_cols:
        return reduce_mem_usage(df)

    grouped = df.groupby(group_cols, sort=False)
    for lag in lags:
        shifted = grouped[available_cols].shift(lag)
        for col in available_cols:
            shift_name = f"{col}_shift_{lag}"
            diff_name = f"{col}_diff_{lag}"
            df[shift_name] = shifted[col]
            df[diff_name] = df[col] - df[shift_name]

    return reduce_mem_usage(df)


def finalize_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.replace([np.inf, -np.inf], np.nan)
    return reduce_mem_usage(df)


def build_features_offline(df: pd.DataFrame) -> pd.DataFrame:
    df = add_base_features(df)
    df = add_cross_sectional_features(df)
    df = add_lag_features_offline(df)
    return finalize_feature_frame(df)


def get_model_feature_cols(df: pd.DataFrame) -> List[str]:
    feature_cols = []
    for col in df.columns:
        if col in NON_FEATURE_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            feature_cols.append(col)
    return feature_cols


def make_stock_stats(train_df: pd.DataFrame) -> pd.DataFrame:
    available_cols = [col for col in STOCK_STAT_COLS if col in train_df.columns]
    stats = train_df.groupby("stock_id", sort=False)[available_cols].agg(
        ["mean", "std", "median"]
    )
    stats.columns = [f"stock_{col}_{stat}" for col, stat in stats.columns]
    return reduce_mem_usage(stats)


def attach_stock_stats(df: pd.DataFrame, stock_stats: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(stock_stats, left_on="stock_id", right_index=True, how="left")
    for col in stock_stats.columns:
        if col not in out.columns:
            out[col] = np.nan
    return reduce_mem_usage(out)


class OnlineFeatureBuilder:
    """Stateful feature builder that mirrors Kaggle's streaming iter_test API."""

    def __init__(
        self,
        lag_cols: Sequence[str] = LAG_COLS,
        lags: Sequence[int] = DEFAULT_CONFIG.lags,
    ) -> None:
        self.lag_cols = list(lag_cols)
        self.lags = tuple(lags)
        self.max_lag = max(self.lags)
        self.history: Dict[Tuple[int, int], List[Dict[str, float]]] = {}

    @staticmethod
    def _row_key(row: pd.Series) -> Tuple[int, int]:
        stock_id = int(row["stock_id"])
        if "date_id" in row.index and pd.notna(row["date_id"]):
            date_id = int(row["date_id"])
        else:
            date_id = 0
        return stock_id, date_id

    def _add_online_lags(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        key_cols = ["stock_id"]
        if "date_id" in df.columns:
            key_cols.append("date_id")
        keys = [self._row_key(row) for _, row in df[key_cols].iterrows()]

        for lag in self.lags:
            for col in self.lag_cols:
                shift_values = []
                for key in keys:
                    hist = self.history.get(key, [])
                    if len(hist) >= lag:
                        shift_values.append(hist[-lag].get(col, np.nan))
                    else:
                        shift_values.append(np.nan)

                shift_name = f"{col}_shift_{lag}"
                diff_name = f"{col}_diff_{lag}"
                df[shift_name] = np.asarray(shift_values, dtype="float32")
                if col in df.columns:
                    df[diff_name] = df[col] - df[shift_name]
                else:
                    df[diff_name] = np.nan

        for idx, key in enumerate(keys):
            snapshot = {}
            for col in self.lag_cols:
                snapshot[col] = df.iloc[idx][col] if col in df.columns else np.nan
            hist = self.history.setdefault(key, [])
            hist.append(snapshot)
            if len(hist) > self.max_lag:
                self.history[key] = hist[-self.max_lag :]

        return reduce_mem_usage(df)

    def transform(self, batch: pd.DataFrame) -> pd.DataFrame:
        df = batch.copy()
        df = add_base_features(df)
        df = add_cross_sectional_features(df)
        df = finalize_feature_frame(df)
        df = self._add_online_lags(df)
        return finalize_feature_frame(df)


def align_to_features(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    df = df.copy()
    for col in feature_cols:
        if col not in df.columns:
            df[col] = np.nan
    return df[list(feature_cols)]
