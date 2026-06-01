from __future__ import annotations

import numpy as np
import pandas as pd

from optiver_close.features import OnlineFeatureBuilder, build_features_offline
from optiver_close.validation import (
    apply_zero_sum_by_time,
    make_date_folds,
    zero_sum_adjust,
)


def _base_rows() -> pd.DataFrame:
    rows = []
    time_id = 0
    for date_id in [0, 1]:
        for seconds in [0, 10, 20]:
            for stock_id in [0, 1]:
                rows.append(
                    {
                        "stock_id": stock_id,
                        "date_id": date_id,
                        "seconds_in_bucket": seconds,
                        "imbalance_size": 100.0 + stock_id + seconds,
                        "imbalance_buy_sell_flag": 1 if stock_id == 0 else -1,
                        "reference_price": 1.00 + 0.001 * stock_id + 0.0001 * seconds,
                        "matched_size": 1000.0 + 10 * stock_id + seconds,
                        "far_price": 1.01 + 0.001 * stock_id,
                        "near_price": 1.005 + 0.001 * stock_id,
                        "bid_price": 0.999 + 0.001 * stock_id,
                        "bid_size": 200.0 + stock_id + seconds,
                        "ask_price": 1.001 + 0.001 * stock_id,
                        "ask_size": 210.0 + stock_id + seconds,
                        "wap": 1.000 + 0.001 * stock_id + 0.0002 * seconds,
                        "target": 0.1 * stock_id - 0.01 * seconds,
                        "time_id": time_id,
                    }
                )
            time_id += 1
    return pd.DataFrame(rows)


def test_build_features_offline_adds_expected_columns_and_lags() -> None:
    features = build_features_offline(_base_rows())

    assert "price_spread" in features.columns
    assert "liquidity_imbalance" in features.columns
    assert "wap_cs_mean" in features.columns
    assert "wap_shift_1" in features.columns
    assert "wap_diff_1" in features.columns

    stock0_date0 = features[
        (features["stock_id"] == 0) & (features["date_id"] == 0)
    ].sort_values("seconds_in_bucket")

    first = stock0_date0.iloc[0]
    second = stock0_date0.iloc[1]
    assert np.isnan(first["wap_shift_1"])
    assert np.isclose(second["wap_shift_1"], first["wap"])
    assert np.isclose(second["wap_diff_1"], second["wap"] - first["wap"])

    numeric = features.select_dtypes(include=[np.number])
    assert not np.isinf(numeric.to_numpy()).any()


def test_zero_sum_adjust_forces_prediction_sum_to_zero() -> None:
    adjusted = zero_sum_adjust(
        pred=np.array([1.0, 2.0, 3.0]),
        volumes=np.array([1.0, 4.0, 9.0]),
    )

    assert abs(float(adjusted.sum())) < 1e-5


def test_apply_zero_sum_by_time_adjusts_each_group() -> None:
    df = pd.DataFrame(
        {
            "time_id": [1, 1, 2, 2],
            "bid_size": [10.0, 20.0, 30.0, 40.0],
            "ask_size": [10.0, 20.0, 30.0, 40.0],
        }
    )
    adjusted = apply_zero_sum_by_time(df, np.array([1.0, 3.0, -2.0, 4.0]))

    for time_id in df["time_id"].unique():
        idx = df["time_id"] == time_id
        assert abs(float(adjusted[idx].sum())) < 1e-5


def test_make_date_folds_uses_forward_chaining() -> None:
    folds = make_date_folds(range(10), n_folds=2, valid_size=2, min_train_size=4)

    train_1, valid_1 = folds[0]
    train_2, valid_2 = folds[1]

    assert train_1.tolist() == [0, 1, 2, 3, 4, 5]
    assert valid_1.tolist() == [6, 7]
    assert train_2.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert valid_2.tolist() == [8, 9]


def test_online_feature_builder_keeps_lag_state_between_batches() -> None:
    data = _base_rows()
    first_batch = data[data["seconds_in_bucket"] == 0].reset_index(drop=True)
    second_batch = data[data["seconds_in_bucket"] == 10].reset_index(drop=True)

    builder = OnlineFeatureBuilder(lags=(1,))
    first_features = builder.transform(first_batch)
    second_features = builder.transform(second_batch)

    first_stock0 = first_features[
        (first_features["stock_id"] == 0) & (first_features["date_id"] == 0)
    ].iloc[0]
    second_stock0 = second_features[
        (second_features["stock_id"] == 0) & (second_features["date_id"] == 0)
    ].iloc[0]

    assert np.isnan(first_stock0["wap_shift_1"])
    assert np.isclose(second_stock0["wap_shift_1"], first_stock0["wap"])
    assert np.isclose(
        second_stock0["wap_diff_1"],
        second_stock0["wap"] - first_stock0["wap"],
    )
