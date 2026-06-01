"""Kaggle competition inference loop."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from optiver_close.config import DEFAULT_CONFIG, PipelineConfig
from optiver_close.features import (
    OnlineFeatureBuilder,
    align_to_features,
    attach_stock_stats,
)
from optiver_close.modeling import predict_with_models
from optiver_close.validation import zero_sum_adjust


def run_kaggle_submission(
    models: Sequence,
    final_feature_cols: Sequence[str],
    stock_stats: pd.DataFrame,
    cfg: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if not cfg.run_submission:
        print("run_submission=False. Skipping Kaggle inference.")
        return

    try:
        import optiver2023
    except Exception as exc:
        print("optiver2023 API is not available in this environment.")
        print("This is normal outside Kaggle competition notebooks.")
        print("Import error:", repr(exc))
        return

    env = optiver2023.make_env()
    iter_test = env.iter_test()
    online_builder = OnlineFeatureBuilder(lags=cfg.lags)

    print("\nStarting Kaggle iter_test inference...")
    for test, revealed_targets, sample_prediction in iter_test:
        test_features = online_builder.transform(test)
        test_features = attach_stock_stats(test_features, stock_stats)
        X_test = align_to_features(test_features, final_feature_cols)

        pred = predict_with_models(models, X_test)

        if cfg.apply_zero_sum:
            volumes = (test["bid_size"].values + test["ask_size"].values).astype(
                "float32"
            )
            pred = zero_sum_adjust(pred, volumes)

        sample_prediction["target"] = pred
        env.predict(sample_prediction)

    print("Kaggle inference complete.")
