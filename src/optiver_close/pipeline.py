"""Command line training entry point."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np

from optiver_close.config import DEFAULT_CONFIG
from optiver_close.data import load_train
from optiver_close.features import (
    build_features_offline,
    finalize_feature_frame,
    get_model_feature_cols,
)
from optiver_close.inference import run_kaggle_submission
from optiver_close.modeling import train_cv, train_final_models
from optiver_close.validation import make_date_folds, write_error_analysis


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Optiver Trading at the Close LightGBM pipeline."
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CONFIG.output_dir)
    parser.add_argument("--fast-debug", action="store_true")
    parser.add_argument("--debug-n-dates", type=int, default=DEFAULT_CONFIG.debug_n_dates)
    parser.add_argument("--no-cv", action="store_true")
    parser.add_argument("--no-submission", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = replace(
        DEFAULT_CONFIG,
        fast_debug=args.fast_debug,
        debug_n_dates=args.debug_n_dates,
        run_cv=not args.no_cv,
        run_submission=not args.no_submission,
        output_dir=args.output_dir,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    train = load_train(args.data_dir)
    print("Target NaNs before drop:", train["target"].isna().sum())
    train = train[train["target"].notna()].copy()
    print("Target NaNs after drop:", train["target"].isna().sum())

    if cfg.fast_debug:
        keep_dates = np.sort(train["date_id"].unique())[-cfg.debug_n_dates :]
        train = train[train["date_id"].isin(keep_dates)].copy()
        print("fast_debug enabled. Train shape:", train.shape)

    print("\nBuilding features...")
    feature_df = build_features_offline(train)
    feature_df = finalize_feature_frame(feature_df)
    base_feature_cols = get_model_feature_cols(feature_df)

    print("Feature frame shape:", feature_df.shape)
    print("Base feature count before stock stats:", len(base_feature_cols))
    print("Date range:", feature_df["date_id"].min(), feature_df["date_id"].max())

    best_iterations = []

    if cfg.run_cv:
        folds = make_date_folds(
            feature_df["date_id"].unique(),
            n_folds=cfg.n_folds,
            valid_size=cfg.valid_size,
            min_train_size=cfg.min_train_size,
        )
        _, best_iterations = train_cv(
            feature_df,
            base_feature_cols,
            folds,
            output_dir=cfg.output_dir,
            cfg=cfg,
        )
        write_error_analysis(
            cfg.output_dir / "oof_predictions.csv",
            output_dir=cfg.output_dir,
            cfg=cfg,
        )
    else:
        print("run_cv=False. Skipping CV.")

    models, final_feature_cols, stock_stats = train_final_models(
        feature_df,
        base_feature_cols,
        best_iterations,
        output_dir=cfg.output_dir,
        cfg=cfg,
    )

    run_kaggle_submission(models, final_feature_cols, stock_stats, cfg=cfg)


if __name__ == "__main__":
    main()
