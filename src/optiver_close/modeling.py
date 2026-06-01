"""LightGBM training routines."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from optiver_close.config import DEFAULT_CONFIG, PipelineConfig
from optiver_close.features import attach_stock_stats, make_stock_stats
from optiver_close.validation import apply_zero_sum_by_time


def _load_lgbm():
    try:
        from lightgbm import LGBMRegressor, early_stopping, log_evaluation
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "lightgbm is required for training. Install project dependencies with "
            "`pip install -e .` or `pip install -r requirements.txt`."
        ) from exc
    return LGBMRegressor, early_stopping, log_evaluation


def build_lgbm(
    seed: int,
    n_estimators: int | None = None,
    cfg: PipelineConfig = DEFAULT_CONFIG,
):
    LGBMRegressor, _, _ = _load_lgbm()
    return LGBMRegressor(
        objective="mae",
        metric="mae",
        n_estimators=n_estimators or cfg.n_estimators_cv,
        learning_rate=0.035,
        num_leaves=128,
        max_depth=-1,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.5,
        max_bin=255,
        random_state=seed,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )


def train_cv(
    feature_df: pd.DataFrame,
    base_feature_cols: List[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    output_dir: str | Path,
    cfg: PipelineConfig = DEFAULT_CONFIG,
) -> Tuple[pd.DataFrame, List[int]]:
    from sklearn.metrics import mean_absolute_error

    _, early_stopping, log_evaluation = _load_lgbm()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    best_iterations = []
    oof = np.full(len(feature_df), np.nan, dtype="float32")
    oof_zs = np.full(len(feature_df), np.nan, dtype="float32")

    for fold_id, (train_dates, valid_dates) in enumerate(folds, start=1):
        print("\n" + "=" * 80)
        print(f"Fold {fold_id}")
        print(f"Train dates: {train_dates[0]} - {train_dates[-1]}")
        print(f"Valid dates: {valid_dates[0]} - {valid_dates[-1]}")

        train_mask = feature_df["date_id"].isin(train_dates).values
        valid_mask = feature_df["date_id"].isin(valid_dates).values

        train_fold = feature_df.loc[train_mask].copy()
        valid_fold = feature_df.loc[valid_mask].copy()

        stock_stats = make_stock_stats(train_fold)
        stock_stat_cols = list(stock_stats.columns)
        feature_cols = base_feature_cols + stock_stat_cols

        train_fold = attach_stock_stats(train_fold, stock_stats)
        valid_fold = attach_stock_stats(valid_fold, stock_stats)

        X_train = train_fold[feature_cols]
        y_train = train_fold["target"]
        X_valid = valid_fold[feature_cols]
        y_valid = valid_fold["target"]

        model = build_lgbm(seed=42 + fold_id, cfg=cfg)
        cat_features = ["stock_id"] if "stock_id" in feature_cols else "auto"

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric="mae",
            categorical_feature=cat_features,
            callbacks=[
                early_stopping(cfg.early_stopping_rounds),
                log_evaluation(cfg.log_every),
            ],
        )

        pred = model.predict(X_valid)
        raw_mae = mean_absolute_error(y_valid, pred)

        if cfg.apply_zero_sum:
            pred_zs = apply_zero_sum_by_time(valid_fold, pred)
            zs_mae = mean_absolute_error(y_valid, pred_zs)
        else:
            pred_zs = pred
            zs_mae = raw_mae

        print(f"Fold {fold_id} raw MAE:      {raw_mae:.6f}")
        print(f"Fold {fold_id} zero-sum MAE: {zs_mae:.6f}")

        valid_positions = np.where(valid_mask)[0]
        oof[valid_positions] = pred.astype("float32")
        oof_zs[valid_positions] = pred_zs.astype("float32")

        best_iter = int(model.best_iteration_ or cfg.n_estimators_cv)
        best_iterations.append(best_iter)
        results.append(
            {
                "fold": fold_id,
                "train_start": int(train_dates[0]),
                "train_end": int(train_dates[-1]),
                "valid_start": int(valid_dates[0]),
                "valid_end": int(valid_dates[-1]),
                "raw_mae": raw_mae,
                "zero_sum_mae": zs_mae,
                "best_iteration": best_iter,
            }
        )

        del train_fold, valid_fold, X_train, X_valid, y_train, y_valid, model
        gc.collect()

    cv_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("CV summary")
    print(cv_df)
    print("Raw MAE mean/std:", cv_df["raw_mae"].mean(), cv_df["raw_mae"].std())
    print(
        "Zero-sum MAE mean/std:",
        cv_df["zero_sum_mae"].mean(),
        cv_df["zero_sum_mae"].std(),
    )

    cv_path = output_dir / "cv_results.csv"
    cv_df.to_csv(cv_path, index=False)
    print(f"Saved CV results to: {cv_path}")

    oof_path = output_dir / "oof_predictions.csv"
    pd.DataFrame(
        {
            "date_id": feature_df["date_id"].values,
            "seconds_in_bucket": feature_df["seconds_in_bucket"].values,
            "stock_id": feature_df["stock_id"].values,
            "target": feature_df["target"].values,
            "oof_pred": oof,
            "oof_pred_zero_sum": oof_zs,
        }
    ).to_csv(oof_path, index=False)
    print(f"Saved OOF predictions to: {oof_path}")

    return cv_df, best_iterations


def infer_final_n_estimators(
    best_iterations: List[int],
    cfg: PipelineConfig = DEFAULT_CONFIG,
) -> int:
    if not best_iterations:
        return cfg.fallback_final_estimators
    return max(200, int(np.mean(best_iterations) * 1.10))


def train_final_models(
    feature_df: pd.DataFrame,
    base_feature_cols: List[str],
    best_iterations: List[int],
    output_dir: str | Path,
    cfg: PipelineConfig = DEFAULT_CONFIG,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stock_stats = make_stock_stats(feature_df)
    stock_stat_cols = list(stock_stats.columns)
    final_feature_cols = base_feature_cols + stock_stat_cols
    train_full = attach_stock_stats(feature_df, stock_stats)

    X = train_full[final_feature_cols]
    y = train_full["target"]
    final_n_estimators = infer_final_n_estimators(best_iterations, cfg)
    print("\nFinal training")
    print("Final feature count:", len(final_feature_cols))
    print("Final n_estimators:", final_n_estimators)
    print("Training rows:", len(X))

    models = []
    cat_features = ["stock_id"] if "stock_id" in final_feature_cols else "auto"
    for seed in cfg.seeds:
        print(f"Training final model, seed={seed}")
        model = build_lgbm(seed=seed, n_estimators=final_n_estimators, cfg=cfg)
        model.fit(X, y, categorical_feature=cat_features)
        models.append(model)

    importance = pd.DataFrame(
        {
            "feature": final_feature_cols,
            "importance": np.mean([m.feature_importances_ for m in models], axis=0),
        }
    ).sort_values("importance", ascending=False)
    importance_path = output_dir / "feature_importance.csv"
    importance.to_csv(importance_path, index=False)
    print(f"Saved feature importance to: {importance_path}")
    print(importance.head(30))

    del train_full, X, y
    gc.collect()

    return models, final_feature_cols, stock_stats


def predict_with_models(models: Sequence, X: pd.DataFrame) -> np.ndarray:
    preds = np.zeros(len(X), dtype="float32")
    for model in models:
        preds += model.predict(X).astype("float32") / len(models)
    return preds
