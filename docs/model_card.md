# Model Card

## Overview

This project trains a LightGBM regression model for Kaggle's Optiver Trading at
the Close competition. The target is the 60-second-ahead relative price movement
for Nasdaq stocks near the closing auction.

## Intended Use

The project is intended as a portfolio-grade competition solution and learning
artifact. It demonstrates market microstructure feature engineering,
leakage-aware validation, and compatibility with Kaggle's streaming inference
API.

It is not intended for live trading, investment advice, or production execution.

## Data

The pipeline expects the official Kaggle competition files, especially
`train.csv`. Competition data is not committed to this repository. Place it in
`data/optiver-trading-at-the-close/` or pass `--data-dir`.

## Features

- Price features: spread, mid-price, WAP relationships, near/far price deltas.
- Size and imbalance features: liquidity imbalance, matched imbalance, signed
  imbalance, auction-size ratios.
- Cross-sectional features: per-time mean, standard deviation, z-score, and
  percentile rank across stocks.
- Lag features: short within-stock, within-date history for core price and
  liquidity features.
- Stock-level statistics: train-fold-only aggregate means, medians, and standard
  deviations for final feature augmentation.

## Validation

Validation uses forward-chaining folds split by `date_id`, which is more
appropriate for this time-dependent setting than random K-fold validation.

Current notebook results:

| Fold | Train Dates | Valid Dates | Raw MAE | Zero-Sum MAE | Best Iteration |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | 0-300 | 301-360 | 6.345991 | 6.345949 | 311 |
| 2 | 0-360 | 361-420 | 6.340254 | 6.340300 | 289 |
| 3 | 0-420 | 421-480 | 5.700121 | 5.699392 | 486 |

Zero-sum CV mean: `6.128547`, standard deviation: `0.371670`.

## Limitations

- The CV score is a portfolio-quality benchmark, not a top-tier competition
  result.
- The current final model uses one seed by default; more seeds may improve
  stability at the cost of runtime.
- Model artifacts are not persisted by default.
- The public/private leaderboard score is not recorded in this repository.
- The streaming inference path is tested structurally, but full Kaggle `iter_test`
  execution requires the Kaggle competition runtime.

## Recommended Next Improvements

- Add model persistence with `joblib` and a reproducible prediction script.
- Add a compact feature-importance chart for README presentation.
- Add an Optuna or manual hyperparameter sweep with time-aware validation.
- Record Kaggle submission scores and notebook version IDs in a release note.
