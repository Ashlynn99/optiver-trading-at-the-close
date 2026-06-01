# Model Card

## Overview

This project trains a LightGBM regression model for Kaggle's Optiver Trading at
the Close competition. The target is the 60-second-ahead relative price movement
for Nasdaq stocks near the closing auction.

The project is structured as a reproducible ML workflow: data loading, feature
engineering, date-based validation, final training, Kaggle inference, and
post-training error analysis are separated into small modules.

## Intended Use

I built this as a personal ML engineering project around a realistic financial
prediction task. The main goal is to demonstrate:

- feature engineering for market microstructure data;
- validation design for time-dependent data;
- clean separation between notebook experimentation and reusable code;
- basic testing around feature generation, lag state, folds, and post-processing.

This project is not intended for live trading, investment advice, or production
execution.

## Data

The pipeline expects the official Kaggle competition files, especially
`train.csv`. Competition data is not committed to this repository. Place it in
`data/optiver-trading-at-the-close/`, pass `--data-dir`, or set
`OPTIVER_DATA_DIR`.

## Feature Groups

- Price features: spread, mid-price, WAP relationships, near/far price deltas.
- Size and imbalance features: liquidity imbalance, matched imbalance, signed
  imbalance, auction-size ratios.
- Cross-sectional features: per-time mean, standard deviation, z-score, and
  percentile rank across stocks.
- Lag features: within-stock, within-date short history for price and liquidity
  signals.
- Stock-level statistics: train-fold-only aggregate means, medians, and standard
  deviations.

## Validation

Validation uses forward-chaining folds split by `date_id`. This is more
appropriate than random K-fold validation because future dates should not
influence earlier validation periods.

Current notebook results:

| Fold | Train Dates | Valid Dates | Raw MAE | Zero-Sum MAE | Best Iteration |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | 0-300 | 301-360 | 6.345991 | 6.345949 | 311 |
| 2 | 0-360 | 361-420 | 6.340254 | 6.340300 | 289 |
| 3 | 0-420 | 421-480 | 5.700121 | 5.699392 | 486 |

Zero-sum CV mean: `6.128547`; standard deviation: `0.371670`.

## Limitations

- The current score is a reproducible baseline, not a fully optimized competition
  result.
- The default final model uses one seed to keep runtime practical.
- The repository does not store trained model artifacts.
- The Kaggle streaming inference path requires the Kaggle competition runtime
  for an end-to-end submission test.
- Public/private leaderboard scores are not recorded here yet.

## Future Work

- Persist model artifacts and add a standalone prediction script.
- Add feature-importance and error-analysis plots.
- Test a small multi-seed ensemble.
- Run a time-aware hyperparameter search.
