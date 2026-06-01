# Optiver Trading at the Close

LightGBM pipeline for Kaggle's Optiver Trading at the Close competition. The
project predicts short-horizon closing price movement using auction imbalance,
order-book, cross-sectional, and lagged microstructure features.

## Professional Verdict

Yes, this is worth uploading to GitHub after cleanup. The modeling idea is
strong enough for a personal ML portfolio project: it uses time-aware validation,
domain-specific features, a zero-sum post-processing step, and a Kaggle
streaming inference path.

The original Kaggle notebook alone was not yet a polished GitHub project. The
weak points were presentation and engineering: single-notebook structure, no
README, no dependency file, no tests, no reusable package, and limited written
analysis of the result. This repository fixes those issues and keeps the
notebook as the experiment record.

## Highlights

- Forward-chaining validation by `date_id` to reduce time leakage.
- Microstructure features from spread, WAP, near/far price, size imbalance, and
  auction pressure.
- Cross-sectional features per time bucket: mean, standard deviation, z-score,
  and rank.
- Stateful online lag feature builder compatible with Kaggle `iter_test`.
- LightGBM MAE objective with early stopping.
- Zero-sum prediction adjustment based on liquidity.
- Unit tests for feature engineering, lag state, validation splits, and
  post-processing.

## Current CV Results

Results are from the Kaggle notebook version `323631906`.

| Fold | Train Dates | Valid Dates | Raw MAE | Zero-Sum MAE | Best Iteration |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | 0-300 | 301-360 | 6.345991 | 6.345949 | 311 |
| 2 | 0-360 | 361-420 | 6.340254 | 6.340300 | 289 |
| 3 | 0-420 | 421-480 | 5.700121 | 5.699392 | 486 |

Mean zero-sum MAE: `6.128547` with standard deviation `0.371670`.

This is a clean, reproducible baseline rather than a claim of a top leaderboard
solution.

## Repository Structure

```text
.
|-- notebooks/
|   `-- optiver_trading_at_the_close.ipynb
|-- src/optiver_close/
|   |-- config.py
|   |-- data.py
|   |-- features.py
|   |-- inference.py
|   |-- modeling.py
|   |-- pipeline.py
|   `-- validation.py
|-- tests/
|   `-- test_features.py
|-- docs/
|   `-- model_card.md
|-- pyproject.toml
`-- requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Or install from the plain requirements file:

```bash
pip install -r requirements.txt
```

## Data

Download the official Kaggle competition data and place it here:

```text
data/optiver-trading-at-the-close/train.csv
```

You can also pass a custom path:

```bash
optiver-close-train --data-dir /path/to/optiver-trading-at-the-close
```

or set:

```bash
export OPTIVER_DATA_DIR=/path/to/optiver-trading-at-the-close
```

## Run

Full local training:

```bash
optiver-close-train \
  --data-dir data/optiver-trading-at-the-close \
  --output-dir outputs
```

Fast smoke run on the latest 30 dates:

```bash
optiver-close-train \
  --data-dir data/optiver-trading-at-the-close \
  --output-dir outputs/debug \
  --fast-debug \
  --debug-n-dates 30 \
  --no-submission
```

Run tests:

```bash
pytest
```

## What I Would Improve Next

- Persist trained models and add a separate prediction command.
- Add feature-importance plots and error-by-time visualizations to the README.
- Run multiple seeds for a stronger final ensemble.
- Add a small hyperparameter search with the same date-based CV.
- Record Kaggle public/private leaderboard scores once available.

## Caveat

This repository demonstrates ML engineering and competition workflow quality. It
does not provide financial advice and should not be used for live trading.
