# Optiver Trading at the Close

This is my machine learning project for Kaggle's Optiver Trading at the Close
competition. The task is to predict short-horizon closing price movement for
Nasdaq stocks using auction imbalance, order book, and intraday microstructure
signals.

My focus in this project was not only to build a working Kaggle notebook, but to
turn the solution into a reproducible project with clear feature engineering,
time-aware validation, a command-line training entry point, and unit tests for
the parts that are easiest to break.

## Project Highlights

- Built a LightGBM regression pipeline for a high-frequency financial prediction
  task.
- Used forward-chaining validation by `date_id` instead of random K-fold splits
  to better match the time-dependent structure of the data.
- Engineered microstructure features from WAP, bid/ask spread, matched size,
  imbalance size, near/far auction prices, and liquidity pressure.
- Added cross-sectional features within each time bucket to compare each stock
  against the market snapshot at the same moment.
- Implemented lag features for both offline training and Kaggle's online
  `iter_test` inference flow.
- Applied a zero-sum post-processing step, reflecting the competition target's
  market-neutral structure.
- Refactored the Kaggle notebook into a small Python package with tests and a
  reproducible CLI.

## Validation Results

The results below come from Kaggle notebook version `323631906`.

| Fold | Train Dates | Valid Dates | Raw MAE | Zero-Sum MAE | Best Iteration |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | 0-300 | 301-360 | 6.345991 | 6.345949 | 311 |
| 2 | 0-360 | 361-420 | 6.340254 | 6.340300 | 289 |
| 3 | 0-420 | 421-480 | 5.700121 | 5.699392 | 486 |

Mean zero-sum MAE: `6.128547` with standard deviation `0.371670`.

These results are presented as a reproducible baseline. I treated the CV setup
as the main quality signal because the problem is time-dependent and public
leaderboard feedback can be noisy.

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

You can also install the dependencies directly:

```bash
pip install -r requirements.txt
```

## Data

The competition data is not included in this repository. Download the official
Kaggle data and place it here:

```text
data/optiver-trading-at-the-close/train.csv
```

Or pass a custom path:

```bash
optiver-close-train --data-dir /path/to/optiver-trading-at-the-close
```

You can also set:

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

Fast smoke run on a small date slice:

```bash
optiver-close-train \
  --data-dir data/optiver-trading-at-the-close \
  --output-dir outputs/debug \
  --fast-debug \
  --debug-n-dates 30 \
  --no-cv \
  --no-submission
```

Run tests:

```bash
pytest
```

If the local Anaconda pytest launcher crashes while loading its debugging
plugin, this equivalent command avoids that plugin:

```bash
python -m pytest -p no:debugging
```

## Notes and Limitations

- The model is a solid, reproducible baseline rather than a heavily tuned
  leaderboard solution.
- The final training path currently uses one seed by default to keep runtime
  manageable.
- Model artifacts are not persisted by default; this keeps the repository small
  and focused on reproducibility.
- Full Kaggle `iter_test` inference requires the Kaggle competition runtime.
- This project is for research and portfolio demonstration only, not for live
  trading or investment advice.

## Next Steps

- Save trained models with `joblib` and add a separate prediction command.
- Add feature-importance and error-by-time plots to make the analysis easier to
  review visually.
- Run a small, time-aware hyperparameter search.
- Compare single-seed and multi-seed ensembles under the same CV design.
