# Task 2: LSTM Reinforcement Timing Strategy

This folder implements the detailed course-work target for `data/SH#880823fen.csv`.

## Method

- Data frequency: 5-minute bars.
- Train period: `2023-09-11` to `2024-09-30`.
- Validation period: `2024-10-01` to `2024-12-31`.
- Test / investment period: `2025-01-01` to `2026-05-06`.
- Initial cash: `100000 RMB`.
- Long-only: no short selling is allowed.
- Trading frequency: at most one operation per bar.
- Model output:
  - `up_probability`: auxiliary probability of an upward bar.
  - `alpha in [-1, 1]`: positive values buy a fraction of cash, negative values sell a fraction of holdings.
- Execution:
  - buy target price: `open * (1 - buy_limit_offset)`.
  - sell target price: `open * (1 + sell_limit_offset)`.
  - orders outside `[low, high]` fail and become no-op.
  - fees and slippage are included.

The LSTM policy is trained with an auxiliary classification objective and a differentiable portfolio objective that rewards larger terminal assets while penalizing drawdown and excessive turnover.

## Run

Install dependencies if needed:

```bash
pip install numpy pandas torch
```

This workspace already has a usable conda environment:

```bash
conda activate datamining
```

Train and backtest:

```bash
python task2/rl_lstm_strategy.py
```

Optional faster smoke test:

```bash
python task2/rl_lstm_strategy.py --epochs 3
```

## Outputs

- `task2_lstm_policy.pth`: trained model and scaler metadata.
- `task2_train_predictions.csv`: train-period model outputs.
- `task2_validation_predictions.csv`: validation-period model outputs.
- `task2_test_predictions.csv`: test-period model outputs.
- `task2_train_backtest.csv`: train-period backtest records.
- `task2_validation_backtest.csv`: validation-period backtest records.
- `task2_test_backtest.csv`: test-period backtest records.
- `task2_summary.json`: summary metrics and configuration.
