# Task 3: Final Index Enhancement Experiment

This is the final experiment aligned with the course requirement:

- Use daily 880823 data as the main dataset.
- Use minute-level data only as auxiliary intraday factors.
- Train machine-learning models before the investment period.
- Predict next-day price movement and next-day upward probability.
- Build a long-only index-enhancement timing strategy.
- Compare the strategy against buy-and-hold benchmark.
- Control drawdown and output visual evaluation.

## Data Split

- Train: `2017-02-03` to `2024-09-30`.
- Validation: `2024-10-01` to `2024-12-31`.
- Test / investment: `2025-01-01` to `2026-05-06`.

Validation is used for strategy-parameter search. The final test model is refit on all data before `2025-01-01` by default.

## Run

```bash
conda activate datamining
python task3/optimized_index_enhancement.py
```

## Outputs

- `task3_training.log`: full experiment log.
- `task3_summary.json`: final metrics and configuration.
- `task3_test_backtest.csv`: test-period trading and asset records.
- `task3_test_signal_predictions.csv`: daily prediction signals.
- `task3_validation_backtest.csv`: validation backtest records.
- `task3_validation_predictions.csv`: validation predictions.
- `task3_strategy_search.csv`: validation strategy search results.
- `task3_result_visualization.png`: final visualization.

