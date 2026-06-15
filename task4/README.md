# Task 4: Tail-Hedged Index Enhancement

Task4 further optimizes Task3 by keeping the high-return full index core and adding a very conservative ML tail hedge.

## Idea

- Use daily data as the main dataset.
- Use minute-level aggregates as auxiliary factors.
- Train the same ensemble model on all data before `2025-01-01`.
- Calibrate the risk-off threshold from the extreme left tail of pre-test predictions.
- Stay fully invested by default.
- Move to cash only when the model predicts an extreme negative next-day return.

The threshold is calibrated without using test-period labels.

## Run

```bash
conda activate datamining
python task4/tail_hedged_index_enhancement.py
```

## Outputs

- `task4_training.log`: experiment log.
- `task4_summary.json`: final summary.
- `task4_test_backtest.csv`: test-period backtest records.
- `task4_test_signal_predictions.csv`: test-period signals.
- `task4_pretest_predictions.csv`: pre-test predictions used for threshold calibration.
- `task4_result_visualization.png`: final visualization.

