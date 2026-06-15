# Task 5: Drawdown + Probability Hedge

Task5 optimizes Task4 by adding a technical risk condition:

- Keep full index exposure by default.
- Move to cash when recent 10-day drawdown is below `-2%` and model upward probability is below `47%`.

Run:

```bash
conda activate datamining
python task5/drawdown_prob_hedge.py
```

