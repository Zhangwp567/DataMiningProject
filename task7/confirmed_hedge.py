"""Task7: confirmed drawdown hedge."""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK5_DIR = os.path.join(ROOT_DIR, "task5")
if TASK5_DIR not in sys.path:
    sys.path.insert(0, TASK5_DIR)

from hedge_common import HedgeRuleConfig, run_experiment


def main() -> None:
    out_dir = os.path.join(ROOT_DIR, "task7")
    cfg = HedgeRuleConfig(
        task_name="task7",
        drawdown_col="dd10",
        drawdown_threshold=-0.01,
        prob_threshold=0.49,
        cooldown_days=0,
        confirm_days=3,
    )
    summary = run_experiment(cfg, out_dir)
    print("\n========== Task7 Final Test Backtest ==========")
    for key, value in summary.items():
        print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()

