"""Task6: drawdown + probability hedge with one-day cooldown."""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK5_DIR = os.path.join(ROOT_DIR, "task5")
if TASK5_DIR not in sys.path:
    sys.path.insert(0, TASK5_DIR)

from hedge_common import HedgeRuleConfig, run_experiment


def main() -> None:
    out_dir = os.path.join(ROOT_DIR, "task6")
    cfg = HedgeRuleConfig(
        task_name="task6",
        drawdown_col="dd10",
        drawdown_threshold=-0.02,
        prob_threshold=0.47,
        cooldown_days=1,
        confirm_days=1,
    )
    summary = run_experiment(cfg, out_dir)
    print("\n========== Task6 Final Test Backtest ==========")
    for key, value in summary.items():
        print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()

