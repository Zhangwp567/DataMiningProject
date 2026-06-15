"""Task5: drawdown + probability risk-off hedge."""

from __future__ import annotations

import os

from hedge_common import HedgeRuleConfig, ROOT_DIR, run_experiment


def main() -> None:
    out_dir = os.path.join(ROOT_DIR, "task5")
    cfg = HedgeRuleConfig(
        task_name="task5",
        drawdown_col="dd10",
        drawdown_threshold=-0.02,
        prob_threshold=0.47,
        cooldown_days=0,
        confirm_days=1,
    )
    summary = run_experiment(cfg, out_dir)
    print("\n========== Task5 Final Test Backtest ==========")
    for key, value in summary.items():
        print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()

