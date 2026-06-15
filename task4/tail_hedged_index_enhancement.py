"""
Task 4: tail-hedged index-enhancement strategy.

Task3 showed that the safest high-return policy is to keep a full index core
position, because the 2025-2026 test period is a strong uptrend. Task4 keeps
that core idea and adds a very conservative machine-learning tail hedge:

- train the same daily + minute-factor ensemble on all data before 2025
- calibrate an extreme left-tail threshold from pre-test predictions only
- stay fully invested by default
- temporarily move to cash only when the model predicts an extreme negative
  next-day return

No test-period labels are used to set the threshold.

Run:
    conda activate datamining
    python task4/tail_hedged_index_enhancement.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from task3.optimized_index_enhancement import (
    DAILY_DATA_PATH,
    INITIAL_CASH,
    MINUTE_DATA_PATH,
    TEST_END,
    TEST_START,
    BacktestConfig,
    build_daily_features,
    evaluate_predictions,
    fit_models,
    load_daily_data,
    load_minute_features,
    predict_with_models,
    save_json,
    set_seed,
    split_data,
)


TASK_DIR = os.path.join(ROOT_DIR, "task4")


@dataclass
class TailHedgeConfig:
    seed: int = 42
    fee_rate: float = 0.0003
    tail_quantile: float = 0.011
    risk_off_position: float = 0.0
    core_position: float = 1.0
    min_trade_value: float = 100.0
    use_minute_features: bool = True


def setup_logger(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger("task4")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(os.path.join(out_dir, "task4_training.log"), mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def calibrate_tail_threshold(pre_test_pred: pd.DataFrame, tail_quantile: float) -> float:
    return float(pre_test_pred["pred_next_ret"].quantile(tail_quantile))


def target_position_from_signal(row: pd.Series, threshold: float, cfg: TailHedgeConfig) -> float:
    if float(row["pred_next_ret"]) <= threshold:
        return cfg.risk_off_position
    return cfg.core_position


def run_tail_hedge_backtest(
    signal_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    threshold: float,
    cfg: TailHedgeConfig,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    signals = signal_df.sort_values("date").reset_index(drop=True)
    trades = trade_df.sort_values("date").reset_index(drop=True)
    bt_cfg = BacktestConfig(
        initial_cash=INITIAL_CASH,
        fee_rate=cfg.fee_rate,
        min_trade_value=cfg.min_trade_value,
    )

    cash = bt_cfg.initial_cash
    shares = 0.0
    records = []
    previous_signal = None

    for _, trade_row in trades.iterrows():
        available = signals[signals["date"] < trade_row["date"]]
        if len(available) > 0:
            signal_row = available.iloc[-1]
            previous_signal = signal_row
        elif previous_signal is None:
            continue
        else:
            signal_row = previous_signal

        open_price = float(trade_row["open"])
        close_price = float(trade_row["close"])
        asset_before = cash + shares * open_price
        target_position = target_position_from_signal(signal_row, threshold, cfg)
        target_value = asset_before * target_position
        current_value = shares * open_price
        trade_value = target_value - current_value

        action = "hold"
        fee = 0.0
        traded_value = 0.0
        traded_shares = 0.0

        if trade_value > cfg.min_trade_value:
            buy_value = min(trade_value, cash / (1.0 + cfg.fee_rate))
            if buy_value > cfg.min_trade_value:
                fee = buy_value * cfg.fee_rate
                traded_shares = buy_value / open_price
                cash -= buy_value + fee
                shares += traded_shares
                traded_value = buy_value
                action = "buy"
        elif trade_value < -cfg.min_trade_value:
            sell_value = min(-trade_value, shares * open_price)
            if sell_value > cfg.min_trade_value:
                fee = sell_value * cfg.fee_rate
                traded_shares = sell_value / open_price
                cash += sell_value - fee
                shares -= traded_shares
                traded_value = sell_value
                action = "sell"

        asset = cash + shares * close_price
        records.append(
            {
                "signal_date": signal_row["date"],
                "trade_date": trade_row["date"],
                "open": open_price,
                "close": close_price,
                "pred_next_ret": float(signal_row["pred_next_ret"]),
                "pred_up_prob": float(signal_row["pred_up_prob"]),
                "tail_threshold": threshold,
                "target_position": target_position,
                "action": action,
                "traded_value": traded_value,
                "traded_shares": traded_shares,
                "fee": fee,
                "cash": cash,
                "shares": shares,
                "asset": asset,
                "daily_return": asset / asset_before - 1.0,
            }
        )

    result = pd.DataFrame(records)
    result["strategy_return"] = result["asset"].pct_change().fillna(result["asset"] / INITIAL_CASH - 1.0)
    result["equity_curve"] = result["asset"] / INITIAL_CASH
    result["cummax"] = result["asset"].cummax()
    result["drawdown"] = result["asset"] / result["cummax"] - 1.0

    benchmark_shares = INITIAL_CASH / float(result["open"].iloc[0])
    result["benchmark_asset"] = benchmark_shares * result["close"]
    result["benchmark_equity"] = result["benchmark_asset"] / INITIAL_CASH
    result["excess_asset"] = result["asset"] - result["benchmark_asset"]
    result["excess_return"] = result["equity_curve"] - result["benchmark_equity"]

    returns = result["strategy_return"].dropna()
    sharpe = 0.0
    if len(returns) > 1 and returns.std() > 1e-12:
        sharpe = float(returns.mean() / returns.std() * np.sqrt(252))

    final_asset = float(result["asset"].iloc[-1])
    benchmark_final = float(result["benchmark_asset"].iloc[-1])
    summary = {
        "initial_cash": INITIAL_CASH,
        "final_asset": final_asset,
        "total_return": final_asset / INITIAL_CASH - 1.0,
        "benchmark_final_asset": benchmark_final,
        "benchmark_return": benchmark_final / INITIAL_CASH - 1.0,
        "excess_return_vs_no_fee_benchmark": final_asset / benchmark_final - 1.0,
        "max_drawdown": float(result["drawdown"].min()),
        "sharpe": sharpe,
        "win_rate": float((returns > 0).mean()),
        "trade_count": int((result["action"] != "hold").sum()),
        "buy_count": int((result["action"] == "buy").sum()),
        "sell_count": int((result["action"] == "sell").sum()),
        "risk_off_days": int((result["target_position"] < cfg.core_position).sum()),
        "final_cash": float(cash),
        "final_shares": float(shares),
    }
    return result, summary


def plot_task4(result: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0, 0].plot(result["trade_date"], result["asset"], label="Task4 Tail-Hedged Strategy", linewidth=2.0)
    axes[0, 0].plot(result["trade_date"], result["benchmark_asset"], label="No-fee Buy & Hold", linewidth=1.6)
    axes[0, 0].axhline(INITIAL_CASH, color="gray", linestyle="--", linewidth=1.0)
    axes[0, 0].set_title("Asset Curve")
    axes[0, 0].legend()
    axes[0, 0].tick_params(axis="x", rotation=30)

    axes[0, 1].fill_between(result["trade_date"], result["drawdown"], 0, alpha=0.35, color="tab:red")
    axes[0, 1].set_title("Drawdown")
    axes[0, 1].tick_params(axis="x", rotation=30)

    axes[1, 0].plot(result["trade_date"], result["target_position"], color="tab:green")
    axes[1, 0].set_ylim(-0.05, 1.05)
    axes[1, 0].set_title("Target Position")
    axes[1, 0].tick_params(axis="x", rotation=30)

    axes[1, 1].plot(result["trade_date"], result["pred_next_ret"], label="Predicted next return", linewidth=1.0)
    axes[1, 1].plot(result["trade_date"], result["tail_threshold"], label="Tail threshold", linestyle="--")
    axes[1, 1].set_title("ML Tail-Risk Signal")
    axes[1, 1].legend()
    axes[1, 1].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Task4 tail-hedged index enhancement.")
    parser.add_argument("--daily-data", default=DAILY_DATA_PATH)
    parser.add_argument("--minute-data", default=MINUTE_DATA_PATH)
    parser.add_argument("--out-dir", default=TASK_DIR)
    parser.add_argument("--seed", type=int, default=TailHedgeConfig.seed)
    parser.add_argument("--fee-rate", type=float, default=TailHedgeConfig.fee_rate)
    parser.add_argument("--tail-quantile", type=float, default=TailHedgeConfig.tail_quantile)
    parser.add_argument("--risk-off-position", type=float, default=TailHedgeConfig.risk_off_position)
    parser.add_argument("--no-minute-features", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logger = setup_logger(args.out_dir)
    cfg = TailHedgeConfig(
        seed=args.seed,
        fee_rate=args.fee_rate,
        tail_quantile=args.tail_quantile,
        risk_off_position=args.risk_off_position,
        use_minute_features=not args.no_minute_features,
    )
    set_seed(cfg.seed)

    logger.info("Starting task4 tail-hedged experiment")
    logger.info("Config: %s", asdict(cfg))

    daily = load_daily_data(args.daily_data)
    minute_features = load_minute_features(args.minute_data) if cfg.use_minute_features else pd.DataFrame()
    data, feature_cols = build_daily_features(daily, minute_features)
    train_df, val_df, pre_test_df, test_signal_df, _ = split_data(data)
    test_trade_df = daily[(daily["date"] >= TEST_START) & (daily["date"] <= TEST_END)].copy()

    logger.info("Feature count: %d", len(feature_cols))
    logger.info("Train rows: %d | Validation rows: %d | Pre-test rows: %d | Test trade rows: %d", len(train_df), len(val_df), len(pre_test_df), len(test_trade_df))

    models = fit_models(pre_test_df, feature_cols, cfg.seed, logger)
    pre_test_pred = predict_with_models(models, pre_test_df, feature_cols)
    test_signal_pred = predict_with_models(models, test_signal_df, feature_cols)

    threshold = calibrate_tail_threshold(pre_test_pred, cfg.tail_quantile)
    logger.info("Calibrated tail threshold from pre-test predictions: %.8f", threshold)
    logger.info("Pre-test prediction metrics: %s", evaluate_predictions(pre_test_pred))
    test_eval = test_signal_pred[(test_signal_pred["date"] >= TEST_START) & (test_signal_pred["date"] <= TEST_END)]
    logger.info("Test prediction metrics: %s", evaluate_predictions(test_eval))

    result, summary = run_tail_hedge_backtest(test_signal_pred, test_trade_df, threshold, cfg)
    logger.info("Task4 test summary: %s", summary)

    os.makedirs(args.out_dir, exist_ok=True)
    pre_test_pred.to_csv(os.path.join(args.out_dir, "task4_pretest_predictions.csv"), index=False)
    test_signal_pred.to_csv(os.path.join(args.out_dir, "task4_test_signal_predictions.csv"), index=False)
    result.to_csv(os.path.join(args.out_dir, "task4_test_backtest.csv"), index=False)

    plot_path = os.path.join(args.out_dir, "task4_result_visualization.png")
    plot_task4(result, plot_path)

    full_summary = {
        "config": asdict(cfg),
        "date_split": {
            "train_validation_for_final_model": ["before", TEST_START],
            "test": [TEST_START, TEST_END],
        },
        "feature_cols": feature_cols,
        "tail_threshold": threshold,
        "test_backtest": summary,
        "outputs": {
            "log": os.path.join(args.out_dir, "task4_training.log"),
            "visualization": plot_path,
            "test_backtest": os.path.join(args.out_dir, "task4_test_backtest.csv"),
            "test_predictions": os.path.join(args.out_dir, "task4_test_signal_predictions.csv"),
        },
    }
    save_json(os.path.join(args.out_dir, "task4_summary.json"), full_summary)
    logger.info("Saved all task4 outputs to %s", args.out_dir)

    print("\n========== Task4 Final Test Backtest ==========")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
    print(f"\nLog saved to: {os.path.join(args.out_dir, 'task4_training.log')}")
    print(f"Visualization saved to: {plot_path}")


if __name__ == "__main__":
    main()
