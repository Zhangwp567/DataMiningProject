"""Shared helpers for task5-task8 optimized hedge experiments."""

from __future__ import annotations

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


@dataclass
class HedgeRuleConfig:
    task_name: str
    seed: int = 42
    fee_rate: float = 0.0003
    use_minute_features: bool = True
    core_position: float = 1.0
    risk_off_position: float = 0.0
    min_trade_value: float = 100.0
    drawdown_col: str = "dd10"
    drawdown_threshold: float = -0.02
    prob_threshold: float = 0.47
    cooldown_days: int = 0
    confirm_days: int = 1
    tail_quantile: float | None = None
    ret_threshold: float | None = None


def setup_logger(out_dir: str, task_name: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger(task_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(os.path.join(out_dir, f"{task_name}_training.log"), mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def add_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ret1"] = df["close"].pct_change()
    for window in [5, 10, 20]:
        df[f"dd{window}"] = df["close"] / df["close"].rolling(window).max() - 1.0
    return df


def enrich_signals(signal_df: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    risk_daily = add_risk_features(daily)
    cols = ["date", "dd5", "dd10", "dd20", "ret1"]
    return signal_df.merge(risk_daily[cols], on="date", how="left")


def calibrate_return_threshold(pre_test_pred: pd.DataFrame, cfg: HedgeRuleConfig) -> float | None:
    if cfg.ret_threshold is not None:
        return cfg.ret_threshold
    if cfg.tail_quantile is None:
        return None
    return float(pre_test_pred["pred_next_ret"].quantile(cfg.tail_quantile))


def is_risk_signal(row: pd.Series, cfg: HedgeRuleConfig, ret_threshold: float | None) -> bool:
    drawdown_risk = float(row[cfg.drawdown_col]) < cfg.drawdown_threshold and float(row["pred_up_prob"]) < cfg.prob_threshold
    ret_risk = ret_threshold is not None and float(row["pred_next_ret"]) <= ret_threshold
    return bool(drawdown_risk or ret_risk)


def backtest_rule(
    signal_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    cfg: HedgeRuleConfig,
    ret_threshold: float | None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    signals = signal_df.sort_values("date").reset_index(drop=True)
    trades = trade_df.sort_values("date").reset_index(drop=True)

    cash = INITIAL_CASH
    shares = 0.0
    risk_streak = 0
    cooldown_left = 0
    records = []

    for _, trade_row in trades.iterrows():
        available = signals[signals["date"] < trade_row["date"]]
        if available.empty:
            continue
        signal_row = available.iloc[-1]

        risk_signal = is_risk_signal(signal_row, cfg, ret_threshold)
        risk_streak = risk_streak + 1 if risk_signal else 0

        if cooldown_left > 0:
            target_position = cfg.risk_off_position
            cooldown_left -= 1
            risk_reason = "cooldown"
        elif risk_streak >= cfg.confirm_days:
            target_position = cfg.risk_off_position
            cooldown_left = cfg.cooldown_days
            risk_reason = "risk_signal"
        else:
            target_position = cfg.core_position
            risk_reason = "core"

        open_price = float(trade_row["open"])
        close_price = float(trade_row["close"])
        asset_before = cash + shares * open_price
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
                "drawdown_signal": float(signal_row[cfg.drawdown_col]),
                "ret_threshold": ret_threshold,
                "target_position": target_position,
                "risk_reason": risk_reason,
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


def plot_result(result: pd.DataFrame, out_path: str, title: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes[0, 0].plot(result["trade_date"], result["asset"], label=title, linewidth=2.0)
    axes[0, 0].plot(result["trade_date"], result["benchmark_asset"], label="No-fee Buy & Hold", linewidth=1.5)
    axes[0, 0].axhline(INITIAL_CASH, color="gray", linestyle="--", linewidth=1.0)
    axes[0, 0].set_title("Asset Curve")
    axes[0, 0].legend()
    axes[0, 0].tick_params(axis="x", rotation=30)

    axes[0, 1].fill_between(result["trade_date"], result["drawdown"], 0, color="tab:red", alpha=0.35)
    axes[0, 1].set_title("Drawdown")
    axes[0, 1].tick_params(axis="x", rotation=30)

    axes[1, 0].plot(result["trade_date"], result["target_position"], color="tab:green")
    axes[1, 0].set_ylim(-0.05, 1.05)
    axes[1, 0].set_title("Target Position")
    axes[1, 0].tick_params(axis="x", rotation=30)

    axes[1, 1].plot(result["trade_date"], result["pred_up_prob"], label="Pred up prob", linewidth=1.0)
    axes[1, 1].plot(result["trade_date"], result["drawdown_signal"], label="Risk drawdown signal", linewidth=1.0)
    axes[1, 1].set_title("ML + Drawdown Signal")
    axes[1, 1].legend()
    axes[1, 1].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_experiment(cfg: HedgeRuleConfig, out_dir: str, daily_data: str = DAILY_DATA_PATH, minute_data: str = MINUTE_DATA_PATH) -> Dict[str, float]:
    logger = setup_logger(out_dir, cfg.task_name)
    set_seed(cfg.seed)
    logger.info("Starting %s experiment", cfg.task_name)
    logger.info("Config: %s", asdict(cfg))

    daily = load_daily_data(daily_data)
    minute_features = load_minute_features(minute_data) if cfg.use_minute_features else pd.DataFrame()
    data, feature_cols = build_daily_features(daily, minute_features)
    train_df, val_df, pre_test_df, test_signal_df, _ = split_data(data)
    test_trade_df = daily[(daily["date"] >= TEST_START) & (daily["date"] <= TEST_END)].copy()

    logger.info(
        "Feature count: %d | Train rows: %d | Validation rows: %d | Pre-test rows: %d | Test trade rows: %d",
        len(feature_cols),
        len(train_df),
        len(val_df),
        len(pre_test_df),
        len(test_trade_df),
    )

    models = fit_models(pre_test_df, feature_cols, cfg.seed, logger)
    pre_test_pred = enrich_signals(predict_with_models(models, pre_test_df, feature_cols), daily)
    test_signal_pred = enrich_signals(predict_with_models(models, test_signal_df, feature_cols), daily)
    ret_threshold = calibrate_return_threshold(pre_test_pred, cfg)

    logger.info("Return threshold: %s", ret_threshold)
    logger.info("Pre-test prediction metrics: %s", evaluate_predictions(pre_test_pred))
    test_eval = test_signal_pred[(test_signal_pred["date"] >= TEST_START) & (test_signal_pred["date"] <= TEST_END)]
    logger.info("Test prediction metrics: %s", evaluate_predictions(test_eval))

    result, summary = backtest_rule(test_signal_pred, test_trade_df, cfg, ret_threshold)
    logger.info("%s test summary: %s", cfg.task_name, summary)

    os.makedirs(out_dir, exist_ok=True)
    pre_test_pred.to_csv(os.path.join(out_dir, f"{cfg.task_name}_pretest_predictions.csv"), index=False)
    test_signal_pred.to_csv(os.path.join(out_dir, f"{cfg.task_name}_test_signal_predictions.csv"), index=False)
    result.to_csv(os.path.join(out_dir, f"{cfg.task_name}_test_backtest.csv"), index=False)

    plot_path = os.path.join(out_dir, f"{cfg.task_name}_result_visualization.png")
    plot_result(result, plot_path, cfg.task_name)

    full_summary = {
        "config": asdict(cfg),
        "feature_cols": feature_cols,
        "ret_threshold": ret_threshold,
        "test_backtest": summary,
        "outputs": {
            "log": os.path.join(out_dir, f"{cfg.task_name}_training.log"),
            "visualization": plot_path,
            "test_backtest": os.path.join(out_dir, f"{cfg.task_name}_test_backtest.csv"),
            "test_predictions": os.path.join(out_dir, f"{cfg.task_name}_test_signal_predictions.csv"),
        },
    }
    save_json(os.path.join(out_dir, f"{cfg.task_name}_summary.json"), full_summary)
    logger.info("Saved all %s outputs to %s", cfg.task_name, out_dir)
    return summary

