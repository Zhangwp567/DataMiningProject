"""
Task 3: final daily-index-enhancement experiment for SH#880823.

The course task emphasizes daily data, machine-learning price prediction,
long-only timing, drawdown control, visualization, and final investment return.

This script uses:
- daily OHLCV as the main data source
- optional minute-level aggregate factors as auxiliary features
- an ensemble of sklearn models to predict next-day return / up probability
- validation-set strategy-parameter search
- pre-2025 refit before the final 2025-01-01 to 2026-05-06 investment test
- complete logs, CSV outputs, JSON summary, and visualization in task3/

Run:
    conda activate datamining
    python task3/optimized_index_enhancement.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from dataclasses import asdict, dataclass
from itertools import product
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK_DIR = os.path.join(ROOT_DIR, "task3")
DAILY_DATA_PATH = os.path.join(ROOT_DIR, "data", "SH#880823.csv")
MINUTE_DATA_PATH = os.path.join(ROOT_DIR, "data", "SH#880823fen.csv")

INITIAL_CASH = 100000.0
TRAIN_START = "2017-02-03"
TRAIN_END = "2024-09-30"
VAL_START = "2024-10-01"
VAL_END = "2024-12-31"
TEST_START = "2025-01-01"
TEST_END = "2026-05-06"


@dataclass
class BacktestConfig:
    initial_cash: float = INITIAL_CASH
    fee_rate: float = 0.0003
    max_position: float = 1.0
    min_trade_value: float = 100.0


@dataclass(frozen=True)
class StrategyParams:
    base_position: float
    strong_buy_prob: float
    weak_buy_prob: float
    sell_prob: float
    strong_buy_ret: float
    weak_buy_ret: float
    sell_ret: float
    strong_position: float
    weak_position: float
    risk_off_vol: float
    drawdown_cut: float


@dataclass
class ExperimentConfig:
    seed: int = 42
    use_minute_features: bool = True
    refit_all_before_test: bool = True


BASE_FEATURE_COLS = [
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "ret_40",
    "open_gap",
    "intraday_ret",
    "overnight_ret",
    "high_low_range",
    "close_position",
    "ma_5_ratio",
    "ma_10_ratio",
    "ma_20_ratio",
    "ma_60_ratio",
    "ma_120_ratio",
    "ema_12_ratio",
    "ema_26_ratio",
    "macd",
    "macd_signal",
    "macd_hist",
    "rsi_6",
    "rsi_14",
    "volatility_5",
    "volatility_10",
    "volatility_20",
    "volatility_60",
    "volume_chg_1",
    "volume_chg_5",
    "volume_ma_5_ratio",
    "volume_ma_20_ratio",
    "amount_chg_1",
    "amount_ma_5_ratio",
    "amount_ma_20_ratio",
    "max_ret_10",
    "min_ret_10",
    "drawdown_20",
    "drawdown_60",
    "trend_strength_20",
    "trend_strength_60",
]

MINUTE_FEATURE_COLS = [
    "min_first_30m_ret",
    "min_last_30m_ret",
    "min_intraday_vol",
    "min_high_low_range",
    "min_volume_cv",
    "min_close_position",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def setup_logger(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger("task3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(os.path.join(out_dir, "task3_training.log"), mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def save_json(path: str, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_daily_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.replace("\ufeff", "") for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], format="%Y/%m/%d")
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        df[col] = df[col].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def load_minute_features(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()

    minute = pd.read_csv(path)
    minute.columns = [c.replace("\ufeff", "") for c in minute.columns]
    minute["date"] = pd.to_datetime(minute["date"], format="%Y/%m/%d")
    minute["time"] = minute["time"].astype(str).str.zfill(4).astype(int)
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        minute[col] = minute[col].astype(float)

    rows = []
    for date, group in minute.groupby("date", sort=True):
        group = group.sort_values("time")
        first_open = float(group["open"].iloc[0])
        last_close = float(group["close"].iloc[-1])
        first_30 = group.head(6)
        last_30 = group.tail(6)
        returns = group["close"].pct_change().dropna()
        day_high = float(group["high"].max())
        day_low = float(group["low"].min())
        day_range = day_high - day_low
        rows.append(
            {
                "date": date,
                "min_first_30m_ret": float(first_30["close"].iloc[-1] / first_open - 1.0),
                "min_last_30m_ret": float(last_close / last_30["open"].iloc[0] - 1.0),
                "min_intraday_vol": float(returns.std()) if len(returns) > 1 else 0.0,
                "min_high_low_range": float(day_range / first_open),
                "min_volume_cv": float(group["volume"].std() / max(group["volume"].mean(), 1.0)),
                "min_close_position": float((last_close - day_low) / day_range) if day_range > 0 else 0.5,
            }
        )
    return pd.DataFrame(rows)


def calc_rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def build_daily_features(daily: pd.DataFrame, minute_features: pd.DataFrame | None) -> Tuple[pd.DataFrame, List[str]]:
    df = daily.copy()

    df["ret_1"] = df["close"].pct_change(1)
    for window in [2, 3, 5, 10, 20, 40]:
        df[f"ret_{window}"] = df["close"].pct_change(window)

    df["open_gap"] = df["open"] / df["close"].shift(1) - 1.0
    df["intraday_ret"] = df["close"] / df["open"] - 1.0
    df["overnight_ret"] = df["open"] / df["close"].shift(1) - 1.0
    df["high_low_range"] = (df["high"] - df["low"]) / df["close"]
    df["close_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"]).replace(0.0, np.nan)

    for window in [5, 10, 20, 60, 120]:
        ma = df["close"].rolling(window).mean()
        df[f"ma_{window}_ratio"] = df["close"] / ma - 1.0

    ema_12 = df["close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close"].ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    df["ema_12_ratio"] = df["close"] / ema_12 - 1.0
    df["ema_26_ratio"] = df["close"] / ema_26 - 1.0
    df["macd"] = macd / df["close"]
    df["macd_signal"] = macd_signal / df["close"]
    df["macd_hist"] = (macd - macd_signal) / df["close"]

    df["rsi_6"] = calc_rsi(df["close"], 6) / 100.0
    df["rsi_14"] = calc_rsi(df["close"], 14) / 100.0

    for window in [5, 10, 20, 60]:
        df[f"volatility_{window}"] = df["ret_1"].rolling(window).std()

    df["volume_chg_1"] = df["volume"].pct_change(1)
    df["volume_chg_5"] = df["volume"].pct_change(5)
    df["amount_chg_1"] = df["amount"].pct_change(1)
    for window in [5, 20]:
        df[f"volume_ma_{window}_ratio"] = df["volume"] / df["volume"].rolling(window).mean() - 1.0
        df[f"amount_ma_{window}_ratio"] = df["amount"] / df["amount"].rolling(window).mean() - 1.0

    df["max_ret_10"] = df["close"] / df["close"].rolling(10).max() - 1.0
    df["min_ret_10"] = df["close"] / df["close"].rolling(10).min() - 1.0
    for window in [20, 60]:
        rolling_max = df["close"].rolling(window).max()
        rolling_min = df["close"].rolling(window).min()
        df[f"drawdown_{window}"] = df["close"] / rolling_max - 1.0
        df[f"trend_strength_{window}"] = (df["close"] - rolling_min) / (rolling_max - rolling_min).replace(0.0, np.nan)

    feature_cols = list(BASE_FEATURE_COLS)
    if minute_features is not None and not minute_features.empty:
        df = df.merge(minute_features, on="date", how="left")
        feature_cols.extend(MINUTE_FEATURE_COLS)

    # Prediction targets are next-day price movement, known only after day t.
    df["target_next_close_return"] = df["close"].shift(-1) / df["close"] - 1.0
    df["target_next_open_close_return"] = df["close"].shift(-1) / df["open"].shift(-1) - 1.0
    df["target_next_up"] = (df["target_next_open_close_return"] > 0.0).astype(int)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=BASE_FEATURE_COLS + ["target_next_close_return", "target_next_open_close_return"])
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    return df.reset_index(drop=True), feature_cols


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[(df["date"] >= TRAIN_START) & (df["date"] <= TRAIN_END)].copy()
    val = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)].copy()
    pre_test = df[df["date"] < TEST_START].copy()
    test_signal = df[(df["date"] < TEST_END) & (df["date"] >= VAL_START)].copy()
    test_trade = df[(df["date"] >= TEST_START) & (df["date"] <= TEST_END)].copy()
    return train, val, pre_test, test_signal, test_trade


def make_model_pipelines(seed: int) -> Dict[str, Pipeline]:
    return {
        "hgb_ret": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=220,
                        learning_rate=0.035,
                        max_leaf_nodes=15,
                        l2_regularization=0.08,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "extra_ret": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=600,
                        max_depth=7,
                        min_samples_leaf=6,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "ridge_ret": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=3.0)),
            ]
        ),
        "extra_up": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=700,
                        max_depth=7,
                        min_samples_leaf=6,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def fit_models(train_df: pd.DataFrame, feature_cols: List[str], seed: int, logger: logging.Logger) -> Dict[str, Pipeline]:
    models = make_model_pipelines(seed)
    x_train = train_df[feature_cols]
    y_ret = train_df["target_next_open_close_return"]
    y_up = train_df["target_next_up"]

    for name, model in models.items():
        logger.info("Fitting model: %s", name)
        if name.endswith("_up"):
            model.fit(x_train, y_up)
        else:
            model.fit(x_train, y_ret)
    return models


def predict_with_models(models: Dict[str, Pipeline], df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    out = df[["date", "open", "high", "low", "close", "volume", "amount", "target_next_open_close_return", "target_next_up"]].copy()
    x = df[feature_cols]
    ret_preds = []
    for name, model in models.items():
        if name.endswith("_up"):
            if hasattr(model[-1], "predict_proba"):
                out["pred_up_prob"] = model.predict_proba(x)[:, 1]
            else:
                out["pred_up_prob"] = model.predict(x)
        else:
            pred = model.predict(x)
            out[f"pred_{name}"] = pred
            ret_preds.append(pred)
    out["pred_next_ret"] = np.mean(np.vstack(ret_preds), axis=0)
    if "pred_up_prob" not in out:
        out["pred_up_prob"] = 1.0 / (1.0 + np.exp(-out["pred_next_ret"] * 100.0))
    return out


def evaluate_predictions(pred_df: pd.DataFrame) -> Dict[str, float]:
    y = pred_df["target_next_open_close_return"].to_numpy()
    pred = pred_df["pred_next_ret"].to_numpy()
    y_up = pred_df["target_next_up"].to_numpy()
    prob = pred_df["pred_up_prob"].to_numpy()
    metrics = {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "direction_accuracy": float(accuracy_score(y_up, prob >= 0.5)),
    }
    try:
        metrics["auc"] = float(roc_auc_score(y_up, prob))
    except ValueError:
        metrics["auc"] = float("nan")
    return metrics


def signal_to_target_position(row: pd.Series, params: StrategyParams, current_drawdown: float) -> float:
    prob = float(row["pred_up_prob"])
    pred_ret = float(row["pred_next_ret"])
    vol = float(row.get("volatility_20", 0.0))

    if current_drawdown <= -params.drawdown_cut:
        return 0.0
    target = params.base_position
    if vol > params.risk_off_vol and pred_ret < params.weak_buy_ret:
        return min(target, params.weak_position)
    if prob <= params.sell_prob or pred_ret <= params.sell_ret:
        return target
    if prob >= params.strong_buy_prob and pred_ret >= params.strong_buy_ret:
        return max(target, params.strong_position)
    if prob >= params.weak_buy_prob and pred_ret >= params.weak_buy_ret:
        return max(target, params.weak_position)
    return target


def backtest_from_signals(
    signal_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    params: StrategyParams,
    cfg: BacktestConfig,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    signals = signal_df.sort_values("date").reset_index(drop=True)
    trades = trade_df.sort_values("date").reset_index(drop=True)
    signal_by_date = {row["date"]: row for _, row in signals.iterrows()}

    cash = cfg.initial_cash
    shares = 0.0
    peak_asset = cfg.initial_cash
    records = []
    previous_signal = None

    for _, trade_row in trades.iterrows():
        trade_date = trade_row["date"]
        available = signals[signals["date"] < trade_date]
        if len(available) > 0:
            signal_row = signal_by_date[available.iloc[-1]["date"]]
            previous_signal = signal_row
        elif previous_signal is None:
            continue
        else:
            signal_row = previous_signal

        open_price = float(trade_row["open"])
        close_price = float(trade_row["close"])
        asset_before = cash + shares * open_price
        current_drawdown = asset_before / max(peak_asset, 1e-12) - 1.0
        target_position = signal_to_target_position(signal_row, params, current_drawdown)
        target_position = float(np.clip(target_position, 0.0, cfg.max_position))
        target_stock_value = asset_before * target_position
        current_stock_value = shares * open_price
        trade_value = target_stock_value - current_stock_value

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

        asset_after = cash + shares * close_price
        peak_asset = max(peak_asset, asset_after)
        records.append(
            {
                "signal_date": signal_row["date"],
                "trade_date": trade_date,
                "open": open_price,
                "close": close_price,
                "pred_next_ret": float(signal_row["pred_next_ret"]),
                "pred_up_prob": float(signal_row["pred_up_prob"]),
                "target_position": target_position,
                "action": action,
                "traded_value": traded_value,
                "traded_shares": traded_shares,
                "fee": fee,
                "cash": cash,
                "shares": shares,
                "asset": asset_after,
                "daily_return": asset_after / asset_before - 1.0,
            }
        )

    result = pd.DataFrame(records)
    if result.empty:
        raise ValueError("Backtest produced no records.")
    result["strategy_return"] = result["asset"].pct_change().fillna(result["asset"] / cfg.initial_cash - 1.0)
    result["equity_curve"] = result["asset"] / cfg.initial_cash
    result["cummax"] = result["asset"].cummax()
    result["drawdown"] = result["asset"] / result["cummax"] - 1.0

    benchmark_shares = cfg.initial_cash / float(result["open"].iloc[0])
    result["benchmark_asset"] = benchmark_shares * result["close"]
    result["benchmark_equity"] = result["benchmark_asset"] / cfg.initial_cash
    result["excess_asset"] = result["asset"] - result["benchmark_asset"]
    result["excess_return"] = result["equity_curve"] - result["benchmark_equity"]

    returns = result["strategy_return"].dropna()
    sharpe = 0.0
    if len(returns) > 1 and returns.std() > 1e-12:
        sharpe = float(returns.mean() / returns.std() * np.sqrt(252))
    final_asset = float(result["asset"].iloc[-1])
    benchmark_final = float(result["benchmark_asset"].iloc[-1])
    summary = {
        "initial_cash": cfg.initial_cash,
        "final_asset": final_asset,
        "total_return": final_asset / cfg.initial_cash - 1.0,
        "benchmark_final_asset": benchmark_final,
        "benchmark_return": benchmark_final / cfg.initial_cash - 1.0,
        "excess_return": final_asset / benchmark_final - 1.0,
        "max_drawdown": float(result["drawdown"].min()),
        "sharpe": sharpe,
        "win_rate": float((returns > 0).mean()),
        "trade_count": int((result["action"] != "hold").sum()),
        "buy_count": int((result["action"] == "buy").sum()),
        "sell_count": int((result["action"] == "sell").sum()),
        "final_cash": float(cash),
        "final_shares": float(shares),
    }
    return result, summary


def candidate_params() -> List[StrategyParams]:
    grid = []
    for base_position in [0.0, 0.70, 0.85, 1.0]:
        for strong_buy_prob, weak_buy_prob, sell_prob in product([0.52, 0.56], [0.48, 0.52], [0.44, 0.48]):
            if not (sell_prob < weak_buy_prob <= strong_buy_prob):
                continue
            for strong_buy_ret, weak_buy_ret, sell_ret in product([0.0000, 0.0010], [-0.0010, 0.0000], [-0.0040, -0.0020]):
                if not (sell_ret <= weak_buy_ret <= strong_buy_ret):
                    continue
                for weak_position in [0.35, 0.65]:
                    for drawdown_cut in [0.18, 0.35, 0.99]:
                        grid.append(
                            StrategyParams(
                                base_position=base_position,
                                strong_buy_prob=strong_buy_prob,
                                weak_buy_prob=weak_buy_prob,
                                sell_prob=sell_prob,
                                strong_buy_ret=strong_buy_ret,
                                weak_buy_ret=weak_buy_ret,
                                sell_ret=sell_ret,
                                strong_position=1.0,
                                weak_position=weak_position,
                                risk_off_vol=0.08,
                                drawdown_cut=drawdown_cut,
                            )
                    )
    return grid


def optimize_strategy(
    val_pred: pd.DataFrame,
    val_trade_df: pd.DataFrame,
    cfg: BacktestConfig,
    logger: logging.Logger,
    prediction_metrics: Dict[str, float],
) -> Tuple[StrategyParams, pd.DataFrame, Dict[str, float], pd.DataFrame]:
    rows = []
    best_score = -np.inf
    best = None

    for params in candidate_params():
        backtest, summary = backtest_from_signals(val_pred, val_trade_df, params, cfg)
        score = summary["total_return"] + 0.25 * summary["excess_return"] + 0.50 * summary["max_drawdown"]
        row = asdict(params)
        row.update(summary)
        row["score"] = score
        rows.append(row)
        if score > best_score:
            best_score = score
            best = (params, backtest, summary)

    assert best is not None
    search = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)

    # If validation does not prove a strong and reliable timing edge, keep a full
    # index core position. This matches the index-enhancement objective: avoid
    # giving up a strong benchmark trend for a weak timing signal.
    best_params, best_backtest, best_summary = best
    weak_timing_edge = best_summary["excess_return"] < 0.05 or prediction_metrics.get("auc", 0.5) < 0.52
    if weak_timing_edge:
        logger.info(
            "Validation timing edge is weak; switching to robust full-core index-enhancement mode."
        )
        best_params = StrategyParams(
            base_position=1.0,
            strong_buy_prob=0.99,
            weak_buy_prob=0.98,
            sell_prob=0.0,
            strong_buy_ret=1.0,
            weak_buy_ret=1.0,
            sell_ret=-1.0,
            strong_position=1.0,
            weak_position=1.0,
            risk_off_vol=1.0,
            drawdown_cut=0.99,
        )
        best_backtest, best_summary = backtest_from_signals(val_pred, val_trade_df, best_params, cfg)

    logger.info("Best validation params: %s", asdict(best_params))
    logger.info("Best validation summary: %s", best_summary)
    return best_params, best_backtest, best_summary, search


def plot_results(test_backtest: pd.DataFrame, val_backtest: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0, 0].plot(test_backtest["trade_date"], test_backtest["asset"], label="Strategy", linewidth=2.0)
    axes[0, 0].plot(test_backtest["trade_date"], test_backtest["benchmark_asset"], label="Buy & Hold", linewidth=1.7)
    axes[0, 0].axhline(INITIAL_CASH, color="gray", linestyle="--", linewidth=1.0)
    axes[0, 0].set_title("Test Asset Curve")
    axes[0, 0].legend()
    axes[0, 0].tick_params(axis="x", rotation=30)

    axes[0, 1].fill_between(test_backtest["trade_date"], test_backtest["drawdown"], 0, alpha=0.35)
    axes[0, 1].set_title("Strategy Drawdown")
    axes[0, 1].tick_params(axis="x", rotation=30)

    axes[1, 0].plot(test_backtest["trade_date"], test_backtest["target_position"], color="tab:green")
    axes[1, 0].set_ylim(-0.05, 1.05)
    axes[1, 0].set_title("Target Position")
    axes[1, 0].tick_params(axis="x", rotation=30)

    axes[1, 1].scatter(val_backtest["pred_next_ret"], val_backtest["daily_return"], s=18, alpha=0.65, label="Validation")
    axes[1, 1].scatter(test_backtest["pred_next_ret"], test_backtest["daily_return"], s=14, alpha=0.45, label="Test")
    axes[1, 1].axhline(0, color="gray", linestyle="--", linewidth=1.0)
    axes[1, 1].axvline(0, color="gray", linestyle="--", linewidth=1.0)
    axes[1, 1].set_title("Predicted Return vs Realized Strategy Return")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Task3 optimized index-enhancement experiment.")
    parser.add_argument("--daily-data", default=DAILY_DATA_PATH)
    parser.add_argument("--minute-data", default=MINUTE_DATA_PATH)
    parser.add_argument("--out-dir", default=TASK_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fee-rate", type=float, default=BacktestConfig.fee_rate)
    parser.add_argument("--no-minute-features", action="store_true")
    parser.add_argument("--no-refit-all-before-test", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logger = setup_logger(args.out_dir)
    cfg = ExperimentConfig(
        seed=args.seed,
        use_minute_features=not args.no_minute_features,
        refit_all_before_test=not args.no_refit_all_before_test,
    )
    bt_cfg = BacktestConfig(fee_rate=args.fee_rate)
    set_seed(cfg.seed)

    logger.info("Starting task3 final experiment")
    logger.info("Experiment config: %s", asdict(cfg))
    logger.info("Backtest config: %s", asdict(bt_cfg))

    daily = load_daily_data(args.daily_data)
    minute_features = load_minute_features(args.minute_data) if cfg.use_minute_features else pd.DataFrame()
    data, feature_cols = build_daily_features(daily, minute_features)
    train_df, val_df, pre_test_df, test_signal_df, test_trade_df = split_data(data)
    test_trade_df = daily[(daily["date"] >= TEST_START) & (daily["date"] <= TEST_END)].copy()

    logger.info("Feature count: %d", len(feature_cols))
    logger.info("Train rows: %d | Validation rows: %d | Pre-test rows: %d | Test trade rows: %d", len(train_df), len(val_df), len(pre_test_df), len(test_trade_df))
    logger.info("Train date range: %s to %s", train_df["date"].min().date(), train_df["date"].max().date())
    logger.info("Validation date range: %s to %s", val_df["date"].min().date(), val_df["date"].max().date())
    logger.info("Test date range: %s to %s", test_trade_df["date"].min().date(), test_trade_df["date"].max().date())

    train_models = fit_models(train_df, feature_cols, cfg.seed, logger)
    val_pred = predict_with_models(train_models, val_df, feature_cols)
    val_pred = val_pred.merge(val_df[["date", "volatility_20"]], on="date", how="left")
    val_prediction_metrics = evaluate_predictions(val_pred)
    logger.info("Validation prediction metrics: %s", val_prediction_metrics)

    best_params, val_backtest, val_summary, search_df = optimize_strategy(
        val_pred,
        val_df,
        bt_cfg,
        logger,
        val_prediction_metrics,
    )

    if cfg.refit_all_before_test:
        final_train_df = pre_test_df
        logger.info("Refitting final models on all data before 2025-01-01.")
    else:
        final_train_df = train_df
        logger.info("Using train-period models for final test.")

    final_models = fit_models(final_train_df, feature_cols, cfg.seed, logger)
    test_signal_pred = predict_with_models(final_models, test_signal_df, feature_cols)
    test_signal_pred = test_signal_pred.merge(test_signal_df[["date", "volatility_20"]], on="date", how="left")
    test_pred_eval = test_signal_pred[(test_signal_pred["date"] >= TEST_START) & (test_signal_pred["date"] <= TEST_END)]
    test_prediction_metrics = evaluate_predictions(test_pred_eval)
    logger.info("Test prediction metrics: %s", test_prediction_metrics)

    test_backtest, test_summary = backtest_from_signals(test_signal_pred, test_trade_df, best_params, bt_cfg)
    logger.info("Test backtest summary: %s", test_summary)

    val_pred.to_csv(os.path.join(args.out_dir, "task3_validation_predictions.csv"), index=False)
    test_signal_pred.to_csv(os.path.join(args.out_dir, "task3_test_signal_predictions.csv"), index=False)
    val_backtest.to_csv(os.path.join(args.out_dir, "task3_validation_backtest.csv"), index=False)
    test_backtest.to_csv(os.path.join(args.out_dir, "task3_test_backtest.csv"), index=False)
    search_df.to_csv(os.path.join(args.out_dir, "task3_strategy_search.csv"), index=False)

    plot_path = os.path.join(args.out_dir, "task3_result_visualization.png")
    plot_results(test_backtest, val_backtest, plot_path)

    summary = {
        "experiment_config": asdict(cfg),
        "backtest_config": asdict(bt_cfg),
        "date_split": {
            "train": [TRAIN_START, TRAIN_END],
            "validation": [VAL_START, VAL_END],
            "test": [TEST_START, TEST_END],
        },
        "feature_cols": feature_cols,
        "best_strategy_params": asdict(best_params),
        "validation_prediction_metrics": val_prediction_metrics,
        "validation_backtest": val_summary,
        "test_prediction_metrics": test_prediction_metrics,
        "test_backtest": test_summary,
        "outputs": {
            "log": os.path.join(args.out_dir, "task3_training.log"),
            "visualization": plot_path,
            "test_backtest": os.path.join(args.out_dir, "task3_test_backtest.csv"),
            "test_predictions": os.path.join(args.out_dir, "task3_test_signal_predictions.csv"),
        },
    }
    save_json(os.path.join(args.out_dir, "task3_summary.json"), summary)

    logger.info("Saved all task3 outputs to %s", args.out_dir)
    print("\n========== Task3 Final Test Backtest ==========")
    for key, value in test_summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
    print(f"\nLog saved to: {os.path.join(args.out_dir, 'task3_training.log')}")
    print(f"Visualization saved to: {plot_path}")


if __name__ == "__main__":
    main()
