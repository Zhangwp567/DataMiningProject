"""
Task 2: LSTM policy-gradient style timing strategy for SH#880823 minute data.

The model only uses information available at the decision moment:
- current bar open price
- all historical bars before the current bar

It outputs:
- up_probability: auxiliary probability that the current bar closes above open
- alpha in [-1, 1]: trading intensity
    alpha > 0: use alpha fraction of cash to buy
    alpha < 0: sell abs(alpha) fraction of current position

The training objective combines:
- supervised BCE loss for the up/down auxiliary task
- differentiable portfolio objective that maximizes validation-like terminal value
- mild drawdown and turnover penalties

Run:
    python task2/rl_lstm_strategy.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data", "SH#880823fen.csv")
OUT_DIR = os.path.join(ROOT_DIR, "task2")

INITIAL_CASH = 100000.0

TRAIN_START = "2023-09-11"
TRAIN_END = "2024-09-30"
VAL_START = "2024-10-01"
VAL_END = "2024-12-31"
TEST_START = "2025-01-01"
TEST_END = "2026-05-06"

FEATURE_COLS = [
    "open_return",
    "open_gap",
    "minute_sin",
    "minute_cos",
    "day_sin",
    "day_cos",
    "prev_return",
    "prev_range",
    "prev_body",
    "prev_upper_shadow",
    "prev_lower_shadow",
    "prev_volume_change",
    "prev_amount_change",
    "ret_3_mean",
    "ret_6_mean",
    "ret_12_mean",
    "ret_24_mean",
    "range_6_mean",
    "range_12_mean",
    "volume_6_z",
    "amount_6_z",
]


@dataclass
class BacktestConfig:
    initial_cash: float = INITIAL_CASH
    fee_rate: float = 0.0003
    slippage_rate: float = 0.0001
    buy_limit_offset: float = 0.0005
    sell_limit_offset: float = 0.0005
    min_trade_alpha: float = 0.03
    annual_periods: int = 48 * 242


@dataclass
class TrainConfig:
    seq_len: int = 32
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    epochs: int = 80
    lr: float = 0.001
    weight_decay: float = 1e-5
    bce_weight: float = 0.15
    drawdown_weight: float = 0.20
    turnover_weight: float = 0.02
    patience: int = 14
    seed: int = 42


class Standardizer:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> "Standardizer":
        self.mean_ = values.mean(axis=0)
        self.std_ = values.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer must be fitted before transform.")
        return (values - self.mean_) / self.std_

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        return self.fit(values).transform(values)

    def to_dict(self) -> Dict[str, List[float]]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer has not been fitted.")
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist()}


class LSTMPolicy(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.logit_head = nn.Linear(64, 1)
        self.alpha_head = nn.Sequential(nn.Linear(64, 1), nn.Tanh())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.lstm(x)
        h = self.head(out[:, -1, :])
        up_logit = self.logit_head(h).squeeze(-1)
        alpha = self.alpha_head(h).squeeze(-1)
        return up_logit, alpha


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.replace("\ufeff", "") for c in df.columns]
    time_str = df["time"].astype(str).str.zfill(4)
    dt = df["date"].astype(str) + " " + time_str.str[:2] + ":" + time_str.str[2:]
    df["datetime"] = pd.to_datetime(dt, format="%Y/%m/%d %H:%M")
    df["date_only"] = df["datetime"].dt.normalize()
    return df.sort_values("datetime").reset_index(drop=True)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = parse_datetime(df)
    numeric_cols = ["open", "high", "low", "close", "volume", "amount"]
    df[numeric_cols] = df[numeric_cols].astype(float)
    return df


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.shift(1).rolling(window).mean()
    std = series.shift(1).rolling(window).std().replace(0.0, np.nan)
    return (series.shift(1) - mean) / std


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    prev_open = df["open"].shift(1)
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    prev_close = df["close"].shift(1)
    prev_volume = df["volume"].shift(1)
    prev_amount = df["amount"].shift(1)

    prev_return = (prev_close - prev_open) / prev_open
    prev_range = (prev_high - prev_low) / prev_open
    prev_body = (prev_close - prev_open) / prev_open

    prev_upper = (prev_high - np.maximum(prev_open, prev_close)) / prev_open
    prev_lower = (np.minimum(prev_open, prev_close) - prev_low) / prev_open

    df["open_return"] = df["open"].pct_change()
    df["open_gap"] = (df["open"] - prev_close) / prev_close

    minutes = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    df["minute_sin"] = np.sin(2.0 * np.pi * minutes / (24.0 * 60.0))
    df["minute_cos"] = np.cos(2.0 * np.pi * minutes / (24.0 * 60.0))
    day_of_year = df["datetime"].dt.dayofyear
    df["day_sin"] = np.sin(2.0 * np.pi * day_of_year / 366.0)
    df["day_cos"] = np.cos(2.0 * np.pi * day_of_year / 366.0)

    df["prev_return"] = prev_return
    df["prev_range"] = prev_range
    df["prev_body"] = prev_body
    df["prev_upper_shadow"] = prev_upper
    df["prev_lower_shadow"] = prev_lower
    df["prev_volume_change"] = (prev_volume - df["volume"].shift(2)) / df["volume"].shift(2)
    df["prev_amount_change"] = (prev_amount - df["amount"].shift(2)) / df["amount"].shift(2)

    for window in (3, 6, 12, 24):
        df[f"ret_{window}_mean"] = prev_return.rolling(window).mean()
    for window in (6, 12):
        df[f"range_{window}_mean"] = prev_range.rolling(window).mean()

    df["volume_6_z"] = rolling_zscore(df["volume"], 6)
    df["amount_6_z"] = rolling_zscore(df["amount"], 6)

    # Label is not used as an input. At the open, it is still unknown.
    df["bar_return"] = (df["close"] - df["open"]) / df["open"]
    df["up_label"] = (df["bar_return"] > 0).astype(float)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURE_COLS + ["bar_return", "up_label"]).reset_index(drop=True)
    return df


def split_by_date(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_start = pd.Timestamp(TRAIN_START)
    train_end = pd.Timestamp(TRAIN_END)
    val_start = pd.Timestamp(VAL_START)
    val_end = pd.Timestamp(VAL_END)
    test_start = pd.Timestamp(TEST_START)
    test_end = pd.Timestamp(TEST_END)

    train = df[(df["date_only"] >= train_start) & (df["date_only"] <= train_end)].copy()
    val = df[(df["date_only"] >= val_start) & (df["date_only"] <= val_end)].copy()
    test = df[(df["date_only"] >= test_start) & (df["date_only"] <= test_end)].copy()
    return train, val, test


def apply_scaling(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Standardizer]:
    scaler = Standardizer()
    train = train.copy()
    val = val.copy()
    test = test.copy()

    train_values = train[FEATURE_COLS].to_numpy(dtype=np.float32)
    scaler.fit(train_values)
    train[FEATURE_COLS] = scaler.transform(train_values)
    val[FEATURE_COLS] = scaler.transform(val[FEATURE_COLS].to_numpy(dtype=np.float32))
    test[FEATURE_COLS] = scaler.transform(test[FEATURE_COLS].to_numpy(dtype=np.float32))
    return train, val, test, scaler


def build_sequences(df: pd.DataFrame, seq_len: int) -> Dict[str, np.ndarray]:
    features = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    labels = df["up_label"].to_numpy(dtype=np.float32)
    open_prices = df["open"].to_numpy(dtype=np.float32)
    high_prices = df["high"].to_numpy(dtype=np.float32)
    low_prices = df["low"].to_numpy(dtype=np.float32)
    close_prices = df["close"].to_numpy(dtype=np.float32)

    x, y, opens, highs, lows, closes, row_idx = [], [], [], [], [], [], []
    for i in range(seq_len - 1, len(df)):
        x.append(features[i - seq_len + 1 : i + 1])
        y.append(labels[i])
        opens.append(open_prices[i])
        highs.append(high_prices[i])
        lows.append(low_prices[i])
        closes.append(close_prices[i])
        row_idx.append(i)

    return {
        "x": np.asarray(x, dtype=np.float32),
        "y": np.asarray(y, dtype=np.float32),
        "open": np.asarray(opens, dtype=np.float32),
        "high": np.asarray(highs, dtype=np.float32),
        "low": np.asarray(lows, dtype=np.float32),
        "close": np.asarray(closes, dtype=np.float32),
        "row_idx": np.asarray(row_idx, dtype=np.int64),
    }


def to_tensor_dict(data: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        key: torch.as_tensor(value, device=device)
        for key, value in data.items()
        if key != "row_idx"
    }


def differentiable_portfolio_loss(
    alpha: torch.Tensor,
    prices: Dict[str, torch.Tensor],
    cfg: BacktestConfig,
    train_cfg: TrainConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    cash = torch.tensor(cfg.initial_cash, device=alpha.device)
    shares = torch.tensor(0.0, device=alpha.device)
    peak_value = torch.tensor(cfg.initial_cash, device=alpha.device)

    max_drawdown_penalty = torch.tensor(0.0, device=alpha.device)
    turnover = torch.tensor(0.0, device=alpha.device)

    for i in range(alpha.shape[0]):
        a = alpha[i]
        open_price = prices["open"][i]
        high = prices["high"][i]
        low = prices["low"][i]
        close = prices["close"][i]

        buy_price = open_price * (1.0 - cfg.buy_limit_offset)
        sell_price = open_price * (1.0 + cfg.sell_limit_offset)
        buy_fill = ((low <= buy_price) & (buy_price <= high)).float()
        sell_fill = ((low <= sell_price) & (sell_price <= high)).float()

        buy_frac = torch.relu(a) * buy_fill
        sell_frac = torch.relu(-a) * sell_fill

        cash_to_use = cash * buy_frac
        buy_fee = cash_to_use * cfg.fee_rate
        buy_exec = buy_price * (1.0 + cfg.slippage_rate)
        bought_shares = (cash_to_use - buy_fee).clamp_min(0.0) / buy_exec
        shares = shares + bought_shares
        cash = cash - cash_to_use

        shares_to_sell = shares * sell_frac
        sell_exec = sell_price * (1.0 - cfg.slippage_rate)
        gross_cash = shares_to_sell * sell_exec
        sell_fee = gross_cash * cfg.fee_rate
        shares = shares - shares_to_sell
        cash = cash + gross_cash - sell_fee

        value = cash + shares * close
        peak_value = torch.maximum(peak_value, value.detach())
        drawdown = (peak_value - value) / peak_value.clamp_min(1e-6)
        max_drawdown_penalty = torch.maximum(max_drawdown_penalty, drawdown)
        turnover = turnover + buy_frac + sell_frac

    final_value = cash + shares * prices["close"][-1]
    objective = -torch.log(final_value / cfg.initial_cash).clamp(min=-5.0, max=5.0)
    objective = objective + train_cfg.drawdown_weight * max_drawdown_penalty
    objective = objective + train_cfg.turnover_weight * turnover / alpha.shape[0]

    stats = {
        "final_value": float(final_value.detach().cpu()),
        "return": float((final_value / cfg.initial_cash - 1.0).detach().cpu()),
        "max_drawdown_penalty": float(max_drawdown_penalty.detach().cpu()),
        "avg_abs_alpha": float(alpha.detach().abs().mean().cpu()),
    }
    return objective, stats


def evaluate_policy_objective(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    bt_cfg: BacktestConfig,
    train_cfg: TrainConfig,
) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits, alpha = model(data["x"])
        bce = nn.functional.binary_cross_entropy_with_logits(logits, data["y"])
        policy_loss, stats = differentiable_portfolio_loss(alpha, data, bt_cfg, train_cfg)
        stats["bce"] = float(bce.detach().cpu())
        stats["objective"] = float((policy_loss + train_cfg.bce_weight * bce).detach().cpu())
    return stats


def train_model(
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    input_size: int,
    train_cfg: TrainConfig,
    bt_cfg: BacktestConfig,
    device: torch.device,
) -> LSTMPolicy:
    train_t = to_tensor_dict(train_data, device)
    val_t = to_tensor_dict(val_data, device)

    model = LSTMPolicy(
        input_size=input_size,
        hidden_size=train_cfg.hidden_size,
        num_layers=train_cfg.num_layers,
        dropout=train_cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    best_state = None
    best_val_objective = math.inf
    stale_epochs = 0

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, alpha = model(train_t["x"])
        bce = nn.functional.binary_cross_entropy_with_logits(logits, train_t["y"])
        policy_loss, train_stats = differentiable_portfolio_loss(alpha, train_t, bt_cfg, train_cfg)
        loss = policy_loss + train_cfg.bce_weight * bce
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        val_stats = evaluate_policy_objective(model, val_t, bt_cfg, train_cfg)
        val_objective = val_stats["objective"]

        if val_objective < best_val_objective:
            best_val_objective = val_objective
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        print(
            f"Epoch {epoch:03d} | "
            f"loss={float(loss.detach().cpu()):.6f} | "
            f"train_final={train_stats['final_value']:.2f} | "
            f"val_final={val_stats['final_value']:.2f} | "
            f"val_obj={val_objective:.6f} | "
            f"val_bce={val_stats['bce']:.6f} | "
            f"avg_abs_alpha={val_stats['avg_abs_alpha']:.4f}"
        )

        if stale_epochs >= train_cfg.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_dataframe(
    model: nn.Module,
    data: Dict[str, np.ndarray],
    source_df: pd.DataFrame,
    device: torch.device,
) -> pd.DataFrame:
    model.eval()
    x = torch.as_tensor(data["x"], device=device)
    with torch.no_grad():
        logits, alpha = model(x)
        prob = torch.sigmoid(logits).detach().cpu().numpy()
        alpha_np = alpha.detach().cpu().numpy()

    aligned = source_df.iloc[data["row_idx"]].copy().reset_index(drop=True)
    aligned["up_probability"] = prob
    aligned["alpha"] = alpha_np
    aligned["pred_action"] = np.where(
        aligned["alpha"] > 0,
        "buy",
        np.where(aligned["alpha"] < 0, "sell", "hold"),
    )
    return aligned


def run_backtest(
    prediction_df: pd.DataFrame,
    cfg: BacktestConfig,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    cash = cfg.initial_cash
    shares = 0.0
    records = []

    trade_count = 0
    buy_count = 0
    sell_count = 0
    failed_buy_count = 0
    failed_sell_count = 0
    no_op_count = 0

    for _, row in prediction_df.iterrows():
        open_price = float(row["open"])
        high_price = float(row["high"])
        low_price = float(row["low"])
        close_price = float(row["close"])
        alpha = float(np.clip(row["alpha"], -1.0, 1.0))

        action = "hold"
        success = False
        target_price = np.nan
        executed_price = np.nan
        traded_cash = 0.0
        traded_shares = 0.0
        fee = 0.0

        if alpha > cfg.min_trade_alpha:
            action = "buy"
            target_price = open_price * (1.0 - cfg.buy_limit_offset)
            if low_price <= target_price <= high_price:
                executed_price = target_price * (1.0 + cfg.slippage_rate)
                cash_to_use = min(cash * alpha, cash)
                if cash_to_use > 0:
                    fee = cash_to_use * cfg.fee_rate
                    traded_shares = (cash_to_use - fee) / executed_price
                    traded_cash = cash_to_use
                    shares += traded_shares
                    cash -= cash_to_use
                    trade_count += 1
                    buy_count += 1
                    success = True
                else:
                    action = "hold"
                    no_op_count += 1
            else:
                action = "buy_failed"
                failed_buy_count += 1
        elif alpha < -cfg.min_trade_alpha:
            action = "sell"
            target_price = open_price * (1.0 + cfg.sell_limit_offset)
            if low_price <= target_price <= high_price:
                executed_price = target_price * (1.0 - cfg.slippage_rate)
                shares_to_sell = min(shares * abs(alpha), shares)
                if shares_to_sell > 0:
                    gross_cash = shares_to_sell * executed_price
                    fee = gross_cash * cfg.fee_rate
                    cash += gross_cash - fee
                    shares -= shares_to_sell
                    traded_cash = gross_cash
                    traded_shares = shares_to_sell
                    trade_count += 1
                    sell_count += 1
                    success = True
                else:
                    action = "hold"
                    no_op_count += 1
            else:
                action = "sell_failed"
                failed_sell_count += 1
        else:
            no_op_count += 1

        position_value = shares * close_price
        total_value = cash + position_value
        records.append(
            {
                "datetime": row["datetime"],
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close_price,
                "up_probability": float(row["up_probability"]),
                "alpha": alpha,
                "action": action,
                "success": success,
                "target_price": target_price,
                "executed_price": executed_price,
                "traded_cash": traded_cash,
                "traded_shares": traded_shares,
                "fee": fee,
                "cash": cash,
                "shares": shares,
                "position_value": position_value,
                "total_value": total_value,
                "return": total_value / cfg.initial_cash - 1.0,
            }
        )

    backtest = pd.DataFrame(records)
    backtest["period_return"] = backtest["total_value"].pct_change().fillna(0.0)
    backtest["equity_curve"] = backtest["total_value"] / cfg.initial_cash
    backtest["cummax"] = backtest["total_value"].cummax()
    backtest["drawdown"] = backtest["total_value"] / backtest["cummax"] - 1.0

    final_value = float(backtest["total_value"].iloc[-1])
    period_ret = backtest["period_return"]
    sharpe = np.nan
    if period_ret.std() > 1e-12:
        sharpe = float(period_ret.mean() / period_ret.std() * np.sqrt(cfg.annual_periods))

    first_open = float(backtest["open"].iloc[0])
    last_close = float(backtest["close"].iloc[-1])
    summary = {
        "initial_cash": cfg.initial_cash,
        "final_value": final_value,
        "total_return": final_value / cfg.initial_cash - 1.0,
        "annual_return": (final_value / cfg.initial_cash) ** (cfg.annual_periods / len(backtest)) - 1.0,
        "max_drawdown": float(backtest["drawdown"].min()),
        "sharpe": sharpe,
        "trade_count": trade_count,
        "buy_count": buy_count,
        "sell_count": sell_count,
        "failed_buy_count": failed_buy_count,
        "failed_sell_count": failed_sell_count,
        "no_op_count": no_op_count,
        "buy_hold_return": last_close / first_open - 1.0,
        "final_cash": cash,
        "final_shares": shares,
        "final_position_value": shares * last_close,
    }
    return backtest, summary


def save_json(path: str, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train task2 LSTM RL timing strategy.")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--seq-len", type=int, default=TrainConfig.seq_len)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--fee-rate", type=float, default=BacktestConfig.fee_rate)
    parser.add_argument("--slippage-rate", type=float, default=BacktestConfig.slippage_rate)
    parser.add_argument("--min-trade-alpha", type=float, default=BacktestConfig.min_trade_alpha)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_cfg = TrainConfig(seq_len=args.seq_len, epochs=args.epochs, lr=args.lr, seed=args.seed)
    bt_cfg = BacktestConfig(
        fee_rate=args.fee_rate,
        slippage_rate=args.slippage_rate,
        min_trade_alpha=args.min_trade_alpha,
    )
    set_seed(train_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    raw = load_data(args.data_path)
    featured = build_features(raw)
    train_df, val_df, test_df = split_by_date(featured)
    train_df, val_df, test_df, scaler = apply_scaling(train_df, val_df, test_df)

    print(f"Train rows: {len(train_df)} | Val rows: {len(val_df)} | Test rows: {len(test_df)}")
    if min(len(train_df), len(val_df), len(test_df)) < train_cfg.seq_len:
        raise ValueError("At least one split is shorter than seq_len.")

    train_data = build_sequences(train_df, train_cfg.seq_len)
    val_data = build_sequences(val_df, train_cfg.seq_len)
    test_data = build_sequences(test_df, train_cfg.seq_len)
    print(
        "Sequence shapes:",
        train_data["x"].shape,
        val_data["x"].shape,
        test_data["x"].shape,
    )

    model = train_model(
        train_data=train_data,
        val_data=val_data,
        input_size=len(FEATURE_COLS),
        train_cfg=train_cfg,
        bt_cfg=bt_cfg,
        device=device,
    )

    model_path = os.path.join(args.out_dir, "task2_lstm_policy.pth")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_cols": FEATURE_COLS,
            "train_config": asdict(train_cfg),
            "backtest_config": asdict(bt_cfg),
            "scaler": scaler.to_dict(),
        },
        model_path,
    )

    train_pred = predict_dataframe(model, train_data, train_df, device)
    val_pred = predict_dataframe(model, val_data, val_df, device)
    test_pred = predict_dataframe(model, test_data, test_df, device)

    train_backtest, train_summary = run_backtest(train_pred, bt_cfg)
    val_backtest, val_summary = run_backtest(val_pred, bt_cfg)
    test_backtest, test_summary = run_backtest(test_pred, bt_cfg)

    train_pred.to_csv(os.path.join(args.out_dir, "task2_train_predictions.csv"), index=False)
    val_pred.to_csv(os.path.join(args.out_dir, "task2_validation_predictions.csv"), index=False)
    test_pred.to_csv(os.path.join(args.out_dir, "task2_test_predictions.csv"), index=False)
    train_backtest.to_csv(os.path.join(args.out_dir, "task2_train_backtest.csv"), index=False)
    val_backtest.to_csv(os.path.join(args.out_dir, "task2_validation_backtest.csv"), index=False)
    test_backtest.to_csv(os.path.join(args.out_dir, "task2_test_backtest.csv"), index=False)

    summary = {
        "train": train_summary,
        "validation": val_summary,
        "test": test_summary,
        "feature_cols": FEATURE_COLS,
        "train_config": asdict(train_cfg),
        "backtest_config": asdict(bt_cfg),
        "date_split": {
            "train": [TRAIN_START, TRAIN_END],
            "validation": [VAL_START, VAL_END],
            "test": [TEST_START, TEST_END],
        },
        "model_path": model_path,
    }
    save_json(os.path.join(args.out_dir, "task2_summary.json"), summary)

    print("\n========== Task2 Test Backtest ==========")
    for key, value in test_summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
    print(f"\nSaved outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
