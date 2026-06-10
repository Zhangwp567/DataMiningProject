import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_PATH = os.path.join("data", "SH#880823fen.csv")

FEATURE_COLS = [
    "open_return",
    "open_gap",

    "prev_open",
    "prev_high",
    "prev_low",
    "prev_close",
    "prev_volume",
    "prev_amount",

    "prev_return",
    "prev_high_low_range",
    "prev_close_open_ratio",
    "prev_volume_change",
    "prev_amount_change",
]

TARGET_COL = "target_return"

# <<<<<<<<<<<<<<<<<< data pre-process <<<<<<<<<<<<<<<<<<

def load_data_for_lstm(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)

    df["time_str"] = df["time"].astype(str).str.zfill(4)

    df["datetime_str"] = (
        df["date"].astype(str)
        + " "
        + df["time_str"].str[:2]
        + ":"
        + df["time_str"].str[2:]
    )

    df["datetime"] = pd.to_datetime(
        df["datetime_str"],
        format="%Y/%m/%d %H:%M"
    )

    df = df.drop(
        ["time_str", "datetime_str", "date", "time"],
        axis=1
    )

    df = df.sort_values("datetime").reset_index(drop=True)

    return df


def build_features_and_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 当前开盘可见特征
    df["open_return"] = df["open"].pct_change()

    # 上一根 K 线的原始行情
    df["prev_open"] = df["open"].shift(1)
    df["prev_high"] = df["high"].shift(1)
    df["prev_low"] = df["low"].shift(1)
    df["prev_close"] = df["close"].shift(1)
    df["prev_volume"] = df["volume"].shift(1)
    df["prev_amount"] = df["amount"].shift(1)

    # 当前开盘价相对上一根收盘价的跳空
    df["open_gap"] = (df["open"] - df["prev_close"]) / df["prev_close"]

    # 上一根 K 线特征
    df["prev_return"] = (
        df["prev_close"] - df["prev_open"]
    ) / df["prev_open"]

    df["prev_high_low_range"] = (
        df["prev_high"] - df["prev_low"]
    ) / df["prev_open"]

    df["prev_close_open_ratio"] = (
        df["prev_close"] - df["prev_open"]
    ) / df["prev_open"]

    # 上一根成交量变化率
    df["prev_volume_change"] = df["volume"].pct_change().shift(1)

    # 上一根成交额变化率
    df["prev_amount_change"] = df["amount"].pct_change().shift(1)

    # 当前 K 线收益率：作为标签，不作为输入
    df["target_return"] = (df["close"] - df["open"]) / df["open"]

    # 处理无穷值与缺失
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)

    return df

def split_train_val_test_by_date(df: pd.DataFrame):
    """根据固定日期范围划分训练、验证、测试集"""
    train_df = df[(df['datetime'] >= '2023-09-11') & (df['datetime'] <= '2024-09-30')].copy()
    val_df = df[(df['datetime'] >= '2024-10-01') & (df['datetime'] <= '2024-12-31')].copy()
    test_df = df[(df['datetime'] >= '2025-01-01') & (df['datetime'] <= '2026-05-06')].copy()

    print(f"训练集样本数: {len(train_df)}")
    print(f"验证集样本数: {len(val_df)}")
    print(f"测试集样本数: {len(test_df)}")
    return train_df, val_df, test_df

def scale_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list
):
    scaler = StandardScaler()

    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    val_df[feature_cols] = scaler.transform(val_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])

    return train_df, val_df, test_df, scaler

def build_lstm_dataset(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    seq_len: int = 20
):
    X = []
    y = []
    datetimes = []

    feature_values = df[feature_cols].values
    target_values = df[target_col].values
    datetime_values = df["datetime"].values

    for i in range(seq_len - 1, len(df)):
        X.append(feature_values[i - seq_len + 1:i + 1])
        y.append(target_values[i])
        datetimes.append(datetime_values[i])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    datetimes = np.array(datetimes)

    return X, y, datetimes

# >>>>>>>>>>>>>>>>>> data preprocess >>>>>>>>>>>>>>>>>>

# <<<<<<<<<<<<<<<<<< dataset <<<<<<<<<<<<<<<<<<

class LSTMDataset(Dataset):
    def __init__(self, X : np.ndarray, y: np.ndarray):
        super().__init__()
        self.X = torch.tensor(X, dtype = torch.float32)
        self.y = torch.tensor(y, dtype = torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, index):
        return self.X[index], self.y[index]

# >>>>>>>>>>>>>>>>>> dataset >>>>>>>>>>>>>>>>>>

# <<<<<<<<<<<<<<<<<< LSTM model <<<<<<<<<<<<<<<<<<

class LSTMRegressor(nn.Module):
    def __init__(self, 
                 input_size : int,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size = input_size,
            hidden_size = hidden_size,
            num_layers = num_layers,
            batch_first = True,
            dropout = dropout if num_layers > 1 else 0.0
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32,1)
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)

        last_hidden = lstm_out[:, -1, :]

        out = self.fc(last_hidden)

        return out

# >>>>>>>>>>>>>>>>>> LSTM model >>>>>>>>>>>>>>>>>>

# <<<<<<<<<<<<<<<<<< Train function <<<<<<<<<<<<<<<<<<

def train_one_epoch(
        model : nn.Module,
        dataloader,
        optimizer,
        criterion,
        device : torch.device
):
    model.train()

    total_loss = 0.0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        pred = model(X_batch)
        loss = criterion(pred, y_batch)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
    
    avg_loss = total_loss / len(dataloader.dataset)

    return avg_loss

# >>>>>>>>>>>>>>>>>> Train function >>>>>>>>>>>>>>>>>>

# <<<<<<<<<<<<<<<<<< Evaluate function <<<<<<<<<<<<<<<<<<

def evaluate(
    model : nn.Module,
    dataloader,
    criterion,
    device : torch.device
):
    model.eval()

    total_loss = 0.0
    preds = []
    targets = []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            pred = model(X_batch)
            loss = criterion(pred, y_batch)

            total_loss += loss.item() * X_batch.size(0)

            preds.append(pred.cpu().numpy())
            targets.append(y_batch.cpu().numpy())

    avg_loss = total_loss / len(dataloader.dataset)

    preds = np.concatenate(preds).reshape(-1)
    targets = np.concatenate(targets).reshape(-1)

    return avg_loss, preds, targets

# >>>>>>>>>>>>>>>>>> Evaluate function >>>>>>>>>>>>>>>>>>

def train_lstm_model(
    X_train,
    y_train,
    X_val,
    y_val,
    input_size: int,
    batch_size: int = 64,
    epochs: int = 50,
    learning_rate: float = 1e-3
):
    train_dataset = LSTMDataset(X_train, y_train)
    val_dataset = LSTMDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )

    model = LSTMRegressor(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ).to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-5
    )

    best_val_loss = float("inf")
    best_model_path = "best_lstm_model.pth"

    patience = 10
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            DEVICE
        )

        val_loss, val_preds, val_targets = evaluate(
            model,
            val_loader,
            criterion,
            DEVICE
        )

        print(
            f"Epoch [{epoch:03d}/{epochs}] "
            f"Train Loss: {train_loss:.8f} "
            f"Val Loss: {val_loss:.8f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            torch.save(model.state_dict(), best_model_path)
            print(f"保存最佳模型，Val Loss = {best_val_loss:.8f}")

        else:
            patience_counter += 1

            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))

    return model

def predict_on_test(
    model,
    X_test,
    y_test,
    dt_test,
    test_df: pd.DataFrame,
    seq_len: int,
    batch_size: int = 64
) -> pd.DataFrame:
    test_dataset = LSTMDataset(X_test, y_test)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )

    criterion = nn.MSELoss()

    test_loss, preds, targets = evaluate(
        model,
        test_loader,
        criterion,
        DEVICE
    )

    print(f"Test Loss: {test_loss:.8f}")

    aligned_test_df = test_df.iloc[seq_len - 1:].copy().reset_index(drop=True)

    result_df = pd.DataFrame({
        "datetime": dt_test,
        "open": aligned_test_df["open"].values,
        "high": aligned_test_df["high"].values,
        "low": aligned_test_df["low"].values,
        "close": aligned_test_df["close"].values,
        "volume": aligned_test_df["volume"].values,
        "amount": aligned_test_df["amount"].values,
        "y_true": targets,
        "y_pred": preds,
    })

    result_df["pred_direction"] = np.where(
        result_df["y_pred"] > 0,
        1,
        -1
    )

    result_df["true_direction"] = np.where(
        result_df["y_true"] > 0,
        1,
        -1
    )

    result_df["direction_correct"] = (
        result_df["pred_direction"] == result_df["true_direction"]
    )

    direction_acc = result_df["direction_correct"].mean()

    print(f"Direction Accuracy: {direction_acc:.4f}")

    return result_df

# <<<<<<<<<<<<<<<<<< callback <<<<<<<<<<<<<<<<<<

def run_backtest(
    result_df: pd.DataFrame,
    initial_cash: float = 100000.0,
    signal_scale: float = 1000.0,
    min_trade_alpha: float = 0.05,
    buy_limit_offset: float = 0.0005,
    sell_limit_offset: float = 0.0005,
    fee_rate: float = 0.0003,
    slippage_rate: float = 0.0001,
    annual_periods: int = 240 * 242
):
    """
    基于 LSTM 预测结果进行回测。

    参数说明：
    result_df:
        必须包含 datetime, open, high, low, close, y_pred

    initial_cash:
        初始资金

    signal_scale:
        将 y_pred 映射到 alpha 前的放大倍数。
        alpha = tanh(y_pred * signal_scale)

    min_trade_alpha:
        当 abs(alpha) 小于该值时，不交易。

    buy_limit_offset:
        买入挂单价格 = open * (1 - buy_limit_offset)

    sell_limit_offset:
        卖出挂单价格 = open * (1 + sell_limit_offset)

    fee_rate:
        单边手续费率。

    slippage_rate:
        滑点率。买入时价格上调，卖出时价格下调。

    annual_periods:
        年化周期数。
        如果是 A 股分钟线，粗略可用 240 * 242。
    """

    df = result_df.copy().reset_index(drop=True)

    cash = initial_cash
    shares = 0.0

    records = []

    trade_count = 0
    buy_count = 0
    sell_count = 0
    failed_buy_count = 0
    failed_sell_count = 0
    no_op_count = 0

    for i, row in df.iterrows():
        dt = row["datetime"]

        open_price = float(row["open"])
        high_price = float(row["high"])
        low_price = float(row["low"])
        close_price = float(row["close"])
        y_pred = float(row["y_pred"])

        # 1. 模型预测收益率 -> 交易强度 alpha
        alpha = np.tanh(y_pred * signal_scale)

        action = "hold"
        target_price = np.nan
        executed_price = np.nan
        traded_cash = 0.0
        traded_shares = 0.0
        fee = 0.0
        success = False

        # 2. 买入逻辑
        if alpha > min_trade_alpha:
            action = "buy"

            # 限价买入价格
            target_price = open_price * (1 - buy_limit_offset)

            # 判断当前 K 线内是否可以成交
            if low_price <= target_price <= high_price:
                # 实际成交价格考虑滑点
                executed_price = target_price * (1 + slippage_rate)

                # 计划使用现金比例 alpha
                cash_to_use = cash * alpha

                # 不能超过当前现金
                cash_to_use = min(cash_to_use, cash)

                if cash_to_use > 0:
                    # 扣除手续费后可用于买股票的钱
                    fee = cash_to_use * fee_rate
                    net_cash_to_buy = cash_to_use - fee

                    traded_shares = net_cash_to_buy / executed_price

                    shares += traded_shares
                    cash -= cash_to_use

                    trade_count += 1
                    buy_count += 1
                    success = True
                else:
                    no_op_count += 1
            else:
                failed_buy_count += 1
                action = "buy_failed"

        # 3. 卖出逻辑
        elif alpha < -min_trade_alpha:
            action = "sell"

            # 限价卖出价格
            target_price = open_price * (1 + sell_limit_offset)

            # 判断当前 K 线内是否可以成交
            if low_price <= target_price <= high_price:
                # 实际成交价格考虑滑点
                executed_price = target_price * (1 - slippage_rate)

                # 计划卖出持仓比例 abs(alpha)
                shares_to_sell = shares * abs(alpha)

                shares_to_sell = min(shares_to_sell, shares)

                if shares_to_sell > 0:
                    gross_cash = shares_to_sell * executed_price
                    fee = gross_cash * fee_rate
                    net_cash = gross_cash - fee

                    shares -= shares_to_sell
                    cash += net_cash

                    traded_shares = shares_to_sell
                    traded_cash = gross_cash

                    trade_count += 1
                    sell_count += 1
                    success = True
                else:
                    no_op_count += 1
            else:
                failed_sell_count += 1
                action = "sell_failed"

        # 4. 不操作
        else:
            action = "hold"
            no_op_count += 1

        # 5. 每根 K 线结束时，按 close 估值
        position_value = shares * close_price
        total_value = cash + position_value

        records.append({
            "datetime": dt,
            "open": open_price,
            "high": high_price,
            "low": low_price,
            "close": close_price,
            "y_pred": y_pred,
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
            "return": total_value / initial_cash - 1.0
        })

    backtest_df = pd.DataFrame(records)

    # 每期收益率
    backtest_df["period_return"] = backtest_df["total_value"].pct_change().fillna(0.0)

    # 资金曲线
    backtest_df["equity_curve"] = backtest_df["total_value"] / initial_cash

    # 回撤
    backtest_df["cummax"] = backtest_df["total_value"].cummax()
    backtest_df["drawdown"] = backtest_df["total_value"] / backtest_df["cummax"] - 1.0

    final_value = backtest_df["total_value"].iloc[-1]
    total_return = final_value / initial_cash - 1.0
    max_drawdown = backtest_df["drawdown"].min()

    # 夏普比率
    period_ret = backtest_df["period_return"]

    if period_ret.std() > 0:
        sharpe = period_ret.mean() / period_ret.std() * np.sqrt(annual_periods)
    else:
        sharpe = np.nan

    # 年化收益率
    num_periods = len(backtest_df)

    if num_periods > 0:
        annual_return = (final_value / initial_cash) ** (annual_periods / num_periods) - 1.0
    else:
        annual_return = np.nan

    # 买入持有对比
    first_open = backtest_df["open"].iloc[0]
    last_close = backtest_df["close"].iloc[-1]
    buy_hold_return = last_close / first_open - 1.0

    summary = {
        "initial_cash": initial_cash,
        "final_value": final_value,
        "total_return": total_return,
        "annual_return": annual_return,
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
        "trade_count": trade_count,
        "buy_count": buy_count,
        "sell_count": sell_count,
        "failed_buy_count": failed_buy_count,
        "failed_sell_count": failed_sell_count,
        "no_op_count": no_op_count,
        "buy_hold_return": buy_hold_return,
        "final_cash": cash,
        "final_shares": shares,
        "final_position_value": shares * backtest_df["close"].iloc[-1],
    }

    return backtest_df, summary

# >>>>>>>>>>>>>>>>>> callback >>>>>>>>>>>>>>>>>>

def main():
    print(f"Using device: {DEVICE}")

    df = load_data_for_lstm(DATA_PATH)

    df = build_features_and_target(df)

    train_df, val_df, test_df = split_train_val_test_by_date(df)

    train_df, val_df, test_df, scaler = scale_features(
        train_df,
        val_df,
        test_df,
        FEATURE_COLS
    )

    seq_len = 20

    X_train, y_train, dt_train = build_lstm_dataset(
        train_df,
        FEATURE_COLS,
        TARGET_COL,
        seq_len
    )

    X_val, y_val, dt_val = build_lstm_dataset(
        val_df,
        FEATURE_COLS,
        TARGET_COL,
        seq_len
    )

    X_test, y_test, dt_test = build_lstm_dataset(
        test_df,
        FEATURE_COLS,
        TARGET_COL,
        seq_len
    )

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    input_size = X_train.shape[2]

    model = train_lstm_model(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        input_size=input_size,
        batch_size=64,
        epochs=50,
        learning_rate=1e-3
    )

    result_df = predict_on_test(
        model=model,
        X_test=X_test,
        y_test=y_test,
        dt_test=dt_test,
        test_df=test_df,
        seq_len=seq_len,
        batch_size=64
    )

    print(result_df.head())

    result_df.to_csv("lstm_test_predictions.csv", index=False)
    print("测试集预测结果已保存到 lstm_test_predictions.csv")

    backtest_df, summary = run_backtest(
        result_df=result_df,
        initial_cash=100000.0,
        signal_scale=1000.0,
        min_trade_alpha=0.05,
        buy_limit_offset=0.0005,
        sell_limit_offset=0.0005,
        fee_rate=0.0003,
        slippage_rate=0.0001,
        annual_periods=240 * 242
    )

    print("\n========== 回测结果 ==========")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f}")
        else:
            print(f"{k}: {v}")

    backtest_df.to_csv("lstm_backtest_result.csv", index=False)
    print("回测明细已保存到 lstm_backtest_result.csv")

if __name__ == "__main__":
    main()