import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler

# 尝试导入自定义模块，如果失败则使用pandas直接读取
try:
    from data.dealdata import load_data
except:
    print("无法导入dealdata，使用pandas直接读取")
    def load_data(path):
        return pd.read_csv(path)

INITIAL_CASH = 100000
FEE_RATE = 0.001
DATA_PATH = "data/SH#880823.csv"  # 修正路径

def create_secondary_feature(df: pd.DataFrame):
    """
    特征工程函数
    
    特征列表:
    return_1       当日收益率（基于收盘价）
    return_3       近3日收益率
    return_5       近5日收益率
    return_10      近10日收益率
    ma5_ratio      收盘价 / 5日均线 - 1
    ma10_ratio     收盘价 / 10日均线 - 1
    ma20_ratio     收盘价 / 20日均线 - 1
    volatility_5   近5日收益率标准差
    volatility_10  近10日收益率标准差
    volatility_20  近20日收益率标准差
    amplitude      当日振幅 (high-low)/close
    intraday_return 当日开盘到收盘收益率
    volume_change  成交量变化率
    volume_ma5_ratio 成交量/5日均量 - 1
    
    标签:
    next_day_return 下一交易日收益率
    label 0/1 (下一交易日是否上涨)
    """
    
    df = df.copy()
    
    # 确保日期列是datetime类型
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    
    # 基础收益率特征
    df["return_1"] = df["close"].pct_change(1)
    df["return_3"] = df["close"].pct_change(3)
    df["return_5"] = df["close"].pct_change(5)
    df["return_10"] = df["close"].pct_change(10)
    
    # 均线特征
    df["ma5"] = df["close"].rolling(window=5, min_periods=1).mean()
    df["ma10"] = df["close"].rolling(window=10, min_periods=1).mean()
    df["ma20"] = df["close"].rolling(window=20, min_periods=1).mean()
    
    df["ma5_ratio"] = df["close"] / df["ma5"] - 1
    df["ma10_ratio"] = df["close"] / df["ma10"] - 1
    df["ma20_ratio"] = df["close"] / df["ma20"] - 1
    
    # 波动率特征
    df["volatility_5"] = df["return_1"].rolling(window=5, min_periods=1).std()
    df["volatility_10"] = df["return_1"].rolling(window=10, min_periods=1).std()
    df["volatility_20"] = df["return_1"].rolling(window=20, min_periods=1).std()
    
    # 振幅特征
    df["amplitude"] = (df["high"] - df["low"]) / df["close"]
    
    # 当日收益率（开盘到收盘）
    df["intraday_return"] = df["close"] / df["open"] - 1
    
    # 成交量特征
    df["volume_change"] = df["volume"].pct_change(1)
    volume_ma5 = df["volume"].rolling(window=5, min_periods=1).mean()
    df["volume_ma5_ratio"] = df["volume"] / volume_ma5 - 1
    
    # 标签：下一交易日收益率
    df["next_day_return"] = df["close"].shift(-1) / df["open"].shift(-1) - 1
    df["label"] = (df["next_day_return"] > 0).astype(int)
    
    # 特征列名
    feature_cols = [
        "return_1",
        "return_3",
        "return_5",
        "return_10",
        "ma5_ratio",
        "ma10_ratio",
        "ma20_ratio",
        "volatility_5",
        "volatility_10",
        "volatility_20",
        "amplitude",
        "intraday_return",
        "volume_change",
        "volume_ma5_ratio",
    ]
    
    # 删除NaN值
    df = df.dropna().reset_index(drop=True)
    
    print(f"特征工程完成，数据形状: {df.shape}")
    print(f"正样本比例: {df['label'].mean():.2%}")
    
    return df, feature_cols

def prob_to_position(prob):
    """
    将上涨概率转换为目标仓位
    仓位范围 [0, 1]
    """
    if prob < 0.45:
        return 0.0
    elif prob < 0.55:
        return 0.3
    elif prob < 0.65:
        return 0.6
    else:
        return 1.0

def backtest(df: pd.DataFrame, probs, initial_cash=INITIAL_CASH, fee_rate=FEE_RATE):
    """
    回测逻辑：
    probs[i] 是在 df.iloc[i] 收盘后得到的预测概率
    根据 probs[i] 转换出的仓位，在 df.iloc[i+1] 开盘调仓
    并在 df.iloc[i+1] 收盘后计算资产
    """
    if len(probs) < 2:
        print("警告：预测数据不足，无法进行回测")
        return pd.DataFrame()
    
    cash = initial_cash
    shares = 0.0
    records = []
    
    for i in range(len(probs) - 1):
        signal_date = df.iloc[i]["date"] if 'date' in df.columns else i
        trade_date = df.iloc[i+1]["date"] if 'date' in df.columns else i+1
        
        open_price = df.iloc[i+1]["open"]
        close_price = df.iloc[i+1]["close"]
        
        prob = probs[i]
        target_position = prob_to_position(prob)
        
        # 计算调仓前的总资产
        asset_before_trade = cash + shares * open_price
        target_stock_value = asset_before_trade * target_position
        current_stock_value = shares * open_price
        
        trade_value = target_stock_value - current_stock_value
        
        # 执行交易
        if trade_value > 0:  # 买入
            # 计算实际可买入金额（考虑手续费）
            max_buy_value = cash / (1 + fee_rate)
            actual_buy_value = min(trade_value, max_buy_value)
            cost = actual_buy_value * fee_rate
            buy_shares = actual_buy_value / open_price
            
            cash -= actual_buy_value + cost
            shares += buy_shares
            action = "buy"
            
        elif trade_value < 0:  # 卖出
            sell_value = min(-trade_value, shares * open_price)
            cost = sell_value * fee_rate
            sell_shares = sell_value / open_price
            
            cash += sell_value - cost
            shares -= sell_shares
            action = "sell"
            
        else:
            cost = 0.0
            action = "hold"
        
        # 计算收盘后资产
        asset_after_close = cash + shares * close_price
        
        records.append({
            "signal_date": signal_date,
            "trade_date": trade_date,
            "prob": prob,
            "target_position": target_position,
            "action": action,
            "open": open_price,
            "close": close_price,
            "cash": cash,
            "shares": shares,
            "asset": asset_after_close,
            "daily_return": (asset_after_close / asset_before_trade - 1) if i > 0 else 0
        })
    
    result = pd.DataFrame(records)
    return result

def calculate_metrics(backtest_result, initial_cash=INITIAL_CASH):
    """计算回测绩效指标"""
    if len(backtest_result) == 0:
        return {}
    
    # 基础指标
    final_asset = backtest_result.iloc[-1]['asset']
    total_return = (final_asset - initial_cash) / initial_cash
    
    # 计算日收益率
    backtest_result['daily_return_calc'] = backtest_result['asset'].pct_change()
    daily_returns = backtest_result['daily_return_calc'].dropna()
    
    if len(daily_returns) > 0 and daily_returns.std() > 0:
        # 夏普比率（假设无风险利率为3%）
        risk_free_rate = 0.03
        excess_returns = daily_returns - risk_free_rate/252
        sharpe_ratio = excess_returns.mean() / daily_returns.std() * np.sqrt(252)
    else:
        sharpe_ratio = 0
    
    # 最大回撤
    cumulative_return = (1 + backtest_result['daily_return_calc']).cumprod()
    rolling_max = cumulative_return.expanding().max()
    drawdown = (cumulative_return - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    
    # 胜率
    win_rate = (backtest_result['daily_return_calc'] > 0).sum() / len(backtest_result)
    
    metrics = {
        'initial_cash': initial_cash,
        'final_asset': final_asset,
        'total_return': total_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'total_trades': len(backtest_result[backtest_result['action'] != 'hold']),
        'buy_trades': len(backtest_result[backtest_result['action'] == 'buy']),
        'sell_trades': len(backtest_result[backtest_result['action'] == 'sell'])
    }
    
    return metrics

def plot_results(backtest_result, test_df=None, y_test=None, pred=None):
    """可视化结果"""
    if len(backtest_result) == 0:
        print("没有回测结果可供可视化")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 资产曲线
    axes[0, 0].plot(range(len(backtest_result)), backtest_result['asset'], label='Strategy Asset', linewidth=2)
    axes[0, 0].axhline(y=INITIAL_CASH, color='r', linestyle='--', label='Initial Capital', alpha=0.7)
    axes[0, 0].set_title('资产曲线', fontsize=12)
    axes[0, 0].set_xlabel('交易次数')
    axes[0, 0].set_ylabel('资产')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 仓位变化
    axes[0, 1].plot(range(len(backtest_result)), backtest_result['target_position'], 
                    label='目标仓位', linewidth=2, alpha=0.7)
    axes[0, 1].plot(range(len(backtest_result)), 
                    backtest_result['shares'] * backtest_result['close'] / backtest_result['asset'], 
                    label='实际仓位', linewidth=2, alpha=0.7)
    axes[0, 1].set_title('仓位变化', fontsize=12)
    axes[0, 1].set_xlabel('交易次数')
    axes[0, 1].set_ylabel('仓位比例')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 预测概率分布
    axes[1, 0].hist(backtest_result['prob'], bins=20, alpha=0.7, edgecolor='black', color='skyblue')
    axes[1, 0].axvline(x=0.5, color='r', linestyle='--', label='阈值 0.5', alpha=0.7)
    axes[1, 0].set_title('预测概率分布', fontsize=12)
    axes[1, 0].set_xlabel('上涨概率')
    axes[1, 0].set_ylabel('频次')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 累计收益曲线
    cumulative_returns = (1 + backtest_result['daily_return']).cumprod()
    axes[1, 1].plot(range(len(cumulative_returns)), cumulative_returns, 
                    label='累计收益', linewidth=2, color='green')
    axes[1, 1].set_title('累计收益曲线', fontsize=12)
    axes[1, 1].set_xlabel('交易次数')
    axes[1, 1].set_ylabel('累计收益')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def feature_importance_analysis(model, feature_cols):
    """特征重要性分析"""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n" + "="*60)
    print("特征重要性分析 (Top 10):")
    print("="*60)
    for i in range(min(10, len(feature_cols))):
        print(f"{i+1:2d}. {feature_cols[indices[i]]:20s} : {importances[indices[i]]:.4f} ({importances[indices[i]]/importances.sum():.2%})")
    
    # 可视化特征重要性
    plt.figure(figsize=(10, 8))
    plt.barh(range(min(15, len(feature_cols))), importances[indices[:15]][::-1])
    plt.yticks(range(min(15, len(feature_cols))), [feature_cols[i] for i in indices[:15]][::-1])
    plt.xlabel('重要性得分')
    plt.title('特征重要性 (Top 15)')
    plt.tight_layout()
    plt.show()

def main():
    print("="*60)
    print("股票预测回测系统")
    print("="*60)
    
    # 1. 加载数据
    print("\n1. 加载数据...")
    try:
        df_raw = load_data(DATA_PATH)
        print(f"成功加载数据，形状: {df_raw.shape}")
        print(f"数据列: {df_raw.columns.tolist()}")
        print(f"日期范围: {df_raw['date'].iloc[0]} 到 {df_raw['date'].iloc[-1]}")
    except Exception as e:
        print(f"加载数据失败: {e}")
        return
    
    # 2. 特征工程
    print("\n2. 进行特征工程...")
    df, feature_cols = create_secondary_feature(df_raw)
    
    # 3. 划分训练集和测试集
    print("\n3. 划分数据集...")
    split_idx = int(len(df) * 0.7)
    
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    X_train = train_df[feature_cols]
    y_train = train_df["label"]
    X_test = test_df[feature_cols]
    y_test = test_df["label"]
    
    print(f"训练集大小: {len(train_df)} ({len(train_df)/len(df):.1%})")
    print(f"测试集大小: {len(test_df)} ({len(test_df)/len(df):.1%})")
    print(f"训练集正样本比例: {y_train.mean():.2%}")
    print(f"测试集正样本比例: {y_test.mean():.2%}")
    
    # 4. 训练模型
    print("\n4. 训练随机森林模型...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,  # 稍微增加深度
        min_samples_split=10,
        min_samples_leaf=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
        verbose=0
    )
    
    model.fit(X_train, y_train)
    print("模型训练完成")
    
    # 5. 模型评估
    print("\n5. 模型评估...")
    pred = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, pred)
    print(f"准确率: {acc:.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, pred, target_names=['下跌', '上涨']))
    
    # 6. 特征重要性
    # feature_importance_analysis(model, feature_cols)
    
    # 7. 回测
    print("\n6. 执行回测...")
    backtest_result = backtest(test_df, probs)
    
    if len(backtest_result) > 0:
        # 计算绩效指标
        metrics = calculate_metrics(backtest_result, INITIAL_CASH)
        
        print("\n" + "="*60)
        print("回测绩效指标:")
        print("="*60)
        print(f"初始资金: ¥{metrics['initial_cash']:,.2f}")
        print(f"最终资产: ¥{metrics['final_asset']:,.2f}")
        print(f"总收益率: {metrics['total_return']:.2%}")
        print(f"年化夏普比率: {metrics['sharpe_ratio']:.4f}")
        print(f"最大回撤: {metrics['max_drawdown']:.2%}")
        print(f"日度胜率: {metrics['win_rate']:.2%}")
        print(f"总交易次数: {metrics['total_trades']}")
        print(f"买入次数: {metrics['buy_trades']}")
        print(f"卖出次数: {metrics['sell_trades']}")
        
        # 显示交易统计
        trade_stats = backtest_result['action'].value_counts()
        print("\n交易统计:")
        for action, count in trade_stats.items():
            print(f"  {action}: {count}次")
        
        # 显示最后10笔交易
        print("\n" + "="*60)
        print("最近10笔交易记录:")
        print("="*60)
        display_cols = ['trade_date', 'action', 'prob', 'target_position', 'asset', 'daily_return']
        if 'trade_date' in backtest_result.columns:
            print(backtest_result[display_cols].tail(10).to_string(index=False))
        else:
            print(backtest_result[['action', 'prob', 'target_position', 'asset']].tail(10).to_string(index=False))
        
        # 8. 可视化
        print("\n7. 生成可视化图表...")
        plot_results(backtest_result)
        
        # 9. 保存结果
        backtest_result.to_csv('backtest_results.csv', index=False, encoding='utf-8-sig')
        print("\n回测结果已保存到 'backtest_results.csv'")
        
        # 保存模型预测结果
        results_df = test_df[['date']].copy() if 'date' in test_df.columns else pd.DataFrame()
        results_df['actual'] = y_test.values
        results_df['predicted'] = pred
        results_df['probability'] = probs
        results_df.to_csv('prediction_results.csv', index=False, encoding='utf-8-sig')
        print("预测结果已保存到 'prediction_results.csv'")
        
    else:
        print("警告：回测结果为空，请检查数据")

    print("\n" + "="*60)
    print("程序执行完成!")
    print("="*60)

if __name__ == "__main__":
    main()