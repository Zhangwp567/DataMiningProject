## Before
It's the projrct of DataMining. 

We are **Weipeng Zhang, Qianle Zhang, Tuoheng Xu & Tengwen Cao**.

##  Requirements:
**Title**: This course provides daily data for MICEX stocks (with some minute-level data for auxiliary reference). Assume an initial capital of 100,000 RMB, with the investment start date on January 1, 2025 (data before this date should be considered as training data) and the investment end date on May 6, 2026. Students are required to use machine learning methods to implement an enhanced index strategy.

(1) Complete the preprocessing of the provided data, search for relevant references independently, and extract relevant factors.

(2) Build a machine learning model, set up the training set, and write the program. The choice of model is not restricted, but the results must have good predictive performance for stock prices.

(3) Based on the stock prices predicted by machine learning, identify buying and selling opportunities, write the trading strategy, implement index enhancement, and obtain excess returns.

(4) The overall drawdown of the enhanced index strategy should be minimized, and individual drawdowns also need to be controlled.

(5) Visualize the final investment results, evaluate the investment outcomes against actual data, and assess the effectiveness of the strategy and model.

(6) In the course report, clearly indicate the machine learning algorithms used, the model built, the machine learning training process, the feature engineering methods, and data processing steps. Explain the advantages of the machine learning methods used for the application.

## Details

### For_Easy

task0 task1

课程作业

在初始资金 100,000 RMB、不可做空、每日最多调仓一次、忽略市场冲击并考虑交易成本的约束下，基于 880823 微盘股指数历史行情数据，训练机器学习模型预测下一交易日上涨概率，并根据预测结果构建只做多择时策略，使回测期末总资产尽可能最大化。需要注意的是，买入的时候可以不完全买入，而卖出的时候也可以不全部卖出。

### F0r_Details

为了明确目标，我们对模型量化最终综合考量如下：

初始拥有金额为100000

在每一个分时内，模型只能进行一次操作，考虑买入、卖出或者不操作

如果考虑买入，模型将设置一个目标买入值，然后我们会进行判定，如果目标买入值超出了可交易范围，即不在 [low, high] 区间内，那么这就是一个失败的操作，也就是说此时买入操作将会变成买入失败操作，也就是等同于不操作

考虑卖出同理。不操作也就是不进行操作。

考虑到真实操作环境下用户不会盲目选择全仓买入或者全部卖出，我们模型的输出应该是这样的，模型会输出一个概率 \alpha \in [-1, 1]，这个概率代表了模型预测此时我们考虑进行如何的买入或者卖出操作，比如 0.5 表示将剩余现金的0.5份转为持股，-0.5表示将0.5的持股转为现金

基于上述标准，我们的损失函数应该类似这样：(时间截止时持有现金 - 100000)，若结束任然持有股份则将会按照收盘价格等比例转化

模型应当是一个能够接受时序输入与强化学习的模型。这个模型每一段时间只能拿到当时的开盘价，以及之前的所有数据。

训练集 train:
    2023-09-11 到 2024-09-30

验证集 validation:
    2024-10-01 到 2024-12-31

测试 / 投资期 test:
    2025-01-01 到 2026-05-06

数据位置在: data/SH#880823fen.csv

任务完成在对应文件夹中 task2
