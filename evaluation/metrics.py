# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import os


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    return rmse, mae


def plot_paper_style_prediction(test_hi_full: np.ndarray, train_len: int, rolling_preds: np.ndarray, output_dir: str):
    """
    完美复现参考论文中的趋势预测图：
    - Training set: 输入给模型的已知历史数据
    - Test set real values: 未来的真实物理走势
    - Test set predictions: 模型自己滚动预测出的未来走势
    """
    plt.figure(figsize=(10, 5))

    # 构造 X 轴的时间点
    x_history = np.arange(train_len)
    x_future = np.arange(train_len, len(test_hi_full))

    # 1. 蓝线：已知的历史序列
    plt.plot(x_history, test_hi_full[:train_len], label='Training set (Known History)', color='blue', linewidth=2)

    # 2. 绿线：真实的未来退化序列
    plt.plot(x_future, test_hi_full[train_len:], label='Test set real values', color='lime', linewidth=2)

    # 3. 红虚线：模型根据历史自己滚动推演出的预测序列
    plt.plot(x_future, rolling_preds, label='Test set predictions', color='red', linestyle=':', linewidth=2.5)

    # 添加交接点的垂直虚线
    plt.axvline(x=train_len, color='black', linestyle='--', alpha=0.5)
    plt.text(train_len + 10, np.mean(test_hi_full), 'Prediction Start', rotation=90, verticalalignment='center')

    plt.title("Bearing HI Trend Forecasting (Autoregressive Method)")
    plt.xlabel("Data group")
    plt.ylabel("Health Indicator (HI)")
    plt.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'paper_style_prediction.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"论文同款走势预测图已保存至: {save_path}")