# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd


def build_sliding_windows(df: pd.DataFrame, window_size: int):
    """
    修改为自回归时间序列任务：
    仅抽取 1D 的 HI 序列。使用 t-W 到 t 的 HI 值，预测 t+1 时刻的 HI 值。
    """
    # 提取构建好的 1D 健康因子
    data = df['HI'].values
    X, Y = [], []

    for i in range(len(data) - window_size):
        X.append(data[i: i + window_size])
        Y.append(data[i + window_size])

    # 转换维度以适配 Transformer: (Batch_Size, Sequence_Length, Input_Dim=1)
    X_arr = np.array(X)[..., np.newaxis]
    Y_arr = np.array(Y)[:, np.newaxis]

    return X_arr, Y_arr