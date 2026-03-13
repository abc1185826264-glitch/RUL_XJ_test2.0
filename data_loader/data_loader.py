import os
import glob
import numpy as np
import pandas as pd


def compute_fpt_3sigma(vibration_signal: np.ndarray) -> int:
    """使用 3-sigma 准则计算首次预测时间 (FPT) 的时间窗索引"""
    n = len(vibration_signal)
    baseline_len = int(n * 0.2)
    baseline_data = vibration_signal[:baseline_len]

    mu = np.mean(baseline_data)
    sigma = np.std(baseline_data)
    threshold = mu + 3 * sigma

    # 寻找连续 3 个点超过阈值的时刻
    consecutive_count = 0
    for i in range(n):
        if vibration_signal[i] > threshold:
            consecutive_count += 1
            if consecutive_count >= 3:
                return i
        else:
            consecutive_count = 0
    return baseline_len  # 如果没找到，默认从 20% 处开始退化


def load_and_label_bearing_data(bearing_folder: str):
    """读取轴承文件夹，提取特征并打上 RUL 标签"""
    csv_files = sorted(glob.glob(os.path.join(bearing_folder, "*.csv")),
                       key=lambda x: int(os.path.basename(x).split('.')[0]))

    # 1. 这里需要调用 feature_engineering/features.py 中的 extract_feature_vector
    # 为了演示，假设已经提取为 DataFrame (包含时频域和熵特征)
    # feats_df = extract_all_files(csv_files)

    # 假设 feats_df 包含一列代表该分钟原始振动幅值的特征（如 'rms'）
    # rms_signal = feats_df['rms'].values

    # 2. 定位 FPT
    # fpt_idx = compute_fpt_3sigma(rms_signal)

    # 3. 生成标签
    # total_len = len(feats_df)
    # rul_labels = np.ones(total_len)
    # decay_len = total_len - fpt_idx
    # if decay_len > 0:
    #     rul_labels[fpt_idx:] = np.linspace(1.0, 0.0, decay_len)

    # feats_df['RUL'] = rul_labels
    # return feats_df
    pass