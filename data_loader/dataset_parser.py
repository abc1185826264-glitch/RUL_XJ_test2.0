# -*- coding: utf-8 -*-
import os
import glob
import pandas as pd
import numpy as np
from tqdm import tqdm
from config import DATA_DIR, CACHE_DIR, FS
from feature_engineering.features import extract_feature_vector, ALL_FEATURES


def compute_fpt_3sigma(feat_signal: np.ndarray) -> int:
    n = len(feat_signal)
    baseline_len = int(n * 0.2)
    baseline_data = feat_signal[:baseline_len]

    mu = np.mean(baseline_data)
    sigma = np.std(baseline_data)
    threshold = mu + 3 * sigma

    consecutive_count = 0
    for i in range(n):
        if feat_signal[i] > threshold:
            consecutive_count += 1
            if consecutive_count >= 3:
                return i
        else:
            consecutive_count = 0
    return baseline_len


def process_single_bearing(bearing_folder: str) -> pd.DataFrame:
    bearing_name = os.path.basename(bearing_folder)
    dataset_name = os.path.basename(os.path.dirname(bearing_folder))
    cache_sub_dir = os.path.join(CACHE_DIR, dataset_name)
    os.makedirs(cache_sub_dir, exist_ok=True)
    cache_file = os.path.join(cache_sub_dir, f"{bearing_name}_features_cache.csv")

    # 删除了对 True_HI 的检查，现在只检查 RUL 和特征
    if os.path.exists(cache_file):
        try:
            df_cache = pd.read_csv(cache_file)
            if 'RUL' in df_cache.columns and all(col in df_cache.columns for col in ALL_FEATURES):
                print(f"  -> 检测到 {bearing_name} 的有效特征缓存，直接加载...")
                return df_cache
        except Exception as e:
            print(f"  -> 读取缓存失败 ({e})，准备重新计算...")

    csv_files = sorted(glob.glob(os.path.join(bearing_folder, "*.csv")),
                       key=lambda x: int(os.path.basename(x).split('.')[0]))

    if not csv_files:
        return pd.DataFrame()

    feats_list = []
    print(f"  -> 未检测到有效缓存，正在从原始信号提取 {bearing_name} 的特征...")
    for f in tqdm(csv_files, leave=False):
        data = pd.read_csv(f).values
        vib_signal = data[:, 1]
        feat_vec = extract_feature_vector(vib_signal, FS)
        feats_list.append(feat_vec)

    df_feats = pd.DataFrame(feats_list, columns=ALL_FEATURES)

    rms_signal = df_feats['rms'].values
    fpt_idx = compute_fpt_3sigma(rms_signal)

    total_len = len(df_feats)
    rul_labels = np.ones(total_len)

    decay_len = total_len - fpt_idx
    if decay_len > 0:
        rul_labels[fpt_idx:] = np.linspace(1.0, 0.0, decay_len)

    df_feats['RUL'] = rul_labels
    # 【核心修改】彻底移除了凭空捏造的平滑 True_HI

    df_feats.to_csv(cache_file, index=False)
    print(f"  -> {bearing_name} 特征已提取完毕并保存至集中缓存: {cache_file}")

    return df_feats


def load_and_preprocess_xjtu_sy(data_dir: str):
    train_dfs = []
    test_df = None

    for i in range(1, 6):
        folder_path = os.path.join(data_dir, f"Bearing1_{i}")
        if os.path.exists(folder_path):
            df = process_single_bearing(folder_path)
            if i < 5:
                train_dfs.append(df)
            else:
                test_df = df

    return train_dfs, test_df