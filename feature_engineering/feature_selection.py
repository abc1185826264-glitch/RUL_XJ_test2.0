import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr


def calculate_monotonicity(feat: np.ndarray) -> float:
    """单调性：特征序列与时间步的绝对秩相关系数"""
    time_steps = np.arange(len(feat))
    score, _ = spearmanr(feat, time_steps)
    return abs(score)


def calculate_trendability(feat: np.ndarray) -> float:
    """相关性：特征序列与时间步的绝对线性相关系数"""
    time_steps = np.arange(len(feat))
    score, _ = pearsonr(feat, time_steps)
    return abs(score)


def calculate_robustness(feat: np.ndarray) -> float:
    """鲁棒性：平滑趋势在原始序列中的占比"""
    # 使用简单的移动平均作为平滑基准
    smooth_feat = pd.Series(feat).rolling(window=5, min_periods=1).mean().values
    residual = feat - smooth_feat
    robustness = np.exp(-np.std(residual) / (np.std(feat) + 1e-12))
    return float(robustness)


def evaluate_and_select_features(df_features: pd.DataFrame, fpt_idx: int, top_k: int = 10) -> list:
    """去冗余 + 三大指标综合打分筛选"""
    # 仅使用 FPT 之后的衰减段进行评估
    decay_data = df_features.iloc[fpt_idx:].copy()

    # 1. 去冗余 (Spearman > 0.90)
    corr_matrix = decay_data.corr(method='spearman').abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] >= 0.90)]
    decay_data = decay_data.drop(columns=to_drop)

    # 2. 计算综合得分
    scores = {}
    for col in decay_data.columns:
        feat_vals = decay_data[col].values
        mon = calculate_monotonicity(feat_vals)
        tre = calculate_trendability(feat_vals)
        rob = calculate_robustness(feat_vals)
        # 加权平均，单调性和相关性权重较高
        scores[col] = 0.4 * mon + 0.4 * tre + 0.2 * rob

    # 3. 排序取 Top K
    sorted_features = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected_cols = [x[0] for x in sorted_features[:top_k]]
    return selected_cols