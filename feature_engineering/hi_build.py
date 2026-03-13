import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler


def spurious_fluctuation_repair(hi_seq: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    基于论文思想改进的 3-sigma 局部修复算法：
    缩小窗口尺寸至 5，仅精准打击极端异常跳变，绝不破坏宏观的故障陡升趋势。
    """
    n = len(hi_seq)
    ihi = np.copy(hi_seq)
    for i in range(window_size, n):
        window_data = hi_seq[i - window_size: i]
        mu = np.mean(window_data)
        sigma = np.std(window_data)
        min_hi = mu - 3 * sigma
        max_hi = mu + 3 * sigma

        # 仅修复超出物理常理的极端跳变
        if hi_seq[i] <= min_hi:
            ihi[i] = mu
        elif hi_seq[i] >= max_hi:
            ihi[i] = max_hi
    return ihi


def build_health_indicator(selected_time_freq_feats: np.ndarray, entropy_feats: np.ndarray) -> np.ndarray:
    """
    融合策略：PCA 提取主方向 (100%保留熵特征突变) + 3-sigma 修复 + 轻量级物理平滑
    """
    # 拼接特征
    if entropy_feats.shape[1] > 0:
        X = np.concatenate([selected_time_freq_feats, entropy_feats], axis=1)
    else:
        X = selected_time_freq_feats

    # 统一归一化
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # 1. 重新启用 PCA：捕捉最大方差方向，完美放大熵特征的故障敏感性
    pca = PCA(n_components=1)
    hi_initial = pca.fit_transform(X_scaled).flatten()

    # 物理方向对齐：确保整体衰减趋势是陡升的 (末期 > 初期)
    if np.mean(hi_initial[-10:]) < np.mean(hi_initial[:10]):
        hi_initial = -hi_initial

    # 2. 局部极端波动修复
    hi_repaired = spurious_fluctuation_repair(hi_initial, window_size=5)

    # 3. “轻量级”物理平滑 (核心修改)
    # alpha = 0.75 意味着：当前真实物理信号占 75% 主导权，历史惯性仅占 25%。
    # 这样既去除了让网络困惑的高频白噪声，又完美保留了物理上的阶梯状上升和局部震荡。
    alpha = 0.75
    hi_smooth = np.zeros_like(hi_repaired)
    hi_smooth[0] = hi_repaired[0]
    for t in range(1, len(hi_repaired)):
        hi_smooth[t] = alpha * hi_repaired[t] + (1 - alpha) * hi_smooth[t - 1]

    # 4. 重映射到 [0, 1] 标尺
    hi_smooth = (hi_smooth - np.min(hi_smooth)) / (np.max(hi_smooth) - np.min(hi_smooth) + 1e-12)

    return hi_smooth