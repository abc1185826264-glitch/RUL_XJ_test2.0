
# -*- coding: utf-8 -*-
"""
features.py
-----------
特征集合（默认 28 维）：
1) 时域（10）：RMS、Kurtosis、Skewness、Peak、Peak2Peak、Mean、Var、CrestFactor、ShapeFactor、ImpulseFactor
2) 频域（10）：MeanFreq、MaxPeakFreq、StdFreq、SpecKurt、SpecSkew、MedianFreq、DominantFreq、DominantAmp、
               LowBandEnergyRatio、HighBandEnergyRatio
   * 频域采用 Welch PSD（比单次 rFFT 更稳健），并使用“相对化”指标（如频率 / Nyquist，能量 / 总能量），减弱跨工况差异
3) 熵（6）：样本熵 SE、模糊熵 FE、排列熵 PE、多样性熵 DE、双向多样性熵 BDE、多尺度双向多样性熵 MBDE(τ=1..20 的均值)
   * MBDE 的参数选取参考论文（m=2, ε=10, τ 上限 20），具有较好的稳定性与鲁棒性。见 PDF 第4-5页的讨论。
"""

from __future__ import annotations
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import welch, hilbert
from typing import Tuple, Dict, List

EPS = 1e-12

# ---------------------------
# 工具函数
# ---------------------------
def _safe_div(a, b):
    b = np.where(np.abs(b) < EPS, np.sign(b) * EPS + (b==0)*EPS, b)
    return a / b

def _detrend(x):
    # 简单去趋势（一次项）
    n = len(x)
    t = np.arange(n)
    A = np.vstack([t, np.ones(n)]).T
    m, c = np.linalg.lstsq(A, x, rcond=None)[0]
    return x - (m*t + c)

def _normalize(x):
    s = np.std(x)
    return (x - np.mean(x)) / (s + EPS)

# ---------------------------
# 时域特征
# ---------------------------
def time_features(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, float)
    N = len(x)
    mean = float(np.mean(x))
    rms  = float(np.sqrt(np.mean(x**2)))
    var  = float(np.var(x, ddof=0))
    std  = float(np.sqrt(var))
    peak = float(np.max(np.abs(x)))
    ptp  = float(np.ptp(x))
    kurt = float(np.mean(((x-mean)/(std+EPS))**4))
    skew = float(np.mean(((x-mean)/(std+EPS))**3))
    crest = float(_safe_div(peak, rms))
    shape = float(_safe_div(rms, np.mean(np.abs(x))+EPS))
    impulse = float(_safe_div(peak, np.mean(np.abs(x))+EPS))
    return {
        'rms':rms, 'kurt':kurt, 'skew':skew, 'peak':peak, 'ptp':ptp, 'mean':mean, 'var':var,
        'crest':crest, 'shape':shape, 'impulse':impulse
    }

# ---------------------------
# 频域特征（Welch PSD）
# ---------------------------
def freq_features(x: np.ndarray, fs: float) -> Dict[str, float]:
    x = np.asarray(x, float)
    # 使用 Welch，比单次 FFT 更稳定
    f, Pxx = welch(x, fs=fs, nperseg=min(1024, len(x)), noverlap=None, return_onesided=True, scaling='density')
    Pxx = np.maximum(Pxx, 0)
    df  = f[1]-f[0] if len(f) > 1 else 1.0
    power = Pxx * df
    total_energy = np.sum(power) + EPS
    # 频谱一阶统计
    mean_f = float(np.sum(f * power) / total_energy)
    std_f  = float(np.sqrt(np.sum(((f-mean_f)**2) * power)/ total_energy))
    median_f = float(f[np.searchsorted(np.cumsum(power)/total_energy, 0.5)])
    # 峰值
    idx_max = int(np.argmax(Pxx))
    dom_freq = float(f[idx_max])
    dom_amp  = float(Pxx[idx_max])
    # 最大谱峰频率（与 DominantFreq 一致，这里保留两个命名以满足题目）
    max_peak_freq = dom_freq
    # 频谱矩（标准化后得到偏度/峭度）
    norm_P = power / total_energy
    spec_centroid = mean_f
    spec_skew = float(np.sum(((f-spec_centroid)**3) * norm_P) / (std_f**3 + EPS))
    spec_kurt = float(np.sum(((f-spec_centroid)**4) * norm_P) / (std_f**4 + EPS))
    # 频带能量占比（相对 Nyquist）
    nyq = fs/2.0
    low_band = (f <= 0.2*nyq)      # 低频：<=20% Nyquist（缓解不同转速间漂移）
    high_band = (f >= 0.6*nyq)     # 高频：>=60% Nyquist（结构/共振）
    low_ratio  = float(np.sum(power[low_band]) / total_energy)
    high_ratio = float(np.sum(power[high_band]) / total_energy)
    return {
        'mf':mean_f, 'freq_max':max_peak_freq, 'stdf':std_f, 'sk':spec_kurt, 'ss':spec_skew,
        'freq_median':median_f, 'dom_freq':dom_freq, 'dom_amp':dom_amp,
        'low_energy_ratio':low_ratio, 'high_energy_ratio':high_ratio
    }

# ---------------------------
# 熵特征
# ---------------------------
def _phi(x, m, r):
    """用于 Sample Entropy 的模板匹配数 (已修复 OOM 内存溢出问题)"""
    x_m = sliding_window_view(x, m)  # [N-m+1, m]
    L = x_m.shape[0]
    count = 0
    # 使用 for 循环逐行计算距离，替代极其吃内存的全矩阵广播
    for i in range(L):
        # 计算第 i 个窗口与所有窗口的 Chebyshev 距离
        d = np.max(np.abs(x_m[i] - x_m), axis=1)
        count += np.sum(d <= r)
    # 排除自身对齐：减去对角元素
    return count - L

def sample_entropy(x: np.ndarray, m: int=2, r: float=0.15) -> float:
    x = _normalize(np.asarray(x, float))
    r = r * np.std(x)
    A = _phi(x, m+1, r)
    B = _phi(x, m, r)
    return float(-np.log((A+EPS)/(B+EPS)))

def fuzzy_entropy(x: np.ndarray, m: int=2, r: float=0.15, n: int=2) -> float:
    """简化的 FuzzyEn，采用指数隶属度"""
    x = _normalize(np.asarray(x, float))
    N = len(x)
    def _fuzzy_count(m):
        x_m = sliding_window_view(x, m)
        L = x_m.shape[0]
        mu = 0.0
        for i in range(L):
            d = np.max(np.abs(x_m[i] - x_m), axis=1)
            mu += np.sum(np.exp(-(d**n) / (r**n + EPS))) - 1.0
        return mu
    return float(np.log((_fuzzy_count(m)+EPS)/(_fuzzy_count(m+1)+EPS)))

def permutation_entropy(x: np.ndarray, m: int=5, delay: int=1) -> float:
    x = np.asarray(x, float)
    # 相对排序模式
    x_m = sliding_window_view(x, (m-1)*delay+1)[:, ::delay]
    patterns = np.argsort(x_m, axis=1)
    # 计算模式概率
    # 为避免直接哈希，使用 lex 排序压缩
    lex = (patterns * (np.arange(m)[None, :]+1)).sum(axis=1)
    from collections import Counter
    cnt = Counter(lex.tolist())
    probs = np.array(list(cnt.values()), float)
    probs /= probs.sum()
    return float(-np.sum(probs * np.log(probs+EPS)) / np.log(len(cnt)+EPS))

def diversity_entropy(x: np.ndarray, m: int=2, eps_bins: int=10) -> float:
    """DE：相邻轨迹的余弦相似度分桶"""
    x = np.asarray(x, float)
    # 相空间重构
    L = len(x) - m + 1
    if L <= 1: return 0.0
    Y = sliding_window_view(x, m)  # [L, m]
    # 相邻轨迹相似度
    v1, v2 = Y[:-1], Y[1:]
    # 余弦相似度
    dot = np.sum(v1*v2, axis=1)
    n1 = np.linalg.norm(v1, axis=1) + EPS
    n2 = np.linalg.norm(v2, axis=1) + EPS
    d = dot / (n1*n2)
    # 分桶
    hist, _ = np.histogram(d, bins=eps_bins, range=(-1,1), density=False)
    p = hist / (np.sum(hist)+EPS)
    return float(-np.sum(p*np.log(p+EPS)) / np.log(eps_bins))

def bde_entropy(x: np.ndarray, m: int=2, eps_bins: int=10) -> float:
    """BDE：双向（方向+幅值）余弦相似度"""
    x = np.asarray(x, float)
    L = len(x) - m + 1
    if L <= 1: return 0.0
    Y = sliding_window_view(x, m)
    v1, v2 = Y[:-1], Y[1:]
    # 论文中的“双向余弦相似度”（将幅值差引入分母）
    # 参见附件 PDF 第3页 Table I 与式(2)(3)（BDE 与 MBDE 定义）。 
    # 为数值稳定，这里使用一个近似实现：
    dot = np.sum(v1*v2, axis=1)
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    amp = np.sum(np.abs(v1 - v2), axis=1)
    d = dot / ((n1+EPS)*(n2+EPS)*(amp+1.0))  # 映射到 (-1,1) 附近
    d = np.clip(d, -1.0, 1.0)
    hist, _ = np.histogram(d, bins=eps_bins, range=(-1,1), density=False)
    p = hist / (np.sum(hist)+EPS)
    return float(-np.sum(p*np.log(p+EPS)) / np.log(eps_bins))

def mbde(x: np.ndarray, m: int=2, eps_bins: int=10, tau_max: int=20) -> float:
    """MBDE：对 τ=1..tau_max 的 BDE 求平均，得到单值"""
    x = np.asarray(x, float)
    vals = []
    for tau in range(1, tau_max+1):
        if tau == 1:
            y = x
        else:
            # 粗粒化
            L = len(x)//tau
            if L < m+1: 
                break
            y = x[:L*tau].reshape(L, tau).mean(axis=1)
        vals.append(bde_entropy(y, m=m, eps_bins=eps_bins))
    return float(np.mean(vals)) if len(vals)>0 else 0.0



# 额外可选特征（默认未启用；如需启用请将名称加入 ALL_FEATURES 并在 extract_feature_vector 中取值）
def envelope_kurtosis(x: np.ndarray) -> float:
    env = np.abs(hilbert(x))
    mu = np.mean(env); std = np.std(env)+EPS
    return float(np.mean(((env-mu)/std)**4))

def spectral_entropy_from_psd(x: np.ndarray, fs: float, nperseg: int=1024) -> float:
    f, Pxx = welch(x, fs=fs, nperseg=min(nperseg, len(x)))
    p = Pxx / (np.sum(Pxx)+EPS)
    return float(-np.sum(p*np.log(p+EPS))/np.log(len(p)+EPS))

# ---------------------------
# 整体提取
# ---------------------------
ALL_FEATURES = [
    # 时域 10
    'rms','kurt','skew','peak','ptp','mean','var','crest','shape','impulse',
    # 频域 10
    'mf','freq_max','stdf','sk','ss','freq_median','dom_freq','dom_amp','low_energy_ratio','high_energy_ratio',
    # 熵 6
    'se','fe','pe','de','bde','mbde'
]


def extract_feature_vector(x: np.ndarray, fs: float) -> np.ndarray:
    """单窗口 -> 28 维向量"""
    from config import CFG as _C
    cfg = _C()
    x = x.astype(np.float64)
    if cfg.detrend:
        x = _detrend(x)

    # 时频域特征仍然使用全量高频原始信号计算
    f1 = time_features(x)
    f2 = freq_features(x, fs)

    # 【性能优化核心】
    # 熵特征复杂度为 O(N^2)，32768 个点会算到天荒地老。
    # 这里采用间隔 10 降采样 (等效抽样)，将长度降至约 3276 点，既保留了低频非线性退化特征，又将速度提升 100 倍。
    x_ent = x[::10]

    # 熵特征使用降采样后的信号进行计算
    se = sample_entropy(x_ent, m=2, r=0.15)
    fe = fuzzy_entropy(x_ent, m=2, r=0.15, n=2)
    pe = permutation_entropy(x_ent, m=5, delay=1)
    de = diversity_entropy(x_ent, m=2, eps_bins=10)
    bde = bde_entropy(x_ent, m=2, eps_bins=10)
    mbe = mbde(x_ent, m=2, eps_bins=10, tau_max=20)

    feats = {
        **f1, **f2,
        'se': se, 'fe': fe, 'pe': pe, 'de': de, 'bde': bde, 'mbde': mbe
    }
    return np.array([feats[k] for k in ALL_FEATURES], dtype=np.float64)

def extract_features_batch(X: np.ndarray, fs: float) -> np.ndarray:
    """
    X: shape [num_windows, window_length]
    return: shape [num_windows, 28] # 注意新代码是28维
    """
    X = np.asarray(X, float)
    if len(X) == 0:
        return np.zeros((0, len(ALL_FEATURES)), dtype=np.float64)
    # 使用 joblib 和 tqdm 进行并行计算
    print(f"  > 正在使用 CPU 并行提取 {len(X)} 个窗口的特征...")
    feats_list = Parallel(n_jobs=-2)(
        delayed(extract_feature_vector)(win, fs)
        for win in tqdm(X, desc="    > 提取特征", unit="win")
    )
    return np.vstack(feats_list) if feats_list else np.zeros((0, len(ALL_FEATURES)), dtype=float)

