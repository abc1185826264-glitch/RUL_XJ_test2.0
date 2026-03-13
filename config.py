# -*- coding: utf-8 -*-
import os

# ================= 数据路径配置 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "XJTU-SY", "35Hz12kN")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# 新增：集中式特征缓存目录
CACHE_DIR = os.path.join(BASE_DIR, "cache")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# ================= 信号参数 =================
FS = 25600.0

# ================= 模型与序列参数 =================
WINDOW_SIZE = 30
TOP_K_FEATURES = 10
HI_SMOOTH_ALPHA = 0.2

# ================= 🚀 特征工程控制面板 🚀 =================
# 在此手动控制你想要保留的熵值特征！从列表中删去名称即可丢弃该特征。
ENTROPY_FEATURES_TO_KEEP = ['se', 'fe', 'pe', 'de', 'bde', 'mbde']

# ================= 🚀 训练控制与调参面板 🚀 =================
USE_XGBOOST = False

D_MODEL = 64
NHEAD = 4
NUM_LAYERS = 2
EPOCHS_TRANSFORMER = 200
BATCH_SIZE = 32
LEARNING_RATE = 1e-4

class CFG:
    detrend = True