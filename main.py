# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import pandas as pd
from config import (DATA_DIR, OUTPUT_DIR, WINDOW_SIZE, TOP_K_FEATURES,
                    USE_XGBOOST, EPOCHS_TRANSFORMER, BATCH_SIZE,
                    D_MODEL, NHEAD, NUM_LAYERS, LEARNING_RATE,
                    ENTROPY_FEATURES_TO_KEEP)
from data_loader.dataset_parser import load_and_preprocess_xjtu_sy
from data_loader.sequence import build_sliding_windows
from feature_engineering.feature_selection import evaluate_and_select_features
from feature_engineering.hi_build import build_health_indicator
from training.train_pipeline import train_hybrid_model
from evaluation.metrics import calculate_metrics, plot_paper_style_prediction


def main():
    print("=" * 60)
    mode_str = "Transformer + XGBoost 混合模式" if USE_XGBOOST else "Transformer 独立评估模式"
    print(f" 轴承 HI 走势预测: {mode_str} 启动 ")
    print("=" * 60)

    # ==========================================
    print("\n[Step 1] 加载数据集并提取特征...")
    train_dfs, test_df = load_and_preprocess_xjtu_sy(DATA_DIR)
    if not train_dfs:
        return

    train_concat = pd.concat(train_dfs, ignore_index=True)
    entropy_feats = ENTROPY_FEATURES_TO_KEEP
    exclude_cols = ['se', 'fe', 'pe', 'de', 'bde', 'mbde', 'RUL']
    time_freq_feats = [col for col in train_concat.columns if col not in exclude_cols]

    # ==========================================
    print("\n[Step 2] 趋势特征评估与全局筛选...")
    fpt_idx_example = train_concat[train_concat['RUL'] < 1.0].index[0]
    selected_time_freq_cols = evaluate_and_select_features(train_concat[time_freq_feats], fpt_idx=fpt_idx_example,
                                                           top_k=TOP_K_FEATURES)

    # ==========================================
    print("\n[Step 3 & 4] 构建健康因子 (AFF融合) 并切片 (任务改为预测未来 HI)...")
    X_train_list, Y_train_list = [], []

    for i, df in enumerate(train_dfs):
        tr_time_freq = df[selected_time_freq_cols].values
        tr_entropy = df[entropy_feats].values if len(entropy_feats) > 0 else np.zeros((len(df), 0))

        # 仅通过 AFF 提取 1D HI
        df['HI'] = build_health_indicator(tr_time_freq, tr_entropy)

        # 切片提取 X (历史 HI) 和 Y (未来 HI)
        X_seq, Y_hi = build_sliding_windows(df, WINDOW_SIZE)
        X_train_list.append(X_seq)
        Y_train_list.append(Y_hi)

    te_time_freq = test_df[selected_time_freq_cols].values
    te_entropy = test_df[entropy_feats].values if len(entropy_feats) > 0 else np.zeros((len(test_df), 0))
    test_df['HI'] = build_health_indicator(te_time_freq, te_entropy)

    # 测试集仅用于提取完整的真实 HI 曲线供作图验证
    test_hi_full = test_df['HI'].values

    X_train_seq = np.vstack(X_train_list)
    Y_train = np.vstack(Y_train_list)
    print(f"最终训练集张量维度 (1维时间序列预测): {X_train_seq.shape}")

    # ==========================================
    print(f"\n[Step 5 & 6] 启动网络训练...")
    # 借用 X_train_seq 的形状骗过初始化，因为在 train_pipeline 里不再做测试评估
    model_nn, model_xgb, _ = train_hybrid_model(
        X_train_seq, Y_train, X_train_seq, Y_train,
        epochs=EPOCHS_TRANSFORMER, batch_size=BATCH_SIZE,
        use_xgboost=USE_XGBOOST, d_model=D_MODEL, nhead=NHEAD,
        num_layers=NUM_LAYERS, lr=LEARNING_RATE
    )

    # ==========================================
    print("\n[Step 7] 执行前x分钟预测后x分钟的自回归滚动推演 (Autoregressive Rolling Forecast)...")

    # 设定交接点：以测试集前 60% 的时间作为已知历史 (模拟论文里的 Training Set)
    T_known = int(len(test_hi_full) * 0.6)
    steps_to_predict = len(test_hi_full) - T_known

    # 提取已知历史的最后 30 个点，作为预测起点的初始窗口
    current_window = test_hi_full[T_known - WINDOW_SIZE: T_known]
    current_tensor = torch.tensor(current_window, dtype=torch.float32).view(1, WINDOW_SIZE, 1)

    rolling_preds = []
    model_nn.eval()

    with torch.no_grad():
        for _ in range(steps_to_predict):
            # 给定当前窗口，预测下一个时刻的 HI 值
            pred_val = model_nn(current_tensor).item()
            rolling_preds.append(pred_val)

            # 关键步骤：滚动窗口 (去掉最老的一个点，将刚才的预测值补充到最新位置)
            pred_tensor = torch.tensor([[[pred_val]]], dtype=torch.float32)
            current_tensor = torch.cat([current_tensor[:, 1:, :], pred_tensor], dim=1)

    rmse, mae = calculate_metrics(test_hi_full[T_known:], np.array(rolling_preds))
    print(f"--> 未来走势盲测结果: RMSE = {rmse:.4f}, MAE = {mae:.4f}")

    plot_paper_style_prediction(test_hi_full, T_known, np.array(rolling_preds), OUTPUT_DIR)
    print("\n流水线执行完毕！请查看 paper_style_prediction.png")


if __name__ == "__main__":
    main()