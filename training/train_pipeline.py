import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb
import numpy as np
from models.transformer_ext import TransformerEncoderExtractor


def train_hybrid_model(X_train_seq, Y_train, X_test_seq, Y_test,
                       epochs=50, batch_size=64, use_xgboost=False,
                       d_model=64, nhead=4, num_layers=2, lr=1e-3):
    # 转为 PyTorch Tensor
    X_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
    Y_tensor = torch.tensor(Y_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32)
    Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32)

    actual_input_dim = X_train_seq.shape[-1]
    model = TransformerEncoderExtractor(
        input_dim=actual_input_dim,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers
    )
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    print(f"=== Stage 1: Training Transformer Encoder (Epochs: {epochs}, Batch: {batch_size}) ===")
    dataset_size = X_tensor.size(0)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        # Mini-Batch 训练机制：打乱索引
        indices = torch.randperm(dataset_size)

        for i in range(0, dataset_size, batch_size):
            batch_idx = indices[i:i + batch_size]
            batch_X = X_tensor[batch_idx]
            batch_Y = Y_tensor[batch_idx]

            optimizer.zero_grad()
            preds = model(batch_X)
            loss = criterion(preds, batch_Y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * batch_X.size(0)

        epoch_loss /= dataset_size

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:03d}/{epochs}, Average Loss: {epoch_loss:.4f}")

    # ================= 分支逻辑：是否引入 XGBoost =================
    if not use_xgboost:
        print("=== Stage 2: Inference & Evaluation (Transformer Only) ===")
        model.eval()
        with torch.no_grad():
            # 直接使用 Transformer 自带的临时回归头输出预测值
            final_preds = model(X_test_tensor).numpy()

        rmse = np.sqrt(np.mean((final_preds.flatten() - Y_test.flatten()) ** 2))
        print(f"Final Test RMSE (Transformer Only): {rmse:.4f}")
        return model, None, final_preds

    else:
        print("=== Stage 2: Extracting Latent Features for XGBoost ===")
        model.eval()
        with torch.no_grad():
            train_latent = model.extract_features(X_tensor).numpy()
            test_latent = model.extract_features(X_test_tensor).numpy()

        print("=== Stage 3: Training XGBoost Regressor ===")
        xgb_reg = xgb.XGBRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8
        )
        xgb_reg.fit(train_latent, Y_train.flatten())

        print("=== Stage 4: Inference & Evaluation (Transformer + XGBoost) ===")
        # 保持 shape 统一，转为 (N, 1)
        final_preds = xgb_reg.predict(test_latent).reshape(-1, 1)

        rmse = np.sqrt(np.mean((final_preds.flatten() - Y_test.flatten()) ** 2))
        print(f"Final Test RMSE (Hybrid Model): {rmse:.4f}")

        return model, xgb_reg, final_preds