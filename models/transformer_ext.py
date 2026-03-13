import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x shape: [batch_size, seq_len, d_model]
        return x + self.pe[:, :x.size(1), :]


class TransformerEncoderExtractor(nn.Module):
    def __init__(self, input_dim=17, d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.1,  # 稍微增加 dropout 防止过拟合
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.temp_regressor = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

    def extract_features(self, x):
        """仅提取高维表征，供 Stage 2 的 XGBoost 使用"""
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        out = self.transformer_encoder(x)

        # 【关键修复】：绝对不能用 mean(dim=1) 平均化！
        # 滑动窗口的物理意义是用这段时间的序列去预测“最后一个点”的寿命。
        # 因此，必须直接切片取出序列末端 (索引为 -1) 的表征向量。
        latent_features = out[:, -1, :]  # Shape: (Batch_Size, d_model)

        return latent_features

    def forward(self, x):
        """Stage 1 预训练前向传播"""
        latent_features = self.extract_features(x)
        rul_pred = self.temp_regressor(latent_features)
        return rul_pred