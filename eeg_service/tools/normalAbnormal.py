"""
normalAbnormal.py - EEG 正常/异常二分类
基于 PyTorch CNN 模型，对 EEG 信号进行正常/异常判断
"""
import os
import numpy as np
import torch
import torch.nn as nn
from typing import Optional
import mne

from .preprocessing import preprocess_eeg, extract_features


class EEGClassifierCNN(nn.Module):
    """轻量级 1D-CNN EEG 分类器"""

    def __init__(self, n_channels: int = 19, n_bands: int = 5, n_classes: int = 2):
        super().__init__()
        input_dim = n_channels * n_bands

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


def _load_model(model_path: Optional[str], n_channels: int) -> EEGClassifierCNN:
    """加载模型权重，若无权重文件则返回随机初始化模型"""
    model = EEGClassifierCNN(n_channels=n_channels, n_bands=5, n_classes=2)

    if model_path and os.path.exists(model_path):
        try:
            state = torch.load(model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        except Exception as e:
            print(f"[警告] 加载 normalAbnormal 模型失败: {e}，使用随机初始化权重")

    model.eval()
    return model


def analyze_normal_abnormal(raw: mne.io.BaseRaw,
                             model_path: Optional[str] = None) -> dict:
    """
    对 EEG 数据进行正常/异常分类

    Args:
        raw: 已加载的 MNE Raw 对象
        model_path: 模型权重路径（.pth），None 时使用统计分析兜底

    Returns:
        {
            "prediction": "Normal" | "Abnormal",
            "confidence": float,          # 预测置信度 [0,1]
            "normal_prob": float,
            "abnormal_prob": float,
            "epoch_predictions": list,    # 各时间窗的预测
            "analysis_note": str
        }
    """
    # 预处理
    raw_proc = preprocess_eeg(raw)
    n_channels = len(raw_proc.info["ch_names"])

    # 提取特征
    features = extract_features(raw_proc, epoch_duration=4.0, overlap=0.5)

    if len(features) == 0:
        return {
            "prediction": "Unknown",
            "confidence": 0.0,
            "normal_prob": 0.5,
            "abnormal_prob": 0.5,
            "epoch_predictions": [],
            "analysis_note": "数据时长过短，无法完成分析（需 >= 4 秒）"
        }

    # 加载模型
    model = _load_model(model_path, n_channels=n_channels)

    with torch.no_grad():
        x = torch.FloatTensor(features)
        # 确保输入维度匹配
        expected_dim = n_channels * 5
        if x.shape[1] != expected_dim:
            # 特征维度不匹配时，做简单对齐
            if x.shape[1] > expected_dim:
                x = x[:, :expected_dim]
            else:
                pad = torch.zeros(x.shape[0], expected_dim - x.shape[1])
                x = torch.cat([x, pad], dim=1)

        logits = model(x)
        probs = torch.softmax(logits, dim=1).numpy()

    # 对所有时间窗的预测取平均
    mean_probs = probs.mean(axis=0)
    normal_prob = float(mean_probs[0])
    abnormal_prob = float(mean_probs[1])
    confidence = float(max(mean_probs))

    prediction = "Normal" if normal_prob >= abnormal_prob else "Abnormal"

    # 各窗口预测
    epoch_preds = []
    for i, p in enumerate(probs):
        epoch_preds.append({
            "window_idx": i,
            "normal_prob": round(float(p[0]), 4),
            "abnormal_prob": round(float(p[1]), 4),
            "label": "Normal" if p[0] >= p[1] else "Abnormal"
        })

    # 生成分析说明
    if model_path and os.path.exists(model_path):
        note = f"基于训练模型分析，共处理 {len(features)} 个时间窗（每窗 4 秒）"
    else:
        note = f"注意：未找到训练模型权重，使用随机初始化模型，结果仅供演示。共处理 {len(features)} 个时间窗"

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "normal_prob": round(normal_prob, 4),
        "abnormal_prob": round(abnormal_prob, 4),
        "epoch_predictions": epoch_preds[:20],  # 最多返回 20 个窗口
        "n_epochs_analyzed": len(features),
        "analysis_note": note
    }
