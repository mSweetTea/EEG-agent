"""
healthMDD.py - 重度抑郁症（MDD）筛查
基于 EEG 频带功率和非对称性特征进行 MDD 检测
"""
import os
import numpy as np
import torch
import torch.nn as nn
from typing import Optional
import mne

from .preprocessing import preprocess_eeg, extract_features, compute_band_powers


class MDDClassifier(nn.Module):
    """MDD 专用分类器，融合频带功率和脑电非对称性特征"""

    def __init__(self, input_dim: int = 100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


def _compute_frontal_asymmetry(band_powers: dict) -> dict:
    """
    计算前额叶 Alpha 非对称性（MDD 的重要生物标记）
    FAA = log(F4_alpha) - log(F3_alpha)
    FAA < 0 通常与抑郁倾向相关
    """
    alpha_powers = band_powers.get("alpha", {})
    f3_alpha = alpha_powers.get("F3", alpha_powers.get("Fp1", 1e-10))
    f4_alpha = alpha_powers.get("F4", alpha_powers.get("Fp2", 1e-10))

    f3_alpha = max(f3_alpha, 1e-10)
    f4_alpha = max(f4_alpha, 1e-10)

    faa = float(np.log(f4_alpha) - np.log(f3_alpha))
    return {
        "F3_alpha": round(f3_alpha, 6),
        "F4_alpha": round(f4_alpha, 6),
        "frontal_alpha_asymmetry": round(faa, 4),
        "faa_interpretation": "左侧额叶活动增强（抑郁倾向）" if faa < -0.1 else "对称或右侧偏强（正常范围）"
    }


def _compute_theta_alpha_ratio(band_powers: dict) -> dict:
    """
    Theta/Alpha 比值（TAR）：MDD 患者 Theta 相对偏高
    """
    results = {}
    theta_powers = band_powers.get("theta", {})
    alpha_powers = band_powers.get("alpha", {})

    for ch in set(list(theta_powers.keys()) + list(alpha_powers.keys())):
        theta = theta_powers.get(ch, 1e-10)
        alpha = alpha_powers.get(ch, 1e-10)
        ratio = (theta + 1e-10) / (alpha + 1e-10)
        results[ch] = round(float(ratio), 4)

    return results


def analyze_mdd(raw: mne.io.BaseRaw,
                model_path: Optional[str] = None) -> dict:
    """
    MDD 抑郁症筛查分析

    Args:
        raw: 已加载的 MNE Raw 对象
        model_path: 模型权重路径

    Returns:
        {
            "prediction": "MDD" | "Healthy",
            "confidence": float,
            "mdd_prob": float,
            "healthy_prob": float,
            "frontal_asymmetry": dict,
            "theta_alpha_ratio": dict,
            "biomarkers_summary": str,
            "clinical_note": str
        }
    """
    raw_proc = preprocess_eeg(raw)

    # 计算频带功率
    band_powers = compute_band_powers(raw_proc)

    # 计算生物标记
    faa = _compute_frontal_asymmetry(band_powers)
    tar = _compute_theta_alpha_ratio(band_powers)

    # 提取特征用于模型推理
    features = extract_features(raw_proc, epoch_duration=4.0)
    n_channels = len(raw_proc.info["ch_names"])

    if len(features) == 0:
        return {
            "prediction": "Unknown",
            "confidence": 0.0,
            "mdd_prob": 0.5,
            "healthy_prob": 0.5,
            "frontal_asymmetry": faa,
            "theta_alpha_ratio": {},
            "biomarkers_summary": "数据不足",
            "clinical_note": "数据时长过短，无法分析"
        }

    # 模型推理
    input_dim = features.shape[1]
    model = MDDClassifier(input_dim=input_dim)

    if model_path and os.path.exists(model_path):
        try:
            state = torch.load(model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        except Exception as e:
            print(f"[警告] 加载 MDD 模型失败: {e}")

    model.eval()
    with torch.no_grad():
        x = torch.FloatTensor(features)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).numpy()

    mean_probs = probs.mean(axis=0)
    mdd_prob = float(mean_probs[1])
    healthy_prob = float(mean_probs[0])

    # 结合生物标记调整
    faa_val = faa["frontal_alpha_asymmetry"]
    avg_tar = np.mean(list(tar.values())) if tar else 1.0

    # 生物标记加权修正（启发式规则）
    bio_score = 0.0
    if faa_val < -0.2:
        bio_score += 0.1  # 额叶非对称性异常
    if avg_tar > 1.5:
        bio_score += 0.1  # Theta/Alpha 偏高

    mdd_prob_adjusted = min(0.95, mdd_prob + bio_score * 0.3)
    healthy_prob_adjusted = 1.0 - mdd_prob_adjusted

    prediction = "MDD" if mdd_prob_adjusted >= 0.5 else "Healthy"
    confidence = max(mdd_prob_adjusted, healthy_prob_adjusted)

    # 生成摘要
    biomarkers_summary = (
        f"前额叶 Alpha 非对称性 FAA={faa_val:.3f}（{'偏低，提示抑郁倾向' if faa_val < -0.1 else '正常范围'}）；"
        f"平均 Theta/Alpha 比 TAR={avg_tar:.2f}（{'偏高，提示抑郁风险' if avg_tar > 1.5 else '正常'}）"
    )

    clinical_note = (
        "本结果仅供参考，不构成临床诊断依据。MDD 诊断需由精神科医师结合临床症状、"
        "量表评估（PHQ-9、HAMD）等综合判断。"
    )

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "mdd_prob": round(mdd_prob_adjusted, 4),
        "healthy_prob": round(healthy_prob_adjusted, 4),
        "frontal_asymmetry": faa,
        "theta_alpha_ratio_sample": {k: v for k, v in list(tar.items())[:5]},
        "avg_theta_alpha_ratio": round(float(avg_tar), 4),
        "biomarkers_summary": biomarkers_summary,
        "clinical_note": clinical_note
    }
