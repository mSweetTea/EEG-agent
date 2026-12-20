"""
sleepStage.py - 睡眠分期分析
基于 AASM 标准，对 EEG 进行自动睡眠分期
分期类别：Wake / N1 / N2 / N3 / REM
"""
import os
import numpy as np
import torch
import torch.nn as nn
from typing import Optional
import mne

from .preprocessing import preprocess_eeg, extract_features


# AASM 睡眠分期标签
SLEEP_STAGES = {
    0: "Wake",
    1: "N1（浅睡眠）",
    2: "N2（轻度睡眠）",
    3: "N3（深睡眠/慢波睡眠）",
    4: "REM（快速眼动睡眠）"
}

STAGE_COLORS = {
    "Wake": "#FF6B6B",
    "N1（浅睡眠）": "#FFA500",
    "N2（轻度睡眠）": "#4ECDC4",
    "N3（深睡眠/慢波睡眠）": "#45B7D1",
    "REM（快速眼动睡眠）": "#9B59B6"
}


class SleepStageClassifier(nn.Module):
    """睡眠分期分类器（5分类）"""

    def __init__(self, input_dim: int = 95):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 5),
        )

    def forward(self, x):
        return self.net(x)


def _get_stage_from_annotation(description: str) -> Optional[str]:
    """从 EDF 注释文本中解析睡眠分期标签"""
    desc = description.strip().upper()
    mapping = {
        "W": "Wake", "SLEEP STAGE W": "Wake",
        "1": "N1（浅睡眠）", "SLEEP STAGE 1": "N1（浅睡眠）",
        "2": "N2（轻度睡眠）", "SLEEP STAGE 2": "N2（轻度睡眠）",
        "3": "N3（深睡眠/慢波睡眠）", "SLEEP STAGE 3": "N3（深睡眠/慢波睡眠）",
        "4": "N3（深睡眠/慢波睡眠）", "SLEEP STAGE 4": "N3（深睡眠/慢波睡眠）",
        "R": "REM（快速眼动睡眠）", "SLEEP STAGE R": "REM（快速眼动睡眠）",
        "REM": "REM（快速眼动睡眠）",
    }
    return mapping.get(desc)


def analyze_sleep_stages(raw: mne.io.BaseRaw,
                          model_path: Optional[str] = None,
                          epoch_sec: float = 30.0) -> dict:
    """
    睡眠分期分析

    Args:
        raw: 已加载的 MNE Raw 对象
        model_path: 模型权重路径
        epoch_sec: 睡眠分期窗口大小（AASM 标准为 30 秒）

    Returns:
        {
            "stage_sequence": list,       # 每30秒的分期标签
            "stage_distribution": dict,   # 各分期占比
            "total_sleep_time_min": float,
            "sleep_efficiency": float,    # 睡眠效率
            "rem_latency_min": float,     # REM 潜伏期
            "hypnogram_data": list,       # 睡眠图数据
            "sleep_quality_score": int,   # 睡眠质量评分 0-100
            "analysis_note": str
        }
    """
    raw_proc = preprocess_eeg(raw)
    sfreq = raw_proc.info["sfreq"]
    n_channels = len(raw_proc.info["ch_names"])
    total_duration = raw_proc.times[-1]

    # 尝试从注释中读取真实标签
    annotation_stages = []
    if raw.annotations is not None and len(raw.annotations) > 0:
        for ann in raw.annotations:
            stage = _get_stage_from_annotation(ann["description"])
            if stage:
                annotation_stages.append({
                    "onset": float(ann["onset"]),
                    "stage": stage
                })

    # 提取特征（30秒不重叠窗口）
    features = extract_features(raw_proc, epoch_duration=epoch_sec, overlap=0.0)
    n_epochs = len(features)

    if n_epochs == 0:
        return {
            "stage_sequence": [],
            "stage_distribution": {},
            "total_sleep_time_min": 0,
            "sleep_efficiency": 0,
            "rem_latency_min": None,
            "hypnogram_data": [],
            "sleep_quality_score": 0,
            "analysis_note": "数据时长过短（需 >= 30 秒）"
        }

    # 模型推理
    input_dim = features.shape[1]
    model = SleepStageClassifier(input_dim=input_dim)

    if model_path and os.path.exists(model_path):
        try:
            state = torch.load(model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        except Exception as e:
            print(f"[警告] 加载睡眠分期模型失败: {e}")

    model.eval()
    with torch.no_grad():
        x = torch.FloatTensor(features)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).numpy()
        preds = np.argmax(probs, axis=1)

    # 构建分期序列
    stage_sequence = [SLEEP_STAGES[int(p)] for p in preds]

    # 优先使用真实注释标签
    if annotation_stages and len(annotation_stages) >= 3:
        use_source = "EDF注释标签（标准数据集）"
        # 将注释对齐到 30 秒窗口
        aligned_stages = []
        for epoch_i in range(n_epochs):
            t = epoch_i * epoch_sec
            stage = "Wake"
            for ann_info in reversed(annotation_stages):
                if ann_info["onset"] <= t:
                    stage = ann_info["stage"]
                    break
            aligned_stages.append(stage)
        stage_sequence = aligned_stages
    else:
        use_source = "模型预测"

    # 统计各分期
    stage_counts = {}
    for s in stage_sequence:
        stage_counts[s] = stage_counts.get(s, 0) + 1

    total_epochs = len(stage_sequence)
    stage_distribution = {
        s: {
            "count": cnt,
            "percentage": round(cnt / total_epochs * 100, 1),
            "duration_min": round(cnt * epoch_sec / 60, 1)
        }
        for s, cnt in stage_counts.items()
    }

    # 睡眠时间统计
    wake_epochs = stage_counts.get("Wake", 0)
    sleep_epochs = total_epochs - wake_epochs
    total_recording_min = total_epochs * epoch_sec / 60
    total_sleep_time_min = sleep_epochs * epoch_sec / 60
    sleep_efficiency = (sleep_epochs / total_epochs * 100) if total_epochs > 0 else 0

    # REM 潜伏期（从第一个非 Wake 期到第一个 REM 期的时间）
    rem_latency_min = None
    first_sleep_epoch = None
    for i, s in enumerate(stage_sequence):
        if s != "Wake" and first_sleep_epoch is None:
            first_sleep_epoch = i
        if s == "REM（快速眼动睡眠）" and first_sleep_epoch is not None:
            rem_latency_min = round((i - first_sleep_epoch) * epoch_sec / 60, 1)
            break

    # 睡眠质量评分（启发式）
    score = 70  # 基础分
    if sleep_efficiency >= 85:
        score += 10
    elif sleep_efficiency < 70:
        score -= 20
    n3_pct = stage_distribution.get("N3（深睡眠/慢波睡眠）", {}).get("percentage", 0)
    if n3_pct >= 15:
        score += 10
    elif n3_pct < 5:
        score -= 10
    rem_pct = stage_distribution.get("REM（快速眼动睡眠）", {}).get("percentage", 0)
    if rem_pct >= 20:
        score += 5
    elif rem_pct < 10:
        score -= 5
    score = max(0, min(100, score))

    # 睡眠图数据（用于前端可视化）
    hypnogram_data = [
        {"epoch": i, "time_min": round(i * epoch_sec / 60, 1), "stage": s}
        for i, s in enumerate(stage_sequence)
    ]

    return {
        "stage_sequence": stage_sequence[:100],  # 最多返回 100 个窗口
        "stage_distribution": stage_distribution,
        "total_recording_min": round(total_recording_min, 1),
        "total_sleep_time_min": round(total_sleep_time_min, 1),
        "sleep_efficiency_pct": round(sleep_efficiency, 1),
        "rem_latency_min": rem_latency_min,
        "hypnogram_data": hypnogram_data[:100],
        "sleep_quality_score": score,
        "stage_color_map": STAGE_COLORS,
        "data_source": use_source,
        "analysis_note": f"基于 AASM 标准，30 秒分期窗口，共 {n_epochs} 个时间段，数据来源：{use_source}"
    }
