"""
baseInfo.py - 获取 EEG 数据基本信息
包含患者基本信息、通道信息、采样率、时长等
"""
import mne
import numpy as np


def get_base_info(raw: mne.io.BaseRaw) -> dict:
    """
    提取 EEG 文件的基本元信息

    Args:
        raw: 已加载的 MNE Raw 对象

    Returns:
        包含 EEG 基本信息的字典
    """
    info = raw.info
    ch_names = info["ch_names"]
    sfreq = info["sfreq"]
    n_times = raw.n_times
    duration_sec = n_times / sfreq

    # 尝试读取受试者信息
    subject_info = info.get("subject_info") or {}
    patient_id = subject_info.get("id", "unknown")
    patient_name = subject_info.get("last_name", "unknown")
    birthday = subject_info.get("birthday", None)

    # 通道类型分布
    ch_types = {}
    for ch in info["chs"]:
        kind = mne.io.constants.FIFF.FIFFV_EEG_CH
        t = mne.channel_type(info, info["ch_names"].index(ch["ch_name"]))
        ch_types[t] = ch_types.get(t, 0) + 1

    # 获取注释（事件标记）
    annotations = []
    if raw.annotations is not None:
        for ann in raw.annotations[:10]:  # 只取前 10 个避免过长
            annotations.append({
                "onset": round(float(ann["onset"]), 2),
                "duration": round(float(ann["duration"]), 2),
                "description": ann["description"]
            })

    return {
        "patient_id": str(patient_id),
        "patient_name": str(patient_name),
        "n_channels": len(ch_names),
        "channel_names": ch_names[:20],  # 最多返回 20 个通道名
        "channel_type_summary": ch_types,
        "sampling_rate_hz": float(sfreq),
        "n_samples": int(n_times),
        "duration_seconds": round(duration_sec, 2),
        "duration_minutes": round(duration_sec / 60, 2),
        "annotations_sample": annotations,
        "measurement_date": str(info.get("meas_date", "unknown")),
    }
