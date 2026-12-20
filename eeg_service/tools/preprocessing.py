"""
preprocessing.py - EEG 信号预处理
包含滤波、重采样、去伪迹、ICA 等标准预处理流程
"""
import mne
import numpy as np
from typing import Optional


def preprocess_eeg(raw: mne.io.BaseRaw,
                   l_freq: float = 0.5,
                   h_freq: float = 50.0,
                   notch_freq: Optional[float] = 50.0,
                   target_sfreq: Optional[float] = 256.0) -> mne.io.BaseRaw:
    """
    标准 EEG 预处理流程

    Args:
        raw: 原始 MNE Raw 对象
        l_freq: 带通滤波低截止频率（Hz）
        h_freq: 带通滤波高截止频率（Hz）
        notch_freq: 工频陷波频率（Hz），None 表示不做陷波
        target_sfreq: 目标采样率，None 表示不重采样

    Returns:
        预处理后的 MNE Raw 对象
    """
    raw = raw.copy()

    # 1. 重采样（如果需要）
    current_sfreq = raw.info["sfreq"]
    if target_sfreq is not None and abs(current_sfreq - target_sfreq) > 1:
        raw.resample(target_sfreq, verbose=False)

    # 2. 带通滤波
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)

    # 3. 工频陷波滤波
    if notch_freq is not None:
        raw.notch_filter(freqs=notch_freq, verbose=False)

    return raw


def extract_features(raw: mne.io.BaseRaw,
                     epoch_duration: float = 4.0,
                     overlap: float = 0.5) -> np.ndarray:
    """
    提取 EEG 频段功率特征，用于模型推理

    Args:
        raw: 预处理后的 MNE Raw 对象
        epoch_duration: 分段时长（秒）
        overlap: 重叠比例 [0, 1)

    Returns:
        特征矩阵，shape: (n_epochs, n_channels * n_bands)
    """
    sfreq = raw.info["sfreq"]
    data = raw.get_data()  # (n_channels, n_times)
    n_channels, n_times = data.shape

    # 频段定义
    freq_bands = {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 50),
    }

    step = int(epoch_duration * sfreq * (1 - overlap))
    win_size = int(epoch_duration * sfreq)

    features = []
    for start in range(0, n_times - win_size + 1, step):
        epoch = data[:, start:start + win_size]
        epoch_features = []
        for ch_data in epoch:
            for band_name, (fmin, fmax) in freq_bands.items():
                # 使用 Welch 方法计算功率谱密度
                from scipy.signal import welch
                freqs, psd = welch(ch_data, fs=sfreq, nperseg=min(256, win_size))
                # 提取频段内平均功率
                mask = (freqs >= fmin) & (freqs <= fmax)
                band_power = np.mean(psd[mask]) if mask.any() else 0.0
                epoch_features.append(np.log1p(band_power))  # 对数变换
        features.append(epoch_features)

    return np.array(features, dtype=np.float32)


def compute_band_powers(raw: mne.io.BaseRaw) -> dict:
    """
    计算全段各频带平均功率（用于报告展示）

    Returns:
        {band_name: {ch_name: power_uV2}}
    """
    from scipy.signal import welch

    sfreq = raw.info["sfreq"]
    data = raw.get_data()
    ch_names = raw.info["ch_names"]

    freq_bands = {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 50),
    }

    result = {}
    for band_name, (fmin, fmax) in freq_bands.items():
        result[band_name] = {}
        for i, ch_name in enumerate(ch_names):
            freqs, psd = welch(data[i], fs=sfreq, nperseg=min(256, data.shape[1]))
            mask = (freqs >= fmin) & (freqs <= fmax)
            power = float(np.mean(psd[mask]) * 1e12) if mask.any() else 0.0  # 转换为 pV²/Hz
            result[band_name][ch_name] = round(power, 4)

    return result
