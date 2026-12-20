"""
windowInfo.py - 时间窗统计信息
对 EEG 信号按时间窗统计各通道的基本统计量
"""
import numpy as np
import mne
from scipy.signal import welch
from typing import Optional


def get_window_info(raw: mne.io.BaseRaw,
                    window_sec: float = 10.0,
                    window_idx: int = 0) -> dict:
    """
    获取指定时间窗的 EEG 统计信息

    Args:
        raw: MNE Raw 对象
        window_sec: 时间窗大小（秒）
        window_idx: 窗口索引（从 0 开始）

    Returns:
        {
            "window_idx": int,
            "time_range": dict,
            "channel_stats": dict,     # 各通道统计量
            "global_stats": dict,      # 全局统计量
            "band_power_summary": dict,
        }
    """
    sfreq = raw.info["sfreq"]
    total_duration = raw.times[-1]
    n_windows = int(total_duration / window_sec)

    if window_idx < 0 or window_idx >= n_windows:
        return {
            "error": f"窗口索引 {window_idx} 超出范围（共 {n_windows} 个窗口）",
            "total_windows": n_windows,
            "window_sec": window_sec
        }

    tmin = window_idx * window_sec
    tmax = min(total_duration, tmin + window_sec)

    raw_win = raw.copy().crop(tmin=tmin, tmax=tmax)
    data = raw_win.get_data()  # (n_channels, n_times)
    ch_names = raw_win.info["ch_names"]
    n_channels, n_times = data.shape

    # 各通道统计
    data_uv = data * 1e6
    channel_stats = {}
    for i, ch in enumerate(ch_names[:20]):  # 最多 20 个通道
        channel_stats[ch] = {
            "mean_uv": round(float(np.mean(data_uv[i])), 4),
            "std_uv": round(float(np.std(data_uv[i])), 4),
            "max_uv": round(float(np.max(data_uv[i])), 4),
            "min_uv": round(float(np.min(data_uv[i])), 4),
            "rms_uv": round(float(np.sqrt(np.mean(data_uv[i] ** 2))), 4),
        }

    # 全局统计
    global_stats = {
        "global_mean_uv": round(float(np.mean(data_uv)), 4),
        "global_std_uv": round(float(np.std(data_uv)), 4),
        "max_amplitude_uv": round(float(np.max(np.abs(data_uv))), 4),
        "n_channels": n_channels,
        "n_samples": n_times,
    }

    # 频带功率摘要（对所有通道平均）
    freq_bands = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
    band_summary = {}
    for band, (fmin, fmax) in freq_bands.items():
        powers = []
        for i in range(n_channels):
            freqs, psd = welch(data[i], fs=sfreq, nperseg=min(256, n_times))
            mask = (freqs >= fmin) & (freqs <= fmax)
            if mask.any():
                powers.append(float(np.mean(psd[mask])) * 1e12)
        band_summary[band] = round(float(np.mean(powers)), 6) if powers else 0.0

    return {
        "window_idx": window_idx,
        "total_windows": n_windows,
        "time_range": {"start_sec": tmin, "end_sec": round(tmax, 2)},
        "window_duration_sec": round(tmax - tmin, 2),
        "channel_stats": channel_stats,
        "global_stats": global_stats,
        "band_power_summary_uv2": band_summary,
    }
