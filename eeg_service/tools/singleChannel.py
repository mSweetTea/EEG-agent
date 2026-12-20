"""
singleChannel.py - 单通道时域/频域分析
提供指定通道的详细波形和功率谱信息
"""
import numpy as np
import mne
from scipy.signal import welch, find_peaks
from typing import Optional


def analyze_single_channel(raw: mne.io.BaseRaw,
                            channel: str,
                            start_sec: float = 0.0,
                            duration_sec: float = 10.0) -> dict:
    """
    单通道详细分析

    Args:
        raw: MNE Raw 对象
        channel: 通道名称（如 "Fp1"）
        start_sec: 分析起始时间（秒）
        duration_sec: 分析时长（秒）

    Returns:
        时域 + 频域完整分析结果
    """
    ch_names = raw.info["ch_names"]
    if channel not in ch_names:
        # 模糊匹配
        matched = [c for c in ch_names if channel.lower() in c.lower()]
        if not matched:
            return {
                "error": f"通道 '{channel}' 不存在，可用通道：{ch_names[:10]}",
                "available_channels": ch_names
            }
        channel = matched[0]

    sfreq = raw.info["sfreq"]
    ch_idx = ch_names.index(channel)

    # 裁剪时间段
    tmin = max(0, start_sec)
    tmax = min(raw.times[-1], tmin + duration_sec)
    raw_crop = raw.copy().crop(tmin=tmin, tmax=tmax)
    data = raw_crop.get_data([ch_idx])[0]  # (n_times,)
    times = raw_crop.times

    # ---- 时域特征 ----
    amplitude_uv = data * 1e6  # 转换为微伏
    time_domain = {
        "mean_uv": round(float(np.mean(amplitude_uv)), 4),
        "std_uv": round(float(np.std(amplitude_uv)), 4),
        "max_uv": round(float(np.max(amplitude_uv)), 4),
        "min_uv": round(float(np.min(amplitude_uv)), 4),
        "peak_to_peak_uv": round(float(np.max(amplitude_uv) - np.min(amplitude_uv)), 4),
        "rms_uv": round(float(np.sqrt(np.mean(amplitude_uv ** 2))), 4),
    }

    # 降采样用于传输（最多 500 个点）
    n_display = min(500, len(amplitude_uv))
    step = max(1, len(amplitude_uv) // n_display)
    waveform_data = {
        "times_sec": [round(float(t), 4) for t in times[::step]],
        "amplitude_uv": [round(float(a), 4) for a in amplitude_uv[::step]],
        "sampling_step": int(step)
    }

    # ---- 频域特征（Welch PSD）----
    nperseg = min(int(sfreq * 4), len(data))
    freqs, psd = welch(data, fs=sfreq, nperseg=nperseg)

    freq_bands = {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 50),
    }

    band_powers = {}
    total_power = 0.0
    for band, (fmin, fmax) in freq_bands.items():
        mask = (freqs >= fmin) & (freqs <= fmax)
        power = float(np.mean(psd[mask])) if mask.any() else 0.0
        band_powers[band] = power
        total_power += power

    # 相对功率（百分比）
    band_power_pct = {
        band: round(pwr / total_power * 100, 2) if total_power > 0 else 0.0
        for band, pwr in band_powers.items()
    }

    # 主频（最大功率对应频率）
    dominant_idx = np.argmax(psd[(freqs >= 1) & (freqs <= 50)])
    dominant_freq = float(freqs[(freqs >= 1) & (freqs <= 50)][dominant_idx])

    # 频谱数据（只取 0-50Hz，降采样）
    mask_50 = freqs <= 50
    psd_data = {
        "freqs_hz": [round(float(f), 2) for f in freqs[mask_50][::2]],
        "psd_uv2_hz": [round(float(p * 1e12), 6) for p in psd[mask_50][::2]]  # 转换为 μV²/Hz
    }

    # 峰值检测（alpha 峰）
    alpha_mask = (freqs >= 8) & (freqs <= 13)
    if alpha_mask.any():
        alpha_psd = psd[alpha_mask]
        alpha_freqs = freqs[alpha_mask]
        peaks, _ = find_peaks(alpha_psd, height=np.mean(alpha_psd))
        if len(peaks) > 0:
            alpha_peak_freq = float(alpha_freqs[peaks[np.argmax(alpha_psd[peaks])]])
        else:
            alpha_peak_freq = float(alpha_freqs[np.argmax(alpha_psd)])
    else:
        alpha_peak_freq = None

    return {
        "channel": channel,
        "analyzed_segment": {"start_sec": tmin, "end_sec": tmax, "duration_sec": round(tmax - tmin, 2)},
        "time_domain": time_domain,
        "waveform_data": waveform_data,
        "band_power_absolute": {k: round(v * 1e12, 6) for k, v in band_powers.items()},
        "band_power_percentage": band_power_pct,
        "dominant_frequency_hz": round(dominant_freq, 2),
        "alpha_peak_frequency_hz": round(alpha_peak_freq, 2) if alpha_peak_freq else None,
        "psd_data": psd_data,
    }
