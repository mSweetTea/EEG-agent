"""
polar.py - 极坐标脑地形图数据
将各通道功率映射到极坐标系，生成脑地形图所需数据
"""
import numpy as np
import mne
from scipy.signal import welch
from typing import Optional


# 标准 10-20 系统通道极坐标位置 (theta, r)
# theta: 角度（度），r: 半径 [0,1]（中心=0, 边缘=1）
CHANNEL_POSITIONS = {
    "Fp1": (-54, 0.92), "Fp2": (54, 0.92),
    "F7": (-90, 0.71), "F3": (-39, 0.50), "Fz": (0, 0.40), "F4": (39, 0.50), "F8": (90, 0.71),
    "T3": (-108, 0.71), "C3": (-54, 0.29), "Cz": (0, 0.0),  "C4": (54, 0.29), "T4": (108, 0.71),
    "T5": (-126, 0.71), "P3": (-54, 0.50), "Pz": (0, 0.40),  "P4": (54, 0.50), "T6": (126, 0.71),
    "O1": (-54, 0.92), "O2": (54, 0.92),
    # 额外常见通道
    "AF3": (-30, 0.71), "AF4": (30, 0.71),
    "FC1": (-18, 0.25), "FC2": (18, 0.25), "FC5": (-72, 0.50), "FC6": (72, 0.50),
    "CP1": (-18, 0.25), "CP2": (18, 0.25), "CP5": (-72, 0.50), "CP6": (72, 0.50),
    "PO3": (-54, 0.71), "PO4": (54, 0.71),
}


def _polar_to_xy(theta_deg: float, r: float) -> tuple:
    """极坐标转笛卡尔坐标 [(-1,1), (-1,1)]"""
    theta_rad = np.deg2rad(theta_deg - 90)  # -90 使 0度朝上
    x = r * np.cos(theta_rad)
    y = r * np.sin(theta_rad)
    return round(float(x), 4), round(float(y), 4)


def get_polar_data(raw: mne.io.BaseRaw,
                   band: str = "alpha") -> dict:
    """
    生成脑地形图所需的极坐标功率数据

    Args:
        raw: MNE Raw 对象
        band: 频带名称（delta/theta/alpha/beta/gamma）

    Returns:
        {
            "band": str,
            "channel_positions": list,  # [{ch, x, y, power, normalized_power}]
            "colormap_range": [min, max],
            "band_description": str
        }
    """
    freq_bands = {
        "delta": (1, 4, "Delta（δ）1-4Hz：深睡眠、高振幅慢波"),
        "theta": (4, 8, "Theta（θ）4-8Hz：困倦、记忆整合"),
        "alpha": (8, 13, "Alpha（α）8-13Hz：放松、闭眼状态，枕叶明显"),
        "beta": (13, 30, "Beta（β）13-30Hz：专注、思考、运动"),
        "gamma": (30, 50, "Gamma（γ）30-50Hz：高级认知加工"),
    }

    if band not in freq_bands:
        band = "alpha"

    fmin, fmax, band_desc = freq_bands[band]
    sfreq = raw.info["sfreq"]
    data = raw.get_data()
    ch_names = raw.info["ch_names"]

    # 计算各通道该频带功率
    channel_powers = {}
    for i, ch in enumerate(ch_names):
        freqs, psd = welch(data[i], fs=sfreq, nperseg=min(int(sfreq * 4), data.shape[1]))
        mask = (freqs >= fmin) & (freqs <= fmax)
        power = float(np.mean(psd[mask])) * 1e12 if mask.any() else 0.0
        channel_powers[ch] = max(0.0, power)

    # 归一化功率
    all_powers = list(channel_powers.values())
    power_min = min(all_powers) if all_powers else 0.0
    power_max = max(all_powers) if all_powers else 1.0
    power_range = power_max - power_min if power_max != power_min else 1.0

    # 构建输出数据
    channel_positions = []
    for ch, power in channel_powers.items():
        # 获取位置（优先精确匹配，再模糊匹配）
        pos = CHANNEL_POSITIONS.get(ch)
        if pos is None:
            # 尝试去除前缀/后缀匹配
            for ref_ch, ref_pos in CHANNEL_POSITIONS.items():
                if ref_ch.lower() in ch.lower() or ch.lower() in ref_ch.lower():
                    pos = ref_pos
                    break
        if pos is None:
            continue  # 无法定位的通道跳过

        theta, r = pos
        x, y = _polar_to_xy(theta, r)
        normalized = round((power - power_min) / power_range, 4) if power_range > 0 else 0.5

        channel_positions.append({
            "channel": ch,
            "x": x,
            "y": y,
            "theta_deg": theta,
            "radius": r,
            "power_uv2": round(power, 6),
            "normalized_power": normalized
        })

    return {
        "band": band,
        "freq_range_hz": [fmin, fmax],
        "band_description": band_desc,
        "channel_positions": channel_positions,
        "colormap_range": [round(power_min, 6), round(power_max, 6)],
        "n_channels_mapped": len(channel_positions),
        "total_channels": len(ch_names)
    }
