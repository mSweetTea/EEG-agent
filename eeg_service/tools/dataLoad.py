"""
dataLoad.py - 加载 EDF 格式 EEG 文件
支持标准 EDF/EDF+ 格式，返回 MNE Raw 对象
"""
import os
import mne
import numpy as np


def load_edf(file_path: str) -> mne.io.BaseRaw:
    """
    加载 EDF 格式 EEG 文件

    Args:
        file_path: EDF 文件路径

    Returns:
        MNE Raw 对象

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件格式不支持
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"EDF 文件不存在: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in [".edf", ".bdf", ".gdf"]:
        raise ValueError(f"不支持的文件格式: {ext}，请使用 EDF/BDF/GDF 格式")

    try:
        # preload=True 将数据加载到内存，后续处理更快
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    except Exception as e:
        raise ValueError(f"读取 EDF 文件失败: {str(e)}")

    return raw


def load_synthetic_eeg(duration_sec: float = 30.0, sfreq: float = 256.0,
                       n_channels: int = 19, seed: int = 42) -> mne.io.BaseRaw:
    """
    生成合成 EEG 数据（用于演示/测试，当没有真实 EDF 文件时）

    Args:
        duration_sec: 时长（秒）
        sfreq: 采样率
        n_channels: 通道数
        seed: 随机种子

    Returns:
        MNE RawArray 对象
    """
    np.random.seed(seed)
    n_times = int(duration_sec * sfreq)

    # 标准 10-20 系统通道名（取前 n_channels 个）
    standard_channels = [
        "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
        "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6",
        "Fz", "Cz", "Pz"
    ]
    ch_names = standard_channels[:n_channels]

    # 生成包含各频段成分的合成信号
    times = np.linspace(0, duration_sec, n_times)
    data = np.zeros((n_channels, n_times))

    for i in range(n_channels):
        # Delta (1-4 Hz)
        data[i] += 20e-6 * np.sin(2 * np.pi * 2 * times + np.random.uniform(0, 2 * np.pi))
        # Theta (4-8 Hz)
        data[i] += 10e-6 * np.sin(2 * np.pi * 6 * times + np.random.uniform(0, 2 * np.pi))
        # Alpha (8-13 Hz)
        data[i] += 15e-6 * np.sin(2 * np.pi * 10 * times + np.random.uniform(0, 2 * np.pi))
        # Beta (13-30 Hz)
        data[i] += 5e-6 * np.sin(2 * np.pi * 20 * times + np.random.uniform(0, 2 * np.pi))
        # 噪声
        data[i] += 3e-6 * np.random.randn(n_times)

    ch_types = ["eeg"] * n_channels
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info, verbose=False)

    return raw
