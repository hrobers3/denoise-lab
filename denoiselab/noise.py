"""噪声谱估计与一个简单的能量 VAD（语音活动检测）。

经典单通道降噪的关键一步是"估计噪声长什么样"。最朴素、也最常用于入门的做法：
假设录音开头有一小段只有噪声（没有语音），用这几帧的平均功率谱作为噪声估计。

这里还提供一个基于帧能量阈值的粗糙 VAD，用来标注"哪些帧大概是噪声"。
它不追求精确，只是让降噪方法有个"从哪里学噪声"的入口。
"""

from __future__ import annotations

import numpy as np

from .stft import stft


def estimate_noise_psd(
    magnitude: np.ndarray,
    n_noise_frames: int = 6,
) -> np.ndarray:
    """用前 ``n_noise_frames`` 帧估计噪声功率谱密度（每个频点一个值）。

    参数
    ----
    magnitude:
        幅度谱，形如 ``(n_freq, n_frames)``。
    n_noise_frames:
        开头用于估计噪声的帧数。
    """
    if magnitude.ndim != 2:
        raise ValueError("magnitude 需为 (n_freq, n_frames)")
    n = min(n_noise_frames, magnitude.shape[1])
    noise_frames = magnitude[:, :n]
    return np.mean(noise_frames**2, axis=1)


def frame_energy_vad(
    x: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
    threshold_db: float = -40.0,
) -> np.ndarray:
    """基于帧能量的简单 VAD，返回每帧的布尔标记（True=有语音）。

    阈值相对于最强帧能量，单位 dB。
    """
    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    n_frames = max(1, len(x) // frame_len)
    trimmed = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    energy = np.mean(trimmed**2, axis=1) + 1e-12
    energy_db = 10.0 * np.log10(energy / np.max(energy))
    return energy_db > threshold_db


def noise_psd_from_signal(
    x: np.ndarray,
    n_fft: int = 512,
    hop_length: int = 128,
    n_noise_frames: int = 6,
) -> np.ndarray:
    """便捷函数：直接从波形估计噪声功率谱。"""
    spectrum = stft(x, n_fft=n_fft, hop_length=hop_length)
    return estimate_noise_psd(np.abs(spectrum), n_noise_frames=n_noise_frames)
