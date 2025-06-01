"""频谱噪声门（Spectral Gating）。

思路和 Audacity 的降噪、以及 ``noisereduce`` 类似：先从"噪声样本"里统计每个频点的
均值和标准差，得到一条阈值曲线；处理时，含噪谱高于阈值的频点判为"信号"予以保留，
低于阈值的判为"噪声"予以衰减。

这一版是**平稳（stationary）**噪声门：阈值在整段音频里固定不变，实现最简单。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from ..stft import istft, magphase, stft


def spectral_gate(
    signal: np.ndarray,
    sample_rate: int,
    n_noise_frames: int = 6,
    n_std_thresh: float = 1.5,
    prop_decrease: float = 1.0,
    smooth_freq: int = 3,
    smooth_time: int = 3,
    n_fft: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    """用平稳频谱噪声门对 ``signal`` 降噪。

    参数
    ----
    n_std_thresh:
        阈值 = 噪声均值 + ``n_std_thresh`` × 噪声标准差（都在 dB 域统计）。
    prop_decrease:
        对被判为噪声的频点，衰减的比例，1.0 表示完全静音、0.0 表示不动。
    smooth_freq, smooth_time:
        对 0/1 掩码在频率 / 时间方向做均值平滑的核大小。硬掩码会产生"音乐噪声"，
        平滑成软掩码后边界更自然。设为 1 表示不平滑。
    """
    spectrum = stft(signal, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = magphase(spectrum)

    db = 20.0 * np.log10(magnitude + 1e-8)
    noise_db = db[:, :n_noise_frames]
    noise_mean = noise_db.mean(axis=1, keepdims=True)
    noise_std = noise_db.std(axis=1, keepdims=True)
    threshold = noise_mean + n_std_thresh * noise_std

    # 高于阈值 -> 保留(1)，低于阈值 -> 衰减。
    mask = (db >= threshold).astype(np.float64)
    if smooth_freq > 1 or smooth_time > 1:
        mask = uniform_filter(mask, size=(smooth_freq, smooth_time), mode="nearest")
    mask = mask + (1.0 - mask) * (1.0 - prop_decrease)

    clean_spectrum = mask * magnitude * phase
    return istft(clean_spectrum, hop_length=hop_length, length=len(signal))
