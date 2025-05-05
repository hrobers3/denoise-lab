"""频谱噪声门（Spectral Gating）。

思路和 Audacity 的降噪、以及 ``noisereduce`` 类似：先从"噪声样本"里统计每个频点的
均值和标准差，得到一条阈值曲线；处理时，含噪谱高于阈值的频点判为"信号"予以保留，
低于阈值的判为"噪声"予以衰减。

这一版是**平稳（stationary）**噪声门：阈值在整段音频里固定不变，实现最简单。
"""

from __future__ import annotations

import numpy as np

from ..stft import istft, magphase, stft


def spectral_gate(
    signal: np.ndarray,
    sample_rate: int,
    n_noise_frames: int = 6,
    n_std_thresh: float = 1.5,
    prop_decrease: float = 1.0,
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
    mask = mask + (1.0 - mask) * (1.0 - prop_decrease)

    clean_spectrum = mask * magnitude * phase
    return istft(clean_spectrum, hop_length=hop_length, length=len(signal))
