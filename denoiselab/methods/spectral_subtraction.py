"""谱减法（Spectral Subtraction）。

最经典、也最容易理解的单通道降噪：假设 ``含噪 = 干净 + 噪声`` 在幅度谱上近似可加，
于是"从含噪幅度谱里减去估计的噪声幅度谱"，再配上原始相位重建波形。

参考：Boll, S. (1979). *Suppression of acoustic noise in speech using spectral
subtraction.* IEEE TASSP.
"""

from __future__ import annotations

import numpy as np

from ..noise import estimate_noise_psd
from ..stft import istft, magphase, stft


def spectral_subtraction(
    signal: np.ndarray,
    sample_rate: int,
    n_noise_frames: int = 6,
    n_fft: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    """用谱减法对 ``signal`` 降噪，返回同长度波形。

    参数
    ----
    signal:
        含噪波形（一维，``[-1, 1]`` 范围）。
    sample_rate:
        采样率（本方法不直接使用，仅为统一接口保留）。
    n_noise_frames:
        开头用于估计噪声的帧数（假设这段只有噪声）。
    """
    spectrum = stft(signal, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = magphase(spectrum)

    noise_psd = estimate_noise_psd(magnitude, n_noise_frames=n_noise_frames)
    noise_mag = np.sqrt(noise_psd)[:, None]

    clean_mag = magnitude - noise_mag
    clean_mag = np.maximum(clean_mag, 0.0)

    clean_spectrum = clean_mag * phase
    return istft(clean_spectrum, hop_length=hop_length, length=len(signal))
