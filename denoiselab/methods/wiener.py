"""维纳滤波（Wiener Filter）降噪。

在频域对每个频点乘以一个增益 ``G = ξ / (1 + ξ)``，其中 ξ 是先验信噪比
（a priori SNR）。增益在信噪比高的频点接近 1（保留），在信噪比低的频点接近 0
（抑制），因此比硬性的谱减法更平滑。

这一版用 Ephraim & Malah 的"判决引导"（decision-directed）方法估计 ξ：
把上一帧的增益结果与当前帧的瞬时估计做平滑，能显著抑制音乐噪声。
"""

from __future__ import annotations

import numpy as np

from ..noise import estimate_noise_psd
from ..stft import istft, magphase, stft


def wiener_filter(
    signal: np.ndarray,
    sample_rate: int,
    n_noise_frames: int = 6,
    alpha: float = 0.98,
    xi_min_db: float = -25.0,
    n_fft: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    """用维纳滤波对 ``signal`` 降噪，返回同长度波形。

    参数
    ----
    alpha:
        判决引导平滑系数，越接近 1 越平滑（通常 0.98）。
    xi_min_db:
        先验信噪比下限（dB），防止增益过小导致语音失真。
    """
    spectrum = stft(signal, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = magphase(spectrum)

    noise_psd = estimate_noise_psd(magnitude, n_noise_frames=n_noise_frames)[:, None]
    power = magnitude**2
    gamma = power / (noise_psd + 1e-12)

    xi_min = 10.0 ** (xi_min_db / 10.0)
    n_freq, n_frames = magnitude.shape
    gain = np.zeros_like(magnitude)

    # 逐帧递推：ξ_k = α·G_{k-1}^2·γ_{k-1} + (1-α)·max(γ_k-1, 0)
    prev_gain = np.ones(n_freq)
    prev_gamma = np.ones(n_freq)
    for k in range(n_frames):
        instant = np.maximum(gamma[:, k] - 1.0, 0.0)
        xi = alpha * (prev_gain**2) * prev_gamma + (1.0 - alpha) * instant
        xi = np.maximum(xi, xi_min)
        g = xi / (1.0 + xi)
        gain[:, k] = g
        prev_gain = g
        prev_gamma = gamma[:, k]

    clean_spectrum = gain * magnitude * phase
    return istft(clean_spectrum, hop_length=hop_length, length=len(signal))
