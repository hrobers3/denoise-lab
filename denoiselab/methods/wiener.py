"""维纳滤波（Wiener Filter）降噪。

在频域对每个频点乘以一个增益 ``G = ξ / (1 + ξ)``，其中 ξ 是先验信噪比
（a priori SNR）。增益在信噪比高的频点接近 1（保留），在信噪比低的频点接近 0
（抑制），因此比硬性的谱减法更平滑。

这一版用最直接的方式估计 ξ：直接由含噪功率与噪声功率相除得到后验信噪比，
再减 1 得到先验信噪比。后续会换成更稳的"判决引导"（decision-directed）估计。
"""

from __future__ import annotations

import numpy as np

from ..noise import estimate_noise_psd
from ..stft import istft, magphase, stft


def wiener_filter(
    signal: np.ndarray,
    sample_rate: int,
    n_noise_frames: int = 6,
    n_fft: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    """用维纳滤波对 ``signal`` 降噪，返回同长度波形。"""
    spectrum = stft(signal, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = magphase(spectrum)

    noise_psd = estimate_noise_psd(magnitude, n_noise_frames=n_noise_frames)[:, None]
    power = magnitude**2

    # 后验信噪比 γ = |Y|^2 / σ_n^2；先验信噪比 ξ ≈ max(γ - 1, 0)。
    gamma = power / (noise_psd + 1e-12)
    xi = np.maximum(gamma - 1.0, 0.0)

    gain = xi / (1.0 + xi)
    clean_spectrum = gain * magnitude * phase
    return istft(clean_spectrum, hop_length=hop_length, length=len(signal))
