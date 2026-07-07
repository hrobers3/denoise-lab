"""对数谱 MMSE（log-MMSE）语音增强。

Ephraim & Malah (1985) 提出在**对数幅度谱**上做最小均方误差估计，比直接维纳增益
更贴合人耳感知，音乐噪声更少。增益公式里带一个指数积分项 ``E1(v)``：

    G(ξ, γ) = ξ / (1 + ξ) · exp( 0.5 · E1(v) ),   v = ξ / (1 + ξ) · γ

其中 ξ、γ 分别是先验 / 后验信噪比，``E1`` 是指数积分（``scipy.special.exp1``）。

参考：Ephraim, Y., & Malah, D. (1985). *Speech enhancement using a minimum
mean-square error log-spectral amplitude estimator.* IEEE TASSP.
"""

from __future__ import annotations

import numpy as np
from scipy.special import exp1

from ..noise import estimate_noise_psd
from ..stft import istft, magphase, stft


def logmmse(
    signal: np.ndarray,
    sample_rate: int,
    n_noise_frames: int = 6,
    alpha: float = 0.98,
    xi_min_db: float = -25.0,
    n_fft: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    """用 log-MMSE 对 ``signal`` 降噪，返回同长度波形。"""
    spectrum = stft(signal, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = magphase(spectrum)

    noise_psd = estimate_noise_psd(magnitude, n_noise_frames=n_noise_frames)
    power = magnitude**2
    xi_min = 10.0 ** (xi_min_db / 10.0)

    n_freq, n_frames = magnitude.shape
    gain = np.zeros_like(magnitude)
    prev_gain = np.ones(n_freq)
    prev_gamma = np.ones(n_freq)

    for k in range(n_frames):
        gamma = power[:, k] / (noise_psd + 1e-12)
        gamma = np.minimum(gamma, 40.0)  # 限幅，避免个别频点爆掉
        instant = np.maximum(gamma - 1.0, 0.0)
        xi = alpha * (prev_gain**2) * prev_gamma + (1.0 - alpha) * instant
        xi = np.maximum(xi, xi_min)

        v = xi / (1.0 + xi) * gamma
        v = np.clip(v, 1e-6, 500.0)
        g = xi / (1.0 + xi) * np.exp(0.5 * exp1(v))

        gain[:, k] = g
        prev_gain = g
        prev_gamma = gamma

    clean_spectrum = gain * magnitude * phase
    return istft(clean_spectrum, hop_length=hop_length, length=len(signal))
