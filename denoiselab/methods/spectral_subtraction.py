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
    over_subtraction: float = 1.5,
    spectral_floor: float = 0.02,
    power: float = 2.0,
    n_fft: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    """用谱减法对 ``signal`` 降噪，返回同长度波形。

    朴素谱减法容易产生"音乐噪声"（随机残留的孤立频点）。两个经典改进：

    - **过减因子** ``over_subtraction`` (α)：多减一点噪声，α>1 更激进；
    - **谱下限** ``spectral_floor`` (β)：把减过头（甚至变负）的地方抬到
      ``β * 噪声`` 而不是直接置零，从而掩盖音乐噪声。

    ``power`` 选择在幅度域（1）还是功率域（2）做减法。

    参数
    ----
    signal:
        含噪波形（一维，``[-1, 1]`` 范围）。
    sample_rate:
        采样率（本方法不直接使用，仅为统一接口保留）。
    n_noise_frames:
        开头用于估计噪声的帧数（假设这段只有噪声）。
    over_subtraction:
        过减因子 α，通常取 1~3。
    spectral_floor:
        谱下限系数 β，通常取 0.005~0.05。
    power:
        1 表示幅度域，2 表示功率域。
    """
    spectrum = stft(signal, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = magphase(spectrum)

    noise_psd = estimate_noise_psd(magnitude, n_noise_frames=n_noise_frames)
    noise_mag = np.sqrt(noise_psd)[:, None]

    sig_p = magnitude**power
    noise_p = (noise_mag) ** power
    clean_p = sig_p - over_subtraction * noise_p

    # 谱下限：低于 β*噪声 的地方用 β*噪声 兜底，避免出现负值和音乐噪声。
    floor_p = (spectral_floor**power) * noise_p
    clean_p = np.maximum(clean_p, floor_p)
    # 再夹一次非负，防止个别频点因浮点误差略小于 0 导致开分数次幂出 nan。
    clean_p = np.maximum(clean_p, 0.0)

    clean_mag = clean_p ** (1.0 / power)
    clean_spectrum = clean_mag * phase
    return istft(clean_spectrum, hop_length=hop_length, length=len(signal))
