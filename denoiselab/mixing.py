"""合成测试信号 & 加噪工具。

课程实验里往往没有现成的干净语音 / 噪声对，这里提供几个可复现的合成信号：
- 多谐波的"类元音"信号，粗略模拟浊音的谐波结构；
- 高斯白噪声；
- 按指定 SNR 混合的加噪函数。

所有随机过程都接受 ``seed``，保证实验可复现。
"""

from __future__ import annotations

import numpy as np


def synth_vowel(
    duration: float = 1.0,
    sample_rate: int = 16000,
    f0: float = 120.0,
    n_harmonics: int = 6,
    seed: int | None = 0,
) -> np.ndarray:
    """合成一个带轻微抖动的多谐波信号，近似一个稳态元音。"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sample_rate)) / sample_rate
    signal = np.zeros_like(t)
    for k in range(1, n_harmonics + 1):
        amp = 1.0 / k  # 高次谐波能量递减
        jitter = 1.0 + 0.003 * rng.standard_normal()
        signal += amp * np.sin(2.0 * np.pi * f0 * k * jitter * t)
    # 加一个缓慢的幅度包络，让信号不那么"机械"。
    envelope = 0.6 + 0.4 * np.sin(2.0 * np.pi * 2.0 * t)
    signal *= envelope
    return _normalize(signal)


def white_noise(n_samples: int, seed: int | None = 1) -> np.ndarray:
    """生成零均值单位方差的高斯白噪声。"""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n_samples)


def add_noise(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """按指定 SNR（dB）把噪声叠加到干净信号上。

    噪声会被缩放到目标 SNR；若噪声比信号短，则循环平铺。
    """
    clean = np.asarray(clean, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if len(noise) < len(clean):
        reps = int(np.ceil(len(clean) / len(noise)))
        noise = np.tile(noise, reps)
    noise = noise[: len(clean)]

    clean_power = np.mean(clean**2) + 1e-12
    noise_power = np.mean(noise**2) + 1e-12
    target_noise_power = clean_power / (10.0 ** (snr_db / 10.0))
    noise = noise * np.sqrt(target_noise_power / noise_power)
    return clean + noise


def _normalize(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    """把峰值缩放到 ``peak``，避免后续写文件时削顶。"""
    m = np.max(np.abs(x)) + 1e-12
    return x / m * peak
