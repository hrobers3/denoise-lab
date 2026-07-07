"""基于非负矩阵分解（NMF）的"学习式"降噪。

这是工具包里唯一带一点"学习"味道的方法，但依然轻量、可离线跑：
先从一段干净语音里学出一组语音的频谱基（``W_speech``），再从一段纯噪声里学出噪声基
（``W_noise``）。推理时把含噪谱在 ``[W_speech, W_noise]`` 上做非负分解，只用语音基
重建的部分作为增强结果。

参考：Smaragdis 等关于监督式 NMF 语音分离的一系列工作。这一版先实现推理骨架，
基的训练放在后续提交里。
"""

from __future__ import annotations

import numpy as np

from ..stft import istft, magphase, stft


def train_bases(
    signal: np.ndarray,
    n_components: int = 16,
    n_iter: int = 100,
    n_fft: int = 512,
    hop_length: int = 128,
    seed: int = 0,
) -> np.ndarray:
    """从一段信号学出 ``(n_freq, n_components)`` 的非负频谱基 W。

    用标准的 KL 散度乘性更新交替更新 W、H，最后返回归一化后的 W。
    通常对干净语音和纯噪声各调用一次，得到 ``w_speech`` 与 ``w_noise``。
    """
    magnitude = np.abs(stft(signal, n_fft=n_fft, hop_length=hop_length))
    n_freq, n_frames = magnitude.shape

    rng = np.random.default_rng(seed)
    w = rng.random((n_freq, n_components)) + 1e-4
    h = rng.random((n_components, n_frames)) + 1e-4
    ones = np.ones_like(magnitude)

    for _ in range(n_iter):
        approx = w @ h + 1e-9
        h *= (w.T @ (magnitude / approx)) / (w.T @ ones + 1e-9)
        approx = w @ h + 1e-9
        w *= ((magnitude / approx) @ h.T) / (ones @ h.T + 1e-9)

    # 按列归一化，让每个基的能量可比。
    w /= np.linalg.norm(w, axis=0, keepdims=True) + 1e-9
    return w


def nmf_denoise(
    signal: np.ndarray,
    sample_rate: int,
    w_speech: np.ndarray,
    w_noise: np.ndarray,
    n_iter: int = 50,
    n_fft: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    """用预先学好的语音 / 噪声基对 ``signal`` 降噪。

    参数
    ----
    w_speech, w_noise:
        形如 ``(n_freq, k)`` 的非负基矩阵，由 :func:`train_bases` 得到。
    n_iter:
        推理阶段固定 W、只更新激活 H 的迭代次数。
    """
    spectrum = stft(signal, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = magphase(spectrum)

    w = np.concatenate([w_speech, w_noise], axis=1)
    ks = w_speech.shape[1]

    rng = np.random.default_rng(0)
    h = rng.random((w.shape[1], magnitude.shape[1])) + 1e-4

    # 固定 W，用乘性更新迭代激活矩阵 H（Kullback-Leibler 散度下）。
    for _ in range(n_iter):
        approx = w @ h + 1e-9
        h *= (w.T @ (magnitude / approx)) / (w.T @ np.ones_like(magnitude) + 1e-9)

    speech_part = w[:, :ks] @ h[:ks]
    total = w @ h + 1e-9
    mask = speech_part / total  # 软维纳式掩码

    clean_spectrum = mask * magnitude * phase
    return istft(clean_spectrum, hop_length=hop_length, length=len(signal))
