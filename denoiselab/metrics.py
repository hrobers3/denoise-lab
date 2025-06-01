"""客观评估指标。

这些指标都是"有参考"（intrusive）的：需要同时提供干净参考信号和被评估信号。
全部用 NumPy 实现，不依赖需要编译的 C 扩展，方便离线、跨平台运行。

.. note::
   这里的 STOI / PESQ 是**风格相近的轻量近似**，用于课程实验里横向比较不同方法的
   相对好坏，并不等价于官方 ITU-T P.862 (PESQ) 或原版 STOI 的绝对分数。
"""

from __future__ import annotations

import numpy as np


def _align(reference: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把两个信号截断到相同长度，并转成 float64。"""
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    n = min(len(reference), len(estimate))
    return reference[:n], estimate[:n]


def snr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """全局信噪比（dB）。

    ``SNR = 10·log10( Σ ref² / Σ (ref - est)² )``。
    """
    reference, estimate = _align(reference, estimate)
    signal_power = float(np.sum(reference**2))
    noise_power = float(np.sum((reference - estimate) ** 2)) + 1e-12
    return 10.0 * np.log10(signal_power / noise_power + 1e-12)
