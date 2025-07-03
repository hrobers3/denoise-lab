"""高层调度接口：按名字选择降噪方法，并一次性算出所有评估指标。

这是给"只想快速试一下"的用户准备的门面（facade），把各个方法和指标模块串起来。
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .methods.logmmse import logmmse
from .methods.spectral_gate import spectral_gate
from .methods.spectral_subtraction import spectral_subtraction
from .methods.wiener import wiener_filter
from .metrics import (
    log_spectral_distance,
    pesq_proxy,
    segmental_snr,
    si_sdr,
    snr,
    stoi_proxy,
)

# 方法名 -> 函数。所有函数签名统一为 (signal, sample_rate, **kwargs)。
METHODS: dict[str, Callable[..., np.ndarray]] = {
    "spectral_subtraction": spectral_subtraction,
    "wiener": wiener_filter,
    "logmmse": logmmse,
    "spectral_gate": spectral_gate,
}


def available_methods() -> list[str]:
    """返回所有可用降噪方法的名字。"""
    return sorted(METHODS)


def denoise(signal: np.ndarray, sample_rate: int, method: str = "logmmse", **kwargs) -> np.ndarray:
    """按名字调用降噪方法。

    参数
    ----
    method:
        :func:`available_methods` 中的一个名字。
    **kwargs:
        透传给具体方法的参数（如 ``over_subtraction``、``alpha`` 等）。
    """
    if method not in METHODS:
        raise ValueError(f"未知方法 {method!r}，可选: {available_methods()}")
    return METHODS[method](signal, sample_rate, **kwargs)


def evaluate(
    reference: np.ndarray,
    estimate: np.ndarray,
    sample_rate: int,
) -> dict[str, float]:
    """一次算出全部指标，返回名字到分数的字典。"""
    return {
        "snr": snr(reference, estimate),
        "segmental_snr": segmental_snr(reference, estimate),
        "si_sdr": si_sdr(reference, estimate),
        "lsd": log_spectral_distance(reference, estimate),
        "stoi_proxy": stoi_proxy(reference, estimate, sample_rate),
        "pesq_proxy": pesq_proxy(reference, estimate, sample_rate),
    }
