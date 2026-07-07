"""WAV 读写工具。

只依赖 ``scipy.io.wavfile``，因此纯 Python、离线可跑，不需要 libsndfile 之类的系统库。
统一把样本转换成 ``[-1, 1]`` 范围的 ``float64`` 单声道，方便后续处理。
"""

from __future__ import annotations

import numpy as np
from scipy.io import wavfile

# 各种整型 PCM 的归一化系数。
_INT_SCALE = {
    np.dtype("int16"): 32768.0,
    np.dtype("int32"): 2147483648.0,
    np.dtype("uint8"): 128.0,  # uint8 需要额外减去中点，见下。
}


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """读取 WAV 文件，返回 ``(signal, sample_rate)``。

    多声道会被下混成单声道；样本转换为 ``[-1, 1]`` 的 float64。
    """
    sr, data = wavfile.read(path)
    signal = _to_float(data)
    if signal.ndim == 2:  # (n_samples, n_channels) -> 单声道
        signal = signal.mean(axis=1)
    return signal, int(sr)


def write_wav(path: str, signal: np.ndarray, sample_rate: int) -> None:
    """把 ``[-1, 1]`` 的浮点信号写成 16-bit PCM WAV。"""
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    wavfile.write(path, int(sample_rate), pcm)


def _to_float(data: np.ndarray) -> np.ndarray:
    """把任意 PCM dtype 转成 ``[-1, 1]`` 的 float64。"""
    if np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float64)
    dtype = data.dtype
    if dtype == np.dtype("uint8"):
        return (data.astype(np.float64) - 128.0) / _INT_SCALE[dtype]
    scale = _INT_SCALE.get(dtype)
    if scale is None:
        raise ValueError(f"不支持的 WAV 数据类型: {dtype}")
    return data.astype(np.float64) / scale
