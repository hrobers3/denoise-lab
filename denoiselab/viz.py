"""可视化：波形、频谱图、指标对比条形图。

依赖 ``matplotlib``（可选依赖，装 ``denoiselab[viz]`` 才有）。函数都接受一个可选的
``ax``，没传就自己新建，方便拼图。所有函数返回 ``matplotlib`` 的 Axes。
"""

from __future__ import annotations

import numpy as np

from .stft import stft


def _lazy_plt():
    """延迟导入 matplotlib，给出友好的报错。"""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("可视化需要 matplotlib，请先 `pip install denoiselab[viz]`") from exc
    return plt


def plot_waveform(signal: np.ndarray, sample_rate: int, ax=None, title: str = "波形"):
    """画出时域波形。"""
    plt = _lazy_plt()
    if ax is None:
        _, ax = plt.subplots()
    t = np.arange(len(signal)) / sample_rate
    ax.plot(t, signal, linewidth=0.6)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("幅度")
    ax.set_title(title)
    return ax


def plot_spectrogram(
    signal: np.ndarray,
    sample_rate: int,
    ax=None,
    n_fft: int = 512,
    hop_length: int = 128,
    title: str = "频谱图",
):
    """画出 dB 频谱图。"""
    plt = _lazy_plt()
    if ax is None:
        _, ax = plt.subplots()
    mag = np.abs(stft(signal, n_fft=n_fft, hop_length=hop_length))
    db = 20.0 * np.log10(mag + 1e-8)
    extent = [0, len(signal) / sample_rate, 0, sample_rate / 2]
    ax.imshow(db, origin="lower", aspect="auto", extent=extent, cmap="magma")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("频率 / Hz")
    ax.set_title(title)
    return ax


def plot_metric_bars(scores: dict[str, dict[str, float]], metric: str, ax=None):
    """对比多个方法在某个指标上的得分。

    ``scores`` 形如 ``{方法名: {指标名: 值}}``。
    """
    plt = _lazy_plt()
    if ax is None:
        _, ax = plt.subplots()
    names = list(scores)
    values = [scores[n][metric] for n in names]
    ax.bar(names, values)
    ax.set_ylabel(metric)
    ax.set_title(f"各方法的 {metric} 对比")
    ax.tick_params(axis="x", rotation=30)
    return ax


def _debug_dump(signal: np.ndarray) -> None:
    """临时调试用：打印信号的一些统计量。"""
    print("min/max/rms:", signal.min(), signal.max(), np.sqrt(np.mean(signal**2)))
