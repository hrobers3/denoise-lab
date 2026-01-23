"""短时傅里叶变换（STFT）及其逆变换。

这是整个工具包的信号处理地基：几乎所有频域降噪方法都先把波形切成
带窗的短帧、做 rFFT，处理完幅度谱后再用重叠相加（overlap-add）拼回波形。

这里刻意用比较朴素的实现（手写分帧 + rFFT），方便初学者对照公式阅读，
而不是直接调用 ``scipy.signal.stft`` 的黑箱。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 默认分析参数：512 点窗、75% 重叠，对语音（8~16 kHz）是常见且稳妥的选择。
DEFAULT_N_FFT = 512
DEFAULT_HOP_LENGTH = 128
DEFAULT_WIN_LENGTH = 512


@dataclass(frozen=True)
class StftConfig:
    """一组 STFT 分析参数，方便在多个模块间传递同一套设置。"""

    n_fft: int = DEFAULT_N_FFT
    hop_length: int = DEFAULT_HOP_LENGTH
    win_length: int = DEFAULT_WIN_LENGTH

    def stft(self, x: np.ndarray) -> np.ndarray:
        return stft(x, self.n_fft, self.hop_length, self.win_length)

    def istft(self, spectrum: np.ndarray, length: int | None = None) -> np.ndarray:
        return istft(spectrum, self.hop_length, self.win_length, length)


def hann_window(win_length: int) -> np.ndarray:
    """返回长度为 ``win_length`` 的周期性 Hann 窗。

    使用 ``sym=False`` 对应的周期窗，便于满足重叠相加的常数重叠相加（COLA）条件。
    """
    n = np.arange(win_length)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / win_length)


def frame_signal(x: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """把一维信号切成形如 ``(n_frames, frame_length)`` 的帧矩阵。

    末尾不足一帧的部分补零。
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("frame_signal 只接受一维信号")
    if len(x) < frame_length:
        x = np.pad(x, (0, frame_length - len(x)))
    n_frames = 1 + (len(x) - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    return x[idx]


def stft(
    x: np.ndarray,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    win_length: int = DEFAULT_WIN_LENGTH,
) -> np.ndarray:
    """计算 STFT，返回形如 ``(n_freq, n_frames)`` 的复数谱。

    ``n_freq = n_fft // 2 + 1``（只保留非负频率，因为输入是实信号）。
    """
    window = hann_window(win_length)
    frames = frame_signal(x, win_length, hop_length)
    if win_length < n_fft:
        pad = n_fft - win_length
        frames = np.pad(frames, ((0, 0), (0, pad)))
    spectrum = np.fft.rfft(frames * window, n=n_fft, axis=1)
    return spectrum.T


def istft(
    spectrum: np.ndarray,
    hop_length: int = DEFAULT_HOP_LENGTH,
    win_length: int = DEFAULT_WIN_LENGTH,
    length: int | None = None,
) -> np.ndarray:
    """STFT 的逆变换，使用加权重叠相加（WOLA）保证近似完美重建。"""
    spectrum = np.asarray(spectrum)
    window = hann_window(win_length)
    frames = np.fft.irfft(spectrum.T, axis=1)[:, :win_length]
    n_frames = frames.shape[0]
    out_len = win_length + hop_length * (n_frames - 1)

    out = np.zeros(out_len, dtype=np.float64)
    norm = np.zeros(out_len, dtype=np.float64)
    for i in range(n_frames):
        start = i * hop_length
        out[start : start + win_length] += frames[i] * window
        norm[start : start + win_length] += window**2

    out = np.where(norm > 1e-8, out / np.maximum(norm, 1e-8), out)
    if length is not None:
        if len(out) < length:
            out = np.pad(out, (0, length - len(out)))
        out = out[:length]
    return out


def magphase(spectrum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把复数谱拆成幅度谱和相位（单位复数）。"""
    magnitude = np.abs(spectrum)
    phase = np.exp(1j * np.angle(spectrum))
    return magnitude, phase
