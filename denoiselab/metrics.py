"""客观评估指标。

这些指标都是"有参考"（intrusive）的：需要同时提供干净参考信号和被评估信号。
全部用 NumPy 实现，不依赖需要编译的 C 扩展，方便离线、跨平台运行。

.. note::
   这里的 STOI / PESQ 是**风格相近的轻量近似**，用于课程实验里横向比较不同方法的
   相对好坏，并不等价于官方 ITU-T P.862 (PESQ) 或原版 STOI 的绝对分数。
"""

from __future__ import annotations

import numpy as np

from .stft import stft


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


def segmental_snr(
    reference: np.ndarray,
    estimate: np.ndarray,
    frame_length: int = 256,
    hop_length: int = 128,
    floor_db: float = -10.0,
    ceil_db: float = 35.0,
) -> float:
    """分段信噪比（dB）：逐帧算 SNR 再取平均。

    比全局 SNR 更贴近听感——它不会被少数高能量帧主导。每帧的 SNR 会被裁剪到
    ``[floor_db, ceil_db]``，避免静音帧给出 ±∞。
    """
    reference, estimate = _align(reference, estimate)
    noise = reference - estimate
    n_frames = max(1, 1 + (len(reference) - frame_length) // hop_length)

    seg = []
    for i in range(n_frames):
        start = i * hop_length
        ref_frame = reference[start : start + frame_length]
        noise_frame = noise[start : start + frame_length]
        ref_energy = float(np.sum(ref_frame**2))
        noise_energy = float(np.sum(noise_frame**2)) + 1e-12
        snr_db = 10.0 * np.log10(ref_energy / noise_energy + 1e-12)
        seg.append(np.clip(snr_db, floor_db, ceil_db))
    return float(np.mean(seg))


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """尺度不变信号失真比（SI-SDR，dB）。

    先把参考信号按最优尺度投影到估计信号上，因此对整体音量缩放不敏感：

        α = <est, ref> / <ref, ref>,   SI-SDR = 10·log10( ‖α·ref‖² / ‖est - α·ref‖² )

    参考：Le Roux et al. (2019). *SDR – half-baked or well done?*
    """
    reference, estimate = _align(reference, estimate)
    reference = reference - reference.mean()
    estimate = estimate - estimate.mean()

    alpha = float(np.dot(estimate, reference)) / (float(np.dot(reference, reference)) + 1e-12)
    projection = alpha * reference
    noise = estimate - projection
    ratio = float(np.sum(projection**2)) / (float(np.sum(noise**2)) + 1e-12)
    return 10.0 * np.log10(ratio + 1e-12)


def log_spectral_distance(
    reference: np.ndarray,
    estimate: np.ndarray,
    n_fft: int = 512,
    hop_length: int = 128,
) -> float:
    """对数谱距离（LSD，dB）：两段信号 log 功率谱的均方根差，越小越接近。

    ``LSD = mean_t sqrt( mean_f ( 10·log10 P_ref - 10·log10 P_est )² )``。
    """
    reference, estimate = _align(reference, estimate)
    ref_mag = np.abs(stft(reference, n_fft=n_fft, hop_length=hop_length))
    est_mag = np.abs(stft(estimate, n_fft=n_fft, hop_length=hop_length))

    ref_db = 10.0 * np.log10(ref_mag**2 + 1e-10)
    est_db = 10.0 * np.log10(est_mag**2 + 1e-10)
    per_frame = np.sqrt(np.mean((ref_db - est_db) ** 2, axis=0))
    return float(np.mean(per_frame))


def _third_octave_bands(
    n_fft: int, sample_rate: int, n_bands: int = 15, f_min: float = 150.0
) -> np.ndarray:
    """构造 1/3 倍频程的频带聚合矩阵，形如 ``(n_bands, n_freq)``。"""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    k = np.arange(n_bands)
    centers = f_min * 2.0 ** (k / 3.0)
    low = centers / 2 ** (1 / 6)
    high = centers * 2 ** (1 / 6)
    bands = np.zeros((n_bands, len(freqs)))
    for b in range(n_bands):
        bands[b] = ((freqs >= low[b]) & (freqs < high[b])).astype(np.float64)
    return bands


def stoi_proxy(
    reference: np.ndarray,
    estimate: np.ndarray,
    sample_rate: int,
    n_fft: int = 512,
    hop_length: int = 128,
    n_bands: int = 15,
    seg_frames: int = 30,
) -> float:
    """短时可懂度近似分数，范围约 ``[0, 1]``，越高越可懂。

    仿照 STOI 的核心思想：把频谱分成 1/3 倍频程子带，在若干帧组成的短时段内，
    比较参考与估计的子带包络之间的相关性，再取平均。这是一个**轻量近似**，
    用于横向比较，不等价于原版 STOI。
    """
    reference, estimate = _align(reference, estimate)
    ref_mag = np.abs(stft(reference, n_fft=n_fft, hop_length=hop_length))
    est_mag = np.abs(stft(estimate, n_fft=n_fft, hop_length=hop_length))

    bands = _third_octave_bands(n_fft, sample_rate, n_bands=n_bands)
    ref_band = np.sqrt(bands @ (ref_mag**2) + 1e-12)
    est_band = np.sqrt(bands @ (est_mag**2) + 1e-12)

    n_frames = ref_band.shape[1]
    if n_frames < seg_frames:
        seg_frames = n_frames

    corrs = []
    for m in range(seg_frames, n_frames + 1):
        x = ref_band[:, m - seg_frames : m]
        y = est_band[:, m - seg_frames : m]
        x = x - x.mean(axis=1, keepdims=True)
        y = y - y.mean(axis=1, keepdims=True)
        num = np.sum(x * y, axis=1)
        den = np.sqrt(np.sum(x**2, axis=1) * np.sum(y**2, axis=1)) + 1e-12
        corrs.append(num / den)
    if not corrs:
        return 0.0
    return float(np.clip(np.mean(corrs), 0.0, 1.0))


def pesq_proxy(
    reference: np.ndarray,
    estimate: np.ndarray,
    sample_rate: int,
) -> float:
    """一个 PESQ 风格的综合 MOS 近似分数，范围 ``[1.0, 4.5]``。

    真正的 PESQ (ITU-T P.862) 依赖复杂的感知模型和 C 参考实现，无法纯 Python 复刻。
    这里退而求其次：把三个易算的指标——分段信噪比、对数谱距离、STOI 近似——各自映射到
    ``[0, 1]`` 再加权，最后线性拉伸到类似 MOS 的 ``[1.0, 4.5]`` 区间。

    它**只用于横向比较**"哪种方法/参数更好"，绝对数值不要和官方 PESQ 直接对比。
    """
    seg = segmental_snr(reference, estimate)
    lsd = log_spectral_distance(reference, estimate)
    intel = stoi_proxy(reference, estimate, sample_rate)

    s_snr = np.clip((seg + 10.0) / 40.0, 0.0, 1.0)
    s_lsd = np.clip(1.0 - lsd / 20.0, 0.0, 1.0)
    s_intel = float(intel)

    composite = 0.4 * s_snr + 0.2 * s_lsd + 0.4 * s_intel
    return float(1.0 + 3.5 * composite)
