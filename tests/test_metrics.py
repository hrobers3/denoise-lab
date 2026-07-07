import numpy as np

from denoiselab.metrics import (
    log_spectral_distance,
    pesq_proxy,
    segmental_snr,
    si_sdr,
    snr,
    stoi_proxy,
)


def test_snr_identical_is_high():
    x = np.random.default_rng(0).standard_normal(8000)
    assert snr(x, x) > 100


def test_si_sdr_scale_invariant():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(8000)
    est = x + 0.2 * rng.standard_normal(8000)  # 带一点误差的估计
    # 对估计整体缩放不应改变 SI-SDR。
    assert abs(si_sdr(x, est) - si_sdr(x, 3.0 * est)) < 1e-6


def test_snr_worse_for_more_noise():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(8000)
    a = x + 0.1 * rng.standard_normal(8000)
    b = x + 0.5 * rng.standard_normal(8000)
    assert snr(x, a) > snr(x, b)


def test_segmental_snr_bounded():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(8000)
    val = segmental_snr(x, x)
    assert val <= 35.0 + 1e-6  # 受 ceil_db 限制


def test_lsd_zero_for_identical():
    x = np.random.default_rng(4).standard_normal(8000)
    assert log_spectral_distance(x, x) < 1e-6


def test_stoi_proxy_in_range(clean, noisy, sample_rate):
    val = stoi_proxy(clean, noisy, sample_rate)
    assert 0.0 <= val <= 1.0


def test_pesq_proxy_in_range(clean, noisy, sample_rate):
    val = pesq_proxy(clean, noisy, sample_rate)
    assert 1.0 <= val <= 4.5
