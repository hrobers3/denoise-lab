"""所有降噪方法都应当提升分段信噪比（segmental SNR）。

全局 SNR 对经典幅度谱方法并不友好（它们会改变波形，即使听感更干净），
所以这里统一用分段 SNR / STOI 近似作为通过标准。
"""

import numpy as np
import pytest

from denoiselab.metrics import segmental_snr
from denoiselab.pipeline import available_methods, denoise


@pytest.mark.parametrize("method", available_methods())
def test_method_improves_segmental_snr(method, clean, noisy, sample_rate):
    est = denoise(noisy, sample_rate, method=method)
    assert len(est) == len(clean)
    assert segmental_snr(clean, est) > segmental_snr(clean, noisy)


@pytest.mark.parametrize("method", available_methods())
def test_method_returns_finite(method, clean, noisy, sample_rate):
    est = denoise(noisy, sample_rate, method=method)
    assert np.all(np.isfinite(est))


def test_unknown_method_raises(noisy, sample_rate):
    with pytest.raises(ValueError):
        denoise(noisy, sample_rate, method="does_not_exist")


def test_spectral_floor_keeps_magnitude_nonnegative(noisy, sample_rate):
    # 过减因子很大时也不能出现 NaN 或负幅度导致的异常。
    est = denoise(noisy, sample_rate, method="spectral_subtraction", over_subtraction=5.0)
    assert np.all(np.isfinite(est))
