import numpy as np
import pytest

from denoiselab.datasets import add_noise, synth_vowel, white_noise


@pytest.fixture
def sample_rate() -> int:
    return 16000


@pytest.fixture
def clean(sample_rate):
    """一段带前导静音的合成语音，便于算法从开头估计噪声。"""
    vowel = synth_vowel(duration=1.0, sample_rate=sample_rate, f0=120.0)
    return np.concatenate([np.zeros(int(0.3 * sample_rate)), vowel])


@pytest.fixture
def noisy(clean):
    noise = white_noise(len(clean), seed=42)
    return add_noise(clean, noise, snr_db=0.0)
