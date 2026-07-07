import numpy as np

from denoiselab.datasets import synth_vowel
from denoiselab.stft import istft, magphase, stft


def test_stft_shapes():
    x = synth_vowel(0.5, 16000)
    spec = stft(x, n_fft=512, hop_length=128)
    assert spec.shape[0] == 512 // 2 + 1
    assert spec.dtype == np.complex128


def test_stft_istft_roundtrip():
    x = synth_vowel(0.5, 16000)
    spec = stft(x)
    recon = istft(spec, length=len(x))
    # 边界受窗影响较大，只比较中间稳定的部分。
    a, b = x[512:-512], recon[512:-512]
    rmse = np.sqrt(np.mean((a - b) ** 2))
    assert rmse < 1e-3


def test_magphase_reconstructs_spectrum():
    x = synth_vowel(0.3, 16000)
    spec = stft(x)
    mag, phase = magphase(spec)
    assert np.allclose(mag * phase, spec, atol=1e-6)
