import numpy as np

from denoiselab.datasets import add_noise, synth_vowel, white_noise
from denoiselab.methods.nmf import nmf_denoise, train_bases
from denoiselab.metrics import segmental_snr


def test_train_bases_shape():
    sr = 16000
    x = synth_vowel(1.0, sr)
    w = train_bases(x, n_components=12, n_iter=30)
    assert w.shape[0] == 512 // 2 + 1
    assert w.shape[1] == 12
    assert np.all(w >= 0)


def test_nmf_denoise_improves_segmental_snr():
    sr = 16000
    vowel = synth_vowel(1.2, sr, f0=130.0)
    clean = np.concatenate([np.zeros(int(0.2 * sr)), vowel])
    noise = white_noise(len(clean), seed=5)

    w_speech = train_bases(vowel, n_components=16, n_iter=60)
    w_noise = train_bases(white_noise(sr, seed=9), n_components=8, n_iter=60)

    noisy = add_noise(clean, noise, snr_db=0.0)
    est = nmf_denoise(noisy, sr, w_speech, w_noise, n_iter=30)

    assert len(est) == len(clean)
    assert segmental_snr(clean, est) > segmental_snr(clean, noisy)
