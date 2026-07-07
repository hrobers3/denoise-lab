import os
import tempfile

import numpy as np

from denoiselab.io import read_wav, write_wav


def test_wav_roundtrip():
    sr = 16000
    x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tone.wav")
        write_wav(path, x, sr)
        y, sr2 = read_wav(path)
    assert sr2 == sr
    assert len(y) == len(x)
    # 16-bit 量化误差应当很小。
    assert np.max(np.abs(x - y)) < 1e-3


def test_write_clips_out_of_range():
    sr = 8000
    x = np.array([2.0, -2.0, 0.0])  # 超出 [-1, 1]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "clip.wav")
        write_wav(path, x, sr)
        y, _ = read_wav(path)
    assert np.all(y <= 1.0) and np.all(y >= -1.0)
