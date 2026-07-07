import os
import tempfile

import numpy as np

from denoiselab.cli import main
from denoiselab.io import write_wav


def _make_wav(path, sr=16000):
    t = np.arange(sr) / sr
    x = 0.3 * np.sin(2 * np.pi * 200 * t)
    write_wav(path, x, sr)


def test_cli_denoise(capsys):
    with tempfile.TemporaryDirectory() as d:
        inp = os.path.join(d, "in.wav")
        out = os.path.join(d, "out.wav")
        _make_wav(inp)
        rc = main(["denoise", inp, "-o", out, "-m", "wiener"])
        assert rc == 0
        assert os.path.exists(out)


def test_cli_evaluate(capsys):
    with tempfile.TemporaryDirectory() as d:
        ref = os.path.join(d, "ref.wav")
        est = os.path.join(d, "est.wav")
        _make_wav(ref)
        _make_wav(est)
        rc = main(["evaluate", ref, est])
        assert rc == 0
    out = capsys.readouterr().out
    assert "snr" in out
