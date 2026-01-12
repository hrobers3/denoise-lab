"""示例 02：横向对比所有内置降噪方法在同一段含噪语音上的表现。

运行::

    python examples/02_compare_methods.py
"""

import numpy as np

import denoiselab as dl
from denoiselab.datasets import add_noise, synth_vowel, white_noise


def main() -> None:
    sr = 16000
    vowel = synth_vowel(duration=1.2, sample_rate=sr, f0=140.0)
    clean = np.concatenate([np.zeros(int(0.3 * sr)), vowel])
    noisy = add_noise(clean, white_noise(len(clean), seed=7), snr_db=0.0)

    rows = {"noisy": dl.evaluate(clean, noisy, sr)}
    for method in dl.available_methods():
        est = dl.denoise(noisy, sr, method=method)
        rows[method] = dl.evaluate(clean, est, sr)

    header = f"{'method':>20} | {'segSNR':>7} | {'STOI':>6} | {'PESQ':>6}"
    print(header)
    print("-" * len(header))
    for name, sc in rows.items():
        print(
            f"{name:>20} | {sc['segmental_snr']:7.2f} | "
            f"{sc['stoi_proxy']:6.3f} | {sc['pesq_proxy']:6.2f}"
        )


if __name__ == "__main__":
    main()
