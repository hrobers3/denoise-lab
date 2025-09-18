"""示例 03：单独演示评估指标的用法。

对比"原样不动"和"轻度低通滤波"两种处理，观察各指标的变化方向。

运行::

    python examples/03_evaluate.py
"""

import numpy as np
from scipy.signal import butter, sosfilt

import denoiselab as dl
from denoiselab.datasets import add_noise, synth_vowel, white_noise


def main() -> None:
    sr = 16000
    clean = synth_vowel(duration=1.0, sample_rate=sr, f0=110.0)
    noisy = add_noise(clean, white_noise(len(clean), seed=3), snr_db=5.0)

    # 一个粗糙的低通，作为"某种处理"的占位。
    sos = butter(4, 3000, btype="low", fs=sr, output="sos")
    lowpassed = sosfilt(sos, noisy)

    print("== 含噪信号 ==")
    for k, v in dl.evaluate(clean, noisy, sr).items():
        print(f"  {k:>14}: {v:8.3f}")

    print("== 低通之后 ==")
    for k, v in dl.evaluate(clean, np.asarray(lowpassed), sr).items():
        print(f"  {k:>14}: {v:8.3f}")


if __name__ == "__main__":
    main()
