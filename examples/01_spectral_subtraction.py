"""示例 01：用谱减法给一段合成语音降噪，并打印前后指标。

运行::

    python examples/01_spectral_subtraction.py
"""

import numpy as np

import denoiselab as dl
from denoiselab.datasets import add_noise, synth_vowel, white_noise


def main() -> None:
    sr = 16000
    # 造一段"前面 0.3 秒静音、之后是浊音"的干净信号，方便算法从开头学噪声。
    vowel = synth_vowel(duration=1.0, sample_rate=sr, f0=120.0)
    clean = np.concatenate([np.zeros(int(0.3 * sr)), vowel])

    noisy = add_noise(clean, white_noise(len(clean), seed=2), snr_db=0.0)
    enhanced = dl.denoise(noisy, sr, method="spectral_subtraction", over_subtraction=2.0)

    before = dl.evaluate(clean, noisy, sr)
    after = dl.evaluate(clean, enhanced, sr)

    print("指标         含噪 -> 降噪后")
    for key in ("segmental_snr", "stoi_proxy", "pesq_proxy"):
        print(f"{key:>14}: {before[key]:7.3f} -> {after[key]:7.3f}")


if __name__ == "__main__":
    main()
