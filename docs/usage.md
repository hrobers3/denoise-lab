# 使用指南

本页介绍 denoise-lab 的常见用法。所有示例都不依赖外部音频，直接用内置的合成信号即可跑通。

## 安装

```bash
git clone https://github.com/hrobers3/denoise-lab.git
cd denoise-lab
pip install -e ".[viz]"      # viz 额外装 matplotlib，用于画图
```

只想用核心功能（不画图）的话，`pip install -e .` 即可，只依赖 numpy 和 scipy。

## 快速上手

```python
import numpy as np
import denoiselab as dl

sr = 16000
# 造一段带前导静音的合成语音，再按 0 dB 加白噪声
vowel = dl.synth_vowel(duration=1.0, sample_rate=sr)
clean = np.concatenate([np.zeros(int(0.3 * sr)), vowel])
noisy = dl.add_noise(clean, dl.white_noise(len(clean)), snr_db=0.0)

# 降噪：可选 spectral_subtraction / wiener / logmmse / spectral_gate
enhanced = dl.denoise(noisy, sr, method="wiener")

# 评估：一次算出全部指标
print(dl.evaluate(clean, enhanced, sr))
```

> **为什么要有"前导静音"？** 谱减法、维纳滤波、log-MMSE 都假设录音开头有一小段
> **只有噪声**的片段，用它来估计噪声谱。如果你的录音开头就是语音，可以调大
> `n_noise_frames`，或改用会自适应更新噪声的 `logmmse`。

## 选择方法

| 方法 | 关键参数 | 特点 |
| --- | --- | --- |
| `spectral_subtraction` | `over_subtraction`, `spectral_floor` | 最直观；过减因子越大越激进，谱下限抑制音乐噪声 |
| `wiener` | `alpha`, `xi_min_db` | 增益平滑，判决引导估计先验 SNR |
| `logmmse` | `alpha`, `noise_update` | 对数谱 MMSE，自适应更新噪声，通常整体最稳 |
| `spectral_gate` | `n_std_thresh`, `prop_decrease` | 类似 Audacity 降噪，软掩码 |

## 命令行

安装后会得到 `denoiselab` 命令：

```bash
denoiselab denoise noisy.wav -m logmmse -o clean.wav
denoiselab evaluate clean.wav enhanced.wav
denoiselab plot noisy.wav -o noisy.png        # 需要 matplotlib
```

## 评估指标

`dl.evaluate` 返回六个指标：

- `snr` / `segmental_snr`：全局 / 分段信噪比（dB）；
- `si_sdr`：尺度不变信号失真比（dB）；
- `lsd`：对数谱距离（越小越好）；
- `stoi_proxy`：可懂度近似（0~1）；
- `pesq_proxy`：PESQ 风格综合分（1.0~4.5）。

> ⚠️ `stoi_proxy` / `pesq_proxy` 是**轻量近似**，只适合横向比较不同方法/参数，
> 不能与官方 STOI / ITU-T PESQ 的绝对分数直接对比。经典幅度谱降噪常常会让
> **全局 SNR 变差**（波形被改动），但**分段 SNR、可懂度、PESQ 风格分数变好**，
> 这与听感一致，建议以后者为主要参考。
