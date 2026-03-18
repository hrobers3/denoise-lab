# 架构说明

denoise-lab 刻意保持"扁平、可读、少抽象"，方便初学者顺着代码理解经典单通道降噪的
每一步。整体是一条 **STFT → 频域处理 → ISTFT** 的流水线。

## 模块划分

```
denoiselab/
├── stft.py        # 分帧、加窗、rFFT / 重叠相加逆变换；StftConfig
├── io.py          # WAV 读写（只依赖 scipy.io.wavfile）
├── mixing.py      # 合成语音、白噪声、按 SNR 加噪
├── noise.py       # 噪声谱估计 + 简单能量 VAD
├── metrics.py     # SNR / segSNR / SI-SDR / LSD / STOI 近似 / PESQ 近似
├── methods/       # 各降噪算法，签名统一为 (signal, sample_rate, **kwargs)
│   ├── spectral_subtraction.py
│   ├── wiener.py
│   ├── logmmse.py
│   ├── spectral_gate.py
│   └── nmf.py     # 监督式 NMF（"学习式"增强）
├── pipeline.py    # denoise() / evaluate() 门面，方法注册表 METHODS
├── viz.py         # 波形 / 频谱图 / 指标对比（可选 matplotlib）
└── cli.py         # denoiselab 命令行
```

## 数据流

```
        read_wav
   wav ──────────► signal (float64, [-1,1])
                        │
                        ▼
                stft()  │  加窗分帧 + rFFT
                        ▼
              magnitude, phase
                        │
        ┌───────────────┼────────────────┐
        ▼               ▼                 ▼
  noise.py 估计    methods/* 计算       （相位一般原样保留）
   噪声谱/VAD        增益或掩码
        └───────────────┼────────────────┘
                        ▼
             clean_mag * phase
                        │
                istft() │  irFFT + 重叠相加(WOLA)
                        ▼
                  enhanced signal
                        │
              metrics.py / viz.py
```

## 几个设计约定

1. **统一方法签名**：每个降噪函数都是 `f(signal, sample_rate, **kwargs) -> signal`，
   因此可以在 `pipeline.METHODS` 里注册、被 CLI 和对比示例统一调用。
2. **相位不处理**：经典方法只修改幅度谱，重建时沿用含噪相位——这是入门阶段最常见、
   也足够好的做法。
3. **噪声估计与降噪解耦**：`noise.py` 只负责"噪声长什么样"，各方法自己决定怎么用。
4. **零系统依赖**：只用 numpy + scipy，WAV I/O 走 `scipy.io.wavfile`，保证离线、跨平台。

## 已知取舍

- 默认"开头 N 帧是噪声"的假设简单但脆弱；`logmmse` 用似然比 VAD 做了自适应缓解。
- STOI / PESQ 是近似实现，见 `docs/design-notes.md` 的说明。
