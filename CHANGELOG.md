# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)，格式参考
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)。

## [Unreleased]

## [0.3.0]

### 新增
- 监督式 NMF 降噪（`train_bases` + `nmf_denoise`）。
- 可视化模块 `viz`：波形、频谱图、方法对比条形图。
- `denoiselab plot` 子命令。

### 变更
- `datasets` 模块更名为 `mixing`，并把 `synth_vowel` / `white_noise` / `add_noise`
  提到顶层命名空间。
- `StftConfig` 数据类，便于在模块间传递统一的 STFT 参数。

## [0.2.0]

### 新增
- 评估指标：分段 SNR、SI-SDR、对数谱距离、STOI 近似、PESQ 风格综合分。
- `denoise()` / `evaluate()` 高层门面与方法注册表。
- `denoiselab denoise` / `evaluate` 命令行。

### 修复
- 谱减法在大过减因子下夹紧幅度，避免出现负值 / NaN。

## [0.1.0]

### 新增
- STFT / ISTFT（加窗分帧 + WOLA 重叠相加）。
- 四种经典降噪：谱减法、维纳滤波、log-MMSE、频谱噪声门。
- WAV 读写、合成信号与加噪工具、噪声谱估计与能量 VAD。
- 全局 SNR 指标、CI、lint/format/type 配置与测试骨架。

[Unreleased]: https://github.com/hrobers3/denoise-lab/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/hrobers3/denoise-lab/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/hrobers3/denoise-lab/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/hrobers3/denoise-lab/releases/tag/v0.1.0
