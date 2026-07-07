# 安全策略

## 支持的版本

本项目处于早期阶段，仅对最新的 `0.3.x` 提供安全修复。

| 版本 | 是否支持 |
| --- | --- |
| 0.3.x | ✅ |
| < 0.3 | ❌ |

## 报告漏洞

如果你发现了安全问题，请**不要**直接开公开 issue。可以通过 GitHub 的
[Security Advisories](https://github.com/hrobers3/denoise-lab/security/advisories/new)
私下报告，我会尽量在数天内回复。

由于本工具只做离线音频处理、不涉及网络或用户凭据，安全风险面很小；不过依赖库
（numpy / scipy / matplotlib）的问题同样欢迎反馈。
