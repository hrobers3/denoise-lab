"""命令行入口：``denoiselab``。

用法示例::

    denoiselab denoise noisy.wav --method wiener -o clean.wav

设计上把每个子命令拆成独立函数，方便测试。
"""

from __future__ import annotations

import argparse

from .io import read_wav, write_wav
from .pipeline import available_methods, denoise, evaluate


def _cmd_denoise(args: argparse.Namespace) -> int:
    signal, sr = read_wav(args.input)
    out = denoise(signal, sr, method=args.method, n_noise_frames=args.noise_frames)
    write_wav(args.output, out, sr)
    print(f"已用 {args.method} 降噪，写入 {args.output}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    reference, sr = read_wav(args.reference)
    estimate, _ = read_wav(args.estimate)
    scores = evaluate(reference, estimate, sr)
    for name, value in scores.items():
        print(f"{name:>14}: {value:8.3f}")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from . import viz  # 延迟导入，避免没装 matplotlib 时影响其它命令

    import matplotlib.pyplot as plt

    signal, sr = read_wav(args.input)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    viz.plot_waveform(signal, sr, ax=ax1)
    viz.plot_spectrogram(signal, sr, ax=ax2)
    fig.tight_layout()
    fig.savefig(args.output, dpi=120)
    print(f"图已保存到 {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="denoiselab", description="语音降噪入门工具包")
    sub = parser.add_subparsers(dest="command", required=True)

    p_denoise = sub.add_parser("denoise", help="对一个 WAV 文件降噪")
    p_denoise.add_argument("input", help="输入的含噪 WAV")
    p_denoise.add_argument("-o", "--output", default="denoised.wav", help="输出 WAV 路径")
    p_denoise.add_argument(
        "-m", "--method", default="logmmse", choices=available_methods(), help="降噪方法"
    )
    p_denoise.add_argument(
        "--noise-frames", type=int, default=6, dest="noise_frames", help="开头用于估计噪声的帧数"
    )
    p_denoise.set_defaults(func=_cmd_denoise)

    p_eval = sub.add_parser("evaluate", help="对比参考与估计信号的各项指标")
    p_eval.add_argument("reference", help="干净参考 WAV")
    p_eval.add_argument("estimate", help="待评估 WAV（降噪结果）")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_plot = sub.add_parser("plot", help="画出波形与频谱图并保存为图片")
    p_plot.add_argument("input", help="输入 WAV")
    p_plot.add_argument("-o", "--output", default="plot.png", help="输出图片路径")
    p_plot.set_defaults(func=_cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
