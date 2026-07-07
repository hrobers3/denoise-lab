"""denoiselab —— 语音增强 / 降噪入门工具包。"""

from .io import read_wav, write_wav
from .methods.logmmse import logmmse
from .methods.spectral_gate import spectral_gate
from .methods.spectral_subtraction import spectral_subtraction
from .methods.wiener import wiener_filter
from .metrics import (
    log_spectral_distance,
    pesq_proxy,
    segmental_snr,
    si_sdr,
    snr,
    stoi_proxy,
)
from .mixing import add_noise, synth_vowel, white_noise
from .pipeline import available_methods, denoise, evaluate
from .stft import istft, magphase, stft

__version__ = "0.3.0"

__all__ = [
    # I/O
    "read_wav",
    "write_wav",
    # STFT
    "stft",
    "istft",
    "magphase",
    # 合成数据 / 加噪
    "synth_vowel",
    "white_noise",
    "add_noise",
    # 方法
    "spectral_subtraction",
    "wiener_filter",
    "logmmse",
    "spectral_gate",
    # 指标
    "snr",
    "segmental_snr",
    "si_sdr",
    "log_spectral_distance",
    "stoi_proxy",
    "pesq_proxy",
    # 高层接口
    "denoise",
    "evaluate",
    "available_methods",
    "__version__",
]
