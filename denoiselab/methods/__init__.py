"""降噪方法集合。

每个方法都遵循同样的约定：接收 ``(signal, sample_rate)`` 及方法特定参数，
返回同长度的降噪后波形。这样它们可以被 :mod:`denoiselab.pipeline` 统一调度。
"""

from __future__ import annotations
