"""最基础的冒烟测试：包能被导入、版本号存在。"""

import denoiselab


def test_package_imports():
    assert denoiselab is not None


def test_has_version():
    assert isinstance(denoiselab.__version__, str)
    assert denoiselab.__version__.count(".") >= 2
