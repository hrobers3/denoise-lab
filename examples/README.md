# 示例

这里的脚本都是**离线可跑、自带合成数据**的，不需要额外下载语音库。

| 脚本 | 说明 |
| --- | --- |
| `01_spectral_subtraction.py` | 谱减法降噪，打印前后指标 |
| `02_compare_methods.py` | 横向对比所有内置降噪方法 |
| `03_evaluate.py` | 单独演示评估指标的用法 |

运行方式（先装好本包）：

```bash
pip install -e ".[viz]"
python examples/01_spectral_subtraction.py
```
