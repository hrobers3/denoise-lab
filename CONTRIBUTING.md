# 贡献指南

欢迎任何形式的贡献：修 bug、加方法、补文档、提问题都可以。这是一个面向入门的学习型项目，
所以**清晰易懂**比"高性能"更重要。

## 开发环境

```bash
git clone https://github.com/hrobers3/denoise-lab.git
cd denoise-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## 提交前自查

```bash
ruff check .            # 静态检查
ruff format .           # 自动格式化
mypy                    # 类型检查
pytest                  # 单元测试
```

CI 会在 Python 3.9–3.12 上跑同样的检查，请确保本地先通过。

## 加一个新的降噪方法

1. 在 `denoiselab/methods/` 下新建模块，函数签名保持
   `f(signal, sample_rate, **kwargs) -> np.ndarray`；
2. 在 `denoiselab/pipeline.py` 的 `METHODS` 里注册；
3. 在 `tests/test_methods.py` 里加一条"应提升分段 SNR"的用例；
4. 在 `docs/api-reference.md` 补一行说明。

## 代码风格

- 遵循 ruff 的默认规则（配置见 `ruff.toml`），行宽 100；
- 公开函数写 docstring，注释解释"为什么"而不是"做了什么"；
- 变量名尽量贴近教科书里的符号（`xi`、`gamma`、`gain` 等）。

## 提 issue

用仓库里的模板，尽量附上：采样率、调用的方法与参数、复现代码或音频片段。
