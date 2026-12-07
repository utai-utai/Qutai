<p align="center">
  <a href="../figures/logo.png#gh-light-mode-only"><img src="../figures/logo.png#gh-light-mode-only" alt="Qutai" width="240"></a>
  <a href="../figures/logo-dark.png#gh-dark-mode-only"><img src="../figures/logo-dark.png#gh-dark-mode-only" alt="Qutai" width="240"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/qutai/"><img src="https://img.shields.io/pypi/v/qutai?label=PyPI&amp;color=007ec6" alt="Qutai 在 PyPI 上的版本"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpypi.org%2Fpypi%2Fqutai%2Fjson&amp;query=%24.info.requires_python&amp;label=Python&amp;color=3776ab" alt="Qutai 所需的 Python 版本"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/License-MIT-2c855c" alt="MIT 许可证"></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <strong>简体中文</strong> · <a href="README.ja.md">日本語</a>
</p>

# Qutai

从零实现的轻量 Python 计算 SDK，涵盖数值计算、神经网络与量子计算。无第三方 Python 运行依赖，支持 CPU、Apple GPU 和 NVIDIA CUDA。

[使用手册](https://qutai.yaoyuhan.com/index.html?lang=zh) · [示例教程](../../examples/README.md)

## 安装

需要 **Python 3.14+**。

```bash
pip install qutai
```

## 快速开始

用普通列表创建 Tensor，完成运算后调用 `backward()` 求导。

```python
from qutai import Tensor

x = Tensor([1, 2, 3], requires_grad=True)
loss = (x * x).sum()
loss.backward()

print(loss.item())     # 14.0
print(x.grad.tolist())  # [2.0, 4.0, 6.0]
```

## 模块

| 入口 | 功能 |
| --- | --- |
| `Tensor`、`Stream` 与数学函数 | 张量运算、自动求导与批次数据流 |
| `nn` | 网络层、损失函数、优化器与模型保存加载 |
| `lm` | 字符语言模型、分词与训练 |
| `generation` | Diffusion、Flow Matching 与 DiT |
| `quantum` | 量子态、量子门、电路、测量与 QAOA |
| `qnn` | 参数化量子电路与量子–经典混合训练 |
| `visualization` | 曲线、表格、图片、网络图、电路图与 Bloch 球 |

## 设备

默认使用 CPU。创建 Tensor、网络层或模型时，可以用 `device=` 选择后端。模型会把各层放到同一设备上。

| 设备 | 运行要求 | 默认精度（实数 / 复数） |
| --- | --- | --- |
| `"cpu"` | 无需额外配置 | `float64` / `complex128` |
| `"apple"` | Apple Silicon、macOS 13+、Xcode Command Line Tools | `float32` / `complex64` |
| `"cuda"` | Windows 或 Linux、NVIDIA 驱动、含 NVRTC 的 CUDA Toolkit | `float32` / `complex64` |

Apple 后端首次使用时会自动编译原生桥接库。

## 实战案例

<img src="../figures/case-studies.jpg" alt="星系生成图、QAOA 图划分、两张脸各 98 个预测关键点、卫星影像、生成的钢琴卷帘图、氢分子 VQE 能量曲线与 MoE 专家路由热力图。" width="960">

[星系生成](https://qutai.yaoyuhan.com/cases/diffusion/flow-galaxy.html?lang=zh) · [QAOA 最大割](https://qutai.yaoyuhan.com/cases/quantum/qaoa-maxcut.html?lang=zh) · [分子 VQE](https://qutai.yaoyuhan.com/cases/quantum/vqe-molecular.html?lang=zh) · [MoE 专家路由](https://qutai.yaoyuhan.com/cases/language/lm-moe.html?lang=zh) · [人脸关键点](https://qutai.yaoyuhan.com/cases/vision/face-landmarks.html?lang=zh) · [遥感地物分类](https://qutai.yaoyuhan.com/cases/quantum/pqc-landcover.html?lang=zh) · [钢琴生成](https://qutai.yaoyuhan.com/cases/diffusion/flow-piano.html?lang=zh)
