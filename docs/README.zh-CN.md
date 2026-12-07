<p align="center"><img src="../logo.png" alt="Qutai" width="240"></p>

# Qutai

[English](../README.md) · 简体中文 · [日本語](README.ja.md)

从零实现的轻量 Python 计算 SDK，涵盖数值计算、神经网络与量子计算。无第三方 Python 运行依赖，支持 CPU、Apple GPU 和 NVIDIA CUDA。

[使用手册](https://qutai.yaoyuhan.com) · [示例教程](../examples/README.md)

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

## 混合训练

在两个线性层之间放入一个双量子比特参数化电路。一次 `loss.backward()` 就能同时计算经典权重和量子电路参数的梯度。

<img src="../assets/hybrid-training.svg" alt="Notebook 一次运行的训练 MSE，在 50 轮内从 0.3089 降到 0.0045" width="620">

[混合训练](../examples/quantum/hybrid.ipynb) · [QAOA](../examples/quantum/qaoa.ipynb) · [VQE](../examples/quantum/vqe.ipynb) · [用 Flow Matching 训练 DiT](../examples/lm/dit.ipynb) · [语言模型](../examples/lm/language_model.ipynb)

Qutai 也支持训练 Dense 和混合专家（MoE）解码器。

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

## 源码开发

在项目根目录执行以下命令。

```bash
python -m pip install -e .
python -m unittest discover -s tests
```
