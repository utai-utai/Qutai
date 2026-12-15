<p align="center">
  <img src="assets/figures/logo-adaptive.svg" alt="Qutai" width="240">
</p>

<p align="center">
  <a href="https://pypi.org/project/qutai/"><img src="https://img.shields.io/pypi/v/qutai?label=PyPI&amp;color=007ec6" alt="Qutai version on PyPI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpypi.org%2Fpypi%2Fqutai%2Fjson&amp;query=%24.info.requires_python&amp;label=Python&amp;color=3776ab" alt="Python version required by Qutai"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2c855c" alt="MIT License"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="assets/docs/README.zh-CN.md">简体中文</a> · <a href="assets/docs/README.ja.md">日本語</a>
</p>

# Qutai

Qutai is a lightweight Python SDK for numerical computing, neural networks, and quantum computing. It is built from scratch, has no third-party Python runtime dependencies, and supports CPU, Apple GPU, and NVIDIA CUDA.

[User guide](https://qutai.yaoyuhan.com/en/index.html)

## Installation

Requires **Python 3.14+**.

```bash
pip install qutai
```

## Quick start

Create a tensor from a Python list and call `backward()` to compute its gradient.

```python
from qutai import Tensor

x = Tensor([1, 2, 3], requires_grad=True)
loss = (x * x).sum()
loss.backward()

print(loss.item())     # 14.0
print(x.grad.tolist())  # [2.0, 4.0, 6.0]
```

## Modules

| API | What it covers |
| --- | --- |
| `Tensor`, `Stream`, math functions | Tensor operations, automatic differentiation, and batching |
| [`Categorical`, `Normal`](assets/docs/rl.md) | Discrete and continuous distributions, sampling, log probabilities, and entropy |
| `nn` | Layers, losses, optimizers, and model serialization |
| [`rl`](assets/docs/rl.md) | Replay and rollout buffers, returns, advantages, and losses for REINFORCE, DQN, Double DQN, PPO, and GRPO |
| `lm` | Character-level language modeling, tokenization, and training |
| `generation` | Diffusion, Flow Matching, and DiT |
| `quantum` | Quantum states, gates, circuits, measurement, and QAOA |
| `qnn` | Parameterized quantum circuits and hybrid training |
| `visualization` | Plots, tables, images, network and circuit diagrams, and Bloch spheres |

## Devices

CPU is the default. Pass `device=` when creating a tensor, layer, or model to select a backend. A model places its layers on the same device.

| Device | Requirements | Default real / complex dtype |
| --- | --- | --- |
| `"cpu"` | No extra setup | `float64` / `complex128` |
| `"apple"` | Apple silicon, macOS 13+, and Xcode Command Line Tools | `float32` / `complex64` |
| `"cuda"` | Windows or Linux, NVIDIA driver, and CUDA Toolkit with NVRTC | `float32` / `complex64` |

The Apple backend builds its native bridge on first use.

## Case studies

<img src="assets/figures/case-studies.jpg" alt="A generated galaxy, a QAOA graph cut, two faces with 98 predicted landmarks each, a satellite image, a generated piano roll, an H₂ energy curve from VQE, and an MoE expert-routing heatmap." width="960">

[Galaxy generation](https://qutai.yaoyuhan.com/en/cases/diffusion/flow-galaxy.html) · [QAOA MaxCut](https://qutai.yaoyuhan.com/en/cases/quantum/qaoa-maxcut.html) · [Molecular VQE](https://qutai.yaoyuhan.com/en/cases/quantum/vqe-molecular.html) · [MoE routing](https://qutai.yaoyuhan.com/en/cases/language/lm-moe.html) · [Face landmarks](https://qutai.yaoyuhan.com/en/cases/vision/face-landmarks.html) · [Land-cover classification](https://qutai.yaoyuhan.com/en/cases/quantum/pqc-landcover.html) · [Piano generation](https://qutai.yaoyuhan.com/en/cases/diffusion/flow-piano.html)
