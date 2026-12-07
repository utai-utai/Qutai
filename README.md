<p align="center"><img src="logo.png" alt="Qutai" width="240"></p>

# Qutai

English · [简体中文](docs/README.zh-CN.md) · [日本語](docs/README.ja.md)

Qutai is a lightweight Python SDK for numerical computing, neural networks, and quantum computing. It is built from scratch, has no third-party Python runtime dependencies, and supports CPU, Apple GPU, and NVIDIA CUDA.

[User guide (Chinese)](https://qutai.yaoyuhan.com) · [Example notebooks (Chinese)](https://github.com/utai-utai/Qutai/blob/main/examples/README.md)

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

## Hybrid training

Put a two-qubit parameterized quantum circuit between two linear layers. One `loss.backward()` call computes gradients for both the classical weights and the quantum circuit parameters.

<img src="assets/hybrid-training.svg" alt="Training MSE from one notebook run, falling from 0.3089 to 0.0045 over 50 epochs" width="620">

[Hybrid training notebook](https://github.com/utai-utai/Qutai/blob/main/examples/quantum/hybrid.ipynb) · [QAOA](https://github.com/utai-utai/Qutai/blob/main/examples/quantum/qaoa.ipynb) · [VQE](https://github.com/utai-utai/Qutai/blob/main/examples/quantum/vqe.ipynb) · [Flow Matching with DiT](https://github.com/utai-utai/Qutai/blob/main/examples/lm/dit.ipynb) · [Language modeling](https://github.com/utai-utai/Qutai/blob/main/examples/lm/language_model.ipynb)

Qutai also supports training Dense and Mixture-of-Experts (MoE) decoders.

## Modules

| API | What it covers |
| --- | --- |
| `Tensor`, `Stream`, math functions | Tensor operations, automatic differentiation, and batching |
| `nn` | Layers, losses, optimizers, and model serialization |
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

## Development

From the repository root:

```bash
python -m pip install -e .
python -m unittest discover -s tests
```
