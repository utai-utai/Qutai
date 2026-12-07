<p align="center"><img src="../logo.png" alt="Qutai" width="240"></p>

# Qutai

[English](../README.md) · [简体中文](README.zh-CN.md) · 日本語

Qutai は、数値計算、ニューラルネットワーク、量子計算向けの軽量な Python SDK です。ゼロから実装されており、実行時に外部の Python パッケージを必要としません。CPU、Apple GPU、NVIDIA CUDA に対応しています。

[ユーザーガイド（中国語）](https://qutai.yaoyuhan.com) · [サンプルノートブック（中国語）](../examples/README.md)

## インストール

**Python 3.14 以降**が必要です。

```bash
pip install qutai
```

## クイックスタート

Python のリストからテンソルを作り、`backward()` で勾配を計算します。

```python
from qutai import Tensor

x = Tensor([1, 2, 3], requires_grad=True)
loss = (x * x).sum()
loss.backward()

print(loss.item())     # 14.0
print(x.grad.tolist())  # [2.0, 4.0, 6.0]
```

## 量子・古典ハイブリッド学習

2 つの線形層の間に、2 量子ビットのパラメータ化量子回路を挟みます。`loss.backward()` を 1 回呼び出すと、古典層の重みと量子回路のパラメータの両方の勾配を計算できます。

<img src="../assets/hybrid-training.svg" alt="ノートブックの実行例。50 エポックで訓練 MSE が 0.3089 から 0.0045 に低下" width="620">

[ハイブリッド学習](../examples/quantum/hybrid.ipynb) · [QAOA](../examples/quantum/qaoa.ipynb) · [VQE](../examples/quantum/vqe.ipynb) · [Flow Matching で DiT を学習](../examples/lm/dit.ipynb) · [言語モデル](../examples/lm/language_model.ipynb)

Dense デコーダーと混合エキスパート（MoE）デコーダーの学習にも対応しています。

## モジュール

| API | 主な機能 |
| --- | --- |
| `Tensor`、`Stream`、数学関数 | テンソル演算、自動微分、バッチ処理 |
| `nn` | ネットワーク層、損失関数、オプティマイザー、モデルの保存と読み込み |
| `lm` | 文字単位の言語モデル、トークン化、学習 |
| `generation` | Diffusion、Flow Matching、DiT |
| `quantum` | 量子状態、量子ゲート、量子回路、測定、QAOA |
| `qnn` | パラメータ化量子回路と量子・古典ハイブリッド学習 |
| `visualization` | グラフ、表、画像、ネットワーク図、量子回路図、ブロッホ球 |

## デバイス

既定は CPU です。テンソル、層、モデルを作成するときに `device=` でバックエンドを指定できます。モデル内の層は同じデバイスに配置されます。

| デバイス | 動作要件 | 既定のデータ型（実数 / 複素数） |
| --- | --- | --- |
| `"cpu"` | 追加設定不要 | `float64` / `complex128` |
| `"apple"` | Apple シリコン、macOS 13 以降、Xcode Command Line Tools | `float32` / `complex64` |
| `"cuda"` | Windows または Linux、NVIDIA ドライバー、NVRTC を含む CUDA Toolkit | `float32` / `complex64` |

Apple バックエンドのネイティブブリッジは初回使用時に自動でビルドされます。

## 開発

リポジトリのルートで以下を実行します。

```bash
python -m pip install -e .
python -m unittest discover -s tests
```
