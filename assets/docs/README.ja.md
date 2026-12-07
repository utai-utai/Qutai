<p align="center">
  <a href="../figures/logo.png#gh-light-mode-only"><img src="../figures/logo.png#gh-light-mode-only" alt="Qutai" width="240"></a>
  <a href="../figures/logo-dark.png#gh-dark-mode-only"><img src="../figures/logo-dark.png#gh-dark-mode-only" alt="Qutai" width="240"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/qutai/"><img src="https://img.shields.io/pypi/v/qutai?label=PyPI&amp;color=007ec6" alt="PyPI 上の Qutai のバージョン"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpypi.org%2Fpypi%2Fqutai%2Fjson&amp;query=%24.info.requires_python&amp;label=Python&amp;color=3776ab" alt="Qutai が必要とする Python のバージョン"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/License-MIT-2c855c" alt="MIT ライセンス"></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <strong>日本語</strong>
</p>

# Qutai

Qutai は、数値計算、ニューラルネットワーク、量子計算向けの軽量な Python SDK です。ゼロから実装されており、実行時に外部の Python パッケージを必要としません。CPU、Apple GPU、NVIDIA CUDA に対応しています。

[ユーザーガイド](https://qutai.yaoyuhan.com/ja/index.html)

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

## 実践例

<img src="../figures/case-studies.jpg" alt="銀河の生成例、QAOA のグラフ分割、2 人の顔に各 98 点のランドマークを推定した画像、衛星画像、生成されたピアノロール、水素分子の VQE エネルギー曲線、MoE のエキスパートルーティングを示すヒートマップ。" width="960">

[銀河画像の生成](https://qutai.yaoyuhan.com/ja/cases/diffusion/flow-galaxy.html) · [QAOA による最大カット](https://qutai.yaoyuhan.com/ja/cases/quantum/qaoa-maxcut.html) · [分子 VQE](https://qutai.yaoyuhan.com/ja/cases/quantum/vqe-molecular.html) · [MoE ルーティング](https://qutai.yaoyuhan.com/ja/cases/language/lm-moe.html) · [顔のランドマーク](https://qutai.yaoyuhan.com/ja/cases/vision/face-landmarks.html) · [土地被覆分類](https://qutai.yaoyuhan.com/ja/cases/quantum/pqc-landcover.html) · [ピアノ曲の生成](https://qutai.yaoyuhan.com/ja/cases/diffusion/flow-piano.html)
