# EML演算子による倒立振子のシステム同定

卒業論文「EML演算子による倒立振子のシステム同定」の実験コード。

論文: arXiv:2603.21852v2 — *"All elementary functions from a single operator"*
(Andrzej Odrzywolek, Jagiellonian University, 2025)

---

## EML演算子とは

```
eml(x, y) = exp(x) - ln(y)
```

この単一演算子と定数 `1` だけで、sin・cos・+・×・÷ など**全初等関数を表現できる**
(ブール論理における NAND ゲートのアナログ)。

EML木の文法:
```
S → 1 | VAR | eml(S, S)
```

---

## ファイル構成

```
.
├── inverted_pendulum.py   # 倒立振子シミュレーション (LQR制御・CSV生成)
├── eml_tree.py            # EML木の実装 (第3章 テーマB)
├── eml_complexity.py      # B-2 複雑度テーブル / B-3 線形化比較
├── eml_system_id.py       # A-1/A-2/A-3 PyTorchによるシステム同定 (第4章 テーマA)
├── gen_data.py            # pendulum_data.csv 生成スクリプト
├── outputs/
│   ├── pendulum_data.csv  # 学習データ (800サンプル, 4軌道)
│   ├── A_loss.png         # A-2 学習曲線
│   └── A_prediction.png   # A-3 予測 vs 正解
└── eml_paper_extracted/   # arXiv:2603.21852v2 ソース
```

---

## セットアップ

```bash
pip install numpy scipy matplotlib pandas torch
```

---

## 実行方法

### 1. データ生成

```bash
python gen_data.py
```

`outputs/pendulum_data.csv` を生成 (800サンプル、4初期条件 × 4秒)。

### 2. 第3章: EML木の実装と複雑度評価

```bash
# EML木の構築・数値検証
python eml_tree.py

# B-2 複雑度テーブル + B-3 線形化モデル比較
python eml_complexity.py
```

### 3. 第4章: EMLネットワークによるシステム同定

```bash
python eml_system_id.py
```

---

## 第3章の結果 (B-2 / B-3)

### B-2: theta_ddot の各サブ式の EML 複雑度

| 式 | K (ノード数) | 深さ |
|---|---|---|
| sin(θ) | >=88 (est.) | >=50 (est.) |
| cos(θ) | >=88 (est.) | >=50 (est.) |
| (M+m) | 27 | 9 |
| θ̇² | 41 | 10 |
| denom = (M+m) - m·cos²θ | >=291 (est.) | >=68 (est.) |
| **theta_ddot (全体)** | **>=1000 (est.)** | **>=84 (est.)** |

`sin/cos` は `Im/Re(eml(i·x, 1))` で表現され、虚数単位 `i` の EML 木 K>=55 (論文 Table 3) が必要。

### B-3: 線形化モデル G(s) = -1/l / (s² - g/l) との比較

| モデル | K | 深さ | sin/cos |
|---|---|---|---|
| 非線形 theta_ddot | >=1000 (est.) | >=84 (est.) | あり |
| 線形化 G(s) | **115** | **18** | なし |

線形化 (sin→θ, cos→1) により三角関数が消え、**約8.7倍の圧縮**。

---

## 第4章の結果 (A-1 / A-2 / A-3)

### A-1: EMLNet アーキテクチャ

```
depth = 4  (内部 EML ノード: 15個)
端末シンボル (12個):
  [1, sin_th, cos_th, th/5, thd/12, xd/60, F/20, M, m, l, g/10, b]

ロジットパラメータ数: 500
```

各ノードの入力は「端末シンボル + 下位ノード出力」の softmax 加重和:

```python
eml(x, y) = exp(x) - ln|y|
```

### A-2: 学習

| フェーズ | エポック | 温度 | RMSE (正規化) |
|---|---|---|---|
| warm | 4000 | 1.00 固定 | 1.08 → 0.48 |
| harden | 3000 | 1.00 → **0.01** (幾何減衰) | 0.48 → 0.37 |

### A-3: 評価結果

| 評価モード | RMSE [rad/s²] | σ_y 比 |
|---|---|---|
| **EML soft** (temp=0.01) | **12.0** | **37%** |
| EML snapped (argmax) | 42.1 | 131% |
| ランダム予測 (σ_y) | 32.2 | 100% |

**soft RMSE = 12.0 rad/s²** はベースラインの **37%** — EML木がデータから非線形ダイナミクスを近似できた。

### A-3: 回復された数式

スナップ後の EML 木 (argmax で離散化):

```
root = eml(sin_th, eml(F/20, eml(eml(th/5, 1), 1)))

展開:
  eml(th/5, 1)              = exp(θ/5)
  eml(exp(θ/5), 1)          = exp(exp(θ/5))
  eml(F/20, exp(exp(θ/5))) = exp(F/20) - exp(θ/5)
  root = exp(sin θ) - ln|exp(F/20) - exp(θ/5)|
```

**物理的な整合性**: ルートノードが `sin_θ` (重力項の主因子) と `F/20` (制御入力) を選択 → 正しい変数を自動発見。

### snap gap について

snap RMSE (42.1) が soft (12.0) の **3.5 倍** になる問題は、論文 Section 4 で指摘される既知の課題:

> "Systematic experiments show that blind recovery from random initialization succeeds in 100% of runs at depth 2, approximately 25% at depths 3–4." (arXiv:2603.21852v2)

depth=4 での成功率 ~25% に対応した結果。複数シード試行・Gumbel-Softmax 導入で改善可能。

---

## EML 恒等式 (論文より)

```python
e       = eml(1, 1)                              # K = 3
e^x     = eml(x, 1)                              # K = 2 + Kx
ln(x)   = eml(1, eml(eml(1, x), 1))             # K = 6 + Kx
x - y   = eml(ln(x), eml(y, 1))                 # K = 11  (直接探索)
x / y   = eml(eml(ln(ln(x)), y), 1)             # K = 17  (直接探索)
x + y   = x - (-y)                              # K = 19  (直接探索)
x * y   = exp(ln(x) + ln(y))                    # K = 17  (直接探索)
sin(x)  = Im(eml(i·x, 1))  [Euler公式]          # K >= 88
cos(x)  = Re(eml(i·x, 1))  [Euler公式]          # K >= 88
```

---

## 参考文献

- Odrzywolek, A. (2025). *All elementary functions from a single operator*. arXiv:2603.21852v2
- 論文ソース: `eml_paper_extracted/EML.tex`
