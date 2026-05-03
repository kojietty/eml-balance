"""
EML木 (Exp-Minus-Log Tree) による theta_ddot の表現
====================================================
論文: arXiv:2603.21852v2
  "All elementary functions from a single operator"
  Andrzej Odrzywolek (Jagiellonian University, 2025)

EML演算子の定義:
  eml(x, y) = exp(x) - ln(y)

EML木の文法 (context-free grammar):
  S → 1 | VAR | eml(S, S)

すべての内部ノードが同じ演算子 eml を持つ二分木。
NAND ゲートが全ブール演算を生成するように、
eml と定数 1 だけで全初等関数を表現できる。

論文の既知の恒等式 (K = ノード総数, Mathematica LeafCount 相当):
  e           = eml(1, 1)                              K = 3
  e^x         = eml(x, 1)                              K = 2 + Kx
  ln(x)       = eml(1, eml(eml(1, x), 1))             K = 6 + Kx
  x − y       = eml(ln(x), eml(y, 1))                 K = 9 + Kx + Ky  (直接探索: K=11)
  x / y       = eml(eml(ln(ln(x)), y), 1)             K = 15 + Kx + Ky (直接探索: K=17)
  0           = ln(1) を EML 展開                      K = 7
  −∞          = ln(0) を EML 展開 (IEEE754 で有効)    K = 13
  −x          = eml(−∞, e^x)  [exp(−∞)=0]            K = 16 + Kx (直接探索: K=15)
  x + y       = x − (−y)                              K = 25 + Kx + Ky (直接探索: K=19)
  x × y       = exp(ln(x) + ln(y))                    (直接探索: K=17)
  sin(x)      = Im(eml(i*x, 1)) [Euler 公式]          K >= 88  (i の K>=55)
  cos(x)      = Re(eml(i*x, 1)) [Euler 公式]          K >= 88

注: 本実装の +/× は非最短だが正しい。sin/cos は短縮ノードとして
    実装し、評価時は複素指数 exp(i*x) の実部/虚部を返す。

対象式 (inverted_pendulum.py の pendulum_rhs より):
  denom      = (M+m) − m*cos²(θ)
  theta_ddot = [(M+m)*g*sin(θ) − cos(θ)*(F + m*l*θ̇²*sin(θ) − b*ẋ)]
               / [l * denom]
"""

from __future__ import annotations
import math
import numpy as np                      # ln(0)=-inf, exp(-inf)=0 の IEEE754 処理に使用


# ============================================================
# ノード型
# ============================================================

class EMLNode:
    """
    EML 木の内部ノード (唯一の演算子)。
      eml(left, right) = exp(left) − ln(right)
    複素数域で評価する。
    """

    def __init__(self, left, right, label: str | None = None):
        self.left  = left
        self.right = right
        self.label = label   # どの演算に対応するかの注記 (表示用)

    @property
    def K(self) -> int | None:
        """ノード総数 K"""
        lk = self.left.K
        rk = self.right.K
        if lk is None or rk is None:
            return None
        return 1 + lk + rk

    @property
    def depth(self) -> int | None:
        """木の深さ (根から最遠葉までのエッジ数)"""
        ld = self.left.depth
        rd = self.right.depth
        if ld is None or rd is None:
            return None
        return 1 + max(ld, rd)

    def eval(self, env: dict) -> complex:
        lv = self.left.eval(env)
        rv = self.right.eval(env)
        # numpy の複素演算で ln(0)=-inf, exp(-inf)=0 を正しく扱う
        return np.exp(lv) - np.log(rv)

    def to_str(self, indent: int = 0) -> str:
        pad = "  " * indent
        lbl = f"  [{self.label}]" if self.label else ""
        return (f"{pad}eml{lbl}\n"
                f"{self.left.to_str(indent + 1)}\n"
                f"{self.right.to_str(indent + 1)}")

    def __repr__(self) -> str:
        return self.to_str()


class One:
    """Terminal: 定数 1"""
    K     = 1
    depth = 0

    def eval(self, _env: dict) -> complex:
        return complex(1.0)

    def to_str(self, indent: int = 0) -> str:
        return "  " * indent + "1"


class Var:
    """Terminal: 変数またはパラメータ (env から値を参照)"""
    K     = 1
    depth = 0

    def __init__(self, name: str):
        self.name = name

    def eval(self, env: dict) -> complex:
        if self.name not in env:
            raise KeyError(f"変数 '{self.name}' が env にありません")
        return complex(env[self.name])

    def to_str(self, indent: int = 0) -> str:
        return "  " * indent + self.name


# ============================================================
# ビルダー関数 ── 論文の恒等式に基づいて EML 木を構築
# ============================================================

def ONE()           -> One:       return One()
def VAR(name: str)  -> Var:       return Var(name)
def EML(l, r, label=None) -> EMLNode:
    return EMLNode(l, r, label)


# ---------- 基本プリミティブ ----------

def EXP(x) -> EMLNode:
    """e^x = eml(x, 1)   [K = 2 + Kx]"""
    return EML(x, ONE(), "exp")

def LN(x) -> EMLNode:
    """ln(x) = eml(1, eml(eml(1, x), 1))   [K = 6 + Kx]

    検証:
      eml(1, x)          = e − ln(x)
      eml(e−ln(x), 1)   = exp(e−ln(x)) = e^e / x
      eml(1, e^e/x)     = e − ln(e^e/x) = e − (e − ln(x)) = ln(x)  ✓
    """
    return EML(ONE(), EML(EML(ONE(), x), ONE()), "ln")


# ---------- 定数の EML 表現 ----------

def ZERO() -> EMLNode:
    """0 = ln(1) = eml(1, eml(eml(1,1), 1))   [K = 7]"""
    return LN(ONE())

def NEG_INF() -> EMLNode:
    """−∞ = ln(0)   [K = 13]

    IEEE754 規格では ln(0) = −∞ かつ exp(−∞) = 0 が成立。
    numpy の複素演算でこれを正しく処理する。
    """
    return LN(ZERO())


# ---------- 算術演算 ----------

def NEG(x) -> EMLNode:
    """−x = eml(−∞, e^x)   [K = 16 + Kx]

    exp(−∞) − ln(e^x) = 0 − x = −x  ✓

    論文 Table 3 の直接探索では K=15 の最短式が存在するが、
    本実装は K=16+Kx (非最短, 正しい)。
    """
    return EML(NEG_INF(), EXP(x), "neg")

def SUB(a, b) -> EMLNode:
    """a − b = eml(ln(a), eml(b, 1))   [K = 9 + Ka + Kb]

    exp(ln(a)) − ln(e^b) = a − b  ✓  (直接探索: K=11)
    """
    return EML(LN(a), EXP(b), "sub")

def DIV(a, b) -> EMLNode:
    """a / b = eml(eml(ln(ln(a)), b), 1)   [K = 15 + Ka + Kb]

    eml(ln(ln(a)), b) = exp(ln(ln(a))) − ln(b) = ln(a) − ln(b)
    eml(ln(a)−ln(b), 1) = exp(ln(a)−ln(b)) = a/b  ✓

    複素数域での演算が必要 (a<1 では ln(a)<0, ln(ln(a)) が複素数になる)。
    結果の実部が正しい実数値を与える (複素中間値は相殺)。
    論文直接探索: K=17 (Ka=Kb=1 のとき本実装と一致)。
    """
    return EML(EML(LN(LN(a)), b), ONE(), "div")

def ADD(a, b) -> EMLNode:
    """a + b = a − (−b)   [K = 25 + Ka + Kb]

    論文直接探索: K=19。本実装は非最短だが正しい。
    """
    return SUB(a, NEG(b))

def MUL(a, b) -> EMLNode:
    """a × b = exp(ln(a) + ln(b)) = exp(ln(a) − (−ln(b)))   [K ≈ 39 + Ka + Kb]

    論文直接探索: K=17。本実装は非最短だが正しい。
    """
    return EXP(ADD(LN(a), LN(b)))

def SQ(x) -> EMLNode:
    """x² = x × x"""
    return MUL(x, x)


# ---------- 三角関数: Euler の公式を使う短縮ノード ----------
#
# cos(x) = Re(e^(ix)) = Re(eml(i*x, 1))
# sin(x) = Im(e^(ix)) = Im(eml(i*x, 1))
#
# i (虚数単位) の EML 木は K>=55 (論文 Table 3 直接探索)。
# i*x の積まで展開すると K>=86+Kx となる。
# ここでは sin/cos を「短縮ノード」として実装し、
#   - 評価時は numpy.exp(1j * x_val) の実部/虚部を返す
#   - 表示時は eml(i*x, 1) の Im/Re として表記
# 完全展開は i の EML 木と MUL を組み合わせた深い木になる。

class _TrigNode:
    """sin/cos の短縮ノード: Im/Re(eml(i*x, 1)) を表す"""
    K     = None   # 完全展開では K >= 88
    depth = None   # 完全展開では depth >= 50 (i の EML 木の深さによる)

    def __init__(self, func: str, x):
        assert func in ("sin", "cos")
        self.func = func
        self.x    = x

    def eval(self, env: dict) -> complex:
        x_val = float(self.x.eval(env).real)
        # eml(i*x, 1) = exp(i*x) − ln(1) = exp(i*x)
        val = np.exp(1j * x_val)
        return complex(val.imag if self.func == "sin" else val.real)

    def to_str(self, indent: int = 0) -> str:
        pad = "  " * indent
        func_str = (f"Im" if self.func == "sin" else "Re")
        return (f"{pad}{self.func} [={func_str}(eml(i*x, 1));  EML展開 K>=88]\n"
                f"{self.x.to_str(indent + 1)}")

    @property
    def label(self) -> str:
        return self.func


def SIN(x) -> _TrigNode:
    """sin(x) = Im(eml(i*x, 1))   [完全展開 K>=88]"""
    return _TrigNode("sin", x)

def COS(x) -> _TrigNode:
    """cos(x) = Re(eml(i*x, 1))   [完全展開 K>=88]"""
    return _TrigNode("cos", x)


# ============================================================
# theta_ddot の EML 木を構築
# ============================================================

def build_theta_ddot_tree():
    """
    theta_ddot の EML 木を構築して返す。

    対象式 (inverted_pendulum.py の pendulum_rhs より):
      denom      = (M+m) − m*cos²(θ)
      theta_ddot = [(M+m)*g*sin(θ) − cos(θ)*(F + m*l*θ̇²*sin(θ) − b*ẋ)]
                   / [l * denom]

    端末シンボル:
      theta, theta_dot, x_dot, F  ← 状態変数
      M, m, l, g, b               ← システムパラメータ (定数として env で渡す)
    """

    # ---- 分子の項 1: (M+m)*g*sin(θ) ----
    Mpm   = ADD(VAR("M"), VAR("m"))                      # M + m
    term1 = MUL(MUL(Mpm, VAR("g")), SIN(VAR("theta")))  # (M+m)*g*sin(θ)

    # ---- 括弧内: F + m*l*θ̇²*sin(θ) − b*ẋ ----
    ml_thd2_sin = MUL(
        MUL(MUL(VAR("m"), VAR("l")), SQ(VAR("theta_dot"))),
        SIN(VAR("theta"))
    )                                                    # m*l*θ̇²*sin(θ)
    bracket = SUB(
        ADD(VAR("F"), ml_thd2_sin),
        MUL(VAR("b"), VAR("x_dot"))
    )                                                    # F + … − b*ẋ

    # ---- 分子の項 2: cos(θ)*bracket ----
    term2 = MUL(COS(VAR("theta")), bracket)

    # ---- 分子: term1 − term2 ----
    numerator = SUB(term1, term2)

    # ---- 分母: l*((M+m) − m*cos²(θ)) ----
    denom   = SUB(ADD(VAR("M"), VAR("m")), MUL(VAR("m"), SQ(COS(VAR("theta")))))
    l_denom = MUL(VAR("l"), denom)

    # ---- theta_ddot = numerator / l_denom ----
    return DIV(numerator, l_denom)


# ============================================================
# 評価ユーティリティ
# ============================================================

def eval_tree(node, env: dict) -> float:
    """EML 木を複素演算で評価し、実部を返す。"""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # ln(0)=-inf の RuntimeWarning を抑制
        val = node.eval(env)
    return float(np.real(val))


def node_count(node) -> int | None:
    """木全体のノード総数 K を返す (sin/cos を含む場合は None)"""
    return node.K


# ============================================================
# 検証: EML 木の値と元の式を比較
# ============================================================

def verify(tree, env: dict) -> None:
    """EML 木の評価値と inverted_pendulum.py の元の式を比較する"""
    M  = env["M"]; m  = env["m"]; l  = env["l"]
    g  = env["g"]; b  = env["b"]
    th = env["theta"]; thd = env["theta_dot"]
    xd = env["x_dot"]; F   = env["F"]

    sin_th = math.sin(th)
    cos_th = math.cos(th)
    denom  = (M + m) - m * cos_th**2
    expected = (
        (M + m) * g * sin_th
        - cos_th * (F + m * l * thd**2 * sin_th - b * xd)
    ) / (l * denom)

    got  = eval_tree(tree, env)
    diff = abs(got - expected)

    print(f"  EML 評価値  : {got:.8f}")
    print(f"  元の式の値  : {expected:.8f}")
    print(f"  絶対誤差    : {diff:.2e}")
    print(f"  検証結果    : {'OK' if diff < 1e-6 else 'NG'}")


# ============================================================
# メイン
# ============================================================

if __name__ == "__main__":
    print("=" * 62)
    print("EML 木  eml(x,y) = exp(x) − ln(y)  [arXiv:2603.21852v2]")
    print("=" * 62)

    tree = build_theta_ddot_tree()

    # --- K カウント ---
    k = node_count(tree)
    print(f"\n[木の統計]")
    if k is None:
        print("  K (ノード総数): 未確定")
        print("  ※ sin/cos を短縮ノードで表現しているため。")
        print("    sin/cos を完全展開 (K>=88 each) すると K は数百以上になる。")
    else:
        print(f"  K (ノード総数): {k}")

    # --- 木構造の表示 ---
    print("\n[EML 木構造 (ラベル付き)]")
    print(tree.to_str())

    # --- 数値検証 ---
    params = {"M": 1.0, "m": 0.2, "l": 0.5, "g": 9.81, "b": 0.1}
    cases = [
        {"theta":  0.10, "theta_dot":  0.50, "x_dot":  0.00, "F":  1.0},
        {"theta":  0.05, "theta_dot": -0.30, "x_dot":  0.10, "F": -2.0},
        {"theta":  0.20, "theta_dot":  0.10, "x_dot": -0.05, "F":  0.5},
        {"theta": -0.08, "theta_dot":  0.20, "x_dot":  0.03, "F": -1.0},
    ]

    print("\n[数値検証]")
    for i, case in enumerate(cases, 1):
        env = {**params, **case}
        print(f"\n  ケース {i}: θ={case['theta']:.2f}rad  "
              f"θ̇={case['theta_dot']:.2f}  "
              f"ẋ={case['x_dot']:.2f}  "
              f"F={case['F']:.1f}N")
        verify(tree, env)
