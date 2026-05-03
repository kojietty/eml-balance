"""
B-2: EML 木の複雑度評価テーブル
B-3: 線形化モデル G(s) との比較
=====================================================
EML 演算子: eml(x,y) = exp(x) - ln(y)
"""

import warnings
warnings.filterwarnings("ignore")

from eml_tree import (
    ONE, VAR, EML, EXP, LN, NEG, SUB, DIV, ADD, MUL, SQ, SIN, COS,
    build_theta_ddot_tree, eval_tree,
    EMLNode, One, Var, _TrigNode,
)
import math


# ============================================================
# ユーティリティ: K/depth の推定 (sin/cos を K_TRIG 定数で代替)
# ============================================================

K_TRIG    = 88    # 論文 Table 3: i の直接探索 K>=55、eml(i*x,1) で K>=88
DEPTH_TRIG = 50   # rough lower bound (i の EML 木の深さ >= ~40)

def _est(node, attr: str, fallback: int) -> int:
    """K または depth を推定 (_TrigNode は fallback 値を使用)"""
    if isinstance(node, _TrigNode):
        return fallback
    if isinstance(node, (One, Var)):
        return getattr(node, attr)
    lv = _est(node.left,  attr, fallback)
    rv = _est(node.right, attr, fallback)
    if attr == "K":
        return 1 + lv + rv
    else:  # depth
        return 1 + max(lv, rv)

def K_est(node)     -> int: return _est(node, "K",     K_TRIG)
def depth_est(node) -> int: return _est(node, "depth", DEPTH_TRIG)

def fmt_k(node) -> str:
    exact = node.K
    return str(exact) if exact is not None else f">={K_est(node)} (est.)"

def fmt_d(node) -> str:
    exact = node.depth
    return str(exact) if exact is not None else f">={depth_est(node)} (est.)"

def has_trig(node) -> bool:
    if isinstance(node, _TrigNode):
        return True
    if isinstance(node, (One, Var)):
        return False
    return has_trig(node.left) or has_trig(node.right)


# ============================================================
# 線形化モデルの EML 木を構築
# B-3: G(s) = -1/l / (s^2 - g/l)
# ============================================================
# theta ~= 0 近傍での線形化 (sin(theta)~theta, cos(theta)~1):
#   theta_ddot ~= (M+m)*g/(M*l)*theta + 1/(M*l)*F
# この transfer function Theta(s)/F(s) で、簡略版 (M >> m を仮定):
#   s^2 * Theta = g/l * Theta + (-1/l) * F
#   G(s) = Theta/F = (-1/l) / (s^2 - g/l)
#
# EML 木はすべて純粋な算術演算 (sin/cos なし) で構成される。

def build_linear_tf_tree():
    """G(s) = -1/l / (s^2 - g/l) の EML 木"""
    s = VAR("s")
    g = VAR("g")
    l = VAR("l")

    s_sq      = SQ(s)                     # s^2
    g_over_l  = DIV(g, l)                 # g/l
    denom_s   = SUB(s_sq, g_over_l)       # s^2 - g/l

    one_over_l = DIV(ONE(), l)            # 1/l
    neg_gain   = NEG(one_over_l)          # -1/l

    return DIV(neg_gain, denom_s)         # G(s) = (-1/l) / (s^2 - g/l)


# ============================================================
# B-2: 非線形モデルの各サブ式の複雑度テーブル
# ============================================================

def nonlinear_subexpressions():
    """theta_ddot を構成する各サブ式を返す (名前, ノード) のリスト"""
    th    = VAR("theta")
    thd   = VAR("theta_dot")
    F     = VAR("F")
    M, m  = VAR("M"), VAR("m")
    l, g  = VAR("l"), VAR("g")
    b, xd = VAR("b"), VAR("x_dot")

    Mpm            = ADD(M, m)
    thd_sq         = SQ(thd)
    cos_th         = COS(th)
    sin_th         = SIN(th)
    cos_sq         = SQ(COS(VAR("theta")))
    m_cos_sq       = MUL(VAR("m"), SQ(COS(VAR("theta"))))
    denom          = SUB(ADD(VAR("M"), VAR("m")),
                         MUL(VAR("m"), SQ(COS(VAR("theta")))))
    l_denom        = MUL(VAR("l"), denom)
    ml_thd2_sin    = MUL(MUL(MUL(m, l), thd_sq), SIN(VAR("theta")))
    bracket        = SUB(ADD(F, ml_thd2_sin), MUL(b, xd))
    term1          = MUL(MUL(Mpm, g), SIN(VAR("theta")))
    term2          = MUL(COS(VAR("theta")), bracket)
    numerator      = SUB(term1, term2)
    theta_ddot     = build_theta_ddot_tree()

    return [
        # (表示名,                               ノード)
        ("sin(theta)",                           sin_th),
        ("cos(theta)",                           cos_th),
        ("cos^2(theta)  = SQ(COS(theta))",       cos_sq),
        ("m*cos^2(theta)",                       m_cos_sq),
        ("(M+m)",                                Mpm),
        ("denom = (M+m) - m*cos^2(theta)",       denom),
        ("l * denom",                            l_denom),
        ("theta_dot^2  = SQ(theta_dot)",         thd_sq),
        ("m*l*theta_dot^2*sin(theta)",           ml_thd2_sin),
        ("bracket = F+m*l*td^2*sin-b*xd",       bracket),
        ("cos(theta) * bracket",                 term2),
        ("(M+m)*g*sin(theta)  [term1]",          term1),
        ("numerator = term1 - term2",            numerator),
        ("theta_ddot  [full]",                   theta_ddot),
    ]


def linear_subexpressions():
    """G(s) を構成する各サブ式 (名前, ノード) のリスト"""
    s = VAR("s")
    g = VAR("g")
    l = VAR("l")

    s_sq       = SQ(s)
    g_l        = DIV(g, l)
    denom_s    = SUB(s_sq, g_l)
    one_l      = DIV(ONE(), l)
    neg_gain   = NEG(one_l)
    G          = build_linear_tf_tree()

    return [
        ("s  (状態変数)",        s),
        ("s^2",                 s_sq),
        ("g/l",                 g_l),
        ("s^2 - g/l  (分母)",   denom_s),
        ("1/l",                 one_l),
        ("-1/l  (ゲイン)",       neg_gain),
        ("G(s) = (-1/l)/(s^2-g/l)", G),
    ]


# ============================================================
# テーブル表示
# ============================================================

COL_W = [38, 12, 10, 8]   # 列幅: 式名, K, depth, 備考

def _row(*cells) -> str:
    parts = []
    for w, c in zip(COL_W, cells):
        parts.append(str(c).ljust(w)[:w])
    return "  ".join(parts)

def _sep() -> str:
    return "  ".join("-" * w for w in COL_W)

def print_table(title: str, rows: list):
    print(f"\n{'='*74}")
    print(f"  {title}")
    print(f"{'='*74}")
    print(_row("式 (sub-expression)", "K (ノード数)", "深さ", "sin/cos"))
    print(_sep())
    for name, node in rows:
        trig = "*" if has_trig(node) else ""
        print(_row(name, fmt_k(node), fmt_d(node), trig))
    print(_sep())


def print_summary_comparison(nonlinear_rows, linear_rows):
    """非線形 vs 線形のサマリ比較テーブル"""
    print(f"\n{'='*74}")
    print("  B-3: 非線形モデル vs 線形化モデル G(s) の複雑度比較")
    print(f"{'='*74}")

    # 非線形 theta_ddot (最後の行)
    _, nl_tree = nonlinear_rows[-1]
    nl_K     = fmt_k(nl_tree)
    nl_depth = fmt_d(nl_tree)

    # 線形 G(s) (最後の行)
    _, lin_tree = linear_rows[-1]
    lin_K     = fmt_k(lin_tree)
    lin_depth = fmt_d(lin_tree)

    hdr = _row("モデル", "K (ノード数)", "深さ", "sin/cos")
    sep = _sep()
    print(hdr)
    print(sep)
    print(_row("非線形 theta_ddot", nl_K, nl_depth, "あり (*)"))
    print(_row("線形化 G(s)",       lin_K, lin_depth, "なし"))
    print(sep)

    # 線形化で削減されるノード数の推定
    nl_K_num = K_est(nl_tree)
    lin_K_num = K_est(lin_tree)
    ratio = nl_K_num / lin_K_num
    print(f"\n  sin/cos K_TRIG={K_TRIG} での推定:")
    print(f"    非線形 K(est.) = {nl_K_num}")
    print(f"    線形化 K       = {lin_K_num}")
    print(f"    削減率 (est.)  = {100*(1 - lin_K_num/nl_K_num):.1f}%  "
          f"(線形化で約 {ratio:.1f} 倍圧縮)")

    print(f"\n  解釈:")
    print(f"    sin/cos を完全 EML 展開すると非線形モデルの K は数千規模になる。")
    print(f"    線形化 (sin->theta, cos->1) により三角関数が消え、")
    print(f"    K={lin_K_num} の浅い木 (深さ={lin_depth}) で表現できる。")
    print(f"    この差が「線形近似の計算コスト削減」の定量的な根拠となる。")


# ============================================================
# G(s) の数値検証
# ============================================================

def verify_gs(M=1.0, m=0.2, l=0.5, g=9.81):
    """G(j*omega) = -1/l / ((j*omega)^2 - g/l) を数値検証"""
    tree = build_linear_tf_tree()
    print(f"\n  [G(s) 数値検証]  パラメータ: M={M}, m={m}, l={l}, g={g}")
    print(f"  {'omega':>6}  {'EML|G(jw)|':>12}  {'exact|G(jw)|':>13}  {'err':>8}")
    print(f"  {'-'*46}")
    for omega in [0.5, 1.0, 2.0, 5.0]:
        s_val = 1j * omega
        env = {"s": s_val, "g": g, "l": l}

        # EML 木で複素評価
        import numpy as np
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # G(s) は複素入力なので eval を直接呼ぶ
            got_complex = tree.eval(env)

        # 解析式
        exact = (-1/l) / (s_val**2 - g/l)

        err = abs(got_complex - exact)
        print(f"  {omega:6.1f}  {abs(got_complex):12.6f}  {abs(exact):13.6f}  {err:8.2e}")


# ============================================================
# メイン
# ============================================================

if __name__ == "__main__":
    nl_rows  = nonlinear_subexpressions()
    lin_rows = linear_subexpressions()

    print_table("B-2: 非線形モデル theta_ddot の各サブ式の EML 複雑度", nl_rows)
    print(f"\n  凡例: * = sin/cos 短縮ノードを含む (K, depth は下限推定値)")
    print(f"        K_TRIG={K_TRIG}, DEPTH_TRIG={DEPTH_TRIG} で推定")
    print(f"        論文 Table 3 より: i の EML 木 K>=55,")
    print(f"        sin/cos = Im/Re(eml(i*theta,1)) なので K>=88")

    print_table("B-3: 線形化モデル G(s) = -1/l / (s^2 - g/l) の EML 複雑度", lin_rows)

    print_summary_comparison(nl_rows, lin_rows)

    verify_gs()

    print()
