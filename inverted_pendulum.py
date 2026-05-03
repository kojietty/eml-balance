"""
倒立振子シミュレーション
================================
卒業論文「EML演算子による倒立振子のシステム同定」用

構成
----
1. システムパラメータ定義
2. 非線形運動方程式 (台車+棒モデル)
3. LQR制御器設計 (安定化)
4. シミュレーション実行 (scipy RK45)
5. 結果の可視化 (4つのサブプロット)
6. システム同定用データのCSVエクスポート

テーマBとの対応
---------------
  theta_ddot の式 ──→ EML木への変換 (第3章)

テーマAとの対応
---------------
  生成したCSVデータ ──→ EML木の最適化入力 (第4章)
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

# ============================================================
# 1. システムパラメータ
# ============================================================
M  = 1.0    # 台車質量 [kg]
m  = 0.2    # 振り子質量 [kg]
l  = 0.5    # 振り子長さ (重心まで) [m]
g  = 9.81   # 重力加速度 [m/s^2]
b  = 0.1    # 台車摩擦係数 [N·s/m]

# ============================================================
# 2. 非線形運動方程式
# ============================================================
# 状態ベクトル: x = [x_cart, x_dot, theta, theta_dot]
#   x_cart  : 台車位置 [m]
#   x_dot   : 台車速度 [m/s]
#   theta   : 振り子角度 (上向き=0) [rad]
#   theta_dot: 角速度 [rad/s]
#
# 運動方程式 (非線形):
#   分母: denom = M + m - m*cos(theta)^2 * m/(M+m)  ← 簡略化版
#   実際: denom = (M+m) - m*cos^2(theta)
#
#   theta_ddot = [ (M+m)*g*sin(theta)
#                  - cos(theta)*(F + m*l*theta_dot^2*sin(theta) - b*x_dot) ]
#                / [ l * ((M+m) - m*cos^2(theta)) ]
#
#   x_ddot = [ F + m*l*(theta_dot^2*sin(theta) - theta_ddot*cos(theta)) - b*x_dot ]
#             / (M+m)

def pendulum_rhs(t, state, F):
    """
    倒立振子の右辺 (RHS)
    第3章 EML変換対象の中心式

    Parameters
    ----------
    t     : 時刻 (solve_ivp の規約で必要)
    state : [x, x_dot, theta, theta_dot]
    F     : 台車への外力 [N]

    Returns
    -------
    [x_dot, x_ddot, theta_dot, theta_ddot]
    """
    _, x_dot, theta, theta_dot = state

    sin_th = np.sin(theta)
    cos_th = np.cos(theta)

    denom = (M + m) - m * cos_th**2           # EML木の分母部分

    # theta_ddot: 非線形項 sin・cos が混在 → 第3章でEML変換する式
    theta_ddot = (
        (M + m) * g * sin_th
        - cos_th * (F + m * l * theta_dot**2 * sin_th - b * x_dot)
    ) / (l * denom)

    x_ddot = (
        F + m * l * (theta_dot**2 * sin_th - theta_ddot * cos_th) - b * x_dot
    ) / (M + m)

    return [x_dot, x_ddot, theta_dot, theta_ddot]


# ============================================================
# 3. LQR制御器設計 (線形化モデルに基づく安定化)
# ============================================================
# 線形化 (theta≈0 近傍):
#   A, B 行列を計算し、連続時間LQRで最適フィードバックゲインKを求める

def design_lqr():
    """線形化モデルで LQR ゲインを設計"""
    total = M + m
    denom_lin = M  # theta≈0 で cos≈1, sin≈0 の近似

    A = np.array([
        [0,          1,                   0,  0],
        [0,  -b/total,       m*g/total,      0],
        [0,          0,                   0,  1],
        [0,  -b/(M*l), (M+m)*g/(M*l),      0],
    ])

    B = np.array([
        [0],
        [1/total],
        [0],
        [1/(M*l)],
    ])

    # 重み行列 (位置・角度を重視)
    Q = np.diag([1.0, 1.0, 100.0, 10.0])  # x, x_dot, theta, theta_dot
    R = np.array([[0.01]])

    # リカッチ方程式を解く
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K.flatten()

K_lqr = design_lqr()


# ============================================================
# 4. シミュレーション実行
# ============================================================
def run_simulation(
    x0=None,
    t_end=10.0,
    dt=0.02,
    use_controller=True,
    noise_std=0.0,
):
    """
    倒立振子シミュレーション

    Parameters
    ----------
    x0           : 初期状態 [x, x_dot, theta, theta_dot]
    t_end        : シミュレーション時間 [s]
    dt           : 出力時間刻み [s]
    use_controller: LQR制御を使うか
    noise_std    : 観測ノイズの標準偏差 (システム同定用データ生成に使用)

    Returns
    -------
    t_out  : 時刻配列
    sol    : 状態配列 (N×4)
    forces : 入力力配列 (N,)
    """
    if x0 is None:
        # 少し傾いた初期状態
        x0 = [0.0, 0.0, 0.08, 0.0]   # theta = 0.08 rad ≈ 4.6°

    t_eval = np.arange(0, t_end, dt)
    forces = []

    def rhs_closed(t, state):
        # 観測ノイズを加えたフィードバック
        obs = np.array(state)
        if noise_std > 0:
            obs = obs + np.random.randn(4) * noise_std

        if use_controller:
            F = float(-K_lqr @ obs)
            F = np.clip(F, -20.0, 20.0)    # 飽和制限
        else:
            F = 0.0
        forces.append((t, F))
        return pendulum_rhs(t, state, F)

    sol = solve_ivp(
        rhs_closed,
        [0, t_end],
        x0,
        method='RK45',
        t_eval=t_eval,
        max_step=dt/2,
        rtol=1e-8,
        atol=1e-10,
    )

    # forces リストから t_eval に対応するものを補間して取り出す
    force_t = np.array([f[0] for f in forces])
    force_v = np.array([f[1] for f in forces])
    F_out = np.interp(sol.t, force_t, force_v)

    return sol.t, sol.y.T, F_out


# ============================================================
# 5. 可視化
# ============================================================
def plot_results(t, states, forces, title="倒立振子シミュレーション", save_path=None):
    """4つのサブプロットで結果を表示"""
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    fig.suptitle(title, fontsize=14, y=0.98)

    labels = ["台車位置 x [m]", "台車速度 ẋ [m/s]",
              "振り子角度 θ [rad]", "角速度 θ̇ [rad/s]"]
    colors = ["#378ADD", "#1D9E75", "#D85A30", "#BA7517"]

    for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
        ax.plot(t, states[:, i], color=color, linewidth=1.5)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_ylabel(label, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    # 入力力をオーバーレイ (角度プロットに)
    ax_twin = axes[2].twinx()
    ax_twin.plot(t, forces, color="#9c9a92", linewidth=1.0,
                 linestyle=":", alpha=0.7, label="制御力 F [N]")
    ax_twin.set_ylabel("F [N]", fontsize=10, color="#9c9a92")
    ax_twin.tick_params(axis='y', colors="#9c9a92")

    axes[-1].set_xlabel("時刻 [s]", fontsize=11)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[保存] {save_path}")
    plt.close()


# ============================================================
# 6. システム同定用データCSVエクスポート
# ============================================================
def export_csv(t, states, forces, path="pendulum_data.csv"):
    """
    テーマA用: EML木の最適化に使うデータをCSVに書き出す

    列: time, x, x_dot, theta, theta_dot, F, theta_ddot_measured
    theta_ddot は数値微分で計算 (同定のターゲット)
    """
    # theta_ddot を数値微分で計算
    theta = states[:, 2]
    theta_dot = states[:, 3]
    theta_ddot_num = np.gradient(theta_dot, t)

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "x", "x_dot", "theta", "theta_dot",
                         "F", "theta_ddot"])
        for i in range(len(t)):
            writer.writerow([
                f"{t[i]:.6f}",
                f"{states[i,0]:.8f}",
                f"{states[i,1]:.8f}",
                f"{states[i,2]:.8f}",
                f"{states[i,3]:.8f}",
                f"{forces[i]:.8f}",
                f"{theta_ddot_num[i]:.8f}",
            ])
    print(f"[保存] {path}  ({len(t)} サンプル)")


# ============================================================
# メイン実行
# ============================================================
if __name__ == "__main__":
    import os
    os.makedirs("/mnt/user-data/outputs", exist_ok=True)
    np.random.seed(42)

    print("=" * 50)
    print("倒立振子シミュレーション")
    print("=" * 50)
    print(f"パラメータ: M={M}kg, m={m}kg, l={l}m, g={g}m/s²")
    print(f"LQR ゲイン: K = {K_lqr.round(3)}")

    # --- ケース1: LQR安定化シミュレーション ---
    print("\n[1] LQR 安定化シミュレーション...")
    t1, s1, f1 = run_simulation(
        x0=[0.0, 0.0, 0.15, 0.0],   # theta=0.15 rad ≈ 8.6°
        t_end=10.0,
        dt=0.02,
        use_controller=True,
    )
    plot_results(t1, s1, f1,
                 title="LQR 安定化シミュレーション (θ₀ = 0.15 rad)",
                 save_path="/mnt/user-data/outputs/sim_lqr.png")

    # --- ケース2: 制御なし (自由落下) ---
    print("[2] 制御なしシミュレーション...")
    t2, s2, f2 = run_simulation(
        x0=[0.0, 0.0, 0.05, 0.0],
        t_end=3.0,
        dt=0.02,
        use_controller=False,
    )
    plot_results(t2, s2, f2,
                 title="制御なし (自由落下, θ₀ = 0.05 rad)",
                 save_path="/mnt/user-data/outputs/sim_free.png")

    # --- ケース3: システム同定用データ (複数初期条件) ---
    print("[3] システム同定用データ生成...")
    all_t, all_s, all_f = [], [], []
    init_conditions = [
        [0.0, 0.0,  0.08, 0.0],
        [0.2, 0.0, -0.08, 0.0],
        [0.0, 0.1,  0.05, 0.1],
        [0.0, 0.0,  0.12, 0.0],
    ]
    t_offset = 0.0
    for x0 in init_conditions:
        ti, si, fi = run_simulation(
            x0=x0, t_end=4.0, dt=0.02,
            use_controller=True,
            noise_std=0.002,            # 軽微な観測ノイズ
        )
        # 時刻をオフセットして連結
        all_t.append(ti + t_offset)
        all_s.append(si)
        all_f.append(fi)
        t_offset += ti[-1] + 0.02

    t_all = np.concatenate(all_t)
    s_all = np.concatenate(all_s)
    f_all = np.concatenate(all_f)

    export_csv(t_all, s_all, f_all,
               path="/mnt/user-data/outputs/pendulum_data.csv")

    # 同定用データも可視化
    plot_results(t_all, s_all, f_all,
                 title="システム同定用データ (4 軌道, 観測ノイズあり)",
                 save_path="/mnt/user-data/outputs/sim_ident.png")

    print("\n[完了] 出力ファイル:")
    print("  sim_lqr.png   - LQR安定化の応答")
    print("  sim_free.png  - 制御なしの自由落下")
    print("  sim_ident.png - システム同定用データの可視化")
    print("  pendulum_data.csv - テーマA用 CSVデータ")
    print()
    print("次のステップ:")
    print("  → pendulum_data.csv を EML 木の学習データとして使う (テーマA)")
    print("  → pendulum_rhs() の theta_ddot 式を EML木に変換する (テーマB)")
