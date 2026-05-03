"""
EML によるシステム同定  A-1 / A-2 / A-3
=========================================
論文: arXiv:2603.21852v2  "All elementary functions from a single operator"

EML 演算子: eml(x, y) = exp(x) - ln(y)
木の文法  : S -> 1 | VAR | eml(S, S)

各内部ノードの入力は "端末シンボル + 下位ノード出力" の softmax 加重和。
Adam で学習 -> 重みをスナップ -> 数式を読み出す。
"""

import math, warnings, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# 物理パラメータ (inverted_pendulum.py と同じ)
M, m, l, g, b = 1.0, 0.2, 0.5, 9.81, 0.1

# ============================================================
# A-1: EML ネットワーク
# ============================================================
#
# 端末シンボル (12 個):
#   インデックス  名前       説明
#   0             "1"        定数 1
#   1             "sin_th"   sin(theta) -- 物理的に自然な基底
#   2             "cos_th"   cos(theta)
#   3             "theta"    角度 [rad]
#   4             "th_dot"   角速度 [rad/s]
#   5             "x_dot"    台車速度 [m/s]
#   6             "F"        制御力 [N]
#   7             "M"        台車質量 = 1.0 [kg]
#   8             "m"        振り子質量 = 0.2 [kg]
#   9             "l"        振り子長 = 0.5 [m]
#   10            "g"        重力 = 9.81 [m/s^2]
#   11            "b"        摩擦係数 = 0.1
#
# sin/cos を端末に含める理由:
#   EML で三角関数を表現するには K>=88 の深い木が必要 (第3章)。
#   データから直接計算できるので端末に含め、
#   EML 木が担う役割を「算術演算の発見」に絞る。

# 数値安定化のため変動の大きい変数を正規化
# 括弧内は典型的な値域 → 正規化後の値域
TERM_NAMES = ["1",       # 0: 1
              "sin_th",  # 1: sin(theta)    [-1, 1]
              "cos_th",  # 2: cos(theta)    [-1, 1]
              "th/5",    # 3: theta/5       [-0.88, 0.88]
              "thd/12",  # 4: th_dot/12     [-0.92, 0.92]
              "xd/60",   # 5: x_dot/60      [-0.93, 0.93]
              "F/20",    # 6: F/20          [-1, 1]
              "M",       # 7: 1.0  (台車質量)
              "m",       # 8: 0.2  (振り子質量)
              "l",       # 9: 0.5  (振り子長)
              "g/10",    # 10: 0.981 (重力/10)
              "b"]       # 11: 0.1  (摩擦)
N_TERM = len(TERM_NAMES)  # 12


class EMLNet(nn.Module):
    """
    パラメータ化 EML 木 (depth D の完全二分木)。

    アーキテクチャ (論文 Section 4):
    - レベル 0 (最深): 2^(D-1) ノード、入力選択肢 = 端末のみ
    - レベル k:        2^(D-1-k) ノード、入力選択肢 = 端末 + 下位ノード出力
    - ルート (レベル D-1): 1 ノード

    各ノードで左・右の入力を softmax 加重和で選択し、
      eml(x, y) = exp(x) - ln(y)
    を適用する。
    """

    def __init__(self, depth: int = 4):
        super().__init__()
        self.depth = depth
        self.n_T   = N_TERM

        # レベルごとのロジット
        # level lv: n_nodes=2^(D-1-lv), n_opts=N_TERM + (0+..+lv 番目までのノード数)
        self.level_logits: list[nn.Parameter] = nn.ParameterList()
        n_opts = self.n_T
        self._n_opts_per_level = []
        for lv in range(depth):
            n_nodes = 2 ** (depth - 1 - lv)
            # shape: [n_nodes, 2, n_opts]  (2 = 左, 右)
            p = nn.Parameter(torch.zeros(n_nodes, 2, n_opts))
            # 初期化: x を sin_th (index 1) に、y を "1" (index 0) に寄せる
            #   → 初期出力 ≈ exp(sin_th) - ln(1) = exp(sin_th) ∈ [0.37, 2.72]
            #   → 安定した出発点 + theta_ddot との相関も高い
            p.data[:, 0, 1] = 1.5   # x -> sin_th
            p.data[:, 1, 0] = 2.0   # y -> 1
            self.level_logits.append(p)
            self._n_opts_per_level.append(n_opts)
            n_opts += n_nodes

        self._snap = None   # スナップ後の選択インデックス

    # ----------------------------------------------------------
    def forward(self, T: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
        """
        T    : [batch, N_TERM] -- 端末シンボルの値
        temp : softmax 温度 (1.0 = 通常, 小 -> argmax に近づく)
        戻り : [batch]          -- theta_ddot の正規化予測値
        """
        avail = T  # [batch, n_opts]

        for lv, logits in enumerate(self.level_logits):
            if self._snap is not None:
                sel = self._snap[lv]               # [n_nodes, 2]
                x_in = avail[:, sel[:, 0]].T       # [n_nodes, batch]
                y_in = avail[:, sel[:, 1]].T
            else:
                w = F.softmax(logits / temp, dim=-1)          # [n_nodes, 2, n_opts]
                x_in = torch.mm(w[:, 0, :], avail.T)          # [n_nodes, batch]
                y_in = torch.mm(w[:, 1, :], avail.T)

            # eml(x, y) = exp(x) - ln|y|
            # log(|y|) で負の y も扱えるようにし、中間出力をクランプして爆発を防ぐ
            out = (torch.exp(x_in.clamp(-6, 6))
                   - torch.log(y_in.abs().clamp(min=1e-7)))    # [n_nodes, batch]
            out = out.clamp(-8, 8)                              # 層間爆発を防ぐ

            avail = torch.cat([avail, out.T], dim=1)

        return out[0]   # ルート出力 [batch]

    # ----------------------------------------------------------
    def snap(self):
        """ロジットを argmax で固定 (学習後に呼ぶ)"""
        self._snap = [p.detach().argmax(dim=-1) for p in self.level_logits]
        return self

    def unsnap(self):
        self._snap = None
        return self

    # ----------------------------------------------------------
    def read_formula(self) -> list[str]:
        """スナップ後の木を人間が読める形式で返す"""
        if self._snap is None:
            self.snap()
        names = list(TERM_NAMES)
        lines = []
        for lv, sel in enumerate(self._snap):
            lv_names = []
            for i in range(sel.shape[0]):
                xi, yi = sel[i, 0].item(), sel[i, 1].item()
                expr = f"eml({names[xi]}, {names[yi]})"
                lv_names.append(expr)
                lines.append(f"  L{lv}[{i}] = eml({names[xi]}, {names[yi]})")
            names.extend(lv_names)
        lines.append(f"  root = {names[-1]}")
        return lines

    # ----------------------------------------------------------
    def entropy_loss(self) -> torch.Tensor:
        """選択の不確実性 (硬化フェーズで最小化する)"""
        ent = torch.tensor(0.0)
        for p in self.level_logits:
            prob = F.softmax(p, dim=-1)
            ent = ent - (prob * (prob + 1e-10).log()).sum()
        return ent


# ============================================================
# データ準備
# ============================================================

def build_terminals(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """DataFrame -> (T [N, N_TERM], y [N])"""
    th  = df["theta"].values.astype(np.float32)
    thd = df["theta_dot"].values.astype(np.float32)
    xd  = df["x_dot"].values.astype(np.float32)
    F_  = df["F"].values.astype(np.float32)
    n   = len(df)

    T = np.stack([
        np.ones(n),          # 0: 1
        np.sin(th),          # 1: sin_th   ∈ [-1, 1]
        np.cos(th),          # 2: cos_th   ∈ [-1, 1]
        th / 5.0,            # 3: th/5     ∈ [-0.88, 0.88]
        thd / 12.0,          # 4: thd/12   ∈ [-0.92, 0.92]
        xd / 60.0,           # 5: xd/60    ∈ [-0.93, 0.93]
        F_ / 20.0,           # 6: F/20     ∈ [-1, 1]
        np.full(n, M),       # 7: M = 1.0
        np.full(n, m),       # 8: m = 0.2
        np.full(n, l),       # 9: l = 0.5
        np.full(n, g/10.0),  # 10: g/10 = 0.981
        np.full(n, b),       # 11: b = 0.1
    ], axis=1).astype(np.float32)   # float32 に統一

    y = df["theta_ddot"].values.astype(np.float32)
    return torch.from_numpy(T), torch.from_numpy(y)


def load_data(csv_path: str, test_frac: float = 0.2, seed: int = 0):
    df = pd.read_csv(csv_path)

    # 正解 theta_ddot を物理式で再計算 (数値微分ノイズを除去)
    th  = df["theta"].values
    thd = df["theta_dot"].values
    xd  = df["x_dot"].values
    F_  = df["F"].values
    sin_th = np.sin(th); cos_th = np.cos(th)
    denom  = (M + m) - m * cos_th**2
    df["theta_ddot"] = (
        (M + m) * g * sin_th
        - cos_th * (F_ + m * l * thd**2 * sin_th - b * xd)
    ) / (l * denom)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_test = int(len(df) * test_frac)
    train_df = df.iloc[idx[n_test:]]
    test_df  = df.iloc[idx[:n_test]]

    T_tr, y_tr = build_terminals(train_df)
    T_te, y_te = build_terminals(test_df)

    # 出力を標準化 (exp/ln の数値範囲を整える)
    y_mean = float(y_tr.mean())
    y_std  = float(y_tr.std())
    y_tr_n = (y_tr - y_mean) / y_std
    y_te_n = (y_te - y_mean) / y_std

    print(f"  train: {len(train_df)}  test: {len(test_df)}")
    print(f"  theta_ddot: mean={y_mean:.2f}  std={y_std:.2f} rad/s^2")
    return T_tr, y_tr_n, T_te, y_te_n, y_mean, y_std


# ============================================================
# A-2: 学習
# ============================================================

def train(net: EMLNet,
          T_tr: torch.Tensor, y_tr: torch.Tensor,
          T_te: torch.Tensor, y_te: torch.Tensor,
          n_warm: int   = 4000,
          n_hard: int   = 3000,
          lr: float     = 3e-3,
          batch: int    = 256) -> dict:
    """
    2フェーズ学習:
      Phase 1 (warm)   : temperature=1.0,  Adam + Cosine LR
      Phase 2 (harden) : temperature 1.0→0.01 (幾何減衰), エントロピー正則化
    """
    opt   = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_warm, eta_min=1e-4)
    n_tr  = T_tr.shape[0]
    hist  = {"epoch": [], "rmse_tr": [], "rmse_te": [], "temp": []}
    final_temp = 1.0   # 最後に使った温度を記録

    total = n_warm + n_hard
    for ep in range(total):
        net.train()

        # 温度スケジュール
        if ep < n_warm:
            temp, phase = 1.0, "warm"
        else:
            # 幾何減衰: 1.0 → 0.01 (スナップに近い温度まで確実に学習)
            frac  = (ep - n_warm) / max(n_hard - 1, 1)
            temp  = 1.0 * (0.01 ** frac)
            phase = "hard"
            final_temp = temp
            if ep == n_warm:
                for g_ in opt.param_groups:
                    g_["lr"] = lr * 0.3   # harden 開始時に lr をリセット

        # ミニバッチ
        idx  = torch.randperm(n_tr)[:batch]
        pred = net(T_tr[idx], temp)
        loss = F.mse_loss(pred, y_tr[idx])

        if phase == "hard":
            # エントロピー正則化: 選択を一点に集中させる
            ent_w = 1e-3 * (1.0 - frac)   # harden 後半で徐々に弱める
            loss  = loss + ent_w * net.entropy_loss()

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        if phase == "warm":
            sched.step()

        # ログ (500 エポックごと)
        if (ep + 1) % 500 == 0:
            net.eval()
            with torch.no_grad():
                rmse_tr = math.sqrt(F.mse_loss(net(T_tr, temp), y_tr).item())
                rmse_te = math.sqrt(F.mse_loss(net(T_te, temp), y_te).item())
            hist["epoch"].append(ep + 1)
            hist["rmse_tr"].append(rmse_tr)
            hist["rmse_te"].append(rmse_te)
            hist["temp"].append(temp)
            tag = "[warm]" if phase == "warm" else "[hard]"
            print(f"  ep {ep+1:5d} {tag} temp={temp:.4f} | "
                  f"RMSE_tr={rmse_tr:.4f}  RMSE_te={rmse_te:.4f}  (normalized)")

    hist["final_temp"] = final_temp
    return hist


# ============================================================
# A-3: 評価と比較
# ============================================================

def evaluate(net: EMLNet,
             T_te: torch.Tensor, y_te: torch.Tensor,
             y_mean: float, y_std: float,
             final_temp: float = 0.01) -> dict:
    """
    最終学習温度での soft 評価とスナップ後の評価。
    RMSE は元スケール [rad/s^2] で報告。

    final_temp: 学習最終エポックで使用した温度 (ここで評価するのが最も公平)
    """
    net.eval()
    with torch.no_grad():
        # --- 最終学習温度での soft 評価 (学習時性能に最も近い) ---
        pred_s = net(T_te, temp=final_temp).numpy() * y_std + y_mean
        # --- snap (argmax で離散化) ---
        net.snap()
        pred_k = net(T_te).numpy() * y_std + y_mean
        net.unsnap()

    truth  = y_te.numpy() * y_std + y_mean
    rmse_s = math.sqrt(np.mean((pred_s - truth)**2))
    rmse_k = math.sqrt(np.mean((pred_k - truth)**2))

    return {
        "truth": truth,
        "pred_soft": pred_s,
        "pred_snap": pred_k,
        "rmse_soft": rmse_s,
        "rmse_snap": rmse_k,
    }


def plot_all(hist: dict, res: dict, y_std: float):
    """学習曲線 + 予測比較を 2 ファイルで保存"""

    # ---- 1. 学習曲線 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.semilogy(hist["epoch"], hist["rmse_tr"], label="Train", color="#378ADD")
    ax.semilogy(hist["epoch"], hist["rmse_te"], label="Test",  color="#D85A30")
    n_warm_ep = next(i for i, e in enumerate(hist["epoch"]) if hist["temp"][i] < 0.99)
    ax.axvline(hist["epoch"][n_warm_ep], color="gray", ls="--", lw=1, label="Harden")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (normalized)")
    ax.set_title("Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ref = y_std  # 元スケールのベースライン
    ax.bar(["Soft (temp=0.01)", "Snapped"],
           [res["rmse_soft"], res["rmse_snap"]],
           color=["#1D9E75", "#D85A30"])
    ax.axhline(ref, color="gray", ls="--", lw=1, label=f"sigma(theta_ddot)={ref:.1f}")
    ax.set_ylabel("RMSE [rad/s^2]")
    ax.set_title("Test RMSE (original scale)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/A_loss.png", dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR}/A_loss.png")

    # ---- 2. 予測 vs 正解 ----
    truth = res["truth"]
    order = np.argsort(truth)
    x_ax  = np.arange(len(order))

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, key, label, col in zip(
        axes,
        ["pred_soft", "pred_snap"],
        ["EML soft (temp=0.01)", "EML snapped (argmax)"],
        ["#1D9E75", "#D85A30"],
    ):
        rmse = res[f"rmse_{key.split('_')[1]}"]
        ax.plot(x_ax, truth[order], "o", ms=3, color="#9c9a92",
                label="True theta_ddot", zorder=2)
        ax.plot(x_ax, res[key][order], "o", ms=3, color=col, alpha=0.7,
                label=f"{label}  RMSE={rmse:.2f} rad/s^2", zorder=3)
        ax.set_ylabel("theta_ddot [rad/s^2]")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Sample (truth-sorted)")
    fig.suptitle("A-3: EML Network vs True theta_ddot", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/A_prediction.png", dpi=150)
    plt.close()
    print(f"  -> {OUT_DIR}/A_prediction.png")


# ============================================================
# メイン
# ============================================================

if __name__ == "__main__":
    CSV = f"{OUT_DIR}/pendulum_data.csv"
    DEPTH = 4

    print("=" * 58)
    print("EML System Identification  A-1 / A-2 / A-3")
    print("=" * 58)

    # --- A-1: ネットワーク構築 ---
    print("\n[A-1] EMLNet (depth={})".format(DEPTH))
    net = EMLNet(depth=DEPTH)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"  terminals : {TERM_NAMES}")
    print(f"  total logit params : {n_params}")
    print(f"  internal EML nodes : {2**DEPTH - 1}")

    # --- データ読み込み ---
    print(f"\n[Data] {CSV}")
    T_tr, y_tr, T_te, y_te, y_mean, y_std = load_data(CSV)

    # --- A-2: 学習 (幾何硬化: temp 1.0→0.01 over 3000 hard epochs) ---
    print("\n[A-2] Training ...")
    hist = train(net, T_tr, y_tr, T_te, y_te,
                 n_warm=4000, n_hard=3000, lr=3e-3, batch=256)

    # --- A-3: 評価 (最終学習温度で soft 評価) ---
    final_temp = hist["final_temp"]
    print(f"\n[A-3] Evaluation  (final_temp={final_temp:.4f})")
    res = evaluate(net, T_te, y_te, y_mean, y_std, final_temp=final_temp)
    print(f"  RMSE soft (temp={final_temp:.4f}) : {res['rmse_soft']:.4f} rad/s^2")
    print(f"  RMSE snapped (argmax)            : {res['rmse_snap']:.4f} rad/s^2")
    print(f"  sigma_y (random-guess baseline)  : {y_std:.4f} rad/s^2")
    print(f"  snap / soft ratio                : {res['rmse_snap']/res['rmse_soft']:.2f}x")

    # --- 数式の読み出し ---
    print("\n[A-3] Recovered formula (snapped):")
    net.snap()
    for line in net.read_formula():
        print(line)
    net.unsnap()

    # --- グラフ ---
    print("\n[A-3] Saving plots ...")
    plot_all(hist, res, y_std)

    print("\nDone.")
