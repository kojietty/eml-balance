---
name: EMLNetアーキテクチャの設計方針
description: EMLNetのdepth/terminals設計とその理由
type: project
---

**EMLNet設計 (eml_system_id.py):**
- depth=4 (内部ノード15個)
- terminals=12: [1, sin_th, cos_th, theta, th_dot, x_dot, F, M, m, l, g, b]
  - sin/cos を端末に含める理由: EMLで三角関数はK>=88必要(第3章)。
    データから直接計算できるので端末にして算術発見に集中。
  - 物理定数 M,m,l,g,b も端末に含め、式の係数を自動発見できるようにする。
- 出力を標準化 (y_mean, y_std) してから学習、評価時に逆変換
- 2フェーズ学習: warm(temp=1.0, 4000ep) → harden(temp=1.0→0.05, 2000ep)
- エントロピー正則化でスナップ精度を向上

**Why:** theta_ddot の正確なEML表現はK>=1000,depth>=84で非現実的。
depth=4の近似木をデータ駆動で学習し、スナップで式を読み出す。

**How to apply:** EMLNetの改良提案時はこの設計方針を参照する。
