---
name: EML倒立振子卒業論文プロジェクト
description: 卒業論文「EML演算子による倒立振子のシステム同定」の進捗と構成
type: project
---

卒業論文「EML演算子による倒立振子のシステム同定」を執筆中。

**Why:** EML演算子 eml(x,y)=exp(x)-ln(y) (arXiv:2603.21852v2) を使った
倒立振子のシステム同定をテーマにした卒業論文。

**現在の進捗:**
- 第3章 (テーマB): EML木の理論実装完了
  - eml_tree.py: EML木ノード + theta_ddot の木構築・数値検証
  - eml_complexity.py: B-2複雑度テーブル / B-3線形化比較
- 第4章 (テーマA): システム同定実験 進行中
  - eml_system_id.py: A-1 EMLNet実装 / A-2 Adam学習 / A-3 評価

**論文構成:**
- B-2: 各サブ式のK(ノード数)・深さを表にまとめる
- B-3: 線形化 G(s) と非線形モデルの複雑度比較 (K=115 vs K>=1000)
- A-1→A-2→A-3: EMLNetでデータからtheta_ddotを同定

**How to apply:** 続きの会話ではこのファイルを参照して文脈を把握する。
