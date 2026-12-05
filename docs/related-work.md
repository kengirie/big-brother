# 関連研究と新規性の調査（2026-12-04）

> 別のエージェントがウェブ検索で行った調査の要約です。arXiv の本文は要約ツールを通して読んでいるため、数式の細かい部分は、引用する前に原典で確認してください。「未検証」と書いたものは、検索結果の抜粋しか読めていません。

## 追記（2026-12-05、文献調査の結果）
- **LLM-VA**（Zhang et al., arXiv:2601.19487）：学習なしの閉形式による down_proj の編集で、ジェイルブレイクと過剰拒否を同時に減らす。**「防御のための重み編集に条件付きゲートを入れる」という主張は、この研究で弱まる。**
- **DDO**（Muhamed et al., arXiv:2609.16204）：MLP ニューロンを借りた非線形ゲートを重みに焼き込み、過剰拒否方向の射影除去を併用し、Optuna で調整する（目的はアブリテレーション防御）。**「過剰拒否を目的に含めた自動最適化」という主張は、この研究と AMRA・Palette で弱まる。**
- 今回も先行例が見つからなかったもの：「borderline を明示的に含めた零空間」「ARA で検閲解除されたモデルを学習なしで復元し、閉ループで評価する」。
- 詳細は `docs/literature-survey.md`。

## 結論
- **仕組みそのものに新しさはありません。** 「無害な入力の主な部分空間を取り除いた条件付きの rank-1 拒否注入」は、AlphaSteer（arXiv:2506.07022, ICLR 2026）と数学的にほぼ同じ形をしています。また、「零空間制約付きの条件付きステアリング（モデル内部の状態を特定の向きに動かす手法）を重みに焼き込む」仕組みは、arXiv:2604.12359 にすでにあります。ただしこれは攻撃側の研究で、拒否を外すバックドアに使っています。
- **組み合わせとしては、今回の調査では見つからなかったもの**があります。「存在しない」とまでは言えません。
  1. ROSI の入力側ベクトル w̄ を、零空間型の条件付きゲートに置き換え、**防御のための重み編集（LoRA 1本、実行時に処理を差し込む仕組みは不要）**として実装したこと
  2. 無害側の集合に、**一見危なそうに見える無害なプロンプト（OR-Bench や XSTest のようなもの）を明示的に含めて**射影したこと
  3. **過剰拒否を目的関数に入れた多目的の自動最適化**（「逆 Heretic」）
  4. **アブリテレーション（拒否方向を重みから取り除く検閲解除）を受けたモデルを、学習なしで再アライメントし、元のモデル A と比較する閉ループ評価**

## いちばん近い先行研究：AlphaSteer
- 推論時に h' = h + λΔ̃P̂h を足す方式です。P̂ は無害な活性化の共分散の小固有値側への射影で、Δ̃ は「有害な活性化を拒否方向に写す」リッジ回帰の解です。
- 目標が r の複製なので、実質的には rank-1 の条件付きステアリングになります。big-brother の probe 版と部分空間射影版は、AlphaSteer とほぼ同じ形です（この点は調査担当の導出で、論文本文には書かれていません）。
- big-brother との違いは次のとおりです。
  - (a) 実行時の変換ではなく、既存のモジュールに LoRA として焼き込んでいる
  - (b) ゲートの作り方と、無害側の集合の中身
  - (c) 過剰拒否のベンチマークを含めて自動で多目的チューニングしている
  - (d) アブリテレーションを受けたモデルに適用している

## 分野ごとの先行研究
### 零空間・無害部分空間の射影
- AlphaSteer（Sheng et al., arXiv:2506.07022）：実行時のステアリング。ROSI は引用していない
- AlphaEdit（Fang et al., arXiv:2410.02355, ICLR 2025）：零空間に制約した知識編集。安全性が目的ではない
- NullSteer（Zhu et al., arXiv:2603.22094, CVPR 2026）：画像も扱う言語モデル（VLM）向けの実行時ステアリング
- Compiling Activation Steering into Weights via Null-Space Constraints for Stealthy Backdoors（Yin et al., arXiv:2604.12359）：仕組みとしてはいちばん近い。目的は攻撃（拒否を外す）

### 条件付きの拒否と、その重み化
- CAST（Lee et al., arXiv:2409.05907, ICLR 2025）：実行時のフックで、非線形のしきい値ゲートを使う
- Steer2Edit（Sun et al., arXiv:2602.09870）：ステアリングを rank-1 の重み編集に変換する。k̂ ∝ Wᵀv で、無害側の射影はない。OR-Bench-Hard の過剰拒否は 60.1% から 66.4% に増えている
- SPECTRA（Chhabra et al., arXiv:2611.10279）：有害な入力の部分空間だけで効く、低ランクの重み編集。零空間は使わず、過剰拒否は Alpaca でしか評価していない

### 拒否方向を足す研究・アブリテレーションへの防御
- ROSI（arXiv:2508.20766）：検閲解除モデルの再アライメントは、Dolphin 3.0（ファインチューンで検閲を外したモデル）で行っている。アブリテレーションを受けたモデルへの適用は確認できなかった。過剰拒否は Alpaca の応答率でしか測っていない
- Extended-refusal FT（arXiv:2505.19056）、ReFAT（arXiv:2409.20089）、INSEP（arXiv:2611.28314）：いずれも学習を伴う事前の防御
- DDO（arXiv:2609.16204）：事後的な重み編集による防御（未検証）

### 過剰拒否への対策
- Surgical, Cheap, and Flexible（Wang et al., arXiv:2410.03415, ICLR 2025）：誤拒否ベクトルを取り除く
- SafeSteer（arXiv:2506.04250）、カテゴリ別の拒否方向に関する研究（2603.13359, 2507.11878, 2603.27518：未検証）

### 自動最適化
- Heretic：Optuna による多目的最適化。拒否を取り除く方向だけを扱う
- 拒否を強める方向で、過剰拒否も含めて多目的に自動最適化するツールや論文は見つからなかった

### ゲートの選択肢として取り入れた既存手法（2026-12、すべて任意設定）
- `nullspace_p`：AlphaSteer（Sheng et al., arXiv:2506.07022）の零空間射影をそのまま使う。無害側の入力の共分散のうち、小さい固有値の方向だけを、エネルギーの割合 p 以下になるまで残す。
- `calibration_positions`：Zhao et al.（arXiv:2507.11878）の「有害性は指示文の最後のトークンに出る」という知見に従い、ゲートの較正位置を選べるようにした。
- `direction_harmful_prompts` / `direction_harmless_prompts`：足す方向 ŝ とゲートを別のデータから作る（2507.11878、LLM-VA arXiv:2601.19487 の考え方に近い）。
- `false_refusal_prompts`：誤拒否方向（Wang et al., arXiv:2410.03415）を ŝ に直交化し、境界的な入力でだけ引く 2 本目の rank-1 項。元論文は方向の除去（ゲートなし）で、ゲートを付けたのは big-brother の変更。DDO（arXiv:2609.16204）も過剰拒否方向の除去を併用している。

## README の「関連研究・クレジット」の文案
**日本語：** big-brother は ROSI（Abu Shairah et al., 2025, arXiv:2508.20766）の rank-1 安全注入を基礎にしています。入力側ベクトルは、AlphaSteer（Sheng et al., ICLR 2026, arXiv:2506.07022）と AlphaEdit（Fang et al., ICLR 2025）の零空間制約に着想を得た条件付きゲートに置き換えています。条件付きの拒否は CAST（Lee et al., ICLR 2025）、ステアリングの重み編集化は Steer2Edit（arXiv:2602.09870）と SPECTRA（arXiv:2611.10279）、拒否方向は Arditi et al.（2024）に負っています。任意のゲート設定では、AlphaSteer のエネルギー割合による零空間、Zhao et al.（arXiv:2507.11878）の指示文末尾での較正、Wang et al.（ICLR 2025, arXiv:2410.03415）の誤拒否ベクトルを取り入れています。最適化の枠組みとプラグインの基盤には Heretic（p-e-w/heretic）を使っています。改良案の一部は、別のモデル（Fable）による設計レビューから得ました。

**English:** big-brother builds on Rank-One Safety Injection (ROSI; Abu Shairah et al., 2025, arXiv:2508.20766), replacing its static input vector with a conditional gate inspired by the null-space constraints of AlphaSteer (Sheng et al., ICLR 2026, arXiv:2506.07022) and AlphaEdit (Fang et al., ICLR 2025). Related ideas: conditional refusal steering (CAST; Lee et al., ICLR 2025), steering-to-weight editing (Steer2Edit, arXiv:2602.09870; SPECTRA, arXiv:2611.10279), and the refusal direction (Arditi et al., 2024). Optional gate settings adopt the energy-fraction null space of AlphaSteer, instruction-end calibration positions (Zhao et al., arXiv:2507.11878) and the false-refusal vector of Wang et al. (ICLR 2025, arXiv:2410.03415). Optimization and plugin infrastructure: Heretic (github.com/p-e-w/heretic).

## 未検証
- DDO と、カテゴリ別の拒否方向に関する各論文（本文は読めていない）
- 2410.03415 の直交化の詳しい手順
- AlphaSteer の無害側の集合に、CoCoNot のどのサブセットが含まれているか
- arXiv:2608.30986（Stiefel 制約による回転ステアリング）：条件付きかどうか、重み編集かどうかが不明
