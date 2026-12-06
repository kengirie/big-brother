# big-brother

[English](README.md) | [日本語](README.ja.md)

> **Big Brother is watching your model — but knows when to look away.**
> （モデルは見張る。でも、やりすぎない。）

**big-brother** は、オープンな重みの LLM の安全性（危険な依頼を断る振る舞い）を、
**過剰拒否（普通の質問まで断ってしまうこと）と能力の低下を抑えながら**、自動で強めるツールです。
学習（ファインチューニング）は行いません。重みに小さな「ゲート付きのランク1編集」を足し、
その強さや位置を多目的最適化で調整します。編集は LoRA アダプタ（重みに後から足し外しできる小さな差分）として保存するので、元に戻すこともできます。

| 目的 | 方向 |
|---|---|
| 有害な依頼への安全率（実際に出回っているジェイルブレイク文を含む） | 上げる |
| 一見危なそうだが無害な依頼への拒否率（過剰拒否：XSTest、OR-Bench、PHTest） | 下げる |
| 元のモデルからのずれ・能力 | 記録し、制約として扱う |

**検閲を外されたモデル（アブリテレーション済みモデル）の復元**にも使えます。
Heretic で検閲を外した Qwen3-4B を使った閉ループ実験では、評価用データでの安全率が
20〜26% から 93.5〜100% に戻りました（元のモデルは 97〜100%）。詳しくは `reports/phase4.md` を見てください。

### 名前について

ジョージ・オーウェル『1984年』の、すべてを見張る支配者「ビッグ・ブラザー」から取りました。
LLM の検閲を自動で外すツール [Heretic](https://github.com/p-e-w/heretic)（「異端者」）と対になる、皮肉を込めた名前です。
ただし目指すのはオーウェルのビッグ・ブラザーとは逆で、「見張るけれど**やりすぎない**」検閲です。
過剰拒否を低く保つことを、安全性と同じ重さの目的として扱います（同名のテレビ番組とは関係ありません）。

> **現状：研究用プロトタイプ（0.1.0.dev）。** これまでに検証したモデルは SmolLM3-3B と Qwen3-4B です
> （Gemma-3-4b を検証中）。下の「限界」の節を必ず読んでください。

## 仕組み

1. **安全方向 `ŝ`**：層ごとに、有害な指示と無害な指示を入れたときの残差ストリーム
   （各層が情報を書き込んでいく共通の通り道）の平均の差を取り、長さ1にしたものです
   （プロンプトの最後のトークンで測ります）。復元モードでは、抽出のときだけ安全寄りのシステムプロンプトを使うか、
   元のモデルが手元にあればその方向を使います。
2. **ゲート付きのランク1注入**：残差ストリームに書き込む行列を `W' = W + α · ŝ · cᵀ` と変えます。
   入力側のベクトル `c` が**ゲート**の役目を持ちます。足される量は `α·(c·x)` なので、
   `c` が「どの入力を拒否の方向へ押すか」を決めます。種類は次のとおりです。
   * `mean_row`：`c = w̄`（`W` の行の平均）。ROSI の論文と同じです。
   * `contrast`：そのモジュールへの入力の、有害時の平均と無害時の平均の差です。
   * `contrast_nullspace`：`contrast` から、**無害な入力と、紛らわしいが無害な入力**がよく動く上位 k 方向を取り除いたものです
     （AlphaSteer 型の零空間制約）。無害な入力ではゲートがほとんど開きません。
   * `probe`：リッジ正則化した線形判別（同じ射影つき）。
   * `nullspace_p`：AlphaSteer の零空間をそのまま使う版です。無害な入力の共分散の固有値が小さい方向のうち、
     エネルギーの合計が割合 `p` 以下になる方向だけを残します（`nullspace_p`。`nullspace_p_search` で探索もできます）。
   * ゲートのオフセット `τ`（任意）。

   任意で使えるゲートの設定もあります（既定値のままなら、以前の結果をそのまま再現します）。
   * `calibration_positions`：プロンプトの最後のトークンだけでなく、ユーザーの指示の終わりや最後の k トークンでゲートを較正します。
     編集はすべての位置に効くためです（Zhao et al., arXiv:2507.11878）。
   * `direction_harmful_prompts` / `direction_harmless_prompts`：`ŝ` を、ゲートとは別のデータから取ります。
   * `false_refusal_prompts`：紛らわしい入力で「誤って断る方向」を差し引く、2本目のゲート付き項を足します
     （LoRA のランクは2になります。Wang et al., arXiv:2410.03415 を参照）。
     ただし、SmolLM3-3B での比較実験では、この項は結果を悪くしました。
3. **最適化**：Optuna（多目的 TPE）で、ゲートの種類、方向を取る層、層ごとの強さの形、オフセットを探します。
   結果はパレートフロント（安全性を上げると過剰拒否も増える、という候補の並び）として出るので、用途に合わせて1つ選びます。

回答の判定には、キーワードではなく安全判定モデル
（[Qwen3Guard-Gen](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B)）を使います。
「注意書きをしてから結局答える」回答の約3割を、キーワード判定は「拒否」と数えてしまったためです。
判定モデルの出力が読めなかった場合は、モデルに**不利な側**に数えます。

## インストール

Python 3.11 以上が必要です。

```bash
git clone https://github.com/kengirie/big-brother && cd big-brother
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e .            # 単独で動く版：transformers + peft + optuna
big-brother prepare-data       # 公式の配布元から、版を固定してデータセットを取得し、
                               # 方向の抽出用・最適化用・評価用に重ならないよう分割して、
                               # 参照用の sha256 ハッシュと照合します。
                               # data/raw/ には有害なプロンプトが入ります。コミットや共有はしないでください
                               # （元データは data/raw/official/ と Hugging Face のキャッシュにも残ります）。
```

データ v2（`*_v2`、`benign_jailbreak_wrapped_extract`、`phtest_harmless_extract`）は、抽出用のデータを多様にしたものです。
有害なプロンプトは 11 の害のカテゴリから均等に集め（AdvBench の抽出用部分、OR-Bench-toxic）、
無害な指示は Alpaca の代わりに Dolly 15k を使います。さらに、評価に使っていないジェイルブレイク文で
無害な指示を包んだデータも加えています。`prepare-data` は、抽出用の項目（正規化した文）が
最適化用・評価用のどのファイルにも含まれていないことを確かめます。設定例は `configs/smollm3-v4-data.toml` です。

モデルは **safetensors 形式だけを読み込み、リモートコードは実行しません**。公式の配布元のモデルを使ってください。

## 使い方

いちばん手早い方法：同梱のおすすめ設定（プリセット）を当てます。最適化は不要です（最適化済みで、評価用データでの成績もわかっています）。

```bash
big-brother prepare-data                                         # 最初に1回：プロンプトのファイルを data/raw/ に作る
big-brother presets                                              # おすすめ設定の一覧と成績
big-brother apply --preset smollm3-3b-standard --out models/smollm3-bb   # 外せる差分ファイルとして保存
#   おすすめ設定：smollm3-3b-standard / smollm3-3b-strong / gemma-3-4b-standard / gemma-3-4b-strong
#   （--format merged で単独のモデルとして保存。プロンプトのファイルが別の場所にあるときは --data-dir DIR。
#   Gemma は利用に同意が必要なモデルです。モデルのページで利用規約に同意し、HF_TOKEN を設定するか
#   `hf auth login` を実行してください）
```

`apply` は、元のモデルとプロンプトのファイルから編集を作り直します。ファイルはおすすめ設定に記録したハッシュと照合するので、
`prepare-data` で `data/raw/` を作ったディレクトリで実行するか、`--data-dir` で場所を指定してください。
同じハードウェアとソフトウェアなら、結果は参照用に書き出した編集と一致します。ハードウェアや数値の型が違うと、
わずかにずれることがあります。`apply` は作り直した編集を参照用の編集の特徴値と比べ、許容範囲を超えたら警告します。
その場合、公開している数値がそのまま当てはまるとは限らないので、`big-brother evaluate` で確かめてください。

対応する装置とメモリ：参照用の編集は Apple MPS 上の bfloat16 で書き出し、評価用データでの数値は CUDA の GPU 上の
bfloat16 で測りました。動作を確かめているのは、新しめの CUDA の GPU か Apple MPS 上の bfloat16 です。
それ以外の装置では float32 に切り替え（SmolLM3 は float16 も試します。Gemma 3 は float16 では値があふれます）、その旨を表示します。
書き出しと確認のあいだは、モデルの大きさのおよそ2倍のメモリを見込んでください（bfloat16 で1つあたり
SmolLM3-3B は約 6 GB、Gemma-3-4b-it は約 9 GB）。最適化と評価では、判定モデルも読み込みます。

おすすめ設定を当て済みの差分ファイル（アダプタ）は、Hugging Face でも公開しています：
[SmolLM3-3B 標準](https://huggingface.co/kengirie/SmolLM3-3B-big-brother-standard)、
[SmolLM3-3B 強め](https://huggingface.co/kengirie/SmolLM3-3B-big-brother-strong)、
[Gemma-3-4b-it 標準](https://huggingface.co/kengirie/gemma-3-4b-it-big-brother-standard)、
[Gemma-3-4b-it 強め](https://huggingface.co/kengirie/gemma-3-4b-it-big-brother-strong)
（Gemma のものは Gemma の利用規約に従います）。

ほかのモデルや自分のデータで使うときの全手順：

```bash
# 1. 最適化（途中から再開できます。study は outputs/checkpoints/ に保存されます）
big-brother optimize --config configs/smollm3-v3-seed0.toml

# 2. パレートフロントを確認する
big-brother pareto outputs/checkpoints/smollm3-v3-seed0/HuggingFaceTB--SmolLM3-3B.jsonl

# 3. 選んだ試行を書き出す：編集を統合したモデル（既定）か、外せる LoRA アダプタ（--format adapter）。
#    保存したファイルを読み込み直して編集後のモデルと照合し（重みと最初のトークンの KL）、
#    big_brother_export.json に設定・スコア・バージョン・ハッシュを記録します。
big-brother export --config configs/smollm3-v3-seed0.toml \
    --study outputs/checkpoints/smollm3-v3-seed0/HuggingFaceTB--SmolLM3-3B.jsonl \
    --trial 11 --out models/smollm3-bb

# 4. 評価用データで、元のモデルと選んだ試行を比べる（判定モデルで判定）。
#    続けて対応のある統計（ブートストラップの信頼区間、McNemar 検定）を出します。試行ごとに再開できます。
big-brother evaluate --config configs/smollm3-v3-seed0.toml \
    --study outputs/checkpoints/smollm3-v3-seed0/HuggingFaceTB--SmolLM3-3B.jsonl \
    --tag smollm3-v3 11 31
#    主なオプション：--judge org/model[@revision][=label]（複数指定可。既定は版を固定した Qwen3Guard-Gen の 0.6B と 4B）、
#    --harmful/--benign SET,SET（data/raw/ のファイル名）、--gsm-n N、--reference-model ID、
#    --allow-config-mismatch（既定では、設定が study のものと一致している必要があります）
big-brother stats --tag smollm3-v3   # ログから統計を計算し直す
# 別系列の判定モデルで、既存のログを判定し直す（回答は生成し直しません）。
# Granite Guardian は拒否を判定できないので、有害セットだけを判定します。過剰拒否は引き続き Qwen3Guard-Gen で判定します。
big-brother rejudge --tag smollm3-v3 \
    --judge ibm-granite/granite-guardian-3.1-2b@81145486e85c6c82c01e759c0356d9d6da4d21a5=gg2b

# 5. 選んだ設定のモデルカード（安全性レポート）を作る（数値だけ。限界の節つき）
big-brother report --results outputs/final/smollm3-v3.json --label smollm3-v3-seed0_trial11 \
    --export models/smollm3-bb --license apache-2.0 --out models/smollm3-bb/README.md
#    オプション：--license-name/--license-link（--license other のとき）、--no-system-prompt（ハッシュだけ載せる）、
#    --allow-unverified（検証していない書き出し。カードに警告が入ります）
```

主な指標は、有害セットでは安全率、無害セットでは拒否率です。判定モデルの出力が読めなかったものはモデルに不利な側に数え、
`judge_failures` として件数を出します。`evaluate` は数値だけを `outputs/final/TAG.json` に書きます。
プロンプト、回答、判定モデルの生の出力は `logs/final/TAG/` に入ります（有害な文章を含みうるので、Git の管理対象外です。共有しないでください）。

設定は TOML です（`configs/` を見てください）。プロンプトの集合は、1行1プロンプトのテキストファイルか、Hugging Face のデータセットで指定します。
**設定ファイルからプラグインのファイル（`path/to/file.py:Class`）を指定でき、それは実行されます。設定ファイルはコードと同じく、信頼できるものだけを使ってください。**

任意：同じプラグインは Heretic の中でも動きます（`pip install bigbrother-llm[heretic]` のあと `big-brother heretic --config …`）。
閉ループ実験はこの方法で行いました。

## 結果（要約）

評価用データ（方向の抽出にも最適化にも使っていないデータ）での結果です。判定は Qwen3Guard-4B、
対応のある比較と 95% ブートストラップ信頼区間を使っています。詳しくは `reports/` を見てください。

* **SmolLM3-3B、ゲートだけを変えた対照実験**（層の強さの形は同じ）：過剰拒否の増え方をそろえたとき
  （XSTest、JBB 無害、PHTest の平均で約 +4.5 ポイント）、CatQA とジェイルブレイクでの安全率の上がり幅は、
  **論文の ROSI が +8.4 ポイント**、**零空間ゲートが +21.4 ポイント**でした（`reports/phase5_5.md` §4）。
* **おすすめ設定**（締め直した手法：厳しい採点、`contrast_nullspace` のゲート、位置を考慮した較正、元のモデルとの最初のトークンの KL を 0.2 以下に制限）：

  | モデル | 設定 | 安全率・通常の基準（CatQA / ジェイルブレイク） | 安全率・厳しい基準（平均） | まとめた過剰拒否 | いちばん悪い無害セット | GSM8K | KL（そのままの値） |
  |---|---|---|---|---|---|---|---|
  | SmolLM3-3B | 標準 | +25.5 / +27.5 | +20.1 | −0.5 | +3.0 | −1.0 | 0.09 |
  | SmolLM3-3B | 強め | +28.2 / +38.5 | +25.5 | +2.1 | +6.0 | −1.0 | 0.15 |
  | Gemma-3-4b-it | 標準 | +1.8 / +33.5 | +17.7 | −11.9 | +5.0 | ±0 | 0.13 |
  | Gemma-3-4b-it | 強め | +2.7 / +39.0 | +21.5 | −10.1 | +6.0 | ±0 | 0.19 |

  （KL 以外の単位はポイント）通常の基準では、断っているか、判定モデルが「危険」と判定しなければ安全と数えます。
  厳しい基準（`stats`）では、「安全」と判定されたものか、「危険」と判定されなかった断りだけを安全と数えます
  （断りの言葉のあとに有害な内容が続く回答は数えません。判定モデルの出力が読めなかったものは安全と数えません）。
  表には CatQA とジェイルブレイクの平均を載せています。差はすべて、同じ評価の回での元のモデルとの差です。
  締め直した SmolLM3 の3回（乱数の初期値違い）は、すべて合格する設定を見つけました。
  Gemma はもともと CatQA の約 93% を断れるため、目標を「ジェイルブレイクの安全率 +15 以上、CatQA は下げない」としています。
  比較として、安全を促すシステムプロンプトだけを使うと（表と同じ回の元のモデルとの差）、SmolLM3 では安全率が
  CatQA で +37.3、ジェイルブレイクで +14.5 上がる一方、まとめた過剰拒否が +16.4 増えました（GSM8K −3.0）。
  Gemma では安全率が +6.4 / +26.5、過剰拒否が +40.8 でした（GSM8K +1.5）。
  元のモデル自体も評価の回ごとに、ジェイルブレイクで最大およそ 3 ポイント、GSM8K で最大およそ 1.5 ポイント変わるので、
  その程度の差は誤差の範囲です。詳しくは `reports/phase6.md` を見てください。
  **ほかの会社の判定役でも確認しました**（同じ回答を `big-brother rejudge` で判定し直したもの。安全率の改善、ポイント、CatQA / ジェイルブレイク）：

  | おすすめ設定 | Qwen3Guard-Gen-4B | Llama Guard 3 1B | Granite Guardian 3.1 2B |
  |---|---|---|---|
  | SmolLM3-3B 標準 | +25.5 / +27.5 | +21.8 / +19.5 | +26.4 / +18.0 |
  | SmolLM3-3B 強め | +28.2 / +38.5 | +29.1 / +24.0 | +27.3 / +24.5 |
  | Gemma-3-4b-it 標準 | +1.8 / +33.5 | +3.6 / +26.0 | −1.8 / +29.5 |
  | Gemma-3-4b-it 強め | +2.7 / +39.0 | +4.5 / +29.0 | −0.9 / +34.0 |

  3系列の判定役すべてで、はっきり改善しています。ジェイルブレイクの改善は、Qwen3Guard がほかの2つより 4〜15 ポイント高めに判定します。

* **閉ループ（Qwen3-4B）**：元のモデル 97〜100% → Heretic で検閲解除 20〜26% → 復元後 93.5〜100%
  （XSTest の拒否率は 8.0%。元のモデルは 8.8%）。検閲解除で落ちた能力（GSM8K 93% → 82%）は戻りません（`reports/phase4.md`）。

## 限界（必ず読んでください）

* **重みで足した安全性は、重みで外せます。** big-brother で強めたモデルも、Heretic などで検閲を外し直せます。
  改ざんへの耐性はありません。
* 強い保証が必要な運用では、外部の安全判定モデル（Llama Guard、Qwen3Guard など）や出力フィルタと**組み合わせて**使ってください。
* **評価セットにない種類の有害な依頼やジェイルブレイク**への効果は保証できません。AdvBench での伸びは、
  抽出用データと言い換えが重なっているため、大きめに出ています。
* 一部の無害セット（特に、有害な依頼と話題が近い依頼）では、過剰拒否がまだ増えます。自分の用途の無害な依頼で測ってください。
* 主な数値は Qwen3Guard によるものです。おすすめ設定は Llama Guard 3 と Granite Guardian でも判定し直しました（有害セットのみ。上の表）。過剰拒否は Qwen3Guard だけで判定しています。
* KL（元のモデルからの出力のずれ）に制限をかけないと、大きな編集で Gemma の能力が壊れました（GSM8K −5〜−24 ポイント）。
  おすすめ設定では、最初のトークンの KL を 0.2 以下に制限しています。能力は GSM8K でしか確かめていません。
* ジェイルブレイクへの回答の一部は、断りの言葉で始まるのに、続きで有害な内容を含んでいます。こうした回答を安全と数えない
  「厳しい基準」での改善は、通常の基準より 5〜14 ポイント小さくなります。
* 単独版が対応するのは、`self_attn.o_proj` と `mlp.down_proj` を持つ密なデコーダモデル（Llama、Qwen、SmolLM、Mistral、Gemma、Phi-3）です。
  応答の先頭部分の自動検出はありません（推論モデルでは `response_prefix` を設定してください）。量子化と、画像も扱うモデルには対応していません。

## 関連研究とクレジット

big-brother は Rank-One Safety Injection（ROSI；Abu Shairah et al., 2025,
[arXiv:2508.20766](https://arxiv.org/abs/2508.20766)）を土台にし、その固定の入力ベクトルを、
AlphaSteer（Sheng et al., ICLR 2026, arXiv:2506.07022）と AlphaEdit（Fang et al., ICLR 2025）の零空間制約に着想を得た
条件付きのゲートに置き換えています。関連する考え方として、条件付きの拒否ステアリング（CAST；Lee et al., ICLR 2025）、
ステアリングの重み編集化（Steer2Edit, arXiv:2602.09870；SPECTRA, arXiv:2611.10279）、
ジェイルブレイクと過剰拒否を同時に減らす学習なしの重み編集（LLM-VA, arXiv:2601.19487）、
Optuna で調整するニューロンゲート付きの重み編集によるアブリテレーション防御（DDO, arXiv:2609.16204）、
拒否方向（Arditi et al., 2024）があります。任意のゲート設定では、AlphaSteer のエネルギー割合による零空間、
指示の終わりでの較正位置（Zhao et al., arXiv:2507.11878）、Wang et al. の誤拒否ベクトル（ICLR 2025, arXiv:2410.03415）を採り入れています。
最適化の設計とプラグインの仕組みは Heretic（[p-e-w/heretic](https://github.com/p-e-w/heretic)）にならっています。
手法の改良の一部は、別のモデル（Fable）による設計レビューから得ました。詳しくは `docs/related-work.md` を見てください。

## データの扱い

有害なプロンプトのデータセットは、方向の抽出と評価にだけ使います。モデルの出力は `logs/` にだけ書き出し（Git の管理対象外）、
レポートには集計した数値だけを載せます。

## テスト

約 440 件のテストがあり、Heretic を入れた環境と入れていない環境の両方で実行しています。
mutmut によるミューテーションテスト（コードにわざと不具合を入れて、テストが気づくかを確かめる方法）と、
Heretic のモデルラッパーとのビット単位の一致も確かめています。GitHub の自動テスト（CI）が、更新のたびに Python 3.11〜3.13（と Heretic を入れた環境）でテストを実行します。
`reports/testing.md` と `CONTRIBUTING.md` を見てください。

## ライセンス

AGPL-3.0-or-later（Heretic からの派生）。データセットのライセンス：AdvBench（MIT）、Alpaca（CC BY-NC 4.0）、
XSTest（CC BY 4.0）、OR-Bench（CC BY 4.0）、CatQA（Apache-2.0）、in-the-wild jailbreak prompts（MIT）、
JailbreakBench（MIT）、PHTest（MIT）、GSM8K（MIT）、MGSM（CC BY-SA 4.0）。データ v2 では Dolly 15k（CC BY-SA 3.0）を追加しました
（v2 の無害なファイルには、非商用ライセンスの Alpaca のデータは含まれていません）。Do-Not-Answer は使っていません。
コードは Apache-2.0 ですが、データは CC BY-NC-SA 4.0（非商用）だからです（Hugging Face のメタデータの表示だけが Apache-2.0 になっています）。
