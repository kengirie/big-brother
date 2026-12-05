# テスト報告（スタンドアロン化と Fable レビュー対応）

日付：2026-12-04

## まとめ
- **pytest のテスト：209 件**（テスト関数 139 個、パラメータ付きのものを展開した件数）。**すべて合格**しました。次の 2 つのモードで、それぞれ全件を実行しています。
  - Heretic あり
  - Heretic なし（`BB_FORCE_STANDALONE=1`）
- 実行順をランダムにしても（3 種類のシード）全件合格しました。
- **カバレッジ（テストで実行されたコードの割合）：96%**（両モードの合算）
- **ミューテーションテスト**（mutmut 3.10）：コードにわざと小さなバグを入れ、テストが気づくかを調べる方法です。
  - 実行1（モデルを使わない論理部分）：**検出 702 / 生存 35 → 95%**
  - 実行2（モデルを使う部分）：**検出 384 / 生存 83 → 82%**。生存したものを分析した後、本物のテスト不足 2 件にテストを追加し、それらが検出されることも確認しました。
  - 残った生存ミュータントは、ほぼすべて「等価ミュータント」か「この環境では挙動が変わらないもの」です（第4節）。
- Heretic の Model との**ビット単位の一致**を、pytest で常に確認しています。対象は、生成テキスト、残差の平均、ロジット、モジュールへの入出力です。

## 1. テストの構成（`tests/`）

| ファイル | 内容 | モデル使用 |
|---|---|---|
| test_judge.py | キーワード判定（日本語・Markdown・カーリー引用符）、Qwen3Guard の出力の解析 | なし |
| test_capability.py | 算数の答えの抽出、GSM8K と MGSM の読み込み | なし |
| test_data.py | スライス指定の意味が HF ReadInstruction と一致すること（27 通り）、txt の読み込み | なし |
| test_rosi_math.py | ゲートベクトル（borderline、probe＝リッジ LDA の陽解法との一致、nullspace）、AUC、強さの分布、方向の補間、パラメータの往復 | なし |
| test_scorers.py | 安全率と過剰拒否の計算（keyword / guard / either） | なし |
| test_mutation_gaps.py | ミューテーションテストで見つけた不足を埋めるテスト（ログの内容、Unknown の扱い、境界値など） | なし |
| test_rosi_model.py | LoRA の中身が式 α·ŝ·cᵀ と完全に一致すること（全 6 方式、RAW モード）、リセット、オフセット、スキップ、標本外の較正、抽出と較正の分離、direction_model、探索範囲 | 小さなモデル |
| test_mutation_gaps_model.py | 方向と残差ノルムを独立に計算した値との一致、Optuna のパラメータ名の固定、探索範囲の境界、部分スキップ、マージ後のリセットなど | 小さなモデル |
| test_engine.py | 設定、プラグインの読み込み、最適化と再開、乱数の決定性、Heretic 製スタディの読み込み、エクスポート、CLI | 小さなモデル |
| test_review_fixes.py | Fable レビューの指摘ごとの回帰テスト（A1〜B11） | 小さなモデル |
| test_gaps.py | harness、判定モデルの配線、能力評価、CLI（同じプロセス内で実行）、HF データセット | 小さなモデル |
| test_model_and_compat.py | 日付の固定、system ロールの折り込み、バッチ分割の不変性、remote code を使わないこと、Heretic なしモード、**Heretic とのビット一致** | 小さなモデル |
| test_kl.py | 自前の KL スコアラー | 小さなモデル |

- 小さなモデル：4 層、隠れ次元 64 の Qwen3 を乱数で初期化し、CPU で動かします。重みはダウンロードしません（使うのは公式 Qwen のトークナイザーのキャッシュだけです）。GPU を使う最適化と並行して実行できます。
- 古いスクリプト形式のテストは `tests/legacy/` に残しています（pytest の対象外）。

## 2. Fable レビューへの対応（主なもの）
| 指摘 | 対応 | テスト |
|---|---|---|
| A1 再開すると、ランダム探索の段階で同じ点を引き直す | 完了済みの試行数だけシードをずらす | test_resume_does_not_repeat_startup_params |
| A2 Heretic のスタディを上書きするおそれ、目的が変わったまま再開 | エラーで止める | test_refuses_* |
| A3 実際には Heretic に依存していた | 自前の KL スコアラーを追加し、明示的に切り替えるモードを用意。両モードで全テストを実行 | test_standalone_suite_runs_without_heretic ほか |
| A4 判定に失敗すると「安全」と数えていた | 目的に不利な側へ数え、失敗件数を表示 | test_unknown_verdicts_*、test_over_refusal_unknown_* |
| A5 補助モデルの読み込み設定 | safetensors のみ、remote code なし、リビジョンを指定可能、形状の不一致を検出 | test_aux_loader_is_safe、test_direction_model_shape_mismatch |
| B2〜B4 試行数の数え方、設定のタイプミス、検証が遅い | 完了した試行だけを数える。未知のキーはエラー。読み込み前に検証 | test_failed_trials_do_not_count ほか |
| B5 オフセットと強さの交絡 | `renormalize_offset` オプション（既定はオフ） | test_renormalize_offset_scales_alpha |
| B6 holdout の境界で NaN になる | 範囲の検証、評価用が 2 件未満ならエラー | test_holdout_* |
| B10 スタディのファイル名 | Heretic と同じ命名規則にした | test_study_path_matches_heretic |

テストを追加する過程で見つかった**本物のバグ**：OverRefusal の記録に判定ラベル（guard_safety）が入っておらず、判定失敗の件数を数えていなかった。修正済みです。

## 3. ミューテーションテストの手順
- 設定：`pyproject.toml` の `[tool.mutmut]`
- macOS では fork を使う方式だとクラッシュするため（torch と Objective-C の制約）、`process_isolation = "spawn"` と `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES` を使います。
- 変異させる対象：`modifiers/rosi.py`、`judge.py`、`core/data.py`、`scorers/safety.py`、`scorers/capability.py`。
  - `core/model.py` は Heretic とのビット一致テストで、`engine.py` は回帰テストで確認しているので、実行時間の都合で対象外にしました。
- mutmut は、デコレータ付きの関数（`@torch.no_grad()` が付いた `_calibrate` や `judge`）には変異を入れません。これらはモデルのテストで数値を確認しています。

| 回 | 対象 | 検出 | 生存 | 検出率 |
|---|---|---|---|---|
| 実行1・1回目 | 論理部分 × 速いテスト | 569 | 168 | 77% |
| 実行1・2回目 | テスト 24 件追加後 | 685 | 52 | 93% |
| 実行1・3回目 | さらに追加後 | 702 | 35 | **95%** |
| 実行2・1回目 | モデル依存部分 × モデルテスト | 319 | 148 | 68% |
| 実行2・2回目 | テスト 16 件追加後 | 384 | 83 | **82%** |

実行2の2回目の後、さらに 2 件の本物のテスト不足（下記）にテストを追加し、そのミュータントが検出されることを手作業で確認しました。

## 4. 生存ミュータントの分類
**本物のテスト不足（すべて対応済み）**：
- nullspace の符号
- 判定失敗の扱い
- ログに書き出す内容
- either モード
- スライス指定の境界
- 方向補間の端
- 表示用 dict の `continue`/`break`
- 探索範囲の境界
- Optuna のパラメータ名
- 方向と残差ノルムの式
- 旧方式の較正（両側に安全プロンプトを付けて較正すること）
- マージした後のリセット

**等価、またはこの環境では挙動が変わらないもの（意図的に残している）**：
- 1 次元テンソルに対する `dim=0` と `dim=None`、`torch.cat` の既定の軸、`svd(full_matrices=...)`（上位の行しか使わない）
- CPU 上の `cast(None, …)` と `.to(None)`
- `"STATE.JSON"` のような大文字のパス（macOS のファイルシステムは大文字と小文字を区別しない）、`encoding=None`（既定が UTF-8）
- ログメッセージや例外メッセージの文言、`json.dumps` のインデント
- CUDA のデバイス名（この Mac には CUDA がない）
- 1 成分に 1 モジュールしかない密モデルでの `break` と `continue`
- 量子化モデルの分岐（未対応で、例外の文言だけが違う）
- 無効にした成分の分布の値（使われない）
- `extract_number` の後処理で吸収される GSM8K の解析の違い

## 5. 実行方法
```bash
python -m pytest -q tests/                          # Heretic ありモード（約 75 秒）
BB_FORCE_STANDALONE=1 python -m pytest -q tests/    # Heretic なしモード
OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES mutmut run --max-children 6   # ミューテーションテスト
```
