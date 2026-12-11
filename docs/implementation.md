# 実装の解説

どのファイルが何をして、試行の記録から説明資料の表と図までどう流れるかをまとめる。節・表・図の番号は説明資料（`docs/PAI応用2最終課題_Fuji1192.pdf`）のもの。設定の記号（E10b5 など）は README の付録を参照。

## 1. ガイダンスの計算

`src/recovla/policy/rtc_guided.py` の `GuidedRTCProcessor` が、LeRobot 0.6.1 の RTCProcessor を置き換える。既定（`jacobian="identity"`）では LeRobot 0.6.1 の `denoise_step` とすべての値が同じ出力になり（`tests/test_rtc_guided.py`）、次元ごとの重みの形（`comp_schedule`。グリッパのみ・並進・回転のみの設定）と、原論文のベクトル・ヤコビアン積（`jacobian="vjp"`）を足してある。設定の定義は `libero/branch_libero.py` の `LEVELS` と `libero/adherence_sample.py` の `EXTRA`。

## 2. LIBERO の試行

`libero/branch_libero.py` が 1 試行を実行する。制御は 20 Hz、チャンクの長さ 50、推論は 6 ステップごと、推論遅延 4 ステップ（推論の計算中はシミュレーションを止める）。推論 i の初期雑音は環境のシードと i から決めるので、設定の間で同じになる。

| 試行の種類 | 入口 | 記録の置き場所 | 説明資料 |
|---|---|---|---|
| 基準ロールアウト（全試行をガイダンスなしで実行し、状態・行動・チャンクを保存） | `run_s8_front.ps1`（π0.5 のシード 3000〜8000 は `run_s4_front.ps1` も） | `<実行>/front/` | すべての比較の基準 |
| フルロールアウト（試行の最初からその設定で実行） | `run_s8_arms.ps1`（遅延区間のみ・LeRobot 既定・重複区間全体）、`run_s10.ps1`（範囲 10）、`run_s11.ps1`（重複区間全体・β=1、グリッパのみ重複区間全体）、`run_s12.ps1`（並進・回転のみ重複区間全体、範囲 20）、`run_sel.ps1`（範囲 10・β=10） | `<実行>/<設定>_T0/` | 表 2〜5、図 1・2・5 |
| 分岐ロールアウト（後に失敗した把持の試みの開始時点から、各設定で実行） | `run_s4_arms.ps1`、`run_s8_arms.ps1`、`run_s9.ps1`（把持後に止まった試み） | `<実行>/<設定>_B1/` | 追従度の値（分岐点）、4.8 節 |
| ガイダンスなしの記録の再生（環境には入力せず、候補ごとにチャンクを作り直す） | `run_m1.ps1`（`adherence_sample.py`）、`run_v1_vjp.ps1`（`adherence_sample_vjp.py`） | `<実行>/`（推論ごとの追従度と境界の変化） | 3.3・4.6 節、6 章 |

各試行の記録は `<試行>.json`（成否・推論の記録・最初の失敗）、`<試行>.npz`（手先・物体の位置・接触・実行した行動）、`<試行>_tape.npz`（推論ごとのチャンク）。この記録は大きいので含めていない。

## 3. 解析

`scripts/conf/` のスクリプトが記録を読み、`results/` の JSON を書く。統計の部品は `main_analysis.py`（McNemar の正確検定 `mcnemar`、対応のある差の Newcombe の区間 `newcombe_paired`、Holm 法 `holm`）と `s10_analysis.py`（2 設定の組の比較 `cmp_pair`、課題を単位にしたブートストラップ `boot_diff`）にあり、ほかのスクリプトが読み込む。

| スクリプト | 出力（`results/`） | 説明資料 |
|---|---|---|
| `s11_analysis.py`、`s11_posthoc_channels.py` | `libero/s11_analysis.json`、`s11_posthoc_channels.json` | 表 2・3 の上の 7 行、4.2・4.3 節、図 1 |
| `s12_analysis.py` | `libero/s12_analysis.json` | 表 2・3 の * の 2 行、表 4、4.4 節、図 1・5 |
| `s11_rank_boot.py` | `libero/s11_rank_boot.json` | 4.3 節の順位相関 |
| `m1_analysis.py`、`m1_cost_reliability.py` | `libero/m1_analysis.json`、`m1_cost_reliability.json` | 4.6 節、図 5（境界の比） |
| `sel_analysis.py` | `libero/sel_analysis.json` | 4.6 節（範囲 10・β=10） |
| `s8_analysis.py`、`s9_analysis.py`、`s10_analysis.py` | `libero/s8_analysis.json`、`s9_analysis.json`、`s10_analysis.json` | 4.8 節、ブートストラップの区間 |
| `v1_vjp_analysis.py` | `libero/v1_vjp_analysis.json` | 6 章（原論文のヤコビアン） |
| `check_numbers.py`（`--pairs` で範囲 10 とほかの設定の差） | 照合の表示だけ | 表 5、4.5 節の差 |

## 4. 別の操作課題と実機

別の操作課題（MuJoCo の Franka Panda が立方体を箱へ入れる。SmolVLA 5 方策）は、`scripts/30_f.py`・`scripts/real/regen_data.py`・`scripts/conf/conf_data.py`（学習データの生成）→ `conf_train.py`（学習）→ `conf_eval.py`（計画は `configs/conf_eval_*.txt`、`run_conf_eval.ps1` で並列に実行）→ `conf_score.py`（採点）→ `s6_analysis.py`・`s7_analysis.py`・`t5_own_seeds.py`（4.8 節）の順。環境と実行系は `src/recovla/`（シミュレーションは `sim/`、実機に合わせたセンサと制限層は `harness/`・`runtime/`、非同期実行と RTC の呼び出しは `runtime/runner.py`・`policy/runner.py`）。制御は 10 Hz（行動 1 つが物理の 50 ステップ）。分岐ロールアウトは推論遅延 4 ステップ・6 ステップごと、説明資料の成功率のフルロールアウトは推論時間の実測の分布（`configs/latency_conf_v1.json`）・8 ステップごと。必要なものと順序は README の「再現に要るもの」。

実機での再生（4.7 節）は、`scripts/real/export_seam_replay.py` が別の操作課題のフルロールアウトの記録から 1 kHz の関節位置の指令を書き出し、`build_seam_bundle.py` が実機側に渡す一式を作る。実機で再生した記録を `seam_real_analysis.py` が読み、チャンク境界から 0.1 秒の手先の加速度の最大値を比べる（`results/real/seam_v1_real.json`）。

## 5. 図と動画

- `figures/make_fig_core.py`（図 1）、`make_fig_frames.py`（図 2）、`make_fig_timeline.py`（図 3）、`make_fig_kappa.py`（図 4）、`make_fig_rule_concept.py`（図 5）。図 1・5 は `results/` の JSON だけを読む。
- 動画：`video/replay_render.py` がフルロールアウトの記録の行動を LIBERO で 1 ステップずつ再生して描画し（方策は動かさない。手先の位置が記録と完全に一致したものだけ使う）、`video/make_video.py` が `video/video_spec.yaml` の場面の表どおりに組み立てる（読み上げは VOICEVOX。「原論文」「追従度」など読み違える語は、`make_video.py` の `USER_WORDS` を合成の前に VOICEVOX の利用者辞書に登録して読ませ、読みは `video/check_kana.py` で確かめる）。`video/make_gif.py` は README の GIF を作る。
