# 実装の解説

どのファイルが何をして、試行の記録から説明資料の表と図までどう流れるかをまとめる。節・表・図の番号は説明資料（`docs/PAI応用2最終課題_Fuji1192.pdf`）のもの。設定の記号（E10b5 など）は README の付録を参照。

## 1. ガイダンスの計算

`src/recovla/policy/rtc_guided.py` の `GuidedRTCProcessor` が、LeRobot 0.6.1 の RTCProcessor を置き換える。既定（`jacobian="identity"`）では LeRobot 0.6.1 の `denoise_step` とすべての値が同じ出力になり（`tests/test_rtc_guided.py`）、次元ごとの重みの形（`comp_schedule`。グリッパのみ・並進・回転のみの設定）と、原論文のベクトル・ヤコビアン積（`jacobian="vjp"`）を足してある。設定の定義は `libero/branch_libero.py` の `LEVELS` と `libero/adherence_sample.py` の `EXTRA`。

## 2. LIBERO の試行

`libero/branch_libero.py` が 1 試行を実行する。制御は 20 Hz、チャンクの長さ 50、推論は 6 ステップごと、推論遅延 4 ステップ（推論の計算中はシミュレーションを止める）。推論 i の初期雑音は環境のシードと i から決めるので、設定の間で同じになる。

| 試行の種類 | 入口 | 記録の置き場所 | 説明資料 |
|---|---|---|---|
| 基準ロールアウト（全試行をガイダンスなしで実行し、状態・行動・チャンクを保存） | `run_s8_front.ps1`（π0.5 のシード 3000〜8000 は `run_s4_front.ps1` も） | `<実行>/front/` | すべての比較の基準 |
| フルロールアウト（試行の最初からその設定で実行） | `run_s8_arms.ps1`（遅延区間のみ・LeRobot 既定・重複区間全体）、`run_s10.ps1`（範囲 10）、`run_s11.ps1`（重複区間全体・β=1、グリッパのみ重複区間全体）、`run_s12.ps1`（並進・回転のみ重複区間全体、範囲 20）、`run_sel.ps1`（範囲 10・β=10） | `<実行>/<設定>_T0/` | 表 2・3、図 1・2・4 |
| 分岐ロールアウト（後に失敗した把持の試みの開始時点から、各設定で実行） | `run_s4_arms.ps1`、`run_s8_arms.ps1`、`run_s9.ps1`（把持後に止まった試み） | `<実行>/<設定>_B1/` | 4.2 節の順位相関（LIBERO の追従度は分岐点で測った値）。分岐ロールアウトの結果は README |
| ガイダンスなしの記録の再生（環境には入力せず、候補ごとにチャンクを作り直す） | `run_m1.ps1`（`adherence_sample.py`）、`run_v1_vjp.ps1`（`adherence_sample_vjp.py`） | `<実行>/`（推論ごとの追従度と境界の変化） | 3.3・4.3・4.4 節、6 章 |

各試行の記録は `<試行>.json`（成否・推論の記録・最初の失敗）、`<試行>.npz`（手先・物体の位置・接触・実行した行動）、`<試行>_tape.npz`（推論ごとのチャンク）。この記録は大きいので含めていない。

## 3. 解析

`scripts/conf/` のスクリプトが記録を読み、`results/` の JSON を書く。統計の部品は `main_analysis.py`（McNemar の正確検定 `mcnemar`、対応のある差の Newcombe の区間 `newcombe_paired`、Holm 法 `holm`）と `s10_analysis.py`（2 設定の組の比較 `cmp_pair`、課題を単位にしたブートストラップ `boot_diff`）にあり、ほかのスクリプトが読み込む。

| スクリプト | 出力（`results/`） | 説明資料 |
|---|---|---|
| `s11_analysis.py`、`s11_posthoc_channels.py` | `libero/s11_analysis.json`、`s11_posthoc_channels.json` | 表 2、4.2 節 |
| `s12_analysis.py` | `libero/s12_analysis.json` | 表 2 の * の 2 行、4.2 節（評価用の 2 設定の内挿） |
| `s11_rank_boot.py` | `libero/s11_rank_boot.json` | 4.2 節の順位相関 |
| `m1_analysis.py`、`m1_cost_reliability.py` | `libero/m1_analysis.json`、`m1_cost_reliability.json` | LIBERO の 15 候補（README。説明資料には載せていない） |
| `sel_analysis.py` | `libero/sel_analysis.json` | 範囲 10・β=10（README） |
| `s8_analysis.py`、`s9_analysis.py`、`s10_analysis.py` | `libero/s8_analysis.json`、`s9_analysis.json`、`s10_analysis.json` | 分岐ロールアウトとブートストラップの区間（README） |
| `v1_vjp_analysis.py` | `libero/v1_vjp_analysis.json` | 6 章（原論文のヤコビアン） |
| `check_numbers.py`（`--pairs` で範囲 10 とほかの設定の差） | 照合の表示だけ | 4.3 節の差（範囲 10 と LeRobot 既定） |

記録からの選定の正しさの評価（`sel_eval.py` ほか。表 3、図 1・4、4.3・4.4 節）は、この文書の 6 節。

## 4. 立方体の課題と実機

立方体の課題（応用1 の箱入れ。MuJoCo の Franka Panda が立方体を箱へ入れる。SmolVLA 5 方策）は、`scripts/30_f.py`・`scripts/real/regen_data.py`・`scripts/conf/conf_data.py`（学習データの生成）→ `conf_train.py`（学習）→ `conf_eval.py`（計画は `configs/conf_eval_*.txt`、`run_conf_eval.ps1` で並列に実行）→ `conf_score.py`（採点）→ `s6_analysis.py`・`s7_analysis.py`・`t5_own_seeds.py`（6 章の把持後に止まった試み）の順。環境と実行系は `src/recovla/`（シミュレーションは `sim/`、実機に合わせたセンサと制限層は `harness/`・`runtime/`、非同期実行と RTC の呼び出しは `runtime/runner.py`・`policy/runner.py`）。制御は 10 Hz（行動 1 つが物理の 50 ステップ）。分岐ロールアウトは推論遅延 4 ステップ・6 ステップごと、説明資料の成功率のフルロールアウトは推論時間の実測の分布（`configs/latency_conf_v1.json`）・8 ステップごと。必要なものと順序は README の「再現に要るもの」。記録からの選定の評価のために足した実行（E44b1・E06b5 のフルロールアウトと、ガイダンスなしの記録の再生）と解析は、この文書の 6 節。

実機での再生（4.5 節）は、`scripts/real/export_seam_replay.py` が立方体の課題のフルロールアウトの記録から 1 kHz の関節位置の指令を書き出し、`build_seam_bundle.py` が実機側に渡す一式を作る。実機で再生した記録を `seam_real_analysis.py` が読み、チャンク境界から 0.1 秒の手先の加速度の最大値を比べる（`results/real/seam_v1_real.json`）。

## 5. 図と動画

- 説明資料の図：`figures/make_fig_mechanism.py`（図 1）、`make_fig_frames.py`（図 2）、`make_fig_timeline.py`（図 3）、`make_fig_screening.py`（図 4）。`make_fig_adherence.py`・`make_fig_kappa.py`・`make_fig_rule_concept.py` の図は動画で使う（説明資料からは 12/15 に外した）。`make_fig_core.py` は前の版の図。図 1・4 と `fig_adherence`・`fig_rule_concept` は `results/` の JSON だけを読む。図 1 と `fig_adherence` は設定を印（形＝ガイダンス範囲、塗り＝基準との違い）で表し、図の下の表に設定値を書く（共通の部品は `figures/fig_rtc_common.py`。文字・印・誤差棒の重なりを数え、重なりがあれば止まる）。
- 動画：`video/replay_render.py` がフルロールアウトの記録の行動を LIBERO で 1 ステップずつ再生して描画し（方策は動かさない。手先の位置が記録と完全に一致したものだけ使う）、`video/make_video.py` が `video/video_spec.yaml` の場面の表どおりに組み立てる（読み上げは VOICEVOX。「原論文」「追従度」など読み違える語は、`make_video.py` の `USER_WORDS` を合成の前に VOICEVOX の利用者辞書に登録して読ませ、読みは `video/check_kana.py` で確かめる）。場面の図は `figures/` の PNG を使う。`video/make_gif.py` は README の GIF を作る。

## 6. 記録からの選定の評価（2026-12-14 に足した解析）

共通の 8 設定（README の付録の ZEROSb5・E10b5・E20b5・E10Lb10・E44b1・E44b5・H44b5・R44b5）で、記録からの選定が、フルロールアウトで基準（境界の比 1.10 以下）を満たす設定の中の最良の設定を選ぶかを、LIBERO の 2 方策と立方体の課題で調べた（説明資料の 4.3・4.4 節）。正解はフルロールアウトの成功率と境界の比から決め、選び方ごとに、全記録での選択と記録の再抽出（2,000 回）での選択の分布を比べる。選び方は、記録による境界の比で判定するもの（M1〜M5）、決め打ち（M6 LeRobot 既定、M7 重複区間全体）、フルロールアウトの境界の比で判定するもの（O1〜O4）で、定義は `sel_eval.py` の `select_all`。あわせて、実行区間の最初のステップの追従度が 0.50 以上かで判定し、その中で κmax（並進・回転とグリッパの追従度の大きい方）が最小の設定を選ぶ「最初のステップによる選定法」を当てた。閾値 0.50 は LIBERO と予備の模擬課題の記録で決めたもので、立方体の課題の記録で確かめた（`sel_eval_own.json` の `prospective`。H1：この判定がフルロールアウトの境界の比による判定と一致するか、H2：この選定法が正しい選定をするか）。予備の模擬課題の記録と集計のコード（`thesis_analysis.py`）は含めておらず、公開版の `sel_eval.json` からはその結果（`cases.t1`）を除いた。

立方体の課題で足した実行：

- フルロールアウト：`conf_eval.py full` で、E44b1（重複区間全体・β=1。この課題でフルロールアウトがなかった設定）と、確認の E06b5（範囲 6。最初のステップによる選定法が 15 候補から選んだ設定。8 設定の評価の後に実行した）を、MAIN・S7 と同じ方策・シード・条件（各 300 試行、推論時間の実測分布、s = 8、上限 90 s）で実行した。計画は `configs/conf_eval_sel_A.txt`（`run_conf_eval.ps1 -Workers 2` で、記録したときと同じ `--shard 0/2`・`1/2` に分ける）、記録は `outputs/conf/eval/SEL/<方策>/<設定>_measured`。E06b5 はこのために `conf_eval.py` の `LEVELS` に足した。
- ガイダンスなしの記録の再生：`own_sample.py`（入口は `run_own_sample.ps1 -Shard 0/2` と `1/2`）が、MAIN の `naive_measured` のうちシード 302000〜302007 × 3 色（5 方策で 120 試行）を実行し直して元の記録と全欄で一致するかを確かめ、推論 1, 4, 7, …, 28 で 15 候補のガイダンス付きのチャンクを作る（`outputs/conf/eval/SEL/<方策>/sample`）。LIBERO の `adherence_sample.py` にあたる。

解析（`scripts/conf/`。出力は立方体の課題の解析も含めて `outputs/libero/` に書き、`results/libero/` に写した）：

| スクリプト | 読むもの | 出力（`results/`） | 中身（説明資料） |
|---|---|---|---|
| `sel_eval.py` | LIBERO のフルロールアウト（`s12_analysis.py` と同じ組）と記録の再生（`m1_open_*`） | `libero/sel_eval.json` | LIBERO の 2 方策の正解、選び方ごとの選択と記録の再抽出での物差し（正しい選定の割合など）、順位相関、閉ループで確かめる場合の試算、上限（1.05〜1.20）の感度（表 3、図 4） |
| `first_step_libero.py` | LIBERO の記録の再生、`sel_eval.json` | `libero/first_step_libero.json` | LIBERO の最初のステップ・それ以降の追従度と、最初のステップによる選定法（閾値を決めたデータでの記述。表 2、図 1） |
| `sel_eval_own.py` | 立方体の課題の MAIN・S7・SEL のフルロールアウト（9 つ × 300 試行）、記録の再生（120 試行）、`conf/eval/S7/s7_analysis.json`（照合） | `libero/sel_eval_own.json` | `sel_eval.py` と同じ評価、最初のステップによる判定の確かめ（H1・H2）、各設定とガイダンスなしの対の差（8 設定で Holm 法。表 2・3、図 1・4） |
| `cands15_own.py` | 立方体の課題の記録の再生 | `libero/sel_eval_own_cands15.json` | 15 候補の追従度と記録による境界の比（4.4 節） |
| `e06_check_own.py` | E06b5 と、ガイダンスなし・E10b5・E10Lb10 のフルロールアウト | `libero/sel_eval_own_e06.json` | 範囲 6 の成功率・境界の比・ガイダンスなしなどとの対の差（4.4 節、図 1） |

対の差の Newcombe の区間・McNemar の正確検定・Holm 法と追従度の式は `sel_stats.py`（結果の JSON を作ったときの式を写したもの。`main_analysis.py` の同じ量とは計算の細部が違う）。

図（`figures/`。`results/libero` の JSON だけを読む）：

| 図 | 中身 | 読む JSON |
|---|---|---|
| `fig_mechanism.png`（`make_fig_mechanism.py`、説明資料の図 1） | 最初のステップの追従度とフルロールアウトの境界の比、それ以降の追従度と成功率の差 | `first_step_libero.json`・`s11_analysis.json`・`s12_analysis.json`・`sel_eval_own.json`・`sel_eval_own_cands15.json`・`sel_eval_own_e06.json` |
| `fig_adherence.png`（`make_fig_adherence.py`、動画） | 実行区間の追従度（κmax）とガイダンスなしとの成功率の差、設定の表 | `s11_posthoc_channels.json`・`s11_analysis.json`・`s12_analysis.json`・`sel_eval_own.json` |
| `fig_screening.png`（`make_fig_screening.py`、説明資料の図 4） | フルロールアウトと記録の再生の境界の比と、各選定法が全記録で選ぶ設定 | `sel_eval.json`・`sel_eval_own.json`・`first_step_libero.json` |
