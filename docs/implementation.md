# 実装の解説

どのファイルが何をして、試行の記録から説明資料の表と図までどう流れるかをまとめる。節・表・図の番号は説明資料（`docs/PAI応用2最終課題_Fuji1192.pdf`）のもの。設定の記号（E10b5 など）は README の付録を参照。

## 1. ガイダンスの計算

`src/recovla/policy/rtc_guided.py` の `GuidedRTCProcessor` が、LeRobot 0.6.1 の RTCProcessor を置き換える。既定（`jacobian="identity"`）では LeRobot 0.6.1 の `denoise_step` とすべての値が同じ出力になり（`tests/test_rtc_guided.py`）、次元ごとの重みの形（`comp_schedule`。グリッパのみ・並進・回転のみ・並進のみ・回転のみの設定）と、原論文のベクトル・ヤコビアン積（`jacobian="vjp"`）を足してある。設定の定義は `libero/branch_libero.py` の `LEVELS` と `libero/adherence_sample.py` の `EXTRA`（15 候補）、立方体の課題は `scripts/conf/conf_eval.py` の `LEVELS`。

J = I（補正を方策のヤコビアンに通さない）なので、各ステップを前のチャンクへ引く強さは設定の値（重み × 係数 min(β, c_τ)）で決まる。説明資料 3.1 節の 2 つの強さ（最初に実行するステップの強さ S_first、実行区間の強さ S_exec）は、`scripts/conf/sel_eval.py` の `prefix_weights`（LeRobot 0.6.1 の `get_prefix_weights` と同じ重み）と `coeff_mean`（係数の平均）から、`scripts/conf/revise/rv4_rules.py` の `s_first`・`s_exec` が計算する。

## 2. LIBERO の試行

`libero/branch_libero.py` が 1 試行を実行する。制御は 20 Hz、チャンクの長さ 50、推論は 6 ステップごと、推論遅延 4 ステップ（推論の計算中はシミュレーションを止める）。推論 i の初期雑音は環境のシードと i から決めるので、設定の間で同じになる。

| 試行の種類 | 入口 | 記録の置き場所 | 説明資料 |
|---|---|---|---|
| 基準ロールアウト（全試行をガイダンスなしで実行し、状態・行動・チャンクを保存） | `run_s8_front.ps1`（π0.5 のシード 3000〜8000 は `run_s4_front.ps1` も） | `<実行>/front/` | すべての比較の基準 |
| フルロールアウト（試行の最初からその設定で実行） | `run_s8_arms.ps1`（遅延区間のみ・LeRobot 既定・重複区間全体）、`run_s10.ps1`（範囲 10）、`run_s11.ps1`（重複区間全体・β=1、グリッパのみ重複区間全体）、`run_s12.ps1`（並進・回転のみ重複区間全体、範囲 20）、`run_sel.ps1`（15 候補の追加：範囲 10・β=10、範囲 8） | `<実行>/<設定>_T0/` | 表 2・3、図 1・3・4 |
| 分岐ロールアウト（後に失敗した把持の試みの開始時点から、各設定で実行） | `run_s4_arms.ps1`、`run_s8_arms.ps1`、`run_s9.ps1` | `<実行>/<設定>_B1/` | 説明資料には載せていない |
| ガイダンスなしの記録の再生（環境には入力せず、候補ごとにチャンクを作り直す） | `run_m1.ps1`（`adherence_sample.py`）、`run_v1_vjp.ps1`（`adherence_sample_vjp.py`） | `<実行>/`（推論ごとの追従度と境界の変化） | 3.1・4.3・4.5 節、5 章 |

各試行の記録は `<試行>.json`（成否・推論の記録・最初の失敗）、`<試行>.npz`（手先・物体の位置・接触・実行した行動）、`<試行>_tape.npz`（推論ごとのチャンク）。この記録は大きいので含めていない。

## 3. 解析

`scripts/conf/` のスクリプトが記録を読み、`outputs/` に JSON を書く（`results/` に写した）。統計の部品は `main_analysis.py`（McNemar の正確検定 `mcnemar`、対応のある差の Newcombe の区間 `newcombe_paired`、Holm 法 `holm`）と `s10_analysis.py`（2 設定の組の比較 `cmp_pair`、課題を単位にしたブートストラップ `boot_diff`）、選定の評価と第 5 版の再計算では `sel_stats.py`（結果の JSON を作ったときの式を写したもの）にあり、ほかのスクリプトが読み込む。

| スクリプト | 出力（`results/`） | 説明資料 |
|---|---|---|
| `s12_analysis.py` | `libero/s12_analysis.json` | 表 2（LIBERO の成功率とガイダンスなしとの差。8 設定がそろう対） |
| `s11_analysis.py`、`s11_posthoc_channels.py`、`s11_rank_boot.py` | `libero/s11_*.json` | 前の版の解析（6 設定の対）。説明資料には載せていない |
| `m1_analysis.py`、`m1_cost_reliability.py` | `libero/m1_analysis.json`、`m1_cost_reliability.json` | 4.6 節（成功率で選ぶ場合の試行数） |
| `sel_analysis.py` | `libero/sel_analysis.json` | 表 3（範囲 10・β=10） |
| `s8_analysis.py`、`s9_analysis.py`、`s10_analysis.py` | `libero/s8_analysis.json`、`s9_analysis.json`、`s10_analysis.json` | 分岐ロールアウトとブートストラップの区間（説明資料には載せていない） |
| `v1_vjp_analysis.py` | `libero/v1_vjp_analysis.json` | 5 章（原論文のヤコビアン） |
| `check_numbers.py`、`check_setting_strength.py` | 照合の表示だけ | 前の版の原稿（2026-11）の LIBERO の数字の照合、設定値から求めた強さ |

記録からの選定の評価（`sel_eval.py` ほか）はこの文書の 6 節、研究の原稿の第 5 版の再計算（`scripts/conf/revise/`）は 7 節。

## 4. 立方体の課題と実機

立方体の課題（応用1 の箱入れ。MuJoCo の Franka Panda が立方体を箱へ入れる。SmolVLA 5 方策）は、`scripts/30_f.py`・`scripts/real/regen_data.py`・`scripts/conf/conf_data.py`（学習データの生成）→ `conf_train.py`（学習）→ `conf_eval.py`（計画は `configs/conf_eval_*.txt`、`run_conf_eval.ps1` で並列に実行）→ `conf_score.py`（採点）→ `s6_analysis.py`・`s7_analysis.py`・`t5_own_seeds.py` の順。環境と実行系は `src/recovla/`（シミュレーションは `sim/`、実機に合わせたセンサと制限層は `harness/`・`runtime/`、非同期実行と RTC の呼び出しは `runtime/runner.py`・`policy/runner.py`）。制御は 10 Hz（行動 1 つが物理の 50 ステップ）。説明資料の成功率のフルロールアウトは、推論時間の実測の分布（`configs/latency_conf_v1.json`）から引き、8 ステップごとに推論した。必要なものと順序は README の「再現に要るもの」。

実機での再生（4.7 節）は、`scripts/real/export_seam_replay.py` が立方体の課題のフルロールアウトの記録から 1 kHz の関節位置の指令を書き出し、`build_seam_bundle.py` が実機側に渡す一式を作る。実機で再生した記録を `seam_real_analysis.py` が読み、チャンク境界から 0.1 秒の手先の加速度の最大値を比べる（`results/real/seam_v1_real.json`）。同じ 10 組の差に、いくつかの区間と検定（ブートストラップ、t 検定、符号検定など）を当てたのが `scripts/conf/revise/rv3_real.py`（`results/libero/revise_20261215/rv3_real.json`）。

## 5. 図と動画

- 説明資料の図：`figures/make_fig_tradeoff.py`（図 1）、`make_fig_weights.py`（図 2）、`make_fig_mechanism.py`（図 3）、`make_fig_screening.py`（図 4）。研究の原稿の第 5 版の図を、日本語で、範囲 10 を説明資料と動画の青で描く。`make_fig_weights.py` 以外は `results/` の JSON だけを読み、設定を印（形＝ガイダンス範囲、塗り＝基準との違い）で表して図の下の表に設定値を書く（共通の部品は `figures/fig_rtc_common.py`。文字・印・誤差の線の重なりを数え、重なりがあれば止まる）。`make_fig_mechanism.py` は順位相関を `values_v5.json`（7 節）から読むので、先に `values_v5.py` を動かす。
- 動画の図：上の 4 つと `make_fig_rule_concept.py`（チャンクと RTC の考え方）。`make_fig_frames.py` は README の GIF と同じ場面の静止画を並べた図。
- 動画：`video/replay_render.py` がフルロールアウトの記録の行動を LIBERO で 1 ステップずつ再生して描画し（方策は動かさない。手先の位置が記録と完全に一致したものだけ使う）、`video/make_video.py` が `video/video_spec.yaml` の場面の表どおりに組み立てる（読み上げは VOICEVOX。「原論文」「追従度」など読み違える語は、`make_video.py` の `USER_WORDS` を合成の前に VOICEVOX の利用者辞書に登録して読ませ、読みは `video/check_kana.py` で確かめる）。場面の図は `figures/` の PNG を切り抜いて使い、独自の記号の入った軸の名前は切り落として画面の文で書く。`video/make_gif.py` は README の GIF を作る。

## 6. 記録からの選定の評価（2026-12-14 に足した解析）

共通の 8 設定（README の付録の ZEROSb5・E10b5・E20b5・E10Lb10・E44b1・E44b5・H44b5・R44b5）で、記録からの選定が、フルロールアウトで基準（境界の比 1.10 以下）を満たす設定の中の最良の設定を選ぶかを、LIBERO の 2 方策と立方体の課題で調べた。正解はフルロールアウトの成功率と境界の比から決め、選び方ごとに、全記録での選択と記録の再抽出（2,000 回）での選択の分布を比べる。選び方は、記録による境界の比で判定するもの（M1〜M5）、決め打ち（M6 LeRobot 既定、M7 重複区間全体）、フルロールアウトの境界の比で判定するもの（O1〜O4）で、定義は `sel_eval.py` の `select_all`。あわせて、実行区間の最初のステップの追従度が 0.50 以上かで判定し、その中で κmax が最小の設定を選ぶ「最初のステップの規則」を当てた（閾値 0.50 は LIBERO の記録で決め、立方体の課題の記録で確かめた。`sel_eval_own.json` の `prospective`）。

立方体の課題で足した実行：

- フルロールアウト：`conf_eval.py full` で、E44b1（重複区間全体・β=1）、E06b5（範囲 6。最初のステップの規則が 15 候補から選んだ設定）、E08b5（範囲 8。設定の値の規則が 15 候補から選んだ設定。規則と閾値を決めた後に実行）を、MAIN・S7 と同じ方策・シード・条件（各 300 試行、推論時間の実測分布、s = 8、上限 90 s）で実行した。計画は `configs/conf_eval_sel_A.txt`、記録は `outputs/conf/eval/SEL/<方策>/<設定>_measured`。E06b5・E08b5 はこのために `conf_eval.py` の `LEVELS` に足した。
- ガイダンスなしの記録の再生：`own_sample.py`（入口は `run_own_sample.ps1 -Shard 0/2` と `1/2`）が、MAIN の `naive_measured` のうちシード 302000〜302007 × 3 色（5 方策で 120 試行）を実行し直して元の記録と全欄で一致するかを確かめ、推論 1, 4, 7, …, 28 で 15 候補のガイダンス付きのチャンクを作る（`outputs/conf/eval/SEL/<方策>/sample`）。LIBERO の `adherence_sample.py` にあたる。

| スクリプト | 読むもの | 出力（`results/`） | 中身 |
|---|---|---|---|
| `sel_eval.py` | LIBERO のフルロールアウト（`s12_analysis.py` と同じ組）と記録の再生（`m1_open_*`） | `libero/sel_eval.json` | LIBERO の 2 方策の正解、選び方ごとの選択と記録の再抽出での正しい選定の割合、順位相関、閉ループで確かめる場合の試算、上限の感度 |
| `first_step_libero.py` | LIBERO の記録の再生、`sel_eval.json` | `libero/first_step_libero.json` | LIBERO の最初のステップ・それ以降の追従度と、最初のステップの規則 |
| `sel_eval_own.py` | 立方体の課題の MAIN・S7・SEL のフルロールアウト、記録の再生（120 試行） | `libero/sel_eval_own.json` | `sel_eval.py` と同じ評価、最初のステップの規則の確かめ、各設定とガイダンスなしの対の差、記録した推論の推論遅延の分布 |
| `cands15_own.py` | 立方体の課題の記録の再生 | `libero/sel_eval_own_cands15.json` | 15 候補の追従度と記録による境界の比 |
| `e06_check_own.py` | E06b5 と、ガイダンスなし・E10b5・E10Lb10 のフルロールアウト | `libero/sel_eval_own_e06.json` | 範囲 6 の成功率・境界の比・対の差 |

## 7. 研究の原稿の第 5 版の再計算（2026-12-15〜16 に足した解析、`scripts/conf/revise/`）

第 5 版では、主張を「設定の値から計算できる強さで基準を満たす設定を見分け、短い閉ループの試行で確かめる」に組み直した。そのための計算が `scripts/conf/revise/` にあり、出力を `results/libero/revise_20261215/` に写した（試行の記録を読むものは、`outputs/` に記録があるときだけ動く）。

| スクリプト | 読むもの | 出力 | 中身（説明資料） |
|---|---|---|---|
| `rv1_start_sens.py` | 立方体の課題の記録の再生と元の試行の実行系の記録 | `rv1_start_sens.json` | 記録した推論に割り当てる推論遅延の 3 通り（ガイダンスが使った値・実際の値・ガイダンス付きの分布から引いた値）での記録の再生による比と選定（4.5 節、図 4） |
| `rv1_unreported.py` | 立方体の課題の追加の設定のフルロールアウト | `rv1_unreported.json` | 並進のみ・回転のみ・VJP の重複区間全体の成功率と境界の比（4.2・4.3 節、図 1・3） |
| `rv3_cube_cluster.py` | 立方体の課題のフルロールアウト | `rv3_cube_cluster.json` | 配置・場面のシードを単位にした頑健な分散の部品と区間（`rv6_common.py` が使う） |
| `rv4_rules.py` | `sel_eval*.json`・`rv1_*.json`・`rv3_cube_cluster.json`、フルロールアウトの記録 | `rv4_rules.json` | S_first・S_exec、LIBERO だけで決める閾値 t* = 1.665 と各場合の当たり、設定の値の規則、閉ループの確かめの模擬（3・4 章、表 3、図 3） |
| `rv5_text_values.py` | LIBERO のフルロールアウトの記録、`rv4_rules.json` | `rv5_text_values.json` | LIBERO の 8 設定がそろう対での差（範囲 44 の 3 設定の比較など）、LIBERO の 15 候補での設定の値の規則（4.2・4.6 節） |
| `rv6_common.py`、`rv6_seed.py` | 立方体の課題のフルロールアウト | `rv6_seed.json` | 立方体の課題の差の区間と p を、20 の場面のシードを単位にした頑健な分散で計算し直す。r_full のブートストラップ（表 2、図 1・3） |
| `rv6_replay.py` | LIBERO と立方体の課題の記録の再生 | `rv6_replay.json` | 記録の再生による比の閾値を LIBERO で合わせ直す（t_rec = 1.33。4.5 節、表 3） |
| `rv6_e08.py`、`rv6_e08_libero.py` | 範囲 8 のフルロールアウト（立方体の課題 300 試行、LIBERO 方策ごとに 2,000 試行） | `rv6_e08.json`、`rv6_e08_libero.json` | 範囲 8 の成功率、境界の比、範囲 10・ガイダンスなしとの差（4.6 節、表 3） |
| `rv3_real.py` | `results/real/seam_v1_real.json` と同じもの | `rv3_real.json` | 実機の再生の差に当てた区間と検定（4.7 節） |
| `values_v5.py` | `results/` の JSON だけ（試行の記録は読まない） | `values_v5.json` | S_first・S_exec・閾値・規則の選択・順位相関・判定のゆとり・t_rec を設定の値と公開の JSON から計算し直し、上の出力と 83 項目で照らす。説明資料の数値の出どころ（`presented`）もまとめる |

依存の順：`rv1_*`・`rv3_cube_cluster` → `rv4_rules` → `rv5_text_values`・`rv6_seed`・`rv6_replay`・`rv6_e08*` → `values_v5` → 図（`figures/make_fig_*.py`）。`rv4_rules.py` と `values_v5.py` には `--selftest` がある。
