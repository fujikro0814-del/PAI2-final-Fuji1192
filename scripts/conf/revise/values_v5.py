"""説明資料・README・動画（第 5 版の内容）に出す数値を、公開した結果の JSON と設定の値から計算し直して照らし、1 つの JSON にまとめる。

目的
  説明資料などの数値は、results/ の JSON（解析の出力。試行ごとの記録は含まない）から作り直せるようにする。
  このスクリプトは試行の記録を読まずに、次の 2 種類を行う。
    (1) 計算し直せるもの：設定の値だけで決まる強さ（S_first・S_exec）、LIBERO で決める閾値 t*、設定の値の規則の選択、
        境界の基準を満たす設定の中の順位相関、判定のゆとり、記録の再生の比の閾値 t_rec。
        研究の解析の出力（rv4_rules.json・rv5_text_values.json・rv6_replay.json）と一致しなければ止まる。
    (2) 写すもの：試行の記録から計算した値（範囲 8 の結果、場面のシード 20 個を単位にした区間、閉ループの確かめの模擬、実機など）を、
        出どころの JSON と鍵を添えて集める（presented）。説明資料の数値はここから引く。

記号（毎回使うもの）
  S_first：最初に実行するステップ d での並進のガイダンスの重み × 生成の 10 ステップの min(β, c_τ) の平均（設定の値と遅れ d で決まる）
  S_exec ：実行区間（ステップ d〜d+s−1）の重みの平均 × 同じ係数の平均
  r_full ：フルロールアウトの境界の比（チャンク境界の指令の変化 ÷ それ以外、どちらも 90 パーセンタイル）。1.10 以下で「基準を満たす」
  r_rec  ：ガイダンスなしの記録の再生から見積もった境界の比
  Δ      ：ガイダンスなしとの成功率の差（ポイント）。低下は −Δ
  場合   ：libero_pi05（LIBERO の π0.5）、libero_sv（LIBERO の SmolVLA）、cube（立方体の課題）

入力（読むだけ。どれもリポジトリの results/ の下）
  libero/sel_eval.json            LIBERO の正解（Δ・r_full）、記録の追従度 κmax、記録の再生の比 r_rec
  libero/first_step_libero.json   LIBERO の最初のステップ・それ以降の追従度（κfirst・κlater）
  libero/s12_analysis.json        LIBERO の成功率と、ガイダンスなしとの対の差（8 設定がそろう対）
  libero/sel_eval_own.json        立方体の課題の正解・追従度・記録した推論の遅れの分布
  libero/sel_eval_own_e06.json    立方体の課題の範囲 6
  libero/sel_analysis.json        LIBERO π0.5 の範囲 10・β=10
  libero/m1_cost_reliability.json 成功率で選ぶ場合の試行数（LIBERO）
  libero/revise_20261215/*.json   研究の第 5 版の再計算（rv1・rv3・rv4・rv5・rv6）
出力
  results/libero/revise_20261215/values_v5.json（figures/ の図のスクリプトも、順位相関をここから読む）

動かし方（リポジトリの根で）
  python scripts\\conf\\revise\\values_v5.py              計算し直して照らし、JSON を書く
  python scripts\\conf\\revise\\values_v5.py --selftest   部品（順位相関・ゆとり・最大ガイダンス範囲）の確かめ
  （numpy と scipy があればよい。GPU・シミュレータ・試行の記録は要らない）

読む順（依存の順）
  1. 設定の値から S_first・S_exec・最大ガイダンス範囲       setting_values()
  2. LIBERO で閾値 t* を決め、各場合の当たりを数える        threshold_block()、main() の 2
  3. 設定の値の規則（8 設定と 15 候補）                      main() の 3（rv4_rules.rule_select）
  4. 順位相関（正確な並べ替えの p）と判定のゆとり             exact_perm()・rank_block()・margin_block()
  5. 記録の再生の比の閾値 t_rec を LIBERO で合わせ直す       replay_block()
  6. 試行の記録から計算した値を写して集める                  presented_block()
  7. 本体と自己点検                                          main()・selftest()
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent                 # scripts/conf/revise
CONF = HERE.parent                                     # scripts/conf
ROOT = CONF.parents[1]                                 # リポジトリの根
for _p in (HERE, CONF, ROOT / "libero"):
    sys.path.insert(0, str(_p))
import rv4_rules as R4  # noqa: E402  S_first・S_exec・閾値の区間・設定の値の規則（設定の値だけを使う関数）
import rv6_common as C6  # noqa: E402  「値 ≤ t なら満たす」の閾値の区間（記録の再生の比の合わせ直し）

SE = R4.SE                                             # sel_eval：重みの式、順位相関、選定の正しさの物差し
RES = ROOT / "results"
LIB = RES / "libero"
RV = LIB / "revise_20261215"
OUT = RV / "values_v5.json"
CUT = 1.10                                             # 境界の基準（r_full ≤ 1.10）
FIRST_CUT = 0.50                                       # 最初のステップの追従度の閾値（LIBERO の記録で決めた）
LIBERO = ("libero_pi05", "libero_sv")
CASES = LIBERO + ("cube",)
MODEL = {"libero_pi05": "pi05", "libero_sv": "sv"}
COMMON8 = list(R4.COMMON8)                             # delay, E10, E20, default, beta1, full, grip, arm
NAMES8 = dict(R4.NAMES8)                               # 呼び名 → 記録の名前（ZEROSb5 など）
# 15 候補（記録の名前）→ 呼び名。8 設定は呼び名に、範囲 6 は E06、ほかは記録の名前のまま（rv4・rv5 と同じ）
KEY15 = {c: R4.INV8.get(c, "E06" if c == "E06b5" else c) for c in R4.CANDS15}
EXTRA = {"T44": "T44b5", "Q44": "Q44b5", "E06": "E06b5"}   # 立方体の課題でだけフルロールアウトした追加の設定
TOL = 1e-9


def rd(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def close(a, b, tol=TOL) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def stop(msg: str):
    raise SystemExit(f"STOP: {msg}")


# ------------------------------------------------------------------ 1. 設定の値だけで決まる強さ

def horizon(name: str, ddist: dict) -> float:
    """最大ガイダンス範囲：重みが 0 でないステップの数（成分の大きい方）。遅延の区間だけの成分は遅れ d の平均。"""
    et, er, eg, _, _ = R4.CFG3[name]
    d_mean = sum(int(d) * float(p) for d, p in ddist.items())
    return max(d_mean if e == "d" else float(e) for e in (et, er, eg))


def setting_values(ddist: dict, s: int, names: dict) -> dict:
    """names ＝ {呼び名: 記録の名前}。設定ごとの S_first・S_exec・最大ガイダンス範囲（rv4_rules と同じ関数）。"""
    return {k: {"name": v, "s_first": R4.s_first(v, ddist), "s_exec": R4.s_exec(v, s, ddist), "horizon": horizon(v, ddist)}
            for k, v in names.items()}


# ------------------------------------------------------------------ 2. 閾値 t*（LIBERO だけで決める）

def threshold_block(sf_lib: dict, rfull: dict) -> dict:
    """rfull ＝ {場合: {設定: r_full}}。「S_first ≥ t なら基準を満たす」と判定したときの誤りが、LIBERO の 2 方策の 8 設定で
    最少になる t の区間 (lo, hi] と、その中点 t*。各場合の当たりの数も出す。"""
    groups = {c: (sf_lib, {k: rfull[c][k] <= CUT for k in COMMON8}) for c in LIBERO}
    bi = R4.best_interval(R4.threshold_pieces(groups))
    if len(bi["intervals"]) != 1:
        stop(f"誤りが最少の区間が 1 つでない {bi}")
    lo, hi = bi["intervals"][0]["t_range_open_closed"]
    return {"interval_open_closed": [lo, hi], "t_star": (lo + hi) / 2.0, "libero_min_errors": bi["min_errors"],
            "libero_errors": bi["intervals"][0]["errors"]}


# ------------------------------------------------------------------ 4. 順位相関と判定のゆとり

_PERMS: dict = {}


def exact_perm(x, y) -> dict:
    """Spearman の順位相関 ρ（同じ値は平均の順位）と、y の全 n! 通りの並べ替えによる正確な両側の p
    （|ρ| が観測以上になる並べ替えの割合）。研究の解析と同じ計算。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r0 = SE.spearman(x, y)
    if r0 is None:
        return {"rho": None, "p_two": None, "n": len(x)}
    rx, ry = rankdata(x), rankdata(y)
    rx = (rx - rx.mean()) / np.sqrt(((rx - rx.mean()) ** 2).sum())
    ryc = ry - ry.mean()
    n = len(y)
    if n not in _PERMS:                                # n ≤ 8 なので全部の並べ替えを列挙できる
        _PERMS[n] = np.array(list(itertools.permutations(range(n))))
    r = (ryc[_PERMS[n]] @ rx) / np.sqrt((ryc ** 2).sum())
    return {"rho": r0, "p_two": float(np.mean(np.abs(r) >= abs(r0) - 1e-12)), "n": n}


MEASURES = ("horizon", "s_first", "s_exec", "k_first", "k_later", "k_max")


def rank_block(vals: dict, loss: dict, passed: dict) -> dict:
    """vals ＝ {設定: {指標: 値}}、loss ＝ {設定: −Δ}。8 設定（all8）と基準を満たす設定（F）で、指標と低下の順位相関。"""
    subsets = {"all8": list(COMMON8), "F": [c for c in COMMON8 if passed[c]]}
    out = {}
    for sn, sub in subsets.items():
        out[sn] = {"settings": sub}
        for m in MEASURES:
            out[sn][m] = exact_perm([vals[c][m] for c in sub], [loss[c] for c in sub])
    return out


def margin_block(x: dict, passed: dict) -> dict:
    """判定のゆとり：基準を満たす設定の最小の値 ÷ 満たさない設定の最大の値（1 より大きければ 1 つの閾値で分けられる）。"""
    pv = [x[c] for c in COMMON8 if passed[c]]
    fv = [x[c] for c in COMMON8 if not passed[c]]
    return {"min_pass": min(pv), "max_fail": max(fv), "ratio": (min(pv) / max(fv)) if max(fv) > 0 else None}


# ------------------------------------------------------------------ 5. 記録の再生の比の閾値 t_rec

def replay_block(sel: dict, rfull: dict, cube_rec: dict, cube_rfull: dict) -> dict:
    """「r_rec ≤ t なら基準を満たす」の閾値を、LIBERO の 2 方策の 8 設定で誤りが最少になる区間（複数なら最も広い有限の区間）の
    中点として決める（rv6_common の関数）。LIBERO と、立方体の課題の 3 通りの遅れの割り当てでの判定を数える。"""
    rec = {c: sel[c]["eval"]["rec_ratio"] for c in LIBERO}
    groups = {c: ({k: rec[c][k] for k in COMMON8}, {k: rfull[c][k] <= CUT for k in COMMON8}) for c in LIBERO}
    pick = C6.pick_interval(C6.min_error_intervals(groups, larger_passes=False))
    t_rec = pick["midpoint"]
    out = {"t_rec": t_rec, "interval": pick["range"], "libero": {}, "cube": {}}
    for c in LIBERO:
        same_110 = [k for k in COMMON8 if (rec[c][k] <= CUT) == (rfull[c][k] <= CUT)]
        none_same = (sel[c]["eval"]["rec_ratio_none"] <= CUT) == (sel[c]["truth"].get("rfull_none", 9.9) <= CUT)
        hit_cal = [k for k in COMMON8 if (rec[c][k] <= t_rec) == (rfull[c][k] <= CUT)]
        out["libero"][c] = {"same_side_110_of_8": len(same_110), "excluded_by_110": [k for k in COMMON8 if rfull[c][k] <= CUT < rec[c][k]],
                            "hit_t_rec_of_8": len(hit_cal), "rec_ratio_none": sel[c]["eval"]["rec_ratio_none"], "none_same_side": none_same}
    for v, rr in cube_rec.items():
        out["cube"][v] = {"pass_110": [k for k in COMMON8 if rr[k] <= CUT],
                          "wrong_110": [k for k in COMMON8 if (rr[k] <= CUT) != (cube_rfull[k] <= CUT)],
                          "wrong_t_rec": [k for k in COMMON8 if (rr[k] <= t_rec) != (cube_rfull[k] <= CUT)],
                          "rec_ratio_F": {k: rr[k] for k in COMMON8 if cube_rfull[k] <= CUT}}
    return out


# ------------------------------------------------------------------ 6. 試行の記録から計算した値を写す

def cmp(d: dict, src: str) -> dict:
    """対の差（ポイント）と 95% 区間を、出どころを添えて写す。"""
    return {"diff_pt": d["diff_pt"], "ci95_pt": list(d["ci95_pt"]), "source": src}


def presented_block(J: dict) -> dict:
    s12, own, e06, rv6s, rv5 = J["s12"], J["own"], J["e06"], J["rv6_seed"], J["rv5"]
    out = {}
    # LIBERO：8 設定がそろう対（π0.5 1862・SmolVLA 1858）での成功率とガイダンスなしとの差
    for c in LIBERO:
        b = s12["blocks"][MODEL[c]]
        out[c] = {"pairs": b["pairs_pick"], "rate_none": b["rate_pick"]["naive"]["p"],
                  "vs_none": {k: cmp(b["vs_naive_pick"][NAMES8[k]], "s12_analysis.json blocks.<方策>.vs_naive_pick") for k in COMMON8},
                  "rfull": {k: J["sel"][c]["truth"]["rfull"][k] for k in COMMON8}}
        a8 = rv5["libero_all8"]["cases"][c]["comparisons"]
        out[c]["within44"] = {k: {**cmp(a8[k], "rv5_text_values.json libero_all8"),
                                  "p_holm_per_policy": a8[k]["p_holm_within44_per_policy"]} for k in ("beta1-full", "grip-full")}
        out[c]["E10-default"] = cmp(a8["E10-default"], "rv5_text_values.json libero_all8")
        # 範囲 10 − 遅延区間のみ：同じ対なので、ガイダンスなしとの差どうしの差（点推定）
        out[c]["E10-delay_point"] = b["vs_naive_pick"]["E10b5"]["diff_pt"] - b["vs_naive_pick"]["ZEROSb5"]["diff_pt"]
    # 立方体の課題：場面の種（20）を単位にした頑健な区間（rv6_seed.json）
    sc = rv6s["seed_cr"]
    out["cube"] = {"pairs": rv6s["pairs"], "rate_none": own["truth"]["rate_naive"],
                   "vs_none": {k: cmp(sc[k], "rv6_seed.json seed_cr") for k in COMMON8 + ["T44", "Q44", "VJP", "E06"]},
                   "p_holm_vs_none": {k: sc[k]["p_holm"] for k in COMMON8 + ["T44", "Q44", "VJP", "E06"]},
                   "rfull": {k: rv6s["rfull_boot"][k]["rfull"] for k in COMMON8 + ["T44", "Q44", "VJP", "E06"]},
                   "p_le_110": {k: rv6s["rfull_boot"][k]["p_le_1.10"] for k in COMMON8 + ["T44", "Q44", "E06"]},
                   "comparisons": {k: {**cmp(rv6s["comparisons"][k], "rv6_seed.json comparisons"),
                                       "p_holm": rv6s["comparisons"][k].get("p_holm")}
                                   for k in ("beta1-full", "grip-full", "E10-default", "E10-E20", "E10-delay", "E06-E10")}}
    # 範囲 8（E08b5）：規則を決めた後に回したフルロールアウト
    e8c, e8l = J["rv6_e08"], J["rv6_e08_libero"]["blocks"]
    out["E08"] = {"cube": {"rate": e8c["rate"], "rfull": e8c["rfull_boot"]["rfull"], "p_le_110": e8c["rfull_boot"]["p_le_1.10"],
                           "vs_E10": cmp(e8c["comparisons"]["E08-E10"], "rv6_e08.json"),
                           "vs_none": cmp(e8c["comparisons"]["E08-none"], "rv6_e08.json")}}
    for c in LIBERO:
        b = e8l[MODEL[c]]
        out["E08"][c] = {"pairs": b["pairs_pick"], "rate": b["rate_pick"]["E08b5"]["p"], "rfull": b["boundary_ratio"]["full"],
                         "rec_ratio": b["boundary_ratio"]["method"],
                         "vs_E10": cmp(b["vs_pick"]["E10b5"], "rv6_e08_libero.json"), "vs_none": cmp(b["vs_pick"]["naive"], "rv6_e08_libero.json")}
    # 範囲 6（立方体の課題）と、範囲 10・β=10（LIBERO π0.5）
    out["E06_cube"] = {"rate": e06["rate"] if "rate" in e06 else None, "rfull": e06["rfull"],
                       "vs_none": cmp(sc["E06"], "rv6_seed.json seed_cr"), "vs_E10": cmp(rv6s["comparisons"]["E06-E10"], "rv6_seed.json")}
    sa = J["sel_analysis"]["blocks"]["pi05"]
    out["E10b10_pi05"] = {"rate": sa["rate_pick"]["E10b10"]["p"], "rfull": sa["boundary_ratio"]["full"],
                          "rec_ratio": sa["boundary_ratio"]["method"], "vs_E10": cmp(sa["vs_pick"]["E10b5"], "sel_analysis.json")}
    # 閉ループの確かめの模擬（S_first ≥ t* で絞り、S_exec の小さい順に、設定ごとに n 試行）
    cl = J["rv4"]["closed_loop"]
    out["closed_loop"] = {c: {n: {"mean_trials": cl[c]["by_n"][n]["i"]["mean_closed_trials"],
                                  "p_correct": cl[c]["by_n"][n]["i"]["p_correct_d1"],
                                  "p_infeasible": cl[c]["by_n"][n]["i"]["p_infeasible"]} for n in ("10", "20", "50")}
                          for c in CASES}
    # 成功率で選ぶ場合（LIBERO、基準を満たす設定ごとに n 試行）：正しい選択の割合
    out["success_rate_selection"] = {}
    for c in LIBERO:
        bud = J["m1"]["blocks"][MODEL[c]]["brute"]["budgets"]
        inv = {v: k for k, v in NAMES8.items()}
        out["success_rate_selection"][c] = {
            n: {"trials_per_setting": bud[f"n{n}"]["mean_trials_per_candidate"], "trials_total": bud[f"n{n}"]["mean_trials_total"],
                "p_correct": SE.metrics({inv[k]: v for k, v in bud[f"n{n}"]["dist"].items()}, J["sel"][c]["truth"])["p_correct_d1"]}
            for n in (114, 380, 950)}
    # 実機での開ループの再生（rv3_real.json：範囲 10 − 遅延区間のみ、境界の後 0.1 s の加速度の最大）
    rows = J["rv3_real"]["rows"]
    r = rows["real.A.seam.E10b5-ZEROSb5"]
    out["real"] = {"diff_m_s2": r["mean"], "relative_to_delay": r["relative_to_b_mean"], "boot_ci95": r["boot_percentile_ci95"],
                   "t_p": r["t_p"], "sign_p": r["sign_p"], "n_negative": r["sign_n_negative"], "n": r["n"],
                   "sim_diff_m_s2": rows["sim.A.seam.E10b5-ZEROSb5"]["mean"], "sim_boot_ci95": rows["sim.A.seam.E10b5-ZEROSb5"]["boot_percentile_ci95"],
                   "excess_E10": rows["real.A.excess.E10b5-ZEROSb5"]["mean_a"], "excess_delay": rows["real.A.excess.E10b5-ZEROSb5"]["mean_b"],
                   "excess_none": rows["real.A.excess.naive-ZEROSb5"]["mean_a"] if "real.A.excess.naive-ZEROSb5" in rows else None,
                   "source": "rv3_real.json rows"}
    return out


# ------------------------------------------------------------------ 7. 本体

def load_all() -> dict:
    sel = rd(LIB / "sel_eval.json")["cases"]
    J = {"sel": sel, "fsl": rd(LIB / "first_step_libero.json")["cases"], "s12": rd(LIB / "s12_analysis.json"),
         "own": rd(LIB / "sel_eval_own.json"), "e06": rd(LIB / "sel_eval_own_e06.json"), "sel_analysis": rd(LIB / "sel_analysis.json"),
         "m1": rd(LIB / "m1_cost_reliability.json")}
    for nm in ("rv1_start_sens", "rv1_unreported", "rv3_real", "rv4_rules", "rv5_text_values", "rv6_seed", "rv6_replay",
               "rv6_e08", "rv6_e08_libero"):
        J[nm] = rd(RV / f"{nm}.json")
    J["rv4"], J["rv5"] = J["rv4_rules"], J["rv5_text_values"]
    return J


def main() -> int:
    t0 = time.time()
    J = load_all()
    sel, own, rv4, rv5 = J["sel"], J["own"], J["rv4"], J["rv5"]
    checks = []

    def check(label, ok):
        checks.append({"label": label, "ok": bool(ok)})
        if not ok:
            stop(label)

    # ---- 1. 設定の値（LIBERO：d = 4・s = 6、立方体の課題：記録した推論の遅れの分布・s = 8）
    d_cube = {int(k): float(v) for k, v in own["record"]["d_distribution"].items()}
    names15 = {KEY15[c]: c for c in R4.CANDS15}
    lib = setting_values({4: 1.0}, 6, names15)
    cube = setting_values(d_cube, int(own["s"]), {**names15, "T44": "T44b5", "Q44": "Q44b5"})
    for c in COMMON8:                                    # rv4_rules.json の値・sel_eval の強さと一致するか
        check(f"LIBERO {c} の S_first・S_exec が rv4 と一致", close(lib[c]["s_first"], rv4["config"]["libero"]["values"][c]["s_first"], 1e-12)
              and close(lib[c]["s_exec"], rv4["config"]["libero"]["values"][c]["s_exec"], 1e-12))
        check(f"LIBERO {c} の S_exec が sel_eval.json の強さと一致", close(lib[c]["s_exec"], sel["libero_pi05"]["eval"]["strength"][c], 1e-12))
        check(f"LIBERO {c} の最大範囲が sel_eval.json と一致", close(lib[c]["horizon"], sel["libero_pi05"]["eval"]["max_horizon"][c], 1e-12))
        check(f"立方体 {c} の最大範囲が sel_eval_own.json と一致", close(cube[c]["horizon"], own["eval"]["max_horizon"][c], 1e-12))
    for k, v in cube.items():
        ref = rv4["settings_cube"]["E06" if k == "E06" else k] if k in rv4["settings_cube"] else None
        check(f"立方体 {k} の S_first・S_exec が rv4 と一致", ref is not None and close(v["s_first"], ref["s_first"], 1e-12)
              and close(v["s_exec"], ref["s_exec"], 1e-12))
    for k, v in lib.items():
        ref = rv5["libero15"]["values"][k]
        check(f"LIBERO 15 候補 {k} の S_first・S_exec が rv5 と一致", close(v["s_first"], ref["s_first"], 1e-12) and close(v["s_exec"], ref["s_exec"], 1e-12))

    # ---- 2. 閾値 t*（LIBERO の 2 方策の 8 設定）と当たりの数
    rfull = {c: sel[c]["truth"]["rfull"] for c in LIBERO}
    rf_cube = dict(own["truth"]["rfull"])
    rf_cube.update({"E06": J["e06"]["rfull"], "T44": J["rv1_unreported"]["arms"]["T44b5"]["rfull"],
                    "Q44": J["rv1_unreported"]["arms"]["Q44b5"]["rfull"]})
    sf_lib = {c: lib[c]["s_first"] for c in COMMON8}
    th = threshold_block(sf_lib, rfull)
    check("閾値の区間と t* が rv4 と一致", close(th["t_star"], rv4["threshold"]["t_star"], 1e-12)
          and all(close(a, b, 1e-12) for a, b in zip(th["interval_open_closed"], rv4["threshold"]["interval_open_closed"])))
    t = th["t_star"]
    judged = {"libero_pi05": (sf_lib, rfull["libero_pi05"]), "libero_sv": (sf_lib, rfull["libero_sv"]),
              "cube8": ({c: cube[c]["s_first"] for c in COMMON8}, rf_cube),
              "cube11": ({c: cube[c]["s_first"] for c in COMMON8 + ["T44", "Q44", "E06"]}, rf_cube)}
    th["at_t_star"] = {}
    for nm, (sf, rf) in judged.items():
        j = R4.judge(sf, rf, t)
        th["at_t_star"][nm] = {"n_hit": j["n_hit"], "n": j["n"], "errors": j["errors"]}
        check(f"t* での当たり {nm} が rv4 と一致", j["n_hit"] == rv4["threshold"]["at_t_star"][nm]["n_hit"])
    th["libero_n_hit_total"] = th["at_t_star"]["libero_pi05"]["n_hit"] + th["at_t_star"]["libero_sv"]["n_hit"]
    th["cube_over_interval"] = rv4["threshold"]["cube_over_interval"]        # 区間の中の閾値ごとの立方体の課題の誤り（rv4 から写す）

    # ---- 3. 設定の値の規則（S_first ≥ t* の中で S_exec が最小）
    rule = {}
    for nm, vals in (("libero_8", {c: lib[c] for c in COMMON8}), ("cube_8", {c: cube[c] for c in COMMON8}),
                     ("libero_15", lib), ("cube_15", {k: cube[k] for k in names15})):
        sf = {c: v["s_first"] for c, v in vals.items()}
        se = {c: v["s_exec"] for c, v in vals.items()}
        rule[nm] = {"selection": R4.rule_select(sf, se, t), "candidates": sorted(c for c in sf if sf[c] >= t)}
    check("8 設定から範囲 10 を選ぶ", rule["libero_8"]["selection"] == {"E10": 1.0} == rule["cube_8"]["selection"])
    check("15 候補の規則が rv4（立方体）・rv5（LIBERO）と一致",
          rule["cube_15"]["selection"] == rv4["rule"]["at_t_star"]["cube15"]["selection"]
          and rule["libero_15"]["selection"] == rv5["libero15"]["selection_at_t_star"])

    # ---- 4. 順位相関（低下 −Δ と各指標）と判定のゆとり
    rank, margin, kfirst_hits = {}, {}, {}
    for c in CASES:
        if c == "cube":
            delta, rf, vals_c = own["truth"]["delta"], own["truth"]["rfull"], cube
            win = own["windows"]["by_setting"]
            kmax = {k: own["eval"]["kappa"][k]["exec_max"] for k in COMMON8}
            kf = {k: win[k]["first"] for k in COMMON8}
            kl = {k: win[k]["rest"] for k in COMMON8}
        else:
            delta, rf, vals_c = sel[c]["truth"]["delta"], rfull[c], lib
            fb = J["fsl"][c]["by_setting"]
            kmax = {k: sel[c]["eval"]["kappa"][k]["exec_max"] for k in COMMON8}
            kf = {k: fb[k]["first"] for k in COMMON8}
            kl = {k: fb[k]["rest"] for k in COMMON8}
        passed = {k: rf[k] <= CUT for k in COMMON8}
        vals = {k: {"horizon": vals_c[k]["horizon"], "s_first": vals_c[k]["s_first"], "s_exec": vals_c[k]["s_exec"],
                    "k_first": kf[k], "k_later": kl[k], "k_max": kmax[k]} for k in COMMON8}
        rank[c] = rank_block(vals, {k: -delta[k] for k in COMMON8}, passed)
        margin[c] = {"s_first": margin_block({k: vals[k]["s_first"] for k in COMMON8}, passed),
                     "k_first": margin_block(kf, passed)}
        kfirst_hits[c] = {"n_hit": sum((kf[k] >= FIRST_CUT) == passed[k] for k in COMMON8),
                          "errors": [k for k in COMMON8 if (kf[k] >= FIRST_CUT) != passed[k]]}
        F = [k for k in COMMON8 if passed[k]]
        check(f"{c} の基準を満たす設定が正解の F と一致",sorted(F) == sorted((own["truth"] if c == "cube" else sel[c]["truth"])["F"]))

    # ---- 5. 記録の再生の比の閾値 t_rec
    sens = J["rv1_start_sens"]["variants"]
    cube_rec = {lab: {k: sens[v]["candidates"][NAMES8[k]]["rec_ratio"] for k in COMMON8}
                for lab, v in (("Used", "a_incl"), ("Actual", "b_incl"), ("Guided", "c1_incl"))}
    for c in LIBERO:                                     # ガイダンスなしのフルロールアウトの比（rv6_replay.json に控えがある）
        sel[c]["truth"]["rfull_none"] = J["rv6_replay"]["cases"][c]["rfull_none"]
    rep = replay_block(sel, rfull, cube_rec, own["truth"]["rfull"])
    check("t_rec が rv6_replay と一致", close(rep["t_rec"], J["rv6_replay"]["t_rec"], 1e-12))
    for k in COMMON8:
        check(f"立方体の Used の r_rec {k} が sel_eval_own.json と一致", close(cube_rec["Used"][k], own["eval"]["rec_ratio"][k], 1e-12))

    res = {"script": "scripts/conf/revise/values_v5.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": "公開した results/ の JSON と設定の値だけから計算した。研究の解析の出力（rv4・rv5・rv6_replay）と一致することを確かめた。",
           "cut": CUT, "first_cut": FIRST_CUT,
           "setting_values": {"libero": {"d": {4: 1.0}, "s": 6, "values": lib},
                              "cube": {"d": d_cube, "s": int(own["s"]), "values": cube}},
           "threshold": th, "rule": rule, "rank": rank, "margin": margin, "k_first_at_0.50": kfirst_hits, "replay": rep,
           "presented": presented_block(J), "checks": {"n": len(checks), "all_ok": all(x["ok"] for x in checks)}}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    report(res)
    print(f"wrote {OUT.relative_to(ROOT)}  checks {len(checks)} ok  ({time.time() - t0:.1f} s)")
    return 0


def report(res: dict) -> None:
    """主な値を表示する（説明資料の数値との突き合わせ用）。"""
    th = res["threshold"]
    print(f"t* = {th['t_star']:.4f}  interval ({th['interval_open_closed'][0]:.4f}, {th['interval_open_closed'][1]:.4f}]  "
          f"LIBERO {th['libero_n_hit_total']}/16  cube8 {th['at_t_star']['cube8']['n_hit']}/8  cube11 {th['at_t_star']['cube11']['n_hit']}/11")
    print("rule:", {k: v["selection"] for k, v in res["rule"].items()})
    for c in CASES:
        F = res["rank"][c]["F"]
        a8 = res["rank"][c]["all8"]
        print(f"{c}: F rho horizon {F['horizon']['rho']:.2f} (p {F['horizon']['p_two']:.3f})  k_later {F['k_later']['rho']:.2f}  "
              f"s_exec {F['s_exec']['rho']:.2f}  s_first {F['s_first']['rho']:.2f}  k_first {F['k_first']['rho']:.2f} | "
              f"all8 k_max {a8['k_max']['rho']:.2f}  s_exec {a8['s_exec']['rho']:.2f}  horizon {a8['horizon']['rho']:.2f} | "
              f"margin s_first {res['margin'][c]['s_first']['ratio']:.2f}  k_first {res['margin'][c]['k_first']['ratio']:.2f} | "
              f"k_first>=0.50 hits {res['k_first_at_0.50'][c]['n_hit']}/8")
    rp = res["replay"]
    print(f"t_rec = {rp['t_rec']:.4f}  LIBERO hits " + ", ".join(f"{c} {v['hit_t_rec_of_8']}/8" for c, v in rp["libero"].items()))
    for v, x in rp["cube"].items():
        print(f"  cube {v}: wrong at 1.10 {x['wrong_110']}  wrong at t_rec {x['wrong_t_rec']}")


# ------------------------------------------------------------------ 自己点検

def selftest() -> int:
    # 順位相関：完全に同じ順なら ρ = 1、4 点の全並べ替えで |ρ| ≥ 1 は 2/24
    r = exact_perm([1, 2, 3, 4], [10, 20, 30, 40])
    assert abs(r["rho"] - 1.0) < 1e-12 and abs(r["p_two"] - 2 / 24) < 1e-12
    # 判定のゆとり：満たす {2, 3}、満たさない {1} → 2 ÷ 1
    m = margin_block({k: v for k, v in zip(COMMON8, (1, 2, 3, 0, 0, 0, 0, 0))}, {k: k in ("E10", "E20") for k in COMMON8})
    assert m["min_pass"] == 2 and m["max_fail"] == 1 and m["ratio"] == 2
    # 最大ガイダンス範囲：遅延の区間だけの設定は推論遅延の平均、グリッパのみ 44 は 44
    assert abs(horizon("ZEROSb5", {3: 0.5, 4: 0.5}) - 3.5) < 1e-12 and horizon("H44b5", {4: 1.0}) == 44.0
    # S_first：範囲 10・指数減衰・β=5、d = 4 で 2.39（説明資料 3.1 節の例）
    assert abs(R4.s_first("E10b5", {4: 1.0}) - 2.3924) < 1e-3
    print("selftest ok")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else main())
