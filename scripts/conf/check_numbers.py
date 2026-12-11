"""原稿に書いた数字を、解析の出力（results の JSON）から計算し直した値と照らす。一致しない項目だけを表示し、最後に項目の数と不一致の数を出す。

照らすもの：LIBERO のフルロールアウトの表（成功率、ガイダンスなしとの差と区間、境界の変化と比、実行区間の追従度）、
最初の把持の成否による内訳、範囲 44 の 2 設定と重複区間全体の差、指標の候補 8 つの順位相関と区間、
実行区間の最初・最後のステップの追従度、評価用の 2 設定、ガイダンスなしの記録からの選定と試行の数、
選定法が選んだ設定のフルロールアウト、分岐ロールアウト、別の操作課題、実機での再生、設定値から求めた強さ S。
表示の見出しの節・表の番号は、原稿の古い版の番号のまま。
読む JSON：results/libero（s8・s9・s11・s12・m1・sel など）、results/conf/eval（S7/s7_analysis.json、MAIN/t5_own_seeds.json・t5_own_x.json・s6_analysis.json）、
results/real/seam_v1_real.json。
--pairs を付けると、範囲 10（E10b5）とほかの設定の差（区間・p 値）を、試行の記録（outputs/libero の基準ロールアウトと
フルロールアウト）から s11_analysis.rows_of と s10_analysis.cmp_pair で計算し直す（数分かかる）。

  python -X utf8 scripts/conf/check_numbers.py [--pairs]"""
from __future__ import annotations

import argparse
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

RTC = Path(__file__).resolve().parents[2]
LIB = RTC / "results" / "libero"
M = ("pi05", "sv")

# ---- 原稿に書いた値（π0.5、SmolVLA の順）
RATE = {"naive": (96.1, 79.2), "ZEROSb5": (96.9, 79.1), "E44b1": (96.4, 78.4), "E10b5": (95.2, 77.6),
        "H44b5": (94.3, 77.3), "E10Lb10": (94.2, 74.0), "E44b5": (90.9, 70.3)}
DELTA = {"ZEROSb5": ((+0.8, -0.1, +1.8), (-0.1, -1.6, +1.4)), "E44b1": ((+0.3, -0.8, +1.4), (-0.8, -2.3, +0.7)),
         "E10b5": ((-0.9, -2.0, +0.2), (-1.6, -3.2, -0.1)), "H44b5": ((-1.8, -2.9, -0.7), (-1.9, -3.4, -0.3)),
         "E10Lb10": ((-1.9, -3.1, -0.7), (-5.2, -7.0, -3.3)), "E44b5": ((-5.1, -6.6, -3.7), (-8.9, -10.9, -6.8))}
SEAM = {"naive": ((0.234, 1.74), (0.289, 2.17)), "ZEROSb5": ((0.184, 1.36), (0.190, 1.44)), "E44b1": ((0.180, 1.36), (0.208, 1.63)),
        "E10b5": ((0.139, 1.03), (0.135, 1.03)), "H44b5": ((0.186, 1.38), (0.205, 1.52)), "E10Lb10": ((0.136, 1.02), (0.136, 1.05)),
        "E44b5": ((0.131, 1.01), (0.132, 1.09))}
KAPPA = {"ZEROSb5": ((.07, .06), (.06, .03)), "E44b1": ((.32, .24), (.26, .11)), "E10b5": ((.32, .28), (.33, .19)),
         "H44b5": ((.08, .61), (.07, .43)), "E10Lb10": ((.68, .62), (.68, .54)), "E44b5": ((.84, .63), (.75, .46)),
         "E20b5": ((.66, .51), (.60, .36)), "R44b5": ((.83, .33), (.74, .07))}
PAIRS = (1866, 1862)
SEAM_TRIALS = (1966, 1959)
VS_FULL = {"E44b1": ((5.5, 4.1, 6.9), (8.1, 6.1, 10.0)), "H44b5": ((3.4, 1.9, 4.9), (7.0, 5.1, 8.9))}
SHARES = {"differ": (53, 55), "none_fcf": (41, 32), "both_fcf": (6, 14)}       # 最初の把持の成否による内訳（%）
NETS = {"total": (96, 165), "differ": (51, 90), "none_fcf": (39, 52), "both_fcf": (6, 23)}   # 同じ内訳の、成功件数の差の件数
RANK = {  # 指標の候補の順位相関 [区間]、最大ガイダンス範囲との差 [区間]
    "x_s8": (((0.66, 0.26, 0.66), (0.19, -0.13, 0.29)), ((0.66, 0.37, 0.83), (0.19, 0.19, 0.44))),
    "far_trans": (((0.60, 0.23, 0.66), (0.14, -0.19, 0.35)), ((0.66, 0.37, 0.83), (0.19, 0.19, 0.44))),
    "near_all": (((0.77, 0.35, 0.83), (0.31, -0.13, 0.52)), ((0.77, 0.60, 0.94), (0.31, 0.21, 0.74))),
    "exec_arm": (((0.77, 0.35, 0.83), (0.31, -0.13, 0.52)), ((0.83, 0.70, 1.00), (0.37, 0.15, 0.80))),
    "exec_grip": (((1.00, 0.77, 1.00), (0.54, 0.21, 0.73)), ((0.94, 0.70, 0.94), (0.48, 0.27, 0.77))),
    "exec_all": (((0.77, 0.35, 0.83), (0.31, -0.13, 0.52)), ((0.83, 0.70, 1.00), (0.37, 0.15, 0.80))),
    "exec_max": (((0.94, 0.60, 0.94), (0.48, 0.10, 0.61)), ((1.00, 0.75, 1.00), (0.54, 0.33, 0.82))),
    "rows": (((0.46, 0.22, 0.62), None), ((0.46, 0.06, 0.62), None))}
FIRST = {"E10b5": (0.90, 0.79), "E10Lb10": (1.00, 0.96), "E44b5": (0.99, 0.88), "ZEROSb5": (0.45, 0.35), "E44b1": (0.55, 0.37)}  # 第 4 ステップ（実行区間の最初）の並進・回転の追従度
LAST_PI = {"E10b5": 0.24, "E10Lb10": 0.58, "E44b5": 0.93}                       # 第 9 ステップ（実行区間の最後）の並進・回転の追従度（π0.5）
DELAY_ARM_E44B1 = (0.32, 0.29)
# 範囲 10 − 相手の差（差, 下, 上）と p 値の書き方（--pairs で照らす）
PAIR_TXT = {"E10Lb10": ((+1.0, -0.2, +2.3), (+3.5, +1.9, +5.2)), "ZEROSb5": ((-1.7, -2.8, -0.6), (-1.5, -3.1, +0.0)),
            "E44b5": ((+4.3, None, None), (+7.3, None, None))}
PAIR_P = {"E10Lb10": ("0.13", "<0.001")}

rows_out, bad = [], 0


def rnd(x: float, nd: int) -> float:
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def chk(label: str, draft, calc: float, nd: int) -> None:
    global bad
    ok = draft is None or abs(rnd(calc, nd) - draft) < 1e-9
    bad += not ok
    rows_out.append((("ok " if ok else "NG "), label, "-" if draft is None else f"{draft:.{nd}f}", f"{rnd(calc, nd):.{nd}f}", f"{calc:.6g}"))


def other_sections() -> None:
    """分岐ロールアウト・別の操作課題・実機での再生の値を照らす。"""
    ev = RTC / "results" / "conf" / "eval"
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    s8 = load(LIB / "s8_analysis.json")["models"]
    for i, m in enumerate(M):
        h = s8[m]["b1"]["hyp"]
        chk(f"5.6 {m} 傾向の検定 z", (-6.6, -3.9)[i], h["trend"]["z"], 1)
        chk(f"5.6 {m} 重複区間全体・β=1 − 重複区間全体", (16.6, 9.1)[i], h["E44b1_gt_E44b5"]["diff_pt"], 1)
        chk(f"5.6 {m} 並進・回転のみ − グリッパのみ", (-19.9, -5.6)[i], h["R_lt_H"]["diff_pt"], 1)
        chk(f"5.6 {m} 目標近傍の空把持の件数", (151, 339)[i], s8[m]["counts_total"]["near_B1"], 0)
    s9 = load(LIB / "s9_analysis.json")
    chk("5.6 把持後停止の件数", 124, s9["counts_summary"]["held_in_type_table"], 0)
    chk("5.6 把持後停止 pi05", 66, s9["decision"]["T4"]["by_model"]["pi05"]["n"], 0)
    chk("5.6 把持後停止 sv", 58, s9["decision"]["T4"]["by_model"]["sv"]["n"], 0)
    chk("5.6 把持後停止 傾向の検定 z", -3.4, s9["decision"]["T4"]["z"], 1)
    s7 = load(ev / "S7" / "s7_analysis.json")["describe"]
    for k, v in {"base": 82.7, "Z": 86.7, "E10": 80.3, "D": 80.3, "main": 61.7, "H": 77.0, "R": 63.3}.items():
        chk(f"5.7 立方体操作環境 成功率 {k}", v, 100 * s7["rate"][k]["success"]["p"], 1)
    for k, v in {"H_minus_main": (15.3, 9.4, 21.1), "R_minus_main": (1.7, -0.2, 3.5)}.items():
        d = s7["paired"][k]["success"]
        chk(f"5.7 {k} 差", v[0], d["diff_pt"], 1)
        chk(f"5.7 {k} 下", v[1], d["ci95_pt"][0], 1)
        chk(f"5.7 {k} 上", v[2], d["ci95_pt"][1], 1)
    rows_out.append(("   ", "5.7 R_minus_main p（本文 0.13）", "0.13", f"{s7['paired']['R_minus_main']['success']['mcnemar_p']:.3g}", ""))
    t5 = load(ev / "MAIN" / "t5_own_seeds.json")["own"]
    sl = list(t5["Q1"]["slopes"].values())
    chk("5.7 傾きの最大（−0.72）", -0.72, max(sl), 2)
    chk("5.7 傾きの最小（−1.30）", -1.30, min(sl), 2)
    chk("5.7 方策による違いの p", 0.55, t5["Q1"]["p"], 2)
    chk("5.7 予測の誤差 追従度", 0.22, t5["Q2"]["rmse_total"]["pull"], 2)
    chk("5.7 予測の誤差 ガイダンス範囲", 0.31, t5["Q2"]["rmse_total"]["range"], 2)
    chk("5.7 空把持の分岐ロールアウトの件数", 290, load(ev / "MAIN" / "t5_own_x.json")["states_total"], 0)
    s6 = load(ev / "MAIN" / "s6_analysis.json")["own"]["describe"]["held"]
    chk("5.7 把持後停止の件数", 97, s6["n"], 0)
    chk("5.7 把持後停止 重複区間全体", 87.6, 100 * s6["rate"]["A"]["p"], 1)
    chk("5.7 把持後停止 遅延区間のみ", 75.3, 100 * s6["rate"]["Z_B1"]["p"], 1)
    rr = load(RTC / "results" / "real" / "seam_v1_real.json")
    c = rr["contrasts"]
    for src, v in {"real": (-0.019, -0.037, -0.001), "sim": (-0.026, -0.043, -0.009)}.items():
        d = c[src]["A.seam.E10b5-ZEROSb5"]
        chk(f"5.8 {src} 範囲 10 − 遅延区間のみ 境界の窓の加速度", v[0], d["mean"], 3)
        chk(f"5.8 {src} 同 下", v[1], d["ci95"][0], 3)
        chk(f"5.8 {src} 同 上", v[2], d["ci95"][1], 3)
    chk("5.8 負の初期状態の数", 8, c["real"]["A.seam.E10b5-ZEROSb5"]["n_negative"], 0)
    d = c["real"]["E_mm.seam.E10b5-ZEROSb5"]
    chk("5.8 追従の誤差の差 mm", 0.001, d["mean"], 3)
    chk("5.8 同 下", -0.011, d["ci95"][0], 3)
    chk("5.8 同 上", 0.012, d["ci95"][1], 3)
    by = {}
    for r in rr["runs"]:
        by.setdefault(r["cond"], []).append(r)
    mean = lambda cond, grp, key: sum(x["real"][grp][key] for x in by[cond]) / len(by[cond])  # noqa: E731
    for cond, v in {"naive": 0.038, "ZEROSb5": 0.024, "E10b5": 0.002}.items():
        chk(f"5.8 境界の窓と境界以外の窓の差 {cond}", v, mean(cond, "A", "excess"), 3)
        chk(f"5.8 記録の数 {cond}", 10, len(by[cond]), 0)
    chk("5.8 遅延区間のみの境界の窓の加速度", 0.378, mean("ZEROSb5", "A", "seam"), 3)
    chk("5.8 追従の誤差 mm（遅延区間のみ）", 0.44, mean("ZEROSb5", "E_mm", "seam"), 2)
    chk("5.8 差 ÷ 境界の窓の加速度（約 5 %）", 5, 100 * abs(c["real"]["A.seam.E10b5-ZEROSb5"]["mean"]) / mean("ZEROSb5", "A", "seam"), 0)
    lags = sorted({x["real"]["lag_ms"] for x in rr["runs"]})
    rows_out.append(("ok " if lags == [6, 7] else "NG ", "5.8 遅れ（本文 6〜7 ms）", "6〜7", str(lags), ""))


def sel() -> None:
    """選定法が選んだ設定（π0.5 の範囲 10・β=10）のフルロールアウトの値を、sel_analysis.json と照らす。"""
    b = json.loads((LIB / "sel_analysis.json").read_text(encoding="utf-8"))["blocks"]["pi05"]
    rows_out.append(("ok " if b["selected"] == "E10b10" and b["brute_best"] == "E10b5" else "NG ",
                     "sel 選んだ設定・総当たりの最良", "E10b10, E10b5", f"{b['selected']}, {b['brute_best']}", ""))
    chk("sel 組の数", 1859, b["pairs_pick"], 0)
    for c, v in {"E10b10": 95.6, "E10b5": 95.2, "naive": 96.1, "ZEROSb5": 96.9}.items():
        chk(f"sel 成功率 {c}", v, 100 * b["rate_pick"][c]["p"], 1)
    for o, (dv, lo, hi, p, nd) in {"E10b5": (0.4, -0.6, 1.4, 0.51, 2), "naive": (-0.5, -1.6, 0.6, 0.38, 2),
                                   "ZEROSb5": (-1.3, -2.4, -0.2, 0.020, 3)}.items():
        d = b["vs_pick"][o]
        chk(f"sel E10b10 − {o} 差", dv, d["diff_pt"], 1)
        chk(f"sel E10b10 − {o} 下", lo, d["ci95_pt"][0], 1)
        chk(f"sel E10b10 − {o} 上", hi, d["ci95_pt"][1], 1)
        chk(f"sel E10b10 − {o} p", p, d["mcnemar_p"], nd)
    cl = b["cluster_vs_default"]
    chk("sel 課題のブートストラップ 下", -0.4, cl["boot_ci95"][0], 1)
    chk("sel 課題のブートストラップ 上", 1.2, cl["boot_ci95"][1], 1)
    rows_out.append(("ok " if cl["leave_one_out_same_direction"] else "NG ", "sel 1 課題を除いても向きは同じ", "True",
                     str(cl["leave_one_out_same_direction"]), ""))
    chk("sel フルロールアウトの境界の比", 0.97, b["boundary_ratio"]["full"], 2)
    chk("sel 選定法の境界の比", 1.040, b["boundary_ratio"]["method"], 3)
    rows_out.append(("ok " if b["boundary_ratio"]["agree"] else "NG ", "sel 1.10 の側の一致", "True", str(b["boundary_ratio"]["agree"]), ""))


def rev7() -> None:
    """最大ガイダンス範囲による内挿値と区間の内外、8 設定がそろった試行でのフルロールアウトの境界の比、境界の比の丸める前の値、
    設定値から求めた強さ S とその順位相関を照らす。"""
    import math
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    A = load(LIB / "s11_analysis.json")
    S = load(LIB / "s12_analysis.json")
    for i, m in enumerate(M):
        b = S["blocks"][m]
        for c, v in {"R44b5": ((-5.1, True), (-8.9, True)), "E20b5": ((-2.1, True), (-3.7, False))}.items():
            p = b["prediction"][c]
            chk(f"表s12 {m} {c} 予測 最大範囲", v[i][0], p["fixed"]["R"], 1)
            rows_out.append(("ok " if bool(p["in_ci"]["R"]) == v[i][1] else "NG ", f"表s12 {m} {c} 最大範囲 区間の内か", str(v[i][1]), str(p["in_ci"]["R"]), ""))
        # 8 設定がそろった試行でのフルロールアウトの境界の比
        for c, v in {"ZEROSb5": (1.37, 1.44), "E44b1": (1.37, 1.63), "E10b5": (1.03, 1.03)}.items():
            s = b["trial"]["seam"][c]["cmd_trans"]
            chk(f"表along {m} {c} フルの比（8 設定の試行）", v[i], s["p90"] / s["rest_p90"], 2)
        # 上限の位置：範囲 10 の比（6 設定の試行）と、除かれる設定の最小の比
        sa = A["blocks"][m]["seam"]["seam"]
        r = {c: sa[c]["cmd_trans"]["p90"] / sa[c]["cmd_trans"]["rest_p90"] for c in ("ZEROSb5", "E44b1", "H44b5", "E10b5")}
        chk(f"5.4 {m} 範囲 10 の丸める前の比", (1.026, 1.027)[i], r["E10b5"], 3)
        if i == 0:
            chk("5.4 除かれる設定の最小の比（pi05）", 1.365, min(r["ZEROSb5"], r["E44b1"], r["H44b5"]), 3)
    chk("表s12 誤差 最大範囲", 1.24, S["decision"]["rules"]["R"]["rmse_pt"], 2)
    # 設定値だけから求めたガイダンスの強さ S と、成功率の低下との順位相関
    d, s = 4, 6
    cfg = {"ZEROSb5": (4, 4, "exp", 5), "E44b1": (44, 44, "exp", 1), "E10b5": (10, 10, "exp", 5), "H44b5": (4, 44, "exp", 5),
           "E10Lb10": (10, 10, "lin", 10), "E44b5": (44, 44, "exp", 5), "E20b5": (20, 20, "exp", 5), "R44b5": (44, 4, "exp", 5)}

    def w(E, i, kind):
        if i < d:
            return 1.0
        if i >= E:
            return 0.0
        c = (E - i) / (E - d + 1)
        return c * (math.exp(c) - 1) / (math.e - 1) if kind == "exp" else c

    def strength(Ea, Eg, kind, beta):
        clip = [beta] + [min(beta, ((1 - t) ** 2 + t ** 2) / (t * (1 - t))) for t in [k / 10 for k in range(1, 10)]]
        ws = [w(Ea, i, kind) for i in range(d, d + s) for _ in range(6)] + [w(Eg, i, kind) for i in range(d, d + s)]
        return sum(clip) / len(clip) * sum(ws) / len(ws)

    Sv = {c: strength(*v) for c, v in cfg.items()}
    for c, v in {"ZEROSb5": 0.0, "E44b1": 0.800, "E10b5": 0.924, "H44b5": 0.404, "E10Lb10": 2.429, "E44b5": 2.828, "E20b5": 2.046, "R44b5": 2.424}.items():
        chk(f"5.2 名目の強さ {c}", v, Sv[c], 3)

    def rank(x):
        o = sorted(range(len(x)), key=lambda k: x[k])
        r = [0.0] * len(x)
        for k, j in enumerate(o):
            r[j] = k + 1.0
        return r

    def spearman(x, y):
        rx, ry = rank(x), rank(y)
        mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        return num / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))

    six = ["ZEROSb5", "E44b1", "E10b5", "H44b5", "E10Lb10", "E44b5"]
    for i, m in enumerate(M):
        drop = {c: -A["blocks"][m]["vs_naive_pick"][c]["diff_pt"] for c in six}
        drop.update({c: -S["blocks"][m]["vs_naive_pick"][c]["diff_pt"] for c in ("E20b5", "R44b5")})
        chk(f"5.2 {m} 名目の強さの順位相関 6 設定", 0.83, spearman([Sv[c] for c in six], [drop[c] for c in six]), 2)
        eight = six + ["E20b5", "R44b5"]
        chk(f"5.5 {m} 名目の強さの順位相関 8 設定", 0.86, spearman([Sv[c] for c in eight], [drop[c] for c in eight]), 2)
        order = sorted(six, key=lambda c: Sv[c])
        chk(f"5.2 {m} 名目の強さでグリッパのみが下から何番目", 2, order.index("H44b5") + 1, 0)
        chk(f"5.2 {m} 低下でグリッパのみが下から何番目", 4, sorted(six, key=lambda c: drop[c]).index("H44b5") + 1, 0)


def s12_m1() -> None:
    """評価用の 2 設定（s12_analysis.json）と、ガイダンスなしの記録からの選定・試行の数（m1_analysis.json・m1_cost_reliability.json）の値を照らす。"""
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    S = load(LIB / "s12_analysis.json")
    M1 = load(LIB / "m1_analysis.json")
    C = load(LIB / "m1_cost_reliability.json")
    s12_rate = {"E20b5": (93.7, 73.2), "R44b5": (92.0, 70.5)}
    s12_delta = {"E20b5": ((-2.5, -3.8, -1.2), (-6.0, -7.8, -4.1)), "R44b5": ((-4.1, -5.5, -2.8), (-8.7, -10.7, -6.7))}
    s12_seam = {"E20b5": ((0.135, 1.01), (0.132, 1.04)), "R44b5": ((0.133, 1.02), (0.133, 1.11))}
    pred = {"R44b5": {"A": (-5.0, -8.4), "M": (-5.0, -8.4), "G": (-1.0, -0.5), "X": (-4.7, -8.2)},
            "E20b5": {"A": (-1.7, -4.4), "M": (-1.8, -4.2), "G": (-1.5, -1.8), "X": (-1.1, -1.2)}}
    in_ci = {("pi05", "R44b5"): "AMX", ("pi05", "E20b5"): "AMG", ("sv", "R44b5"): "AMX", ("sv", "E20b5"): "AM"}
    for i, m in enumerate(M):
        b = S["blocks"][m]
        chk(f"S12 {m} 組の数", (1862, 1858)[i], b["pairs_pick"], 0)
        chk(f"S12 {m} 境界の試行", (1961, 1954)[i], b["trial"]["trials"], 0)
        for c in ("E20b5", "R44b5"):
            chk(f"表2 S12 {m} {c} 成功率", s12_rate[c][i], 100 * b["rate_pick"][c]["p"], 1)
            d = b["vs_naive_pick"][c]
            for j, k in enumerate(("差", "下", "上")):
                chk(f"表2 S12 {m} {c} {k}", s12_delta[c][i][j], (d["diff_pt"], *d["ci95_pt"])[j], 1)
            s = b["trial"]["seam"][c]["cmd_trans"]
            chk(f"表2 S12 {m} {c} 境界 p90", s12_seam[c][i][0], s["p90"], 3)
            chk(f"表2 S12 {m} {c} 境界の比", s12_seam[c][i][1], s["p90"] / s["rest_p90"], 2)
            p = b["prediction"][c]
            for r, v in pred[c].items():
                chk(f"表s12 {m} {c} 予測 {r}", v[i], p["fixed"][r], 1)
                ok = p["in_ci"][r] == (r in in_ci[(m, c)])
                rows_out.append(("ok " if ok else "NG ", f"表s12 {m} {c} {r} 区間の内か", "", str(p["in_ci"][r]), ""))
            chk(f"5.3 {m} {c} 課題を除いても同じ向き", 1, float(b["cluster"][c]["leave_one_out_same_direction"]), 0)
        for o, v in {"E44b5": ((1.1, -0.1, 2.2), (0.2, -1.2, 1.5))}.items():
            d = b["vs_near_pick"]["R44b5"][o]
            for j, k in enumerate(("差", "下", "上")):
                chk(f"5.3 {m} 並進・回転のみ − 重複区間全体 {k}", v[i][j], (d["diff_pt"], *d["ci95_pt"])[j], 1)
        d = b["E20b5_to_E10b5_pick"]
        for j, k in enumerate(("差", "下", "上")):
            chk(f"5.3 {m} 範囲 10 − 範囲 20 {k}", ((1.6, 0.3, 2.9), (4.4, 2.7, 6.0))[i][j], (d["diff_pt"], *d["ci95_pt"])[j], 1)
    fam = S["decision"]["family_S12"]
    rows_out.append(("ok " if all(v["rejected"] for v in fam.values()) else "NG ", "5.3 4 つの判定がすべて有意", "True", str([v["verdict"] for v in fam.values()]), ""))
    chk("5.3 S12a p（1.7e-9 の仮数）", 1.7, fam["S12a"]["mcnemar_p"] * 1e9, 1)
    chk("5.3 S12b p（9.1e-18 の仮数）", 9.1, fam["S12b"]["mcnemar_p"] * 1e18, 1)
    chk("5.3 S12c p", 0.023, fam["S12c"]["mcnemar_p"], 3)
    rows_out.append(("ok " if fam["S12d"]["mcnemar_p"] < 0.001 else "NG ", "5.3 S12d p<0.001", "", f"{fam['S12d']['mcnemar_p']:.3g}", ""))
    for r, v in {"A": (0.98, 4), "M": (1.06, 4), "G": (4.90, 1), "X": (2.54, 2)}.items():
        x = S["decision"]["rules"][r]
        chk(f"表s12 誤差 {r}", v[0], x["rmse_pt"], 2)
        chk(f"表s12 区間に入った点 {r}", v[1], x["points_in_ci"], 0)
    chk("5.3 最大ガイダンス範囲 区間に入った点", 3, S["decision"]["rules"]["R"]["points_in_ci"], 0)
    # ガイダンスなしの記録からの選定（m1_analysis.json）
    for i, m in enumerate(M):
        b = M1["blocks"][m]
        chk(f"5.5 {m} 測った推論", (1036, 1236)[i], b["n_points"], 0)
        chk(f"5.5 {m} 記録と同じ経過", 114, b["replay_identical"], 0)
        chk(f"5.5 {m} 分岐点との順位相関 並進・回転", 0.98, b["A"]["all_exec_arm"]["spearman"], 2)
        chk(f"5.5 {m} 入れ替わり 1 組", 1, len(b["A"]["all_exec_arm"]["flips"]), 0)
        chk(f"5.5 {m} 分岐点との順位相関 グリッパ", 1.00, b["A"]["all_exec_grip"]["spearman"], 2)
        pp = [b["A"][k]["spearman"] for k in b["A"] if k.startswith(("pre", "post"))]
        chk(f"5.5 {m} 前後の順位相関の最小", 0.98, min(pp), 2)
        chk(f"5.5 {m} 前後の順位相関の最大", 1.00, max(pp), 2)
        for k, v in {"all_exec_max": (1.00, 1.00), "all_exec_arm": (0.83, 0.83), "all_exec_grip": (1.00, 0.94)}.items():
            chk(f"5.5 {m} 成功率の低下との順位相関 {k}", v[i], b["D"][k], 2)
        chk(f"5.5 {m} 判定の一致", (8, 7)[i], int(b["B"]["agree"].split("/")[0]), 0)
        rows_out.append(("ok " if b["E"]["select_by_exec_max"] == ("E10b10", "E10b5")[i] else "NG ", f"5.5 {m} 全候補からの選定", ("E10b10", "E10b5")[i], b["E"]["select_by_exec_max"], ""))
        sweep = {c: v["select_by_exec_max"] for c, v in b["F"]["E_sweep"].items()}
        want = ({**{f"1.{k:02d}": "E10b10" for k in range(5, 11)}, "1.11": "E12b5", "1.12": "E12b5",
                 **{f"1.{k}": "E10b5" for k in range(13, 17)}, **{f"1.{k}": "E08b5" for k in range(17, 21)}},
                {**{f"1.{k:02d}": "E10b10" for k in range(5, 9)}, "1.09": "E12b5", "1.10": "E10b5", "1.11": "E10b5",
                 **{f"1.{k}": "E08b5" for k in range(12, 21)}})[i]
        want = {("1.20" if k == "1.2" else k): v for k, v in want.items()}
        rows_out.append(("ok " if sweep == want else "NG ", f"5.5 {m} 境目を動かしたときの選定", "", "一致" if sweep == want else str(sweep), ""))
    rows_out.append(("ok " if C["blocks"]["pi05"]["method"]["ref_selection"]["FULL"] == "E20b5" else "NG ", "5.5 pi05 8 設定に限った選定", "E20b5", C["blocks"]["pi05"]["method"]["ref_selection"]["FULL"], ""))
    pc = M1["blocks"]["pi05"]["C"]
    chk("5.5 pi05 フルロールアウトの記録との順位相関 並進・回転", 1.00, pc["exec_arm"]["spearman"], 2)
    chk("5.5 pi05 同 グリッパ", 0.98, pc["exec_grip"]["spearman"], 2)
    chk("5.5 pi05 範囲 10 自身の記録での選定法の比", 1.086, pc["per_cond"]["E10b5"]["ratio"]["ratio"], 3)
    # 選定に用いる試行の数の表と、計算の時間
    meth = {"n5": (0.22, 0.07), "n10": (0.27, 0.08), "n20": (0.38, 0.11), "n38": (0.47, 0.18), "n76": (0.66, 0.28), "task_bootstrap": (0.61, 0.20)}
    brute = {"n5": ((0.25, 1.79), (0.36, 3.20)), "n10": ((0.30, 1.60), (0.42, 2.82)), "n20": ((0.35, 1.41), (0.50, 2.31)),
             "n38": ((0.39, 1.21), (0.60, 1.79)), "n76": ((0.47, 0.91), (0.72, 1.18)), "n114": ((0.53, 0.71), (0.81, 0.76)),
             "n380": ((0.74, 0.31), (0.98, 0.07)), "n950": ((0.95, 0.05), (1.00, 0.00))}
    for i, m in enumerate(M):
        b = C["blocks"][m]
        for k, v in meth.items():
            chk(f"表budget {m} 選定法 {k}", v[i], b["method"]["budgets"][k]["ALL"]["same_as_all"], 2)
        for k, v in brute.items():
            chk(f"表budget {m} 成功率 {k} 割合", v[i][0], b["brute"]["budgets"][k]["hit"], 2)
            chk(f"表budget {m} 成功率 {k} 差", v[i][1], b["brute"]["budgets"][k]["regret_pt"], 2)
        chk(f"表budget {m} 成功率の候補の数", (5, 4)[i], len(b["brute"]["candidates"]), 0)
        hits = [b["method"]["budgets"][k]["FULL"]["hit"] for k in meth]
        chk(f"5.5 {m} 8 設定に限った正解の割合 最小", (0.19, 0.52)[i], min(hits), 2)
        chk(f"5.5 {m} 同 最大", (0.42, 0.59)[i], max(hits), 2)
        none = [b["method"]["budgets"][k]["FULL"]["share_without_delta"] * 100 for k in meth]
        chk(f"5.5 {m} 候補がなくなる抽出 % 最小", (0, 10)[i], min(none), 0)
        chk(f"5.5 {m} 同 最大", (20, 26)[i], max(none), 0)
        t = b["time"]
        chk(f"5.5 {m} 選定法の実時間 h", (1.72, 1.85)[i], t["method"]["wall_s"] / 3600, 2)
        chk(f"5.5 {m} 候補 1 つあたり 分", (6.9, 7.4)[i], t["per_candidate_s"] / 60, 1)
        chk(f"5.5 {m} フルロールアウト 1 設定 h", (7.50, 8.89)[i], t["full_mean_s"] / 3600, 2)
        chk(f"5.5 {m} 比（候補 1 つあたり）", (65, 72)[i], t["ratio_full_per_candidate"], 0)
        chk(f"5.5 {m} ガイダンスなしの 114 試行 h", (0.38, 0.42)[i], t["baseline_same_trials"]["wall_s"] / 3600, 2)
        chk(f"5.5 {m} 比（15 候補，記録込み）", (54, 59)[i], t["ratio_brute_total"], 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", action="store_true", help="5.4 節の範囲 10 と他設定の差を試行の記録から計算し直す（数分）")
    a = ap.parse_args()
    A = json.loads((LIB / "s11_analysis.json").read_text(encoding="utf-8"))
    P = json.loads((LIB / "s11_posthoc_channels.json").read_text(encoding="utf-8"))
    R = json.loads((LIB / "s11_rank_boot.json").read_text(encoding="utf-8"))
    for i, m in enumerate(M):
        b = A["blocks"][m]
        chk(f"{m} 組の数", PAIRS[i], b["pairs_pick"], 0)
        chk(f"{m} 境界の集計の試行", SEAM_TRIALS[i], b["seam"]["trials"], 0)
        for c, v in RATE.items():
            chk(f"表2 {m} {c} 成功率", v[i], 100 * b["rate_pick"][c]["p"], 1)
        for c, v in DELTA.items():
            d = b["vs_naive_pick"][c]
            chk(f"表2 {m} {c} 差", v[i][0], d["diff_pt"], 1)
            chk(f"表2 {m} {c} 差の下", v[i][1], d["ci95_pt"][0], 1)
            chk(f"表2 {m} {c} 差の上", v[i][2], d["ci95_pt"][1], 1)
        for c, v in SEAM.items():
            s = b["seam"]["seam"][c]["cmd_trans"]
            chk(f"表2 {m} {c} 境界 p90", v[i][0], s["p90"], 3)
            chk(f"表2 {m} {c} 境界の比", v[i][1], s["p90"] / s["rest_p90"], 2)
        for c, v in KAPPA.items():
            x = P["indices"][m][c]
            chk(f"表2 {m} {c} κ 並進・回転", v[i][0], x["exec_arm"], 2)
            chk(f"表2 {m} {c} κ グリッパ", v[i][1], x["exec_grip"], 2)
        for c, v in VS_FULL.items():
            d = b["vs_E44b5_pick"][c]
            chk(f"5.2 {m} {c}−重複区間全体 差", v[i][0], d["diff_pt"], 1)
            chk(f"5.2 {m} {c}−重複区間全体 下", v[i][1], d["ci95_pt"][0], 1)
            chk(f"5.2 {m} {c}−重複区間全体 上", v[i][2], d["ci95_pt"][1], 1)
        st = P["A"][m]["vs"]["naive"]["E44b5"]["strata"]
        chk(f"5.1 {m} 最初の把持の成否が異なる組の寄与 %", SHARES["differ"][i], 100 * (st["new_fcf"]["share_of_total"] + st["ref_fcf"]["share_of_total"]), 0)
        chk(f"5.1 {m} 両方成立の組 %", SHARES["none_fcf"][i], 100 * st["none_fcf"]["share_of_total"], 0)
        chk(f"5.1 {m} 両方失敗の組 %", SHARES["both_fcf"][i], 100 * st["both_fcf"]["share_of_total"], 0)
        chk(f"5.1 {m} 成功件数の差", NETS["total"][i], -P["A"][m]["vs"]["naive"]["E44b5"]["total_net"], 0)
        chk(f"5.1 {m} 成否が異なる組の件数", NETS["differ"][i], -(st["new_fcf"]["net"] + st["ref_fcf"]["net"]), 0)
        chk(f"5.1 {m} 両方成立の組の件数", NETS["none_fcf"][i], -st["none_fcf"]["net"], 0)
        chk(f"5.1 {m} 両方失敗の組の件数", NETS["both_fcf"][i], -st["both_fcf"]["net"], 0)
        for k, v in RANK.items():
            e = R["blocks"][m]["metrics"][k]
            (rs, lo, hi), df = v[i]
            chk(f"表4 {m} {k} 順位相関", rs, e["rs_point"], 2)
            chk(f"表4 {m} {k} 区間の下", lo, e["rs_ci95"][0], 2)
            chk(f"表4 {m} {k} 区間の上", hi, e["rs_ci95"][1], 2)
            if df is not None:
                chk(f"表4 {m} {k} 範囲との差", df[0], e["diff_vs_rows_point"], 2)
                chk(f"表4 {m} {k} 差の下", df[1], e["diff_vs_rows_ci95"][0], 2)
                chk(f"表4 {m} {k} 差の上", df[2], e["diff_vs_rows_ci95"][1], 2)
        prof = P["B"][m]["row_profile"]
        for c, v in FIRST.items():
            chk(f"5.4 {m} {c} 第 4 ステップの追従度（並進・回転）", v[i], prof[c]["arm"][4], 2)
        chk(f"5.4 {m} E44b1 推論遅延の区間の追従度", DELAY_ARM_E44B1[i], P["B"][m]["levels"]["E44b1"]["all"]["delay_arm"]["median"], 2)
        chk(f"5.4 {m} 範囲 10 − 重複区間全体（差の差）", PAIR_TXT["E44b5"][i][0], b["vs_naive_pick"]["E10b5"]["diff_pt"] - b["vs_naive_pick"]["E44b5"]["diff_pt"], 1)
    for c, v in LAST_PI.items():
        chk(f"5.4 pi05 {c} 第 9 ステップの追従度（並進・回転）", v, P["B"]["pi05"]["row_profile"][c]["arm"][9], 2)
    other_sections()
    s12_m1()
    sel()
    rev7()
    pmax = max(v["mcnemar_p"] for v in A["decision"]["family_S11"].values())
    rows_out.append(("ok " if pmax <= 1.3e-5 * 1.0000001 else "NG ", "5.2 4 つの検定の p の最大（本文 p≤1.3e-5。Holm の調整前）", "1.3e-05", f"{pmax:.3g}", ""))
    if a.pairs:
        sys.path.insert(0, str(RTC / "scripts" / "conf"))
        sys.path.insert(0, str(RTC / "libero"))
        import famL_analysis as F  # noqa: E402
        import s8_analysis as S8  # noqa: E402
        import s10_analysis as S10  # noqa: E402
        import s11_analysis as S11  # noqa: E402
        plan = F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
        for i, (m, cfg) in enumerate(S11.MODELS.items()):
            rows, _ = S11.rows_of(S11.LIB / cfg["s8"], S11.LIB / cfg["s10"], S11.LIB / cfg["s11"], plan)
            pick = [r for r in rows if r["pick"]]
            for o, v in PAIR_TXT.items():
                d = S10.cmp_pair(pick, o, "E10b5")
                chk(f"5.4 {m} 範囲 10 − {o} 差", v[i][0], d["diff_pt"], 1)
                if v[i][1] is not None:
                    chk(f"5.4 {m} 範囲 10 − {o} 下", v[i][1], d["ci95_pt"][0], 1)
                    chk(f"5.4 {m} 範囲 10 − {o} 上", v[i][2], d["ci95_pt"][1], 1)
                if o in PAIR_P:
                    rows_out.append(("   ", f"5.4 {m} 範囲 10 − {o} p（本文 {PAIR_P[o][i]}）", PAIR_P[o][i], f"{d['mcnemar_p']:.3g}", ""))
    w = max(len(r[1]) for r in rows_out)
    for r in rows_out:
        if r[0] != "ok ":
            print(f"{r[0]} {r[1]:<{w}}  下書き {r[2]:>8}  計算 {r[3]:>8}  （{r[4]}）")
    ng = sum(r[0] == "NG " for r in rows_out)
    print(f"項目 {len(rows_out)}、不一致 {ng}" + ("" if a.pairs else "（--pairs なし：5.4 節の区間は未点検）"))
    return 1 if ng else 0


if __name__ == "__main__":
    sys.exit(main())
