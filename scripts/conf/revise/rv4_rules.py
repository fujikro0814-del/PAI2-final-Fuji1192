"""追加の解析 rv4：設定の値だけで決まる「最初の行の並進のガイダンスの強さ」s_first による境界の判定と、設定の選び方（2026-12-16）。

目的
  記録も試行も使わずに、設定の値（範囲・重みの形・β）だけで
    (1) 境界の基準（フルロールアウトの境界の比 r_full ≤ 1.10）を満たすかを当てられるか、
    (2) その判定と「実行区間の平均の強さ s_exec が最小」を組み合わせた選び方が、正しい設定を選ぶか、
    (3) 閉ループで確かめるとき、設定の値の順に確かめると試行がいくつ要るか、
  を計算する。閾値は LIBERO の 2 方策だけで決める。
  新しい試行・GPU・シミュレーションは使わない。既存の台本は import して関数だけを使う（main は実行しない）。

記号（毎回使うもの）
  s_first ：最初に実行する行 d での並進（3 次元）の重み（LeRobot 0.6.1 の get_prefix_weights）× 生成の 10 ステップの
            min(β, c_τ) の平均。d は記録の d の分布で平均する（LIBERO は d = 4、立方体の課題は記録の分布）。
  s_exec  ：実行区間（行 d〜d+s−1）の平均の強さ（sel_eval.strength）。T44・Q44 は次元ごとの重み（並進 3・回転 3・グリッパ 1）で計算。
  r_full  ：フルロールアウトの境界の比。≤ 1.10 で「境界の基準を満たす」。
  t*      ：LIBERO の 2 方策の 8 設定で判定の誤りが最少になる s_first の閾値の区間の中点（丸めない）。
  T44・Q44：立方体の課題だけで回した、並進だけ範囲 44・回転だけ範囲 44（ほかの次元は遅延区間だけ）。
  VJP     ：元の定式のヤコビアン（ベクトル・ヤコビアン積）で Full を回したもの。設定の値の予測の対象外（下の notes）。

入力（読むだけ）
  outputs/libero/sel_eval.json             LIBERO の正解（r_full・Δ）、記録の κ、選定の三つ組、閉ループの試算（照合用）
  outputs/libero/sel_eval_own.json         立方体の課題の正解・記録の κ・選定の三つ組・閉ループの試算（照合用）と、記録の d の分布
  outputs/libero/sel_eval_own_e06.json     範囲 6（E06）の r_full・Δ
  outputs/libero/first_step_libero.json    LIBERO の最初のステップの追従度の規則（F1）の選択と三つ組
  outputs/libero/revise_20261215/rv1_unreported.json   T44・Q44・VJP の r_full・Δ
  outputs/libero/revise_20261215/rv1_start_sens.json   立方体の課題の起点の版 (a)・(b)・(c1) の記録の比・選択・三つ組
  outputs/libero/revise_20261215/rv3_cube_cluster.json 配置を単位にした区間（8 設定と E06。照合と表のため）
  フルロールアウトの記録（閉ループの試算のため）：LIBERO は sel_eval_cache/seam_<方策>.npz（sel_eval.truth_libero が読む）、
  立方体の課題は outputs/conf/eval/{MAIN,S7,SEL}/<方策>/<条件>/（sel_eval_own.full_rows が読む）
出力
  outputs/libero/revise_20261215/rv4_rules.json（部分ができるたびに書き出す）

動かし方（リポジトリの根で、解析の環境の python を使う）
  python scripts\\conf\\revise\\rv4_rules.py --selftest
  python scripts\\conf\\revise\\rv4_rules.py

読む順（依存の順）
  0. 設定の値（次元ごとの範囲）                CFG3
  1. s_first・s_exec を設定の値だけで計算      s_first() / s_exec() / config_block()
  2. LIBERO で閾値の区間と t* を決める          threshold_pieces() / best_interval() / split_interval() / judge()
  3. 設定の値の規則（s_first ≥ t → s_exec 最小） rule_select() / truth_from()
  4. 記録による規則の三つ組を読む              triples_block()
  5. 立方体の課題の追加 3 設定の配置単位の区間   load_cube() / cube_added_block()
  6. 閉ループの確かめの試算（アルゴリズム 1）    draw_ratios() / apply_order() / closed_loop_case()
  7. 本体（部分ごとに JSON を書き出す）          main()
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                 # scripts/conf/revise
CONF = HERE.parent                                     # scripts/conf
ROOT = CONF.parents[1]                                 # リポジトリの根
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CONF))
sys.path.insert(0, str(ROOT / "libero"))
import sel_eval as SE  # noqa: E402   重みの式（LeRobot 0.6.1 と同じ）・min(β, c_τ) の平均・選定の物差し・境界の比
import sel_eval_own as SO  # noqa: E402   立方体の課題のフルロールアウトの読み方

LIB = ROOT / "outputs" / "libero"
RV = LIB / "revise_20261215"
OUT = RV / "rv4_rules.json"
CUT = SE.CUT                                           # 境界の基準 r_full ≤ 1.10
FIRST_CUT = 0.50                                       # 最初のステップの追従度の規則（F1）の閾値（既存）
N_LOOP = (10, 20, 50)                                  # 閉ループの確かめの試行数（表に出す n）
SEED10 = 3                                             # n = 10 の引き直しの乱数の種の 3 つ目（既存の 0・1・2 と重ならない）

# ------------------------------------------------------------------ 0. 設定の値
# (並進の範囲, 回転の範囲, グリッパの範囲, 重みの形, β)。範囲 "d" は遅延区間の行だけ（重み 1、その先は 0）。
# 8 設定は並進・回転が同じ範囲（sel_eval.CFG の「腕」）。T44・Q44 は実行の記録の rtc_processor.comp_schedule で確かめた
# （T44b5：rot と gripper が ZEROS、Q44b5：trans と gripper が ZEROS）。
CFG3 = {}
for _nm, (_ea, _eg, _sch, _b) in SE.CFG.items():
    CFG3[_nm] = (_ea, _ea, _eg, _sch, _b)
CFG3.update({"E06b5": (6, 6, 6, "exp", 5), "E08b5": (8, 8, 8, "exp", 5), "E12b5": (12, 12, 12, "exp", 5),
             "E14b5": (14, 14, 14, "exp", 5), "E30b5": (30, 30, 30, "exp", 5), "E10Lb5": (10, 10, 10, "lin", 5),
             "E10b10": (10, 10, 10, "exp", 10),
             "T44b5": (44, "d", "d", "exp", 5), "Q44b5": ("d", 44, "d", "exp", 5)})

COMMON8 = list(SE.COMMON)                              # delay, E10, E20, default, beta1, full, grip, arm（表 1 の順）
NAMES8 = dict(SE.NAMES["libero"])                      # 共通名 → 記録の名前（LIBERO と立方体の課題で同じ）
EXTRA = {"T44": "T44b5", "Q44": "Q44b5", "E06": "E06b5"}            # 立方体の課題で全試行のある追加の設定（VJP は別扱い）
CANDS15 = ["ZEROSb5", "E06b5", "E08b5", "E10b5", "E12b5", "E14b5", "E20b5", "E30b5", "E10Lb5", "E10b10", "E10Lb10",
           "E44b1", "E44b5", "H44b5", "R44b5"]           # 立方体の課題の 15 候補（own_sample.py の CANDS と同じ集合）
INV8 = {v: k for k, v in NAMES8.items()}
NOTES = {
    "vjp": "元の定式のヤコビアン（VJP）での更新は、方策のヤコビアンを通るので、ガイダンスの効き方が設定の値だけでは決まらない。"
           "そのため s_first・s_exec による予測の対象外とした（立方体の課題の Full (VJP) は r_full 2.06 で基準を満たさない）。",
    "s_first_dims": "s_first は並進の 3 次元の重みで計算する。8 設定と 15 候補は並進・回転の重みが同じなので、"
                    "並進・回転の 6 次元の重みで計算しても同じ値になる。",
    "closed_loop": "sel_eval.closed_loop_block と同じ引き方：全試行から n 試行を重複なしで引き、r_full を計算して ≤ 1.10 なら"
                   "その設定を選んで止める（2,000 回）。n = 20・50 は既存の乱数（[20261214, 場合, 1]）の引き方をそのまま再現し、"
                   "同じ引き直しの比に (i) と (ii) の 2 つの順を当てた。n = 10 は新しい乱数 [20261214, 場合, 3] で引いた。",
}


# ------------------------------------------------------------------ 1. 設定の値だけの強さ

def _w(d: int, end, sch: str) -> np.ndarray:
    """LeRobot 0.6.1 の get_prefix_weights と同じ重み（sel_eval.prefix_weights）。end ＝ "d" なら遅延区間だけ。"""
    return SE.prefix_weights(int(d), end, SE.T_CHUNK, sch)


def s_first(name: str, ddist: dict) -> float:
    """最初に実行する行 d の並進の重み × min(β, c_τ) の平均。d は分布 {d: 確率} で平均する。"""
    et, _, _, sch, beta = CFG3[name]
    tot = sum(float(p) * float(_w(int(d), et, sch)[int(d)]) for d, p in ddist.items())
    return SE.coeff_mean(beta) * tot


def s_exec(name: str, s: int, ddist: dict) -> float:
    """実行区間（行 d〜d+s−1）の平均の強さ：min(β, c_τ) の平均 × (3×並進 ＋ 3×回転 ＋ グリッパ) ÷ 7 の重みの行の平均。
    並進と回転の範囲が同じなら sel_eval.strength（(6×腕 ＋ グリッパ) ÷ 7）と同じ式になる。"""
    et, er, eg, sch, beta = CFG3[name]
    tot = 0.0
    for d, p in ddist.items():
        d = int(d)
        wt, wr, wg = _w(d, et, sch), _w(d, er, sch), _w(d, eg, sch)
        tot += float(p) * float(np.mean([(3 * wt[i] + 3 * wr[i] + wg[i]) / 7 for i in range(d, d + s)]))
    return SE.coeff_mean(beta) * tot


def config_block(ddist: dict, s: int, names: dict) -> dict:
    """names ＝ {表の名前: 記録の名前}。各設定の s_first・s_exec。"""
    return {k: {"name": v, "s_first": s_first(v, ddist), "s_exec": s_exec(v, s, ddist)} for k, v in names.items()}


# ------------------------------------------------------------------ 2. 閾値

def errors_at(vals: dict, passed: dict, t: float) -> list:
    """「s_first ≥ t なら基準を満たす」と予測したときに誤る設定。"""
    return sorted(c for c in vals if (vals[c] >= t) != passed[c])


def threshold_pieces(groups: dict) -> list:
    """groups ＝ {組の名前: (値, 基準を満たすか)}。閾値 t の区間 (v_i, v_{i+1}] ごとの誤り（区間の中では誤りは変わらない）。"""
    pts = sorted(set(v for x, _ in groups.values() for v in x.values()))
    edges = [-math.inf] + pts + [math.inf]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        t = hi if hi != math.inf else lo + 1.0                  # 区間 (lo, hi] の代表（上端。∞ なら lo の少し上）
        err = {g: errors_at(x, p, t) for g, (x, p) in groups.items()}
        out.append({"t_range_open_closed": [lo, hi], "errors": err, "n_errors": sum(len(v) for v in err.values())})
    return out


def best_interval(pieces: list) -> dict:
    """誤りが最少の区間（隣り合う区間はつなぐ）。最少の区間が離れて 2 つ以上あれば全部返す。"""
    m = min(p["n_errors"] for p in pieces)
    runs, cur = [], None
    for p in pieces:
        if p["n_errors"] == m:
            if cur is None:
                cur = [p["t_range_open_closed"][0], p["t_range_open_closed"][1], p["errors"]]
            else:
                cur[1] = p["t_range_open_closed"][1]
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    return {"min_errors": m, "intervals": [{"t_range_open_closed": [a, b], "errors": e} for a, b, e in runs]}


def split_interval(lo: float, hi: float, values: list) -> list:
    """区間 (lo, hi] を、その中にある値で区切る。返り値は [(a, b), …]（どれも (a, b]）。"""
    inner = sorted(set(v for v in values if lo < v < hi))
    edges = [lo] + inner + [hi]
    return list(zip(edges[:-1], edges[1:]))


def judge(vals: dict, rfull: dict, t: float) -> dict:
    """閾値 t での判定と、r_full ≤ 1.10 との一致。"""
    by = {c: {"s_first": vals[c], "rfull": rfull[c], "pred_pass": vals[c] >= t, "full_pass": rfull[c] <= CUT,
              "hit": (vals[c] >= t) == (rfull[c] <= CUT)} for c in vals}
    return {"by_setting": by, "n_hit": sum(v["hit"] for v in by.values()), "n": len(by),
            "errors": sorted(c for c, v in by.items() if not v["hit"])}


# ------------------------------------------------------------------ 3. 設定の値の規則

def rule_select(sf: dict, se: dict, t: float) -> dict:
    """s_first ≥ t の設定の中で s_exec が最小のもの（同点は等分。sel_eval.pick_min）。"""
    return SE.pick_min([c for c in sf if sf[c] >= t], se)


def truth_from(delta: dict, rfull: dict) -> dict:
    """正解（F ＝ r_full ≤ 1.10 の集合、best ＝ F の中で Δ が最大のもの）。sel_eval.truth_from と同じ定め方（区間は付けない）。"""
    F = [c for c in delta if rfull[c] <= CUT]
    d_best = max(delta[c] for c in F) if F else None
    best = [c for c in F if abs(delta[c] - d_best) <= 1e-9] if F else []
    return {"delta": delta, "rfull": rfull, "F": F, "best": best}


# ------------------------------------------------------------------ 6. 閉ループの確かめの試算

def draw_ratios(per: dict, order: list, n: int, rng) -> dict | None:
    """sel_eval.closed_loop_block と同じ引き方：order の順に、設定ごとに n 試行を重複なしで 2,000 回引き、境界の比を計算する。"""
    ratios = {}
    for c in order:
        N = len(per[c])
        if n > N:
            return None
        ratios[c] = np.array([SE.pooled_ratio(per[c], rng.choice(N, size=n, replace=False)) for _ in range(SE.N_DRAW)])
    return ratios


def apply_order(ratios: dict, order: list, n: int, truth: dict) -> dict:
    """引いた比に、確かめる順 order を当てる（アルゴリズム 1）。最初に比 ≤ 1.10 になった設定を選ぶ。どれも通らなければ選ばない。"""
    dist, checked = {}, []
    for j in range(SE.N_DRAW):
        chosen, k = None, 0
        for c in order:
            k += 1
            if ratios[c][j] <= CUT:
                chosen = c
                break
        checked.append(k)
        if chosen is not None:
            dist[chosen] = dist.get(chosen, 0.0) + 1.0 / SE.N_DRAW
    return {"order": list(order), "p_pass": {c: float(np.mean(ratios[c] <= CUT)) for c in order},
            "dist": dict(sorted(dist.items(), key=lambda kv: -kv[1])), **SE.metrics(dist, truth),
            "mean_candidates_checked": float(np.mean(checked)), "mean_closed_trials": float(np.mean(checked)) * n}


def closed_loop_case(per: dict, kmax: dict, sf: dict, se: dict, t_star: float, truth: dict, ref: dict, ci: int) -> dict:
    """1 つの場合の閉ループの試算。ref ＝ 既存の closed_loop（照合用）。ci ＝ 既存の乱数の種の 2 つ目（LIBERO 0・1、立方体 10）。"""
    order_ii = sorted(COMMON8, key=lambda c: kmax[c])                       # 既存と同じ：κmax の小さい順（安定ソート）
    order_i = [c for c in sorted(COMMON8, key=lambda c: se[c]) if sf[c] >= t_star]   # (i)：s_first ≥ t* で絞り、s_exec の小さい順
    if order_ii != ref["order"]:
        raise SystemExit(f"STOP: κmax の順 {order_ii} が既存 {ref['order']} と違う")
    out = {"order_i": order_i, "order_ii": order_ii, "by_n": {}, "reproduce_ii": {}}
    # 既存の引き方の再現（n = 20, 50, 100, 200, 400 の順に同じ乱数で引く）。同じ比に (i) も当てる。
    rng = np.random.default_rng([SE.SEED, ci, 1])
    for n in SE.N_CLOSED:
        ratios = draw_ratios(per, order_ii, n, rng)
        if ratios is None:
            continue
        ii = apply_order(ratios, order_ii, n, truth)
        r = ref["by_n"][str(n)]
        diffs = {k: abs(ii[k] - r[k]) for k in ("p_correct_d1", "p_infeasible", "p_none", "mean_closed_trials", "p_best")}
        diffs["p_pass"] = max(abs(ii["p_pass"][c] - r["p_pass"][c]) for c in order_ii)
        out["reproduce_ii"][str(n)] = {"max_abs_diff": max(diffs.values()), "diffs": diffs}
        if max(diffs.values()) > 1e-9:
            raise SystemExit(f"STOP: (ii) n={n} が既存の closed_loop と一致しない {diffs}")
        out["by_n"][str(n)] = {"i": apply_order(ratios, order_i, n, truth), "ii": ii, "rng": f"[{SE.SEED}, {ci}, 1]（既存の再現）"}
    # n = 10（新しい乱数）
    rng10 = np.random.default_rng([SE.SEED, ci, SEED10])
    ratios = draw_ratios(per, order_ii, 10, rng10)
    out["by_n"]["10"] = {"i": apply_order(ratios, order_i, 10, truth), "ii": apply_order(ratios, order_ii, 10, truth),
                         "rng": f"[{SE.SEED}, {ci}, {SEED10}]"}
    out["by_n"] = {k: out["by_n"][k] for k in sorted(out["by_n"], key=int)}
    return out


# ------------------------------------------------------------------ 5. 立方体の課題のフルロールアウトを読む

def load_cube():
    """立方体の課題のフルロールアウト（ガイダンスなし・8 設定・E06・T44・Q44・VJP）。対は全部の腕で記録が揃い監査を通った試行。"""
    SO.FULL_DIRS.update({"E06b5": ("SEL", "E06b5_measured"), "T44b5": ("S7", "T44b5_measured"),
                         "Q44b5": ("S7", "Q44b5_measured"), "E44b5_vjp_mask": ("MAIN", "E44b5_vjp_mask_measured")})  # メモリの中だけ
    names = tuple(SO.FULL_DIRS)
    rows = SO.full_rows(names)
    keys = [k for k in rows if all(rows[k][nm]["state"] == "ok" for nm in names)]
    succ = {nm: np.array([rows[k][nm]["success"] for k in keys], bool) for nm in names}
    per = {nm: [(rows[k][nm]["seam"], rows[k][nm]["else"]) for k in keys] for nm in names}
    layout = np.array([f"{k[1]}_{k[2]}" for k in keys])
    return keys, succ, per, layout


def cube_added_block(succ: dict, layout, rv3: dict) -> dict:
    """T44・Q44・VJP のガイダンスなしとの差：配置に頑健な分散（CR1、rv3_cube_cluster と同じ式）と、Holm（追加の 3 本の族、
    参考に 8 設定と合わせた 11 本の族）。8 設定の値が rv3_cube_cluster.json と一致することも確かめる。"""
    import rv3_cube_cluster as RV3
    import sel_stats as TA                                # Holm 法（研究のコードの同名の関数と同じ計算）

    def cr(y, x):
        d = succ[y].astype(float) - succ[x].astype(float)
        return {"iid": RV3.iid_compare(succ[y], succ[x]), "layout_cr": RV3.cr_block(RV3.cluster_means(d, layout), d)}
    out = {}
    for c, nm in NAMES8.items():
        out[c] = cr(nm, "naive")
        ref = rv3["comparisons"][f"{c}-none"]["layout_cr"]
        got = out[c]["layout_cr"]
        if abs(got["diff_pt"] - ref["diff_pt"]) > 1e-9 or abs(got["p"] - ref["p"]) > 1e-12 or \
                max(abs(a - b) for a, b in zip(got["ci95_pt"], ref["ci95_pt"])) > 1e-9:
            raise SystemExit(f"STOP: {c} の配置の区間が rv3_cube_cluster.json と違う")
    for c, nm in (("T44", "T44b5"), ("Q44", "Q44b5"), ("VJP", "E44b5_vjp_mask")):
        out[c] = cr(nm, "naive")
    h3 = TA.holm({c: out[c]["layout_cr"]["p"] for c in ("T44", "Q44", "VJP")})
    h11 = TA.holm({c: out[c]["layout_cr"]["p"] for c in COMMON8 + ["T44", "Q44", "VJP"]})
    for c in ("T44", "Q44", "VJP"):
        out[c]["layout_cr"]["p_holm_added3"] = h3[c]["p_holm"]
        out[c]["layout_cr"]["rejected_holm_added3"] = bool(h3[c]["rejected"])
    for c in COMMON8 + ["T44", "Q44", "VJP"]:
        out[c]["layout_cr"]["p_holm_vs_none11"] = h11[c]["p_holm"]
    for c in COMMON8:
        out[c]["layout_cr"]["p_holm_vs_none8"] = rv3["comparisons"][f"{c}-none"]["layout_cr"]["p_holm"]
    return {"by_setting": out,
            "families": {"vs_none8": "8 設定とガイダンスなし（rv3_cube_cluster の vs_none。表の主）",
                         "added3": "T44・Q44・VJP とガイダンスなし（この台本で新しく置いた族。表の主）",
                         "vs_none11": "上の 2 つを合わせた 11 本（参考）",
                         "H6": "E06 は rv3_cube_cluster の H6 の族（ガイダンスなし・E10・既定との差の 3 本）"},
            "method": "配置（種 × 標的の色、60）を単位にした頑健な分散（CR1）。差の平均 ± t(59) × SE。p は t(59) の両側。"}


# ------------------------------------------------------------------ 4. 記録による規則の三つ組

def triple(m: dict) -> list:
    return [m["p_correct_d1"], m["p_infeasible"], m["p_none"]]


def triples_block(sel: dict, fsl: dict, own: dict, sens: dict) -> dict:
    out = {}
    for case in ("libero_pi05", "libero_sv"):
        b = sel["cases"][case]
        f = fsl["cases"][case]
        out[case] = {"M1_replay_rule": {"selection": b["eval"]["point"]["M1"]["selection"], "triple": triple(b["eval"]["bootstrap"]["M1"]),
                                        "rec_pass": b["eval"]["rec_pass"]},
                     "F1_first_step_rule": {"selection": f["rule_8"]["selection"], "triple": triple(f["rule_8_boot"])},
                     "O3_closed_loop_min_s_exec": {"selection": b["eval"]["point"]["O3"]["selection"]}}
    out["cube"] = {"M1_replay_rule": {"selection": own["eval"]["point"]["M1"]["selection"], "triple": triple(own["eval"]["bootstrap"]["M1"]),
                                      "rec_pass": own["eval"]["rec_pass"]},
                   "F1_first_step_rule": {"selection": own["prospective"]["H2"]["point_8"]["selection"],
                                          "triple": triple(own["prospective"]["H2"]["boot_8"])},
                   "O3_closed_loop_min_s_exec": {"selection": own["eval"]["point"]["O3"]["selection"]},
                   "start_version": "a_incl（原稿の起点。主）"}
    vers = {}
    for v, blk in sens["variants"].items():
        ev, h2 = blk["eval"], blk["prospective"]["H2"]
        vers[v] = {"rec_ratio": {c: blk["candidates"][NAMES8[c]]["rec_ratio"] for c in COMMON8} | {"none": blk["candidates"]["none"]["rec_ratio"]},
                   "rec_pass": ev["rec_pass"],
                   "M1_replay_rule": {"selection": ev["point"]["M1"]["selection"], "triple": triple(ev["bootstrap"]["M1"])},
                   "F1_first_step_rule": {"selection": h2["point_8"]["selection"], "triple": triple(h2["boot_8"])},
                   "k_first": {c: blk["candidates"][NAMES8[c]]["first"] for c in COMMON8}}
    # 照合：(a)_incl の値は sel_eval_own.json と同じ
    a = vers["a_incl"]
    if a["M1_replay_rule"]["selection"] != out["cube"]["M1_replay_rule"]["selection"] or \
            max(abs(x - y) for x, y in zip(a["M1_replay_rule"]["triple"], out["cube"]["M1_replay_rule"]["triple"])) > 1e-12 or \
            max(abs(x - y) for x, y in zip(a["F1_first_step_rule"]["triple"], out["cube"]["F1_first_step_rule"]["triple"])) > 1e-12:
        raise SystemExit("STOP: rv1_start_sens の a_incl が sel_eval_own.json と違う")
    for c in COMMON8:
        if abs(a["rec_ratio"][c] - own["eval"]["rec_ratio"][c]) > 1e-12:
            raise SystemExit(f"STOP: a_incl の記録の比 {c} が sel_eval_own.json と違う")
    out["cube_start_versions"] = vers
    out["cube_start_versions_note"] = ("a ＝ ガイダンスに渡した d（原稿の起点、主）、b ＝ 実際に引き継いだ行、c1 ＝ 実行系が使った遅れの分布 v1 から"
                                       "引いた d。_incl は結果が届く前に試行が終わった 12 点を含める版（表の主）。")
    return out


# ------------------------------------------------------------------ 本体

def write(res: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    tmp.replace(OUT)


def rd(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    t0 = time.time()
    sel, own, e06 = rd(LIB / "sel_eval.json"), rd(LIB / "sel_eval_own.json"), rd(LIB / "sel_eval_own_e06.json")
    fsl, unrep, sens = rd(LIB / "first_step_libero.json"), rd(RV / "rv1_unreported.json"), rd(RV / "rv1_start_sens.json")
    rv3 = rd(RV / "rv3_cube_cluster.json")
    res = {"script": "rtc_exp/scripts/conf/revise/rv4_rules.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "cut": CUT, "notes": NOTES,
           "definitions": {"s_first": "最初に実行する行 d での並進（3 次元）の重み（LeRobot 0.6.1 の get_prefix_weights）× 生成の 10 ステップの min(β, c_τ) の平均。d は記録の d の分布で平均",
                           "s_exec": "実行区間（行 d〜d+s−1）の平均の強さ：min(β, c_τ) の平均 × (3×並進 ＋ 3×回転 ＋ グリッパ)÷7 の重みの行の平均（sel_eval.strength と同じ）",
                           "rule": "設定の値の規則：s_first ≥ t* の設定の中で s_exec が最小のもの",
                           "correct": "選定が正しい ＝ 選んだ設定が r_full ≤ 1.10 を満たし、その中の最良との Δ の差が 1 ポイント以内（δ = 1）"}}

    # ---- 1. 設定の値
    d_cube = {int(k): float(v) for k, v in own["record"]["d_distribution"].items()}   # 立方体の課題の記録の d の分布（sel_eval_own.json）
    cfg_lib = config_block({4: 1.0}, 6, NAMES8)
    cube_names = dict(NAMES8)
    cube_names.update(EXTRA)
    cube_names.update({c: c for c in CANDS15 if c not in INV8 and c != "E06b5"})
    cfg_cube = config_block(d_cube, SO.S, cube_names)
    checks = {}
    # 照合：8 設定の s_exec が sel_eval の strength（設定値から求めた強さ）と一致すること
    for case, cfg in (("libero_pi05", cfg_lib), ("libero_sv", cfg_lib), ("cube", cfg_cube)):
        strength = sel["cases"][case]["eval"]["strength"] if case != "cube" else own["eval"]["strength"]
        dst = max(abs(cfg[c]["s_exec"] - strength[c]) for c in COMMON8)
        checks[f"{case}_vs_sel_eval_strength_max_abs_diff"] = dst
        if dst > 1e-12:
            raise SystemExit(f"STOP: {case} の s_exec が sel_eval の strength と違う（{dst}）")
    res["config"] = {"libero": {"d": {4: 1.0}, "s": 6, "values": cfg_lib},
                     "cube": {"d": d_cube, "s": SO.S, "values": cfg_cube, "not_predicted": {"VJP": NOTES["vjp"]}}}
    res["checks"] = checks
    print(f"config ok  ({time.time() - t0:.0f} s)", flush=True)

    # ---- 2. 閾値（LIBERO の 2 方策の 8 設定）
    sf_lib = {c: cfg_lib[c]["s_first"] for c in COMMON8}
    groups = {}
    for case in ("libero_pi05", "libero_sv"):
        rf = sel["cases"][case]["truth"]["rfull"]
        groups[case] = (sf_lib, {c: rf[c] <= CUT for c in COMMON8})
    pieces = threshold_pieces(groups)
    bi = best_interval(pieces)
    if len(bi["intervals"]) != 1:
        raise SystemExit(f"STOP: 誤りが最少の区間が 1 つでない {bi}")
    lo, hi = bi["intervals"][0]["t_range_open_closed"]
    t_star = (lo + hi) / 2.0
    # 立方体の課題の正解（r_full・Δ）：8 設定・E06・T44・Q44（VJP は予測の対象外だが値は載せる）
    tr_own = own["truth"]
    rf_cube = {c: tr_own["rfull"][c] for c in COMMON8}
    dl_cube = {c: tr_own["delta"][c] for c in COMMON8}
    rf_cube.update({"E06": e06["rfull"], "T44": unrep["arms"]["T44b5"]["rfull"], "Q44": unrep["arms"]["Q44b5"]["rfull"]})
    dl_cube.update({"E06": e06["vs_none"]["diff_pt"], "T44": unrep["arms"]["T44b5"]["vs_none"]["diff_pt"],
                    "Q44": unrep["arms"]["Q44b5"]["vs_none"]["diff_pt"]})
    vjp = {"rfull": unrep["arms"]["E44b5_vjp_mask"]["rfull"], "delta": unrep["arms"]["E44b5_vjp_mask"]["vs_none"]["diff_pt"]}
    sf_cube = {c: cfg_cube[c]["s_first"] for c in COMMON8 + list(EXTRA)}
    judged = COMMON8 + ["T44", "Q44", "E06"]
    th = {"rule": "s_first ≥ t なら基準を満たすと予測する。誤り ＝ 予測と r_full ≤ 1.10 が食い違う設定",
          "libero_pieces": pieces, "libero_min_errors": bi["min_errors"], "interval_open_closed": [lo, hi], "t_star": t_star,
          "libero_errors_in_interval": bi["intervals"][0]["errors"],
          "at_t_star": {"libero_pi05": judge(sf_lib, sel["cases"]["libero_pi05"]["truth"]["rfull"], t_star),
                        "libero_sv": judge(sf_lib, sel["cases"]["libero_sv"]["truth"]["rfull"], t_star),
                        "cube8": judge({c: sf_cube[c] for c in COMMON8}, rf_cube, t_star),
                        "cube_added": judge({c: sf_cube[c] for c in ("T44", "Q44", "E06")}, rf_cube, t_star),
                        "cube11": judge({c: sf_cube[c] for c in judged}, rf_cube, t_star)},
          "cube_over_interval": []}
    for a, b in split_interval(lo, hi, [sf_cube[c] for c in judged]):
        j = judge({c: sf_cube[c] for c in judged}, rf_cube, b)
        j8 = [c for c in j["errors"] if c in COMMON8]
        th["cube_over_interval"].append({"t_range_open_closed": [a, b], "errors_cube11": j["errors"], "errors_cube8": j8,
                                         "n_hit_cube11": j["n_hit"], "n_hit_cube8": 8 - len(j8)})
    th["cube_VJP"] = {"rfull": vjp["rfull"], "full_pass": vjp["rfull"] <= CUT, "note": NOTES["vjp"]}
    res["threshold"] = th
    print(f"threshold: interval ({lo:.4f}, {hi:.4f}]  t* {t_star:.6f}  cube11 hits {th['at_t_star']['cube11']['n_hit']}/11 "
          f"errors {th['at_t_star']['cube11']['errors']}", flush=True)

    # ---- 3. 設定の値の規則
    se_lib = {c: cfg_lib[c]["s_exec"] for c in COMMON8}
    se_cube = {c: cfg_cube[c]["s_exec"] for c in cfg_cube}
    sf_cube_all = {c: cfg_cube[c]["s_first"] for c in cfg_cube}
    truth = {"libero_pi05": sel["cases"]["libero_pi05"]["truth"], "libero_sv": sel["cases"]["libero_sv"]["truth"], "cube8": tr_own,
             "cube11": truth_from({c: dl_cube[c] for c in judged}, {c: rf_cube[c] for c in judged})}
    sets = {"libero_pi05": (sf_lib, se_lib), "libero_sv": (sf_lib, se_lib),
            "cube8": ({c: sf_cube_all[c] for c in COMMON8}, {c: se_cube[c] for c in COMMON8}),
            "cube11": ({c: sf_cube_all[c] for c in judged}, {c: se_cube[c] for c in judged})}
    c15 = {(INV8.get(c, "E06" if c == "E06b5" else c)): c for c in CANDS15}      # 表の名前 → 記録の名前
    sets["cube15"] = ({k: sf_cube_all[k] for k in c15}, {k: se_cube[k] for k in c15})
    rule = {"at_t_star": {}, "over_interval": {}}
    for nm, (sf, se) in sets.items():
        selc = rule_select(sf, se, t_star)
        blk = {"candidates": sorted(c for c in sf if sf[c] >= t_star), "selection": selc}
        if nm in truth:
            blk.update(SE.metrics(selc, truth[nm]))
            blk["delta_of_selection"] = {c: truth[nm]["delta"][c] for c in selc}
        else:
            blk["note"] = "15 候補の多くは r_full が無いので、選択だけを書く"
            blk["rfull_of_selection"] = {c: (rf_cube.get(c)) for c in selc}
        rule["at_t_star"][nm] = blk
        ov = []
        for a, b in split_interval(lo, hi, list(sf.values())):
            s2 = rule_select(sf, se, b)
            ov.append({"t_range_open_closed": [a, b], "selection": s2,
                       **({"p_correct_d1": SE.metrics(s2, truth[nm])["p_correct_d1"]} if nm in truth else {})})
        rule["over_interval"][nm] = ov
    res["rule"] = rule
    print("rule at t*: " + "  ".join(f"{k} {v['selection']}" for k, v in rule["at_t_star"].items()), flush=True)

    # ---- 4. 記録による規則の三つ組
    res["replay_triples"] = triples_block(sel, fsl, own, sens)
    res["settings_cube"] = {c: {"s_first": sf_cube_all[c], "s_exec": se_cube[c], "rfull": rf_cube.get(c), "delta": dl_cube.get(c),
                                "full_pass": (rf_cube[c] <= CUT) if c in rf_cube else None,
                                "pred_pass_t_star": sf_cube_all[c] >= t_star} for c in cfg_cube}
    res["settings_cube"]["VJP"] = {"s_first": None, "s_exec": None, "rfull": vjp["rfull"], "delta": vjp["delta"], "full_pass": vjp["rfull"] <= CUT,
                                   "pred_pass_t_star": None}
    res["settings_libero"] = {case: {c: {"s_first": sf_lib[c], "s_exec": se_lib[c], "rfull": sel["cases"][case]["truth"]["rfull"][c],
                                         "delta": sel["cases"][case]["truth"]["delta"][c],
                                         "full_pass": sel["cases"][case]["truth"]["rfull"][c] <= CUT,
                                         "pred_pass_t_star": sf_lib[c] >= t_star} for c in COMMON8}
                              for case in ("libero_pi05", "libero_sv")}
    write(res)
    print(f"wrote {OUT} (parts 1-4)  ({time.time() - t0:.0f} s)", flush=True)

    # ---- 5. 立方体の課題のフルロールアウト（追加 3 設定の区間と、閉ループの試算の材料）
    keys, succ, per_raw, layout = load_cube()
    if len(keys) != 300:
        raise SystemExit(f"STOP: 立方体の課題の対が 300 でない（{len(keys)}）")
    for c, nm in NAMES8.items():
        r = SE.pooled_ratio(per_raw[nm])
        if abs(r - tr_own["rfull"][c]) > 1e-12:
            raise SystemExit(f"STOP: {c} の r_full {r} が sel_eval_own.json と違う")
    for c, nm in (("T44", "T44b5"), ("Q44", "Q44b5"), ("VJP", "E44b5_vjp_mask"), ("E06", "E06b5")):
        r = SE.pooled_ratio(per_raw[nm])
        ref = vjp["rfull"] if c == "VJP" else rf_cube[c]
        if abs(r - ref) > 1e-12:
            raise SystemExit(f"STOP: {c} の r_full {r} が既存の値 {ref} と違う")
    res["cube_added"] = cube_added_block(succ, layout, rv3)
    res["cube_added"]["rates"] = {"none": float(succ["naive"].mean()), "T44": float(succ["T44b5"].mean()),
                                  "Q44": float(succ["Q44b5"].mean()), "VJP": float(succ["E44b5_vjp_mask"].mean())}
    write(res)
    print(f"cube added ok  ({time.time() - t0:.0f} s)", flush=True)

    # ---- 6. 閉ループの確かめの試算
    cl = {}
    per_cube = {c: per_raw[nm] for c, nm in NAMES8.items()}
    kmax_cube = {c: own["eval"]["kappa"][c]["exec_max"] for c in COMMON8}
    cl["cube"] = closed_loop_case(per_cube, kmax_cube, {c: sf_cube_all[c] for c in COMMON8}, {c: se_cube[c] for c in COMMON8},
                                  t_star, tr_own, own["closed_loop"], 10)
    print(f"closed loop cube done  ({time.time() - t0:.0f} s)", flush=True)
    for ci, (case, model) in enumerate((("libero_pi05", "pi05"), ("libero_sv", "sv"))):
        trl, per = SE.truth_libero(model)
        for c in COMMON8:
            if abs(trl["rfull"][c] - sel["cases"][case]["truth"]["rfull"][c]) > 1e-12:
                raise SystemExit(f"STOP: {case} {c} の r_full が sel_eval.json と違う")
        b = sel["cases"][case]
        kmax = {c: b["eval"]["kappa"][c]["exec_max"] for c in COMMON8}
        cl[case] = closed_loop_case(per, kmax, sf_lib, se_lib, t_star, b["truth"], b["closed_loop"], ci)
        print(f"closed loop {case} done  ({time.time() - t0:.0f} s)", flush=True)
    res["closed_loop"] = {k: cl[k] for k in ("libero_pi05", "libero_sv", "cube")}
    write(res)
    report(res)
    print(f"wrote {OUT}  ({time.time() - t0:.0f} s)")
    return 0


def report(res: dict) -> None:
    th = res["threshold"]
    print(f"== t* {th['t_star']:.6f}  interval {th['interval_open_closed']}")
    for k, v in th["at_t_star"].items():
        print(f"  {k}: {v['n_hit']}/{v['n']}  errors {v['errors']}")
    for p in th["cube_over_interval"]:
        print(f"  cube over ({p['t_range_open_closed'][0]:.4f}, {p['t_range_open_closed'][1]:.4f}]: errors {p['errors_cube11']}")
    for k, v in res["rule"]["at_t_star"].items():
        print(f"  rule {k}: {v['selection']}  correct {v.get('p_correct_d1')}")
    for case, c in res.get("closed_loop", {}).items():
        for n, v in c["by_n"].items():
            if int(n) in N_LOOP:
                i, ii = v["i"], v["ii"]
                print(f"  {case} n={n}: (i) corr {i['p_correct_d1']:.3f} inel {i['p_infeasible']:.3f} none {i['p_none']:.3f} trials {i['mean_closed_trials']:.1f}"
                      f" | (ii) corr {ii['p_correct_d1']:.3f} inel {ii['p_infeasible']:.3f} none {ii['p_none']:.3f} trials {ii['mean_closed_trials']:.1f}")


def selftest() -> int:
    # s_first：8 設定（並進と回転が同じ範囲）では、並進だけで計算しても、並進・回転の 6 次元で計算した値と同じ式になる
    d = {4: 1.0}
    assert s_first("ZEROSb5", d) == 0.0 and s_first("H44b5", d) == 0.0
    assert abs(s_first("T44b5", d) - s_first("E44b5", d)) < 1e-15 and s_first("Q44b5", d) == 0.0
    # s_exec：並進と回転の範囲が同じなら sel_eval.strength と同じ
    for nm in SE.NAMES["libero"].values():
        assert abs(s_exec(nm, 6, d) - SE.strength(nm, "libero")) < 1e-12, nm
    # T44 と Q44 の s_exec の和 − 遅延区間の分 ＝ R44（腕の両方）の s_exec
    assert abs(s_exec("T44b5", 6, d) + s_exec("Q44b5", 6, d) - s_exec("R44b5", 6, d)) < 1e-12   # 遅延区間の外は重み 0 なので和が一致
    # 閾値の区間：値 {a:0, b:1, c:2}、満たすのは b・c → (0, 1] で誤り 0
    pcs = threshold_pieces({"g": ({"a": 0.0, "b": 1.0, "c": 2.0}, {"a": False, "b": True, "c": True})})
    bi = best_interval(pcs)
    assert bi["min_errors"] == 0 and bi["intervals"][0]["t_range_open_closed"] == [0.0, 1.0]
    assert split_interval(0.0, 1.0, [0.5, 2.0, 0.0]) == [(0.0, 0.5), (0.5, 1.0)]
    # 規則：t = 1 で b・c が候補、s_exec の小さい c
    assert rule_select({"a": 0.0, "b": 1.0, "c": 2.0}, {"a": 0.0, "b": 0.9, "c": 0.5}, 1.0) == {"c": 1.0}
    # 閉ループの順の当て方：2 回の引き直しで、1 回目は x が通る、2 回目は y だけ通る
    truth = {"F": ["x", "y"], "best": ["x"], "delta": {"x": -1.0, "y": -3.0}}
    saved = SE.N_DRAW
    SE.N_DRAW = 2
    try:
        m = apply_order({"x": np.array([1.0, 1.2]), "y": np.array([1.0, 1.0])}, ["x", "y"], 10, truth)
    finally:
        SE.N_DRAW = saved
    assert abs(m["p_correct_d1"] - 0.5) < 1e-12 and abs(m["mean_closed_trials"] - 15.0) < 1e-12
    print("selftest ok")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else main())
