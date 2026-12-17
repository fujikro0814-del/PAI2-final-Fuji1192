"""rv6 の解析（立方体の課題の種を単位にした区間、r_full のブートストラップ、閾値の区間）で共通に使う読み方と計算（2026-12-16）。

目的
  rv6_seed.py・rv6_replay.py・rv6_e08.py が共通に使う部品をまとめる。この台本だけを動かしても何も書かない（出力なし）。

中身（読む順）
  1. 立方体の課題のフルロールアウトを全部の腕で読む        load_cube_all()
  2. 種（20）を単位にした頑健な分散（CR1、t(19)）         seed_cr()（rv3_cube_cluster の cr_block を種で使う）
  3. 単位（課題・種）を引き直す r_full のブートストラップ    rfull_boot()
  4. 「値 ≥ t（または ≤ t）なら基準を満たす」の閾値の区間   min_error_intervals()・pick_interval()
入力：sel_eval_own.full_rows が読むフルロールアウトの記録（outputs/conf/eval/{MAIN,S7,SEL,SW1}/<方策>/<条件>/）
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                 # scripts/conf/revise
CONF = HERE.parent                                     # scripts/conf
ROOT = CONF.parents[1]                                 # リポジトリの根
for _p in (HERE, CONF, ROOT / "libero"):
    sys.path.insert(0, str(_p))
import sel_eval as SE  # noqa: E402
import sel_eval_own as SO  # noqa: E402

LIB = ROOT / "outputs" / "libero"
RV = LIB / "revise_20261215"
CUT = SE.CUT

# 立方体の課題の腕：表の名前 → 記録の名前（置き場所は FULL_DIRS に足す）
CUBE_ARMS = {"none": "naive", "delay": "ZEROSb5", "E10": "E10b5", "E20": "E20b5", "default": "E10Lb10", "beta1": "E44b1",
             "full": "E44b5", "grip": "H44b5", "arm": "R44b5", "E06": "E06b5", "T44": "T44b5", "Q44": "Q44b5",
             "VJP": "E44b5_vjp_mask", "SW_N": "SW_N", "SW_P": "SW_P"}
EXTRA_DIRS = {"E06b5": ("SEL", "E06b5_measured"), "T44b5": ("S7", "T44b5_measured"), "Q44b5": ("S7", "Q44b5_measured"),
              "E44b5_vjp_mask": ("MAIN", "E44b5_vjp_mask_measured"), "SW_N": ("SW1", "SW_N_measured"), "SW_P": ("SW1", "SW_P_measured")}


def load_cube_all(arms=CUBE_ARMS):
    """全部の腕の試行ごとの成否と境界の跳び。対は全部の腕で記録が揃い監査を通った試行（同じ方策・種・色）。
    返り値：keys（(方策, 種, 色) の並び）、succ・per（表の名前ごと）、seed（種の並び）、layout（種_色）。"""
    SO.FULL_DIRS.update(EXTRA_DIRS)                     # メモリの中だけ（ファイルは書かない）
    raw = tuple(arms.values())
    rows = SO.full_rows(raw)
    keys = [k for k in rows if all(rows[k][nm]["state"] == "ok" for nm in raw)]
    succ = {c: np.array([rows[k][nm]["success"] for k in keys], bool) for c, nm in arms.items()}
    per = {c: [(rows[k][nm]["seam"], rows[k][nm]["else"]) for k in keys] for c, nm in arms.items()}
    seed = np.array([str(k[1]) for k in keys])
    layout = np.array([f"{k[1]}_{k[2]}" for k in keys])
    return keys, succ, per, seed, layout


def seed_cr(succ: dict, y: str, x: str, unit: np.ndarray) -> dict:
    """y − x の成功率の差：単位（種）を単位にした頑健な分散（CR1）と、試行を独立とみなした値（参考）。"""
    import rv3_cube_cluster as RV3
    d = succ[y].astype(float) - succ[x].astype(float)
    out = RV3.cr_block(RV3.cluster_means(d, unit), d)
    out["iid"] = RV3.iid_compare(succ[y], succ[x])
    return out


def holm_into(res: dict, names: list, key: str) -> None:
    """res[name]["p"] に Holm をかけ、res[name][key] に書く。"""
    import sel_stats as TA                              # Holm 法（研究のコードの同名の関数と同じ計算）
    h = TA.holm({n: res[n]["p"] for n in names})
    for n in names:
        res[n][key] = h[n]["p_holm"]


def rfull_boot(per: list, unit: np.ndarray, draws: np.ndarray) -> dict:
    """r_full（境界の跳びの 90 パーセンタイル ÷ それ以外の 90 パーセンタイル、全試行をまとめる）を、単位を引き直して計算する。
    速くするため、単位ごとに跳びを先につなげておく。draws ＝ [回数, 単位の数] の単位の番号。"""
    us = np.unique(unit)
    sb = [np.concatenate([per[i][0] for i in np.where(unit == u)[0]]) for u in us]
    rb = [np.concatenate([per[i][1] for i in np.where(unit == u)[0]]) for u in us]
    bs = np.empty(draws.shape[0])
    for j, idx in enumerate(draws):
        bs[j] = np.percentile(np.concatenate([sb[i] for i in idx]), 90) / np.percentile(np.concatenate([rb[i] for i in idx]), 90)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"rfull": SE.pooled_ratio(per), "ci95": [float(lo), float(hi)], "p_le_1.10": float(np.mean(bs <= CUT)),
            "p_le": {f"{u:.2f}": float(np.mean(bs <= u)) for u in (1.05, 1.10, 1.15, 1.20)}, "n_units": len(us)}


def min_error_intervals(groups: dict, larger_passes: bool = True) -> dict:
    """groups ＝ {組: ({設定: 値}, {設定: 基準を満たすか})}。
    larger_passes ＝ True なら「値 ≥ t で満たす」（区間は (v_i, v_{i+1}]）、False なら「値 ≤ t で満たす」（区間は [v_i, v_{i+1})）。
    誤りが最少になる区間（隣り合う区間はつなぐ）と、各区間での誤る設定。"""
    pts = sorted(set(v for x, _ in groups.values() for v in x.values()))
    edges = [-math.inf] + pts + [math.inf]
    pieces = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        t = (hi if larger_passes else lo) if math.isfinite(hi if larger_passes else lo) else (lo + 1.0 if larger_passes else hi - 1.0)
        err = {g: sorted(c for c in x if ((x[c] >= t) if larger_passes else (x[c] <= t)) != p[c]) for g, (x, p) in groups.items()}
        pieces.append({"range": [lo, hi], "errors": err, "n_errors": sum(len(v) for v in err.values())})
    m = min(p["n_errors"] for p in pieces)
    runs, cur = [], None
    for p in pieces:
        if p["n_errors"] == m:
            if cur is None:
                cur = {"range": list(p["range"]), "errors": p["errors"]}
            else:
                cur["range"][1] = p["range"][1]
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    return {"min_errors": m, "intervals": runs, "larger_passes": larger_passes,
            "interval_form": "(下端, 上端]" if larger_passes else "[下端, 上端)"}


def pick_interval(mi: dict) -> dict:
    """誤りが最少の区間が複数あるときは、最も広い（有限の）区間を使う。返り値はその区間と中点。"""
    fin = [r for r in mi["intervals"] if all(math.isfinite(x) for x in r["range"])]
    if not fin:
        raise SystemExit("STOP: 有限の区間が無い")
    best = max(fin, key=lambda r: r["range"][1] - r["range"][0])
    return {"range": best["range"], "midpoint": (best["range"][0] + best["range"][1]) / 2.0, "errors": best["errors"],
            "n_intervals": len(mi["intervals"]), "rule": "誤りが最少の区間が複数あるときは、最も広い有限の区間の中点を閾値にする"}
