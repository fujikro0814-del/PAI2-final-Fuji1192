"""評価用の 2 設定（R44b5・E20b5）のフルロールアウトを、ガイダンスなし・開発用の 6 設定と同じ試行の組で比べ、6 設定からの内挿値と照らし合わせる。

R44b5 ＝ 並進・回転のみ重複区間全体（グリッパは推論遅延の区間だけ）、E20b5 ＝ 範囲 20・指数減衰・β=5。
読む記録：s11_analysis.py と同じ記録と、outputs/libero/<s12_pi05_7000 | s12_sv_4000> の R44b5_T0・E20b5_T0（試行の採否は s11_analysis.rows_of と同じ）。
成功率（運搬課題）、ガイダンスなしなどとの差（Newcombe の 95 % 区間、McNemar の正確検定）、チャンク境界での並進の指令の変化、
把持の出来事、最初の把持の成否による内訳を求め、R44b5 − ガイダンスなしと E10b5 − E20b5 の 2 方策の 4 つの検定を Holm 法で調整する。
内挿値：ガイダンスなし (0, 0) と 6 設定の (指標の値, ガイダンスなしとの差) を指標の順に結ぶ折れ線で、評価用の設定の指標の値での差を
区分線形に内挿する（G ＝ exec_grip、A ＝ exec_arm、M ＝ exec_max、X ＝ x_s8〔当初の指標〕。R ＝ 最大ガイダンス範囲：R44b5 は E44b5 の差、
E20b5 は E10b5 と E44b5 の差を範囲で内挿）。指標ごとに、内挿値が実測の 95 % 区間に入る点の数と誤差の二乗平均平方根を求め、
R44b5 では G と A のどちらの内挿値が区間に入るかを読む。
結果は outputs/libero/s12_analysis.json（原稿の表「LIBERO のフルロールアウト」の下段と表「評価用の 2 設定での検証」）に書く。

  python scripts\\conf\\s12_analysis.py --counts        記録の数だけ数える
  python scripts\\conf\\s12_analysis.py --print-fixed   IDX・D_KNOWN・PRED を元の json から計算して表示する
  python scripts\\conf\\s12_analysis.py                 解析して json を書く
  python scripts\\conf\\s12_analysis.py --selftest
  python scripts\\conf\\s12_analysis.py --dev --dirs pi05=<フォルダ>:<フォルダ>:<フォルダ>   開発用（判定せず s12_analysis_dev.json に書く）"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "libero"))
import famL_analysis as F  # noqa: E402
import s4_analysis as S4  # noqa: E402
import s8_analysis as S8  # noqa: E402
import s8_benefit_side as BS  # noqa: E402
import s10_analysis as S10  # noqa: E402  cmp_pair・judge_success・boot_diff
import s11_analysis as S11  # noqa: E402  pull_pred（区分線形の内挿）・ガイダンスなしと開発用の 6 設定（CONDS）
import s11_posthoc_channels as PC  # noqa: E402  decompose・trial_events

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "s12_analysis.json"
OLD7 = S11.CONDS                                           # naive・ZEROSb5・E10b5・H44b5・E10Lb10・E44b1・E44b5（ガイダンスなしと開発用の 6 設定）
NEW = ("R44b5", "E20b5")                                   # 評価用の 2 設定
CONDS = ("naive", "ZEROSb5", "E10b5", "H44b5", "E10Lb10", "E44b1", "E20b5", "R44b5", "E44b5")
KNOWN = tuple(c for c in OLD7 if c != "naive")
MODELS = {m: {**cfg, "s12": f"s12_{'pi05_7000' if m == 'pi05' else 'sv_4000'}"} for m, cfg in S11.MODELS.items()}
NAMES = {("pi05", "R44b5"): "S12a", ("sv", "R44b5"): "S12b", ("pi05", "E20b5"): "S12c", ("sv", "E20b5"): "S12d"}
RULES = ("G", "A", "M", "X", "R")
RULE_INDEX = {"G": "exec_grip", "A": "exec_arm", "M": "exec_max", "X": "x_s8"}
NEAR = {"R44b5": ("E44b5", "H44b5"), "E20b5": ("E10b5", "E10Lb10")}   # 並べる相手（記述）
N_TRIALS = 2000
ALPHA = 0.05
# IDX ＝ 指標の値（s11_posthoc_channels.json の indices。分岐点の中央値）、D_KNOWN ＝ 開発用の 6 設定のガイダンスなしとの差
# （s11_analysis.json の vs_naive_pick の diff_pt）、PRED ＝ 評価用の 2 設定の内挿値（all_preds で計算）。
IDX = {
    "pi05": {
        "ZEROSb5": {"exec_grip": 0.058361, "exec_arm": 0.066517, "exec_max": 0.066517, "x_s8": 0.025749},
        "E10b5": {"exec_grip": 0.277665, "exec_arm": 0.316323, "exec_max": 0.316323, "x_s8": 0.044178},
        "H44b5": {"exec_grip": 0.608113, "exec_arm": 0.077782, "exec_max": 0.608113, "x_s8": 0.053613},
        "E10Lb10": {"exec_grip": 0.616335, "exec_arm": 0.678408, "exec_max": 0.678408, "x_s8": 0.086324},
        "E44b1": {"exec_grip": 0.243388, "exec_arm": 0.319303, "exec_max": 0.319303, "x_s8": 0.128139},
        "E44b5": {"exec_grip": 0.631723, "exec_arm": 0.838325, "exec_max": 0.838325, "x_s8": 0.388048},
        "R44b5": {"exec_grip": 0.33194, "exec_arm": 0.828887, "exec_max": 0.828887, "x_s8": 0.364836},
        "E20b5": {"exec_grip": 0.512011, "exec_arm": 0.655465, "exec_max": 0.655465, "x_s8": 0.101827}},
    "sv": {
        "ZEROSb5": {"exec_grip": 0.032034, "exec_arm": 0.063703, "exec_max": 0.063703, "x_s8": 0.037325},
        "E10b5": {"exec_grip": 0.187047, "exec_arm": 0.325498, "exec_max": 0.325498, "x_s8": 0.065602},
        "H44b5": {"exec_grip": 0.427009, "exec_arm": 0.073528, "exec_max": 0.427009, "x_s8": 0.068958},
        "E10Lb10": {"exec_grip": 0.537262, "exec_arm": 0.682972, "exec_max": 0.682972, "x_s8": 0.115706},
        "E44b1": {"exec_grip": 0.112659, "exec_arm": 0.26143, "exec_max": 0.26143, "x_s8": 0.119215},
        "E44b5": {"exec_grip": 0.458244, "exec_arm": 0.746056, "exec_max": 0.746056, "x_s8": 0.385611},
        "R44b5": {"exec_grip": 0.074803, "exec_arm": 0.73842, "exec_max": 0.73842, "x_s8": 0.362663},
        "E20b5": {"exec_grip": 0.355589, "exec_arm": 0.604612, "exec_max": 0.604612, "x_s8": 0.130647}}}
D_KNOWN = {
    "pi05": {
        "ZEROSb5": 0.8039,
        "E10b5": -0.8574,
        "H44b5": -1.7685,
        "E10Lb10": -1.8757,
        "E44b1": 0.3215,
        "E44b5": -5.1447},
    "sv": {
        "ZEROSb5": -0.1074,
        "E10b5": -1.6112,
        "H44b5": -1.8797,
        "E10Lb10": -5.1557,
        "E44b1": -0.8056,
        "E44b5": -8.8614}}
PRED = {
    "pi05": {
        "R44b5": {"G": -1.007, "A": -4.952, "M": -4.952, "X": -4.657, "R": -5.145},
        "E20b5": {"G": -1.504, "A": -1.735, "M": -1.841, "X": -1.061, "R": -2.118}},
    "sv": {
        "R44b5": {"G": -0.478, "A": -8.413, "M": -8.413, "X": -8.167, "R": -8.861},
        "E20b5": {"G": -1.8, "A": -4.379, "M": -4.153, "X": -1.151, "R": -3.744}}}
DEPS = ("s12_analysis.py", "s11_posthoc_channels.py", "s11_analysis.py", "s10_analysis.py", "s8_benefit_side.py", "s8_analysis.py",
        "s4_analysis.py", "famL_analysis.py", "main_analysis.py")


# ------------------------------------------------------------------ 内挿値

def range_pred(d: dict, c: str) -> float:
    if c == "R44b5":
        return float(d["E44b5"])
    return float(d["E10b5"] + (20 - 10) / (44 - 10) * (d["E44b5"] - d["E10b5"]))


def all_preds(idx: dict, d: dict) -> dict:
    out = {}
    for c in NEW:
        out[c] = {r: S11.pull_pred({k: idx[k][ix] for k in KNOWN}, d, idx[c][ix]) for r, ix in RULE_INDEX.items()}
        out[c]["R"] = range_pred(d, c)
    return out


def load_fixed() -> tuple:
    """IDX と D_KNOWN の元の値（指標の値と、開発用の 6 設定のガイダンスなしとの差）を json から読む。"""
    ja = json.loads((LIB / "s11_analysis.json").read_text(encoding="utf-8"))
    jp = json.loads((LIB / "s11_posthoc_channels.json").read_text(encoding="utf-8"))
    idx = {m: {c: {ix: jp["indices"][m][c][ix] for ix in RULE_INDEX.values()} for c in KNOWN + NEW} for m in MODELS}
    dk = {m: {c: ja["blocks"][m]["vs_naive_pick"][c]["diff_pt"] for c in KNOWN} for m in MODELS}
    return idx, dk


def check_pred() -> str:
    """IDX・D_KNOWN・PRED を、元の json から計算し直して確かめる。"""
    idx, dk = load_fixed()
    for m in MODELS:
        for c in KNOWN + NEW:
            for ix in RULE_INDEX.values():
                if abs(idx[m][c][ix] - IDX[m][c][ix]) > 5e-7:
                    raise SystemExit(f"STOP: IDX[{m}][{c}][{ix}] が s11_posthoc_channels.json と違う")
        for c in KNOWN:
            if abs(dk[m][c] - D_KNOWN[m][c]) > 5e-5:
                raise SystemExit(f"STOP: D_KNOWN[{m}][{c}] が s11_analysis.json と違う")
        p = all_preds(IDX[m], D_KNOWN[m])
        for c in NEW:
            for r in RULES:
                if abs(p[c][r] - PRED[m][c][r]) > 5e-4:
                    raise SystemExit(f"STOP: PRED[{m}][{c}][{r}] {PRED[m][c][r]} が計算し直した値 {p[c][r]:.4f} と違う")
    return "ok"


def point_reading(pred: dict, ci) -> dict:
    if ci is None:
        return {"label": "判定できない", "in_ci": {r: None for r in RULES}}
    inn = {r: bool(ci[0] <= pred[r] <= ci[1]) for r in RULES}
    g, a = inn["G"], inn["A"]
    lab = "区別できない" if g and a else "グリッパの指標に合う" if g else "腕の指標に合う" if a else "どちらにも合わない"
    return {"label": lab, "in_ci": inn}


def overall_reading(labels: list) -> str:
    if labels and all(x == "腕の指標に合う" for x in labels):
        return "腕の指標が支持される"
    if labels and all(x == "グリッパの指標に合う" for x in labels):
        return "グリッパの指標が支持される"
    return "決着しない"


# ------------------------------------------------------------------ 試行の組

def rows_of(d8: Path, d10: Path, d11: Path, d12: Path, plan):
    rows7, excl = S11.rows_of(d8, d10, d11, plan)
    base, _, fronts = S4.type_rows(d8, plan, outcome=True)
    new, drop_new = S8.through_rows(d12, plan, base, fronts, NEW)
    by_new = {r["stem"]: r for r in new}
    out, lost = [], 0
    for r in rows7:
        b = by_new.get(r["stem"])
        if b is None:
            lost += 1
            continue
        if b["naive"] is not r["naive"]:
            raise SystemExit(f"STOP: {r['stem']} の基準ロールアウトの成否が読み込みで違う")
        out.append({**r, **{c: b[c] for c in NEW}, "type": {**r["type"], **{c: b["type"][c] for c in NEW}}})
    return out, {**excl, "S12": drop_new, "valid_in_7_but_not_S12": lost}


def dir_of(d8: Path, d10: Path, d11: Path, d12: Path, c: str) -> Path:
    return d12 / f"{c}_T0" if c in NEW else S11.dir_of(d8, d10, d11, c)


def trial_part(dirs, rows) -> dict:
    """チャンク境界での指令の変化（全課題）と、把持の出来事・最初の把持の成否による内訳（運搬課題）を求める。"""
    store = {c: [] for c in CONDS}
    per_trial = {c: [] for c in CONDS}
    ev = {c: {e: {} for e in BS.EVENTS} for c in CONDS}
    tev = {c: {} for c in CONDS}
    tasks = []
    for r in rows:
        st = r["stem"]
        tasks.append(r["task"])
        for c in CONDS:
            arrs, meta = BS.load(dir_of(*dirs, c), st)
            if bool(r[c]) is not bool(meta["success"]):
                raise SystemExit(f"STOP: {st} {c} success mismatch")
            j = BS.jumps(arrs)
            store[c].append(j)
            per_trial[c].append(float(j[0].mean()) if j[0].size else np.nan)
            if r["pick"]:
                e = BS.events(meta, arrs)
                e["success"] = bool(r[c])
                for k in BS.EVENTS:
                    ev[c][k][st] = bool(e[k])
                tev[c][st] = PC.trial_events(meta, arrs)
    thr = BS.pct(np.concatenate([x[1] for x in store["naive"]]), 99) if store["naive"] else None
    vals = {c: np.array(per_trial[c], float) for c in CONDS}
    pick = [r for r in rows if r["pick"]]
    out = {"trials": len(rows), "seam": BS.seam_block(store, CONDS, thr if thr is not None else np.inf, len(rows)),
           "trial_mean_cmd_trans": {c: float(np.nanmean(vals[c])) if len(rows) else None for c in CONDS},
           "diff": {f"{c}-{o}": S10.boot_diff(vals, tasks, c, o) for c in NEW for o in ("ZEROSb5", "E10b5", "E44b5")},
           "events": {c: {k: {"k": int(sum(ev[c][k].values())), "n": len(ev[c][k])} for k in BS.EVENTS} for c in CONDS},
           "events_vs": {c: {o: {k: BS.paired(ev[o][k], ev[c][k]) for k in BS.EVENTS} for o in ("naive", "ZEROSb5", "E44b5")} for c in NEW},
           "strata": {ref: {c: PC.decompose(pick, tev, ref, c) for c in NEW} for ref in PC.REFS} if pick else {}}
    return out


def model_block(model: str, dirs, plan) -> dict:
    rows, excl = rows_of(*dirs, plan)
    pick = [r for r in rows if r["pick"]]
    blk = {"dirs": {k: d.name for k, d in zip(("s8", "s10", "s11", "s12"), dirs)}, "excluded": excl, "pairs_all": len(rows), "pairs_pick": len(pick),
           "rate_pick": S4.rates(pick, CONDS), "rate_all": S4.rates(rows, CONDS),
           "vs_naive_pick": {c: S10.cmp_pair(pick, "naive", c) for c in CONDS if c != "naive"},
           "vs_ZEROSb5_pick": {c: S10.cmp_pair(pick, "ZEROSb5", c) for c in NEW},
           "vs_near_pick": {c: {o: S10.cmp_pair(pick, o, c) for o in NEAR[c]} for c in NEW},
           "E20b5_to_E10b5_pick": S10.cmp_pair(pick, "E20b5", "E10b5"),
           "cluster": {c: S8.cluster(pick, "diff", ("naive", c)) for c in NEW},
           "first_failure_types_pick": {c: dict(Counter(r["type"][c] for r in pick)) for c in CONDS},
           "by_suite_pick": {su: {"n": len(v), **{c: sum(bool(r[c]) for r in v) for c in CONDS}}
                             for su in S8.SUITES for v in [[r for r in pick if r["suite"] == su]] if v}}
    blk["trial"] = trial_part(dirs, rows)
    if model in PRED:
        blk["prediction"] = {}
        for c in NEW:
            v = blk["vs_naive_pick"][c]
            obs, ci = v["diff_pt"], v["ci95_pt"]
            blk["prediction"][c] = {"fixed": PRED[model][c], "observed_diff_pt": obs, "ci95_pt": ci, **point_reading(PRED[model][c], ci),
                                    "abs_error": {r: None if obs is None else abs(obs - PRED[model][c][r]) for r in RULES}}
    return blk


def decide(blocks: dict) -> dict:
    fam = {}
    for (m, c), nm in NAMES.items():
        if m not in blocks:
            continue
        if c == "R44b5":
            fam[nm] = {**blocks[m]["vs_naive_pick"][c], "kind": "vs_naive", "model": m, "cond": c}
        else:
            fam[nm] = {**blocks[m]["E20b5_to_E10b5_pick"], "kind": "vs_default", "model": m, "cond": c}
    fam = S10.judge_success(fam)
    labels = {f"{m}:R44b5": blocks[m]["prediction"]["R44b5"]["label"] for m in blocks}
    rules = {}
    for r in RULES:
        pts = [(blocks[m]["prediction"][c]["in_ci"][r], blocks[m]["prediction"][c]["abs_error"][r]) for m in blocks for c in NEW]
        rules[r] = {"points_in_ci": int(sum(bool(a) for a, _ in pts)), "points": len(pts),
                    "rmse_pt": float(np.sqrt(np.mean([e * e for _, e in pts]))) if all(e is not None for _, e in pts) else None}
    return {"family_S12": fam, "points_R44b5": labels, "overall_R44b5": overall_reading(list(labels.values())), "rules": rules}


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def counts() -> dict:
    out = {}
    for m, cfg in MODELS.items():
        d = LIB / cfg["s12"]
        out[m] = {**S11.counts()["by_model"][m], **{f"s12_{lv}_T0": S11.count_json(d / f"{lv}_T0") for lv in NEW}}
    return {"by_model": out, "complete": all(v == N_TRIALS for d in out.values() for v in d.values())}


def report(res: dict) -> None:
    f = lambda v, nd=1: "—" if v is None else f"{v:+.{nd}f}"
    for m, b in res["blocks"].items():
        print(f"== {m}  pairs_pick {b['pairs_pick']}  pairs_all {b['pairs_all']}  excluded {json.dumps(b['excluded'], ensure_ascii=False)}")
        print("  success (pick): " + "  ".join(f"{c} {100 * b['rate_pick'][c]['p']:.1f}" for c in CONDS if b["rate_pick"][c]["p"] is not None))
        for c in NEW:
            for o, v in [("naive", b["vs_naive_pick"][c]), ("ZEROSb5", b["vs_ZEROSb5_pick"][c])] + [(o, b["vs_near_pick"][c][o]) for o in NEAR[c]]:
                ci = v["ci95_pt"]
                print(f"    {c} - {o:8s} diff {f(v['diff_pt'])} [{f(ci[0]) if ci else '—'}, {f(ci[1]) if ci else '—'}]"
                      f"  only_{o} {v['only_ref']}  only_{c} {v['only_new']}  p {v['mcnemar_p']:.4g}")
            if "prediction" in b:
                p = b["prediction"][c]
                print(f"    {c} 予測 " + "  ".join(f"{r} {p['fixed'][r]:+.2f}{'*' if p['in_ci'][r] else ''}" for r in RULES) + f"  （* ＝ 区間の内）-> {p['label']}")
            for ref, dd in b["trial"]["strata"].items():
                s = dd[c]["strata"]
                print(f"    {c} - {ref:8s} 層別 " + " | ".join(f"{k} {s[k]['pt']:+.2f} ({s[k]['only_ref']}:{s[k]['only_new']})" for k in PC.STRATA))
        s = b["trial"]
        print("  seam cmd_trans p90 (rest p90): " + "  ".join(
            f"{c} {s['seam'][c]['cmd_trans']['p90']:.3f} ({s['seam'][c]['cmd_trans']['rest_p90']:.3f})" for c in CONDS if s["seam"][c]["cmd_trans"]["p90"] is not None))
        print("  first_close_failed: " + "  ".join(f"{c} {s['events'][c]['first_close_failed']['k']}" for c in CONDS)
              + "   grasp_miss: " + "  ".join(f"{c} {s['events'][c]['grasp_miss']['k']}" for c in CONDS))
    dec = res.get("decision")
    if dec:
        print("== 判定")
        for k in sorted(dec["family_S12"]):
            v = dec["family_S12"][k]
            print(f"  {k} ({v['model']}, {v['ref']} → {v['new']}): {v['verdict']}  diff {f(v['diff_pt'])}  p {v['mcnemar_p']:.4g}  Holm の閾値 {v['holm_threshold']:.4g}")
        for k, v in dec["points_R44b5"].items():
            print(f"  点 {k}: {v}")
        print(f"  全体の読み（R44b5）: {dec['overall_R44b5']}")
        for r, v in dec["rules"].items():
            print(f"  指標 {r}: 区間の内 {v['points_in_ci']}/{v['points']}  RMSE {'—' if v['rmse_pt'] is None else format(v['rmse_pt'], '.2f')}")


def selftest() -> int:
    ok = True
    d = {"E10b5": -1.0, "E44b5": -5.0}
    ok &= abs(range_pred(d, "R44b5") + 5.0) < 1e-12 and abs(range_pred(d, "E20b5") - (-1.0 - 4.0 * 10 / 34)) < 1e-12
    pr = {"G": -1.0, "A": -5.0, "M": -5.0, "X": -4.5, "R": -5.0}
    ok &= point_reading(pr, [-2.0, 0.0])["label"] == "グリッパの指標に合う" and point_reading(pr, [-6.0, -4.0])["label"] == "腕の指標に合う"
    ok &= point_reading(pr, [-6.0, 0.0])["label"] == "区別できない" and point_reading(pr, [-3.5, -2.0])["label"] == "どちらにも合わない"
    ok &= point_reading(pr, None)["label"] == "判定できない" and point_reading(pr, [-6.0, -4.0])["in_ci"]["X"] is True
    A, G = "腕の指標に合う", "グリッパの指標に合う"
    ok &= overall_reading([A, A]) == "腕の指標が支持される" and overall_reading([G, G]) == "グリッパの指標が支持される"
    ok &= overall_reading([A, G]) == "決着しない" and overall_reading([A, "区別できない"]) == "決着しない" and overall_reading([]) == "決着しない"
    ok &= set(CONDS) == set(OLD7) | set(NEW) and CONDS[0] == "naive" and set(RULES) == set(RULE_INDEX) | {"R"}

    def mk(n_both, n_ref, n_new, n_none, ref, new):
        return ([{ref: True, new: True}] * n_both + [{ref: True, new: False}] * n_ref + [{ref: False, new: True}] * n_new
                + [{ref: False, new: False}] * n_none)
    fam = S10.judge_success({"S12a": {**S10.cmp_pair(mk(50, 40, 5, 5, "naive", "R44b5"), "naive", "R44b5"), "kind": "vs_naive"},
                             "S12b": {**S10.cmp_pair(mk(50, 12, 10, 28, "naive", "R44b5"), "naive", "R44b5"), "kind": "vs_naive"},
                             "S12c": {**S10.cmp_pair(mk(50, 5, 40, 5, "E20b5", "E10b5"), "E20b5", "E10b5"), "kind": "vs_default"}})
    ok &= [fam[k]["verdict"] for k in ("S12a", "S12b", "S12c")] == ["低下あり", "低下は検出されない", "支持"]
    if PRED:
        print("PRED check:", check_pred())
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--print-fixed", action="store_true", help="解析で使う値（IDX・D_KNOWN・PRED）を元の json から計算して表示する（結果は読まない）")
    ap.add_argument("--dev", action="store_true", help="道筋の確かめ用：判定を出さず、出力は s12_analysis_dev.json")
    ap.add_argument("--dirs", default="", help="--dev のとき：<方策>=<基準ロールアウトと ZEROSb5・E10Lb10・E44b5・E10b5 のフォルダ>:<E44b1・H44b5 のフォルダ>:<R44b5・E20b5 のフォルダ>（, 区切り）")
    ap.add_argument("--suites", default=",".join(S8.SUITES))
    ap.add_argument("--tasks", default=S8.TASKS)
    ap.add_argument("--init", default=S8.INITS)
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.print_fixed:
        idx, dk = load_fixed()
        pred = {m: all_preds(idx[m], dk[m]) for m in MODELS}
        print("IDX = " + json.dumps(idx))
        print("D_KNOWN = " + json.dumps(dk))
        print("PRED = " + json.dumps({m: {c: {r: round(v, 3) for r, v in pc.items()} for c, pc in p.items()} for m, p in pred.items()}))
        return 0
    custom = bool(a.dirs) or a.suites != ",".join(S8.SUITES) or a.tasks != S8.TASKS or a.init != S8.INITS
    if custom and not a.dev:
        raise SystemExit("--dirs・--suites・--tasks・--init は --dev のときだけ")
    cn = counts()
    if a.counts:
        print(json.dumps(cn, ensure_ascii=False, indent=1))
        return 0
    plan = F.make_plan([x for x in a.suites.split(",") if x], a.tasks, a.init)
    if a.dev:
        if not a.dirs:
            raise SystemExit("--dev には --dirs が要る")
        dirs = {}
        for kv in a.dirs.split(","):
            m, v = kv.split("=")
            o, n11, n12 = v.split(":")
            dirs[m] = (LIB / o, LIB / o, LIB / n11, LIB / n12)
    else:
        if not cn["complete"]:
            raise SystemExit(f"STOP: 記録がそろっていない: {json.dumps(cn, ensure_ascii=False)}")
        if OUT.exists():
            raise SystemExit(f"STOP: {OUT} が既にある（上書きしない）")
        if check_pred() != "ok":
            raise SystemExit("STOP: 予測の数値を照合できない")
        dirs = {m: (LIB / cfg["s8"], LIB / cfg["s10"], LIB / cfg["s11"], LIB / cfg["s12"]) for m, cfg in MODELS.items()}
    res = {"script": "scripts/conf/s12_analysis.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "dev": bool(a.dev), "counts": cn, "pred_fixed": PRED, "idx": IDX, "d_known": D_KNOWN, "blocks": {}}
    for m, dd in dirs.items():
        t0 = time.time()
        res["blocks"][m] = model_block(m, dd, plan)
        print(f"{m}: done ({time.time() - t0:.0f} s)", flush=True)
    if not a.dev:
        res["decision"] = decide(res["blocks"])
    out = LIB / "s12_analysis_dev.json" if a.dev else OUT
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
