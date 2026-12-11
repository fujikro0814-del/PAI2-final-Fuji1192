"""ガイダンスなしと開発用の 6 設定（ZEROSb5・E10b5・H44b5・E10Lb10・E44b1・E44b5）のフルロールアウトを、同じ試行の組で比べる。

読む記録：outputs/libero/<s4_pi05_7000 | s8_sv_4000>（基準ロールアウト front と ZEROSb5・E10Lb10・E44b5）、
<s10_pi05_7000 | s10_sv_4000>（E10b5）、<s11_pi05_7000 | s11_sv_4000>（E44b1・H44b5）。試行の採否は s10_analysis.rows_of と同じ。
成功率（運搬課題）、ガイダンスなし・E44b5 との差（Newcombe の 95 % 区間、McNemar の正確検定。E44b1・H44b5 と E44b5 の
2 方策の 4 つの検定を Holm 法で調整）、チャンク境界での並進の指令の変化（全課題の試行。境界と境界以外のステップの
90 パーセンタイルで、その比がフルロールアウトの境界の比）、把持の出来事を求める。E44b1・H44b5 のガイダンスなしとの差は、
当初の指標による内挿値（pull）と範囲が同じ E44b5 の値（range）のどちらが実測の 95 % 区間に入るかも見る。
結果は outputs/libero/s11_analysis.json（原稿の表「LIBERO のフルロールアウト」の上段）に書く。

  python scripts\\conf\\s11_analysis.py --counts    記録の数だけ数える
  python scripts\\conf\\s11_analysis.py             解析して json を書く
  python scripts\\conf\\s11_analysis.py --selftest  内挿と判定の手続きを作った値で確かめる
  python scripts\\conf\\s11_analysis.py --dev --dirs pi05=<フォルダ>:<フォルダ>   開発用（判定せず s11_analysis_dev.json に書く）"""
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

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "s11_analysis.json"
OLD = tuple(S8.THROUGH)                                   # ZEROSb5・E10Lb10・E44b5
MID = "E10b5"                                             # MODELS の s10 のフォルダにあるフルロールアウト
NEW = ("E44b1", "H44b5")                                  # MODELS の s11 のフォルダにあるフルロールアウト（最大ガイダンス範囲 44 のまま追従を弱めた 2 設定）
BASE = "E44b5"
CONDS = ("naive", "ZEROSb5", "E10b5", "H44b5", "E10Lb10", "E44b1", "E44b5")
MODELS = {"pi05": {"s8": "s4_pi05_7000", "s10": "s10_pi05_7000", "s11": "s11_pi05_7000"},
          "sv": {"s8": "s8_sv_4000", "s10": "s10_sv_4000", "s11": "s11_sv_4000"}}
NAMES = {("pi05", "E44b1"): "S11a", ("sv", "E44b1"): "S11b", ("pi05", "H44b5"): "S11c", ("sv", "H44b5"): "S11d"}
NEAR = {"E44b1": "E10Lb10", "H44b5": "E10b5"}             # 当初の指標が近い設定（記述の比べに使う）
N_TRIALS = 2000
ALPHA = 0.05
# X_S8 ＝ 当初の指標（目標近傍の空把持の分岐点で測った、1〜2 s 先の並進の追従度の中央値。s8_types.json の pull_fixed）。
# D_KNOWN ＝ ZEROSb5・E10b5・E10Lb10・E44b5 のガイダンスなしとの成功率の差（運搬課題、ポイント。s10_analysis.json の vs_naive_pick）。
# PRED ＝ E44b1・H44b5 の差の内挿値（pull。all_preds で計算）と、範囲が同じ E44b5 の差（range）。
X_S8 = {"pi05": {"ZEROSb5": 0.025749291942788965, "E10b5": 0.04417845032177101, "E10Lb10": 0.08632371212383365,
                 "E44b5": 0.3880484306088656, "E44b1": 0.12813936642654167, "H44b5": 0.05361334482314721},
        "sv": {"ZEROSb5": 0.037325013861854626, "E10b5": 0.06560172363728033, "E10Lb10": 0.11570608197560225,
               "E44b5": 0.3856110291017598, "E44b1": 0.1192149941882326, "H44b5": 0.06895846031647358}}
D_KNOWN = {"pi05": {"ZEROSb5": 0.8013, "E10b5": -0.8547, "E10Lb10": -1.8697, "E44b5": -5.0748},
           "sv": {"ZEROSb5": -0.1069, "E10b5": -1.6034, "E10Lb10": -5.1309, "E44b5": -8.8723}}
PRED = {"pi05": {"E44b1": {"pull": -2.314, "range": -5.075}, "H44b5": {"pull": -1.082, "range": -5.075}},
        "sv": {"E44b1": {"pull": -5.180,"range": -8.872}, "H44b5": {"pull": -1.840, "range": -8.872}}}
DEPS = ("s11_analysis.py", "s10_analysis.py", "s8_benefit_side.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py", "main_analysis.py")


# ------------------------------------------------------------------ 内挿値

def pull_pred(x_pts: dict, d_pts: dict, x_new: float) -> float:
    """ガイダンスなし (0, 0) と各設定の (指標の値, 差) を指標の順に結ぶ折れ線で、x_new での差を区分線形に内挿する
    （範囲の外は端の 2 点で延長）。"""
    pts = sorted([(0.0, 0.0)] + [(x_pts[k], d_pts[k]) for k in d_pts])
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    if x_new <= xs[-1]:
        return float(np.interp(x_new, xs, ys))
    return float(ys[-2] + (ys[-1] - ys[-2]) * (x_new - xs[-2]) / (xs[-1] - xs[-2]))


def line_pred(x_pts, d_pts, a: str, b: str, x_new: float) -> float:
    return float(d_pts[a] + (d_pts[b] - d_pts[a]) * (x_new - x_pts[a]) / (x_pts[b] - x_pts[a]))


def all_preds(model: str) -> dict:
    x, d = X_S8[model], D_KNOWN[model]
    out = {}
    for c in NEW:
        out[c] = {"pull": pull_pred(x, d, x[c]), "range": d[BASE],
                  "sens_line_ZEROSb5_E44b5": line_pred(x, d, "ZEROSb5", "E44b5", x[c]),
                  "sens_line_ZEROSb5_E10Lb10": line_pred(x, d, "ZEROSb5", "E10Lb10", x[c])}
    return out


def check_pred() -> str:
    """X_S8・D_KNOWN・PRED を、s8_types.json と s10_analysis.json から計算し直して確かめる。"""
    ft, fa = LIB / "s8_types.json", LIB / "s10_analysis.json"
    if not (ft.exists() and fa.exists()):
        return "skipped (no files)"
    jt, ja = json.loads(ft.read_text(encoding="utf-8")), json.loads(fa.read_text(encoding="utf-8"))
    for m in MODELS:
        for lv, v in X_S8[m].items():
            if abs(jt["pull_fixed"][m][lv] - v) > 1e-12:
                raise SystemExit(f"STOP: X_S8[{m}][{lv}] が s8_types.json と違う")
        for lv, v in D_KNOWN[m].items():
            if abs(ja["blocks"][m]["vs_naive_pick"][lv]["diff_pt"] - v) > 5e-5:
                raise SystemExit(f"STOP: D_KNOWN[{m}][{lv}] が s10_analysis.json と違う")
        p = all_preds(m)
        for c in NEW:
            for k in ("pull", "range"):
                if abs(p[c][k] - PRED[m][c][k]) > 5e-4:
                    raise SystemExit(f"STOP: PRED[{m}][{c}][{k}] {PRED[m][c][k]} が計算し直した値 {p[c][k]:.4f} と違う")
    return "ok"


def point_reading(pred: dict, ci) -> dict:
    if ci is None:
        return {"label": "判定できない", "pull_in": None, "range_in": None}
    pin, rin = ci[0] <= pred["pull"] <= ci[1], ci[0] <= pred["range"] <= ci[1]
    lab = ("区別できない" if pin and rin else "追従度の規則に合う" if pin else "範囲の規則に合う" if rin else "どちらにも合わない")
    return {"label": lab, "pull_in": bool(pin), "range_in": bool(rin)}


def overall_reading(labels: list) -> str:
    npl, nrg = labels.count("追従度の規則に合う"), labels.count("範囲の規則に合う")
    if npl >= 3 and nrg == 0:
        return "追従度の規則が支持される"
    if nrg >= 3 and npl == 0:
        return "範囲の規則が支持される"
    return "決着しない"


# ------------------------------------------------------------------ 試行の組

def rows_of(d8: Path, d10: Path, d11: Path, plan):
    rows, miss, fronts = S4.type_rows(d8, plan, outcome=True)
    old, drop_old = S8.through_rows(d8, plan, rows, fronts, OLD)
    mid, drop_mid = S8.through_rows(d10, plan, rows, fronts, (MID,))
    new, drop_new = S8.through_rows(d11, plan, rows, fronts, NEW)
    by_mid, by_new = {r["stem"]: r for r in mid}, {r["stem"]: r for r in new}
    out, lost = [], Counter()
    for r in old:
        a, b = by_mid.get(r["stem"]), by_new.get(r["stem"])
        if a is None or b is None:
            lost["missing_E10b5" if a is None else "missing_S11"] += 1
            continue
        if a["naive"] is not r["naive"] or b["naive"] is not r["naive"]:
            raise SystemExit(f"STOP: {r['stem']} の基準ロールアウトの成否が読み込みで違う")
        out.append({**r, MID: a[MID], **{c: b[c] for c in NEW},
                    "type": {**r["type"], MID: a["type"][MID], **{c: b["type"][c] for c in NEW}}})
    return out, {"s8_levels": drop_old, "E10b5": drop_mid, "S11": drop_new, "lost": dict(lost), "front_missing": dict(miss)}


def dir_of(d8: Path, d10: Path, d11: Path, c: str) -> Path:
    if c == "naive":
        return d8 / "front"
    return (d10 if c == MID else d11 if c in NEW else d8) / f"{c}_T0"


def seam_part(d8, d10, d11, rows) -> dict:
    store = {c: [] for c in CONDS}
    per_trial = {c: [] for c in CONDS}
    ev = {c: {e: {} for e in BS.EVENTS} for c in CONDS}
    tasks = []
    for r in rows:
        st = r["stem"]
        tasks.append(r["task"])
        for c in CONDS:
            arrs, meta = BS.load(dir_of(d8, d10, d11, c), st)
            if bool(r[c]) is not bool(meta["success"]):
                raise SystemExit(f"STOP: {st} {c} success mismatch")
            j = BS.jumps(arrs)
            store[c].append(j)
            per_trial[c].append(float(j[0].mean()) if j[0].size else np.nan)
            if r["pick"]:
                e = BS.events(meta, arrs)
                e["success"] = bool(r[c])                 # s10_analysis.seam_part と同じ
                for k in BS.EVENTS:
                    ev[c][k][st] = bool(e[k])
    thr = BS.pct(np.concatenate([x[1] for x in store["naive"]]), 99) if store["naive"] else None
    vals = {c: np.array(per_trial[c], float) for c in CONDS}
    out = {"trials": len(rows), "seam": BS.seam_block(store, CONDS, thr if thr is not None else np.inf, len(rows)),
           "trial_mean_cmd_trans": {c: float(np.nanmean(vals[c])) if len(rows) else None for c in CONDS},
           "diff": {f"{c}-{o}": S10.boot_diff(vals, tasks, c, o) for c in NEW for o in ("ZEROSb5", NEAR[c], BASE)},
           "events": {c: {k: {"k": int(sum(ev[c][k].values())), "n": len(ev[c][k])} for k in BS.EVENTS} for c in CONDS}}
    out["events_vs"] = {c: {o: {k: BS.paired(ev[o][k], ev[c][k]) for k in BS.EVENTS} for o in ("ZEROSb5", NEAR[c], BASE)} for c in NEW}
    return out


def model_block(model: str, d8: Path, d10: Path, d11: Path, plan) -> dict:
    rows, excl = rows_of(d8, d10, d11, plan)
    pick = [r for r in rows if r["pick"]]
    blk = {"dirs": {"s8": d8.name, "s10": d10.name, "s11": d11.name}, "excluded": excl, "pairs_all": len(rows), "pairs_pick": len(pick),
           "rate_pick": S4.rates(pick, CONDS), "rate_all": S4.rates(rows, CONDS),
           "vs_naive_pick": {c: S10.cmp_pair(pick, "naive", c) for c in CONDS if c != "naive"},
           "vs_E44b5_pick": {c: S10.cmp_pair(pick, BASE, c) for c in NEW},
           "vs_near_pick": {c: S10.cmp_pair(pick, NEAR[c], c) for c in NEW},
           "vs_ZEROSb5_pick": {c: S10.cmp_pair(pick, "ZEROSb5", c) for c in NEW},
           "cluster": {c: S8.cluster(pick, "diff", (BASE, c)) for c in NEW},
           "first_failure_types_pick": {c: dict(Counter(r["type"][c] for r in pick)) for c in CONDS},
           "by_suite_pick": {su: {"n": len(v), **{c: sum(bool(r[c]) for r in v) for c in CONDS}}
                             for su in S8.SUITES for v in [[r for r in pick if r["suite"] == su]] if v}}
    blk["seam"] = seam_part(d8, d10, d11, rows)
    preds = all_preds(model)
    blk["prediction"] = {c: {**preds[c], "fixed": PRED[model][c], "observed_diff_pt": blk["vs_naive_pick"][c]["diff_pt"],
                             "ci95_pt": blk["vs_naive_pick"][c]["ci95_pt"],
                             **point_reading(PRED[model][c], blk["vs_naive_pick"][c]["ci95_pt"])} for c in NEW}
    return blk


def decide(blocks: dict) -> dict:
    fam = {}
    for (m, c), nm in NAMES.items():
        if m in blocks:
            fam[nm] = {**blocks[m]["vs_E44b5_pick"][c], "kind": "vs_default", "model": m, "cond": c}
    fam = S10.judge_success(fam)
    labels = {f"{m}:{c}": blocks[m]["prediction"][c]["label"] for (m, c) in NAMES if m in blocks}
    return {"family_S11": fam, "points": labels, "overall": overall_reading(list(labels.values()))}


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def count_json(p: Path) -> int:
    return sum(1 for _ in p.glob("*.json")) if p.exists() else 0


def counts() -> dict:
    out = {}
    for m, cfg in MODELS.items():
        d8, d10, d11 = LIB / cfg["s8"], LIB / cfg["s10"], LIB / cfg["s11"]
        out[m] = {"s8_front": count_json(d8 / "front"), **{f"s8_{lv}_T0": count_json(d8 / f"{lv}_T0") for lv in OLD},
                  f"s10_{MID}_T0": count_json(d10 / f"{MID}_T0"), **{f"s11_{lv}_T0": count_json(d11 / f"{lv}_T0") for lv in NEW}}
    return {"by_model": out, "complete": all(v == N_TRIALS for d in out.values() for v in d.values())}


def report(res: dict) -> None:
    def f(v, nd=1):
        return "—" if v is None else f"{v:+.{nd}f}"
    for m, b in res["blocks"].items():
        print(f"== {m}  pairs_pick {b['pairs_pick']}  pairs_all {b['pairs_all']}  excluded {json.dumps(b['excluded'], ensure_ascii=False)}")
        print("  success (pick): " + "  ".join(f"{c} {100 * b['rate_pick'][c]['p']:.1f}" for c in CONDS if b["rate_pick"][c]["p"] is not None))
        for c in NEW:
            for k, o in (("vs_E44b5_pick", BASE), ("vs_near_pick", NEAR[c]), ("vs_ZEROSb5_pick", "ZEROSb5")):
                v = b[k][c]
                ci = v["ci95_pt"]
                print(f"    {c} - {o:8s} diff {f(v['diff_pt'])} [{f(ci[0]) if ci else '—'}, {f(ci[1]) if ci else '—'}]"
                      f"  only_{o} {v['only_ref']}  only_{c} {v['only_new']}  p {v['mcnemar_p']:.4g}")
            p = b["prediction"][c]
            print(f"    {c} - naive    observed {f(p['observed_diff_pt'], 2)} ci {p['ci95_pt']}  pull {p['fixed']['pull']:+.3f}  range {p['fixed']['range']:+.3f}"
                  f"  -> {p['label']}  (sens: line Z-E44 {p['sens_line_ZEROSb5_E44b5']:+.2f}, line Z-E10L {p['sens_line_ZEROSb5_E10Lb10']:+.2f})")
        s = b["seam"]
        print("  seam cmd_trans p90 (rest p90): " + "  ".join(
            f"{c} {s['seam'][c]['cmd_trans']['p90']:.3f} ({s['seam'][c]['cmd_trans']['rest_p90']:.3f})" for c in CONDS if s["seam"][c]["cmd_trans"]["p90"] is not None))
    dec = res.get("decision")
    if dec:
        print("== 判定")
        for k in sorted(dec["family_S11"]):
            v = dec["family_S11"][k]
            print(f"  {k} ({v['model']}, {v['ref']} → {v['new']}): {v['verdict']}  diff {f(v['diff_pt'])}  p {v['mcnemar_p']:.4g}  Holm の閾値 {v['holm_threshold']:.4g}")
        for k, v in dec["points"].items():
            print(f"  点 {k}: {v}")
        print(f"  全体の読み: {dec['overall']}")


def selftest() -> int:
    ok = True
    x, d = X_S8["pi05"], D_KNOWN["pi05"]
    ok &= abs(pull_pred(x, d, 0.0)) < 1e-12 and abs(pull_pred(x, d, x["E10Lb10"]) - d["E10Lb10"]) < 1e-12
    ok &= abs(pull_pred(x, d, x["E44b5"]) - d["E44b5"]) < 1e-12
    mid = 0.5 * (x["E10b5"] + x["E10Lb10"])
    ok &= abs(pull_pred(x, d, mid) - 0.5 * (d["E10b5"] + d["E10Lb10"])) < 1e-12
    ok &= abs(pull_pred({"a": 1.0, "b": 2.0}, {"a": -1.0, "b": -2.0}, 3.0) + 3.0) < 1e-12        # 範囲の外は端で延長
    ok &= abs(line_pred(x, d, "ZEROSb5", "E44b5", x["E44b5"]) - d["E44b5"]) < 1e-12
    pr = {"pull": -2.0, "range": -5.0}
    ok &= point_reading(pr, [-3.0, -1.0])["label"] == "追従度の規則に合う"
    ok &= point_reading(pr, [-6.0, -4.0])["label"] == "範囲の規則に合う"
    ok &= point_reading(pr, [-6.0, -1.0])["label"] == "区別できない"
    ok &= point_reading(pr, [-1.5, 0.0])["label"] == "どちらにも合わない"
    ok &= point_reading(pr, None)["label"] == "判定できない"
    P, R, B, N = "追従度の規則に合う", "範囲の規則に合う", "区別できない", "どちらにも合わない"
    ok &= overall_reading([P, P, P, B]) == "追従度の規則が支持される" and overall_reading([P, P, P, R]) == "決着しない"
    ok &= overall_reading([R, R, R, N]) == "範囲の規則が支持される" and overall_reading([P, P, B, B]) == "決着しない"

    def mk(n_both, n_ref, n_new, n_none, ref, new):
        return ([{ref: True, new: True}] * n_both + [{ref: True, new: False}] * n_ref + [{ref: False, new: True}] * n_new
                + [{ref: False, new: False}] * n_none)
    fam = S10.judge_success({"S11a": {**S10.cmp_pair(mk(50, 5, 40, 5, BASE, "E44b1"), BASE, "E44b1"), "kind": "vs_default"},
                             "S11c": {**S10.cmp_pair(mk(50, 12, 10, 28, BASE, "H44b5"), BASE, "H44b5"), "kind": "vs_default"},
                             "S11b": {**S10.cmp_pair(mk(50, 40, 5, 5, BASE, "E44b1"), BASE, "E44b1"), "kind": "vs_default"}})
    ok &= [fam[k]["verdict"] for k in ("S11a", "S11c", "S11b")] == ["支持", "支持されない", "逆向き"]
    ok &= CONDS[0] == "naive" and set(CONDS) == {"naive", *OLD, MID, *NEW}
    for m in MODELS:
        p = all_preds(m)
        ok &= all(abs(p[c][k] - PRED[m][c][k]) < 5e-4 for c in NEW for k in ("pull", "range"))
    print("PRED check:", check_pred())
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dev", action="store_true", help="道筋の確かめ用：判定を出さず、出力は s11_analysis_dev.json")
    ap.add_argument("--dirs", default="", help="--dev のとき：<方策>=<基準ロールアウトと ZEROSb5・E10Lb10・E44b5・E10b5 のフォルダ>:<E44b1・H44b5 のフォルダ>（, 区切り）")
    ap.add_argument("--suites", default=",".join(S8.SUITES))
    ap.add_argument("--tasks", default=S8.TASKS)
    ap.add_argument("--init", default=S8.INITS)
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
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
            o, n = v.split(":")
            dirs[m] = (LIB / o, LIB / o, LIB / n)
    else:
        if not cn["complete"]:
            raise SystemExit(f"STOP: 記録がそろっていない: {json.dumps(cn, ensure_ascii=False)}")
        if OUT.exists():
            raise SystemExit(f"STOP: {OUT} が既にある（上書きしない）")
        if check_pred() != "ok":
            raise SystemExit("STOP: 予測の数値を照合できない")
        dirs = {m: (LIB / cfg["s8"], LIB / cfg["s10"], LIB / cfg["s11"]) for m, cfg in MODELS.items()}
    res = {"script": "scripts/conf/s11_analysis.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "dev": bool(a.dev), "counts": cn, "pred_fixed": PRED, "x_s8": X_S8, "d_known": D_KNOWN, "blocks": {}}
    for m, (d8, d10, d11) in dirs.items():
        t0 = time.time()
        res["blocks"][m] = model_block(m, d8, d10, d11, plan)
        print(f"{m}: done ({time.time() - t0:.0f} s)", flush=True)
    if not a.dev:
        res["decision"] = decide(res["blocks"])
    out = LIB / "s11_analysis_dev.json" if a.dev else OUT
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
