"""E10b5（範囲 10・指数減衰・β=5）のフルロールアウトを、ガイダンスなし・ZEROSb5・E10Lb10・E44b5 と同じ試行の組で比べる。

読む記録：outputs/libero/<s4_pi05_7000 | s8_sv_4000>（基準ロールアウト front と ZEROSb5・E10Lb10・E44b5 のフルロールアウト）と
<s10_pi05_7000 | s10_sv_4000>/E10b5_T0。全設定の記録がそろい、ガイダンスが働き始めるまで基準ロールアウトと一致した試行を使う。
成功率（運搬課題。全課題の値も）、E10b5 と E10Lb10・ガイダンスなしとの差（Newcombe の 95 % 区間、McNemar の正確検定。
2 方策の 4 つの検定を Holm 法で調整）、チャンク境界での並進の指令の変化（試行ごとの平均の E10b5 − ZEROSb5 の差と、
課題を単位にしたブートストラップの 95 % 区間）、把持の出来事、ガイダンスなしとの差と PRED の比べを求め、
判定と方策ごとの読み方とともに outputs/libero/s10_analysis.json に書く。cmp_pair・judge_success・boot_diff は s11_analysis.py なども使う。

  python scripts\\conf\\s10_analysis.py --counts    記録の数だけ数える
  python scripts\\conf\\s10_analysis.py             解析して json を書く
  python scripts\\conf\\s10_analysis.py --selftest  判定の手続きを作った行で確かめる
  python scripts\\conf\\s10_analysis.py --dev --dirs pi05=<フォルダ>   開発用（1 つのフォルダから読み、判定せず s10_analysis_dev.json に書く）"""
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
import main_analysis as MA  # noqa: E402  McNemar の正確検定・Holm 法
import s4_analysis as S4  # noqa: E402  対応のある比較（compare）・成功率（rates）
import s8_analysis as S8  # noqa: E402  フルロールアウトの試行の採否（through_rows）・課題を単位にした感度（cluster）
import s8_benefit_side as BS  # noqa: E402  チャンク境界での指令の変化（jumps）・出来事（events）

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "s10_analysis.json"
NEW = "E10b5"
OLD = tuple(S8.THROUGH)                                   # ZEROSb5・E10Lb10・E44b5（MODELS の s8 のフォルダにあるフルロールアウト）
REF, DEF = "ZEROSb5", "E10Lb10"
CONDS = ("naive", REF, NEW, DEF, "E44b5")                 # 追従度の小さい順
MODELS = {"pi05": {"s8": "s4_pi05_7000", "s10": "s10_pi05_7000"}, "sv": {"s8": "s8_sv_4000", "s10": "s10_sv_4000"}}
NAMES = {"pi05": ("S10a", "S10c", "S10e"), "sv": ("S10b", "S10d", "S10f")}
N_TRIALS = 2000
ALPHA = 0.05
N_BOOT, SEED = 10000, 20261123
# 当初の指標（目標近傍の空把持の分岐点で測った、1〜2 s 先の並進の追従度の中央値。outputs/libero/s8_types.json の pull_fixed）。
X_S8 = {"pi05": {"ZEROSb5": 0.025749291942788965, "E10b5": 0.04417845032177101, "E10Lb10": 0.08632371212383365},
        "sv": {"ZEROSb5": 0.037325013861854626, "E10b5": 0.06560172363728033, "E10Lb10": 0.11570608197560225}}
# E10b5 − ガイダンスなしの成功率の差（ポイント）と比べる値。pull ＝ ZEROSb5 と E10Lb10 の差を当初の指標で線形に内挿した値、range ＝ 範囲が同じ E10Lb10 の差。
PRED = {"pi05": {"pull": -0.011, "range": -1.867}, "sv": {"pull": -1.968, "range": -5.171}}
DEPS = ("s10_analysis.py", "s8_benefit_side.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py", "main_analysis.py")


# ------------------------------------------------------------------ 試行の組

def rows_of(d8: Path, d10: Path, plan):
    """全設定の記録がそろった試行の行と、除いた数を理由ごとに返す（採否は s8_analysis.through_rows）。
    d8 ＝ 基準ロールアウトと ZEROSb5・E10Lb10・E44b5 の記録のフォルダ、d10 ＝ E10b5 のフルロールアウトのフォルダ。"""
    rows, miss, fronts = S4.type_rows(d8, plan, outcome=True)
    old, drop_old = S8.through_rows(d8, plan, rows, fronts, OLD)
    new, drop_new = S8.through_rows(d10, plan, rows, fronts, (NEW,))
    by_new = {r["stem"]: r for r in new}
    out, lost = [], 0
    for r in old:
        n = by_new.get(r["stem"])
        if n is None:
            lost += 1
            continue
        if n["naive"] is not r["naive"]:
            raise SystemExit(f"STOP: {r['stem']} の基準ロールアウトの成否が 2 つの読み込みで違う")
        out.append({**r, NEW: n[NEW], "type": {**r["type"], NEW: n["type"][NEW]}})
    return out, {"s8_levels": drop_old, "E10b5": drop_new, "valid_in_s8_but_not_E10b5": lost, "front_missing": dict(miss)}


def cmp_pair(rows, ref: str, new: str) -> dict:
    """同じ試行の組で ref と new の成功率を比べる（差は new − ref、Newcombe の 95 % 区間、McNemar の正確検定）。
    only_ref・only_new ＝ 片方だけ成功した組の数。"""
    c = S4.compare(rows, ref, new)
    return {**c, "ref": ref, "new": new, "only_ref": c[f"only_{ref}"], "only_new": c[f"only_{new}"]}


# ------------------------------------------------------------------ 判定

def judge_success(fam: dict) -> dict:
    """比べの組の p 値を Holm 法で調整し、比べごとに判定を書き足す。fam[名前] ＝ cmp_pair の結果に kind を足したもの。
    kind が vs_default なら new が高いかを（支持／逆向き／支持されない）、vs_naive（ref がガイダンスなし）なら低下を（低下あり／上昇あり／低下は検出されない）判定する。"""
    ps = {k: float(v["mcnemar_p"]) for k, v in fam.items()}
    rej = MA.holm(ps, ALPHA)
    for k, v in fam.items():
        v["holm_threshold"] = MA.holm_threshold(ps, ALPHA, k)
        v["rejected"] = bool(rej[k])
        more_new = v["only_new"] > v["only_ref"]
        if v["kind"] == "vs_default":
            v["verdict"] = "支持されない" if not rej[k] else ("支持" if more_new else "逆向き")
        else:
            v["verdict"] = "低下は検出されない" if not rej[k] else ("上昇あり" if more_new else "低下あり")
    return fam


def boot_diff(vals: dict, tasks: list, a: str, b: str) -> dict:
    """試行ごとの値（nan 可）の平均の差 a − b と、課題を単位にしたブートストラップ（N_BOOT 回）の 95 % 区間を返す。"""
    by = {}
    for i, t in enumerate(tasks):
        by.setdefault(t, []).append(i)
    ts = sorted(by)
    est = float(np.nanmean(vals[a]) - np.nanmean(vals[b]))
    if len(ts) < 2:
        return {"a": a, "b": b, "diff": est, "ci95": None, "tasks": len(ts)}
    rng = np.random.default_rng(SEED)
    dd = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = np.concatenate([by[ts[j]] for j in rng.integers(0, len(ts), len(ts))])
        dd[i] = np.nanmean(vals[a][idx]) - np.nanmean(vals[b][idx])
    dd = dd[np.isfinite(dd)]
    ci = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))] if len(dd) else None
    return {"a": a, "b": b, "diff": est, "ci95": ci, "tasks": len(ts), "mean_a": float(np.nanmean(vals[a])), "mean_b": float(np.nanmean(vals[b]))}


def judge_seam(bd: dict) -> str:
    ci = bd.get("ci95")
    if ci is None:
        return "判定できない"
    return "成立" if ci[1] < 0 else "逆向き" if ci[0] > 0 else "判定できない"


def reading(v_default: str, v_naive: str, v_seam: str) -> str:
    if v_naive == "低下あり":
        return "両立しない"
    if v_default == "支持" and v_seam == "成立":
        return "固定で両立"
    return "判定できない"


def pred_check(model: str, cmp_nv: dict) -> dict:
    obs, ci = cmp_nv["diff_pt"], cmp_nv["ci95_pt"]
    out = {"observed_diff_pt": obs, "ci95_pt": ci}
    for k, p in PRED[model].items():
        out[k] = {"predicted": p, "abs_error": None if obs is None else abs(obs - p), "in_ci": None if ci is None else bool(ci[0] <= p <= ci[1])}
    if obs is not None:
        out["closer"] = "pull" if out["pull"]["abs_error"] < out["range"]["abs_error"] else "range"
    return out


# ------------------------------------------------------------------ チャンク境界の不連続と把持の出来事

def dir_of(d8: Path, d10: Path, c: str) -> Path:
    return d8 / "front" if c == "naive" else (d10 if c == NEW else d8) / f"{c}_T0"


def seam_part(d8: Path, d10: Path, rows) -> dict:
    store = {c: [] for c in CONDS}
    per_trial = {c: [] for c in CONDS}
    ev = {c: {e: {} for e in BS.EVENTS} for c in CONDS}
    steps = {c: {} for c in CONDS}
    tasks, clean = [], []
    for r in rows:
        st = r["stem"]
        tasks.append(r["task"])
        clean.append(all(r["type"][c] in (F.NOFAIL, F.NONPICK) for c in CONDS))
        for c in CONDS:
            arrs, meta = BS.load(dir_of(d8, d10, c), st)
            j = BS.jumps(arrs)
            store[c].append(j)
            per_trial[c].append(float(j[0].mean()) if j[0].size else np.nan)
            ok = bool(r[c])
            if ok is not bool(meta["success"]):
                raise SystemExit(f"STOP: {st} {c} success mismatch")
            steps[c][st] = int(meta["n_steps"])
            if r["pick"]:
                e = BS.events(meta, arrs)
                e["success"] = ok
                for k in BS.EVENTS:
                    ev[c][k][st] = bool(e[k])
    thr = BS.pct(np.concatenate([x[1] for x in store["naive"]]), 99) if store["naive"] else None
    vals = {c: np.array(per_trial[c], float) for c in CONDS}
    cl = np.array(clean, bool)
    out = {"trials": len(rows), "big_threshold_cmd_trans": thr,
           "seam": BS.seam_block(store, CONDS, thr if thr is not None else np.inf, len(rows)),
           "trial_mean_cmd_trans": {c: float(np.nanmean(vals[c])) if len(rows) else None for c in CONDS},
           "judged_E10b5_minus_ZEROSb5": boot_diff(vals, tasks, NEW, REF),
           "E10b5_minus_E10Lb10": boot_diff(vals, tasks, NEW, DEF),
           "E10b5_minus_naive": boot_diff(vals, tasks, NEW, "naive"),
           "seam_clean": {"trials": int(cl.sum()),
                          **BS.seam_block({c: [x for x, k in zip(store[c], cl) if k] for c in CONDS}, CONDS,
                                          thr if thr is not None else np.inf, int(cl.sum()))},
           "events": {}}
    for c in CONDS:
        out["events"][c] = {"rate": {k: {"k": int(sum(ev[c][k].values())), "n": len(ev[c][k]),
                                         "p": float(np.mean(list(ev[c][k].values()))) if ev[c][k] else None,
                                         "wilson95": BS.wilson(int(sum(ev[c][k].values())), len(ev[c][k]))} for k in BS.EVENTS}}
    out["events"][NEW]["vs"] = {o: {k: BS.paired(ev[o][k], ev[NEW][k]) for k in BS.EVENTS} for o in ("naive", REF, DEF)}
    both = [r["stem"] for r in rows if all(r[c] for c in CONDS)]
    out["steps_to_success"] = {"n_all_success": len(both), **{c: float(np.median([steps[c][s] for s in both])) if both else None for c in CONDS}}
    return out


def model_block(model: str, d8: Path, d10: Path, plan) -> dict:
    rows, excl = rows_of(d8, d10, plan)
    pick = [r for r in rows if r["pick"]]
    blk = {"dirs": {"s8": d8.name, "s10": d10.name}, "excluded": excl, "pairs_all": len(rows), "pairs_pick": len(pick),
           "rate_pick": S4.rates(pick, CONDS), "rate_all": S4.rates(rows, CONDS),
           "vs_naive_pick": {c: cmp_pair(pick, "naive", c) for c in CONDS if c != "naive"},
           "E10b5_vs_pick": {c: cmp_pair(pick, c, NEW) for c in (REF, DEF, "E44b5")},
           "E10b5_vs_all": {c: cmp_pair(rows, c, NEW) for c in ("naive", REF, DEF, "E44b5")},
           "cluster_E10b5_minus_naive": S8.cluster(pick, "diff", ("naive", NEW)),
           "cluster_E10b5_minus_E10Lb10": S8.cluster(pick, "diff", (DEF, NEW)),
           "first_failure_types_pick": {c: dict(Counter(r["type"][c] for r in pick)) for c in CONDS},
           "by_suite_pick": {su: {"n": len(v), **{c: sum(bool(r[c]) for r in v) for c in CONDS}}
                             for su in S8.SUITES for v in [[r for r in pick if r["suite"] == su]] if v}}
    blk["seam"] = seam_part(d8, d10, rows)
    blk["prediction"] = pred_check(model, blk["vs_naive_pick"][NEW]) if model in PRED else None
    return blk


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def count_json(p: Path) -> int:
    return sum(1 for _ in p.glob("*.json")) if p.exists() else 0


def counts() -> dict:
    out = {}
    for m, cfg in MODELS.items():
        d8, d10 = LIB / cfg["s8"], LIB / cfg["s10"]
        out[m] = {"s8_front": count_json(d8 / "front"), **{f"s8_{lv}_T0": count_json(d8 / f"{lv}_T0") for lv in OLD},
                  f"s10_{NEW}_T0": count_json(d10 / f"{NEW}_T0")}
    return {"by_model": out, "complete": all(v == N_TRIALS for d in out.values() for v in d.values())}


def decide(blocks: dict) -> dict:
    fam = {}
    for m, b in blocks.items():
        a, c, _ = NAMES[m]
        fam[a] = {**b["E10b5_vs_pick"][DEF], "kind": "vs_default", "model": m}
        fam[c] = {**b["vs_naive_pick"][NEW], "kind": "vs_naive", "model": m}
    fam = judge_success(fam)
    out = {"family_S10": fam, "seam": {}, "reading": {}}
    for m, b in blocks.items():
        a, c, e = NAMES[m]
        bd = b["seam"]["judged_E10b5_minus_ZEROSb5"]
        out["seam"][e] = {**bd, "model": m, "verdict": judge_seam(bd)}
        out["reading"][m] = reading(fam[a]["verdict"], fam[c]["verdict"], out["seam"][e]["verdict"])
    return out


def report(res: dict) -> None:
    def f(v, nd=1):
        return "—" if v is None else f"{v:+.{nd}f}"
    dec = res.get("decision")
    for m, b in res["blocks"].items():
        print(f"== {m}  pairs_pick {b['pairs_pick']}  pairs_all {b['pairs_all']}  excluded {json.dumps(b['excluded'], ensure_ascii=False)}")
        print("  success (pick): " + "  ".join(f"{c} {100 * b['rate_pick'][c]['p']:.1f}" for c in CONDS if b["rate_pick"][c]["p"] is not None))
        for c in CONDS[1:]:
            v = b["vs_naive_pick"][c]
            print(f"    {c:8s} - naive    diff {f(v['diff_pt'])} [{f(v['ci95_pt'][0]) if v['ci95_pt'] else '—'}, {f(v['ci95_pt'][1]) if v['ci95_pt'] else '—'}]"
                  f"  only_naive {v['only_ref']}  only_{c} {v['only_new']}  p {v['mcnemar_p']:.4g}")
        for c in (REF, DEF, "E44b5"):
            v = b["E10b5_vs_pick"][c]
            print(f"    E10b5 - {c:8s}    diff {f(v['diff_pt'])} [{f(v['ci95_pt'][0]) if v['ci95_pt'] else '—'}, {f(v['ci95_pt'][1]) if v['ci95_pt'] else '—'}]"
                  f"  only_{c} {v['only_ref']}  only_E10b5 {v['only_new']}  p {v['mcnemar_p']:.4g}")
        s = b["seam"]
        print("  seam cmd_trans p90 (rest p90): " + "  ".join(
            f"{c} {s['seam'][c]['cmd_trans']['p90']:.3f} ({s['seam'][c]['cmd_trans']['rest_p90']:.3f})" for c in CONDS if s["seam"][c]["cmd_trans"]["p90"] is not None))
        for k in ("judged_E10b5_minus_ZEROSb5", "E10b5_minus_E10Lb10", "E10b5_minus_naive"):
            v = s[k]
            ci = v["ci95"]
            print(f"    trial-mean seam jump {k}: {v['diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else f"    trial-mean seam jump {k}: {v['diff']:+.4f}")
        p = b.get("prediction")
        if p:
            print(f"  prediction: observed {f(p['observed_diff_pt'], 2)}  pull {p['pull']['predicted']:+.3f} (err {p['pull']['abs_error']:.2f}, in CI {p['pull']['in_ci']})"
                  f"  range {p['range']['predicted']:+.3f} (err {p['range']['abs_error']:.2f}, in CI {p['range']['in_ci']})  closer: {p.get('closer')}")
    if dec:
        print("== 判定")
        for k in sorted(dec["family_S10"]):
            v = dec["family_S10"][k]
            print(f"  {k} ({v['model']}, {v['ref']} → {v['new']}): {v['verdict']}  diff {f(v['diff_pt'])}  p {v['mcnemar_p']:.4g}  Holm の閾値 {v['holm_threshold']:.4g}")
        for k in sorted(dec["seam"]):
            v = dec["seam"][k]
            print(f"  {k} ({v['model']}): {v['verdict']}  diff {v['diff']:+.4f}  ci {v['ci95']}")
        for m, r in dec["reading"].items():
            print(f"  読み方 {m}: {r}")


def check_pred() -> str:
    """X_S8 と PRED を、s8_types.json の当初の指標と s8_analysis.json の成功率の差から計算し直して確かめる（ファイルがあるときだけ）。"""
    fa, ft = LIB / "s8_analysis.json", LIB / "s8_types.json"
    if not (fa.exists() and ft.exists()):
        return "skipped (no s8 files)"
    ja, jt = json.loads(fa.read_text(encoding="utf-8")), json.loads(ft.read_text(encoding="utf-8"))
    for m in MODELS:
        for lv, v in X_S8[m].items():
            if abs(jt["pull_fixed"][m][lv] - v) > 1e-12:
                raise SystemExit(f"STOP: X_S8[{m}][{lv}] が s8_types.json と違う")
        mn = ja["models"][m]["through"]["minus_naive_pick"]
        z, l = mn[REF]["diff_pt"], mn[DEF]["diff_pt"]
        x = X_S8[m]
        pull = z + (l - z) * (x[NEW] - x[REF]) / (x[DEF] - x[REF])
        if abs(pull - PRED[m]["pull"]) > 5e-4 or abs(l - PRED[m]["range"]) > 5e-4:
            raise SystemExit(f"STOP: PRED[{m}] が計算し直した値（pull {pull:.4f}・range {l:.4f}）と違う")
    return "ok"


def selftest() -> int:
    ok = True

    def mk(n_both, n_ref, n_new, n_none, ref, new):
        return ([{ref: True, new: True}] * n_both + [{ref: True, new: False}] * n_ref + [{ref: False, new: True}] * n_new
                + [{ref: False, new: False}] * n_none)
    fam = judge_success({
        "a": {**cmp_pair(mk(50, 5, 40, 5, "E10Lb10", "E10b5"), "E10Lb10", "E10b5"), "kind": "vs_default"},   # E10b5 が高い → 支持
        "b": {**cmp_pair(mk(50, 12, 10, 28, "E10Lb10", "E10b5"), "E10Lb10", "E10b5"), "kind": "vs_default"},  # 差なし → 支持されない
        "c": {**cmp_pair(mk(50, 40, 5, 5, "naive", "E10b5"), "naive", "E10b5"), "kind": "vs_naive"},          # E10b5 が低い → 低下あり
        "d": {**cmp_pair(mk(50, 9, 10, 31, "naive", "E10b5"), "naive", "E10b5"), "kind": "vs_naive"}})       # 差なし → 低下は検出されない
    ok &= [fam[k]["verdict"] for k in "abcd"] == ["支持", "支持されない", "低下あり", "低下は検出されない"]
    ok &= abs(fam["a"]["diff_pt"] - 35.0) < 1e-9 and fam["a"]["only_ref"] == 5 and fam["a"]["only_new"] == 40
    ok &= abs(fam["a"]["holm_threshold"] - ALPHA / 4) < 1e-12 or abs(fam["c"]["holm_threshold"] - ALPHA / 4) < 1e-12
    rev = judge_success({"a": {**cmp_pair(mk(50, 40, 5, 5, "E10Lb10", "E10b5"), "E10Lb10", "E10b5"), "kind": "vs_default"},
                         "c": {**cmp_pair(mk(50, 5, 40, 5, "naive", "E10b5"), "naive", "E10b5"), "kind": "vs_naive"}})
    ok &= rev["a"]["verdict"] == "逆向き" and rev["c"]["verdict"] == "上昇あり"
    tasks = [f"t{i % 10}" for i in range(200)]
    rng = np.random.default_rng(0)
    base = rng.random(200)
    vals = {"E10b5": base - 0.05, "ZEROSb5": base, "E10Lb10": base - 0.05 + rng.normal(0, 0.2, 200)}
    lo = boot_diff(vals, tasks, "E10b5", "ZEROSb5")
    ok &= abs(lo["diff"] + 0.05) < 1e-9 and judge_seam(lo) == "成立" and judge_seam(boot_diff(vals, tasks, "ZEROSb5", "E10b5")) == "逆向き"
    ok &= judge_seam(boot_diff(vals, tasks, "E10b5", "E10Lb10")) == "判定できない"
    nanv = {"a": np.array([1.0, np.nan, 3.0, 2.0]), "b": np.array([0.0, 1.0, np.nan, 1.0])}
    ok &= abs(boot_diff(nanv, ["x", "x", "y", "y"], "a", "b")["diff"] - (2.0 - 2.0 / 3.0)) < 1e-9
    ok &= reading("支持", "低下は検出されない", "成立") == "固定で両立" and reading("支持", "低下あり", "成立") == "両立しない"
    ok &= reading("支持されない", "低下は検出されない", "成立") == "判定できない" and reading("支持", "上昇あり", "成立") == "固定で両立"
    ok &= reading("支持", "低下は検出されない", "判定できない") == "判定できない"
    p = pred_check("sv", {"diff_pt": -2.5, "ci95_pt": [-4.0, -1.0]})
    ok &= p["closer"] == "pull" and p["pull"]["in_ci"] and not p["range"]["in_ci"] and abs(p["range"]["abs_error"] - 2.671) < 1e-9
    ok &= CONDS == ("naive", "ZEROSb5", "E10b5", "E10Lb10", "E44b5") and OLD == ("ZEROSb5", "E10Lb10", "E44b5")
    print("PRED check:", check_pred())
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", action="store_true", help="結果を読まない数え（json の数だけ）")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dev", action="store_true", help="道筋の確かめ用：判定を出さず、出力は s10_analysis_dev.json")
    ap.add_argument("--dirs", default="", help="--dev のとき：<方策>=<フォルダ>（, 区切り）。基準ロールアウトと ZEROSb5・E10Lb10・E44b5・E10b5 を同じフォルダから読む")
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
        pairs = {kv.split("=")[0]: (LIB / kv.split("=")[1], LIB / kv.split("=")[1]) for kv in a.dirs.split(",") if kv}
    else:
        if not cn["complete"]:
            raise SystemExit(f"STOP: 記録がそろっていない: {json.dumps(cn, ensure_ascii=False)}")
        if OUT.exists():
            raise SystemExit(f"STOP: {OUT} が既にある（上書きしない）。やり直すなら消してから実行する")
        if check_pred() != "ok":
            raise SystemExit("STOP: 予測の数値を照合できない（s8_analysis.json・s8_types.json がない）")
        pairs = {m: (LIB / cfg["s8"], LIB / cfg["s10"]) for m, cfg in MODELS.items()}
    res = {"script": "scripts/conf/s10_analysis.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "dev": bool(a.dev), "counts": cn, "pred_fixed": PRED, "x_s8": X_S8, "blocks": {}}
    for m, (d8, d10) in pairs.items():
        t0 = time.time()
        res["blocks"][m] = model_block(m, d8, d10, plan)
        print(f"{m}: done ({time.time() - t0:.0f} s)", flush=True)
    if not a.dev:
        res["decision"] = decide(res["blocks"])
    out = LIB / "s10_analysis_dev.json" if a.dev else OUT
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
