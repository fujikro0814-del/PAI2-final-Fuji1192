"""選定法が選んだ設定（π0.5 では範囲 10・β=10 の E10b10）のフルロールアウトを、ほかの設定と同じ試行の組で比べる。

対象：選定法（m1_analysis.json の blocks.<方策>.E.select_by_exec_max）が範囲 10（E10b5）以外の、フルロールアウトのない設定を選んだ方策。
読む記録：outputs/libero/sel_<pi05_7000 | sv_4000>/<設定>_T0（libero/run_sel.ps1 で、ほかの設定と同じシード・同じ基準ロールアウトから 2,000 試行）と、
s12_analysis.rows_of の 9 設定（ガイダンスなしを含む）の記録。10 設定がそろった試行だけを使い、主な対象は運搬課題。
出すもの（方策ごと、outputs/libero/sel_analysis.json）：成功率（Wilson の区間）、選んだ設定と E10b5・ガイダンスなし・ZEROSb5・総当たりの選択との差
（McNemar の正確検定、Newcombe の 95 % 区間）、E10b5 との差の課題を単位にした感度（s8_analysis.cluster）、フルロールアウトの境界の比
（チャンク境界での並進の指令の変化の 90 パーセンタイル ÷ 境界以外のステップの 90 パーセンタイル）と、記録による境界の比（m1_analysis.json の open_ratio）で
1.10 以下かの判定が一致するか。

  python scripts\\conf\\sel_analysis.py --counts    選ばれた設定と記録の数だけ見る
  python scripts\\conf\\sel_analysis.py
  python scripts\\conf\\sel_analysis.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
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
import s10_analysis as S10  # noqa: E402
import s12_analysis as S12  # noqa: E402

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "sel_analysis.json"
M1 = LIB / "m1_analysis.json"
S12J = LIB / "s12_analysis.json"
SEL_DIR = {"pi05": "sel_pi05_7000", "sv": "sel_sv_4000"}
DEFAULT = "E10b5"
EXTRA_OK = ("E06b5", "E08b5", "E12b5", "E14b5", "E10Lb5", "E10b10", "E30b5")   # 15 候補のうちフルロールアウトのない設定
RATIO_CUT = 1.10
N_TRIALS = 2000
DEPS = ("sel_analysis.py", "s12_analysis.py", "s8_analysis.py", "s10_analysis.py", "s8_benefit_side.py")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def selected(m1: dict, model: str):
    """選定法が選んだ設定を返す。追加のフルロールアウトの対象なら (名前, 理由)、そうでなければ (None, 理由)。"""
    blk = (m1.get("blocks") or {}).get(model)
    if not blk:
        return None, "M1 の記録なし"
    lv = blk["E"].get("select_by_exec_max")
    if lv is None:
        return None, "選定法が設定を選ばなかった"
    if lv == DEFAULT:
        return None, "範囲 10 を選んだ（追加のフルロールアウトは不要）"
    if lv not in EXTRA_OK:
        return None, f"{lv} は既にフルロールアウトがある（S12 までの記録で足りる）"
    return lv, "対象"


def brute_best(s12: dict, model: str):
    """総当たりの選択を返す：フルロールアウトのある 8 設定のうち、フルロールアウトの境界の比が 1.10 以下で運搬課題の成功率が最大の設定。"""
    b = s12["blocks"][model]
    seam = b["trial"]["seam"]
    ok = [c for c in S12.CONDS if c != "naive" and seam[c]["cmd_trans"]["p90"]
          and seam[c]["cmd_trans"]["p90"] / seam[c]["cmd_trans"]["rest_p90"] <= RATIO_CUT]
    return max(ok, key=lambda c: b["rate_pick"][c]["p"]) if ok else None


def count_dir(d: Path) -> int:
    return sum(1 for _ in d.glob("*.json")) if d.exists() else 0


def counts(m1: dict) -> dict:
    out = {}
    for m in SEL_DIR:
        lv, why = selected(m1, m) if m1 else (None, "m1_analysis.json がまだない")
        out[m] = {"selected": lv, "why": why, "trials": count_dir(LIB / SEL_DIR[m] / f"{lv}_T0") if lv else None}
    return out


def model_block(model: str, lv: str, m1: dict, s12: dict, plan) -> dict:
    cfg = S12.MODELS[model]
    dirs = (LIB / cfg["s8"], LIB / cfg["s10"], LIB / cfg["s11"], LIB / cfg["s12"])
    rows9, excl = S12.rows_of(*dirs, plan)
    base, _, fronts = S4.type_rows(dirs[0], plan, outcome=True)
    dsel = LIB / SEL_DIR[model]
    new, drop = S8.through_rows(dsel, plan, base, fronts, (lv,))
    by = {r["stem"]: r for r in new}
    rows, lost = [], 0
    for r in rows9:
        b = by.get(r["stem"])
        if b is None:
            lost += 1
            continue
        if b["naive"] is not r["naive"]:
            raise SystemExit(f"STOP: {r['stem']} の基準ロールアウトの成否が読み込みで違う")
        rows.append({**r, lv: b[lv]})
    pick = [r for r in rows if r["pick"]]
    best = brute_best(s12, model)
    conds = S12.CONDS + (lv,)
    blk = {"selected": lv, "brute_best": best, "excluded": {**excl, "SEL": drop, "valid_in_9_but_not_SEL": lost},
           "pairs_all": len(rows), "pairs_pick": len(pick), "rate_pick": S4.rates(pick, conds),
           "vs_pick": {o: S10.cmp_pair(pick, o, lv) for o in dict.fromkeys((DEFAULT, "naive", "ZEROSb5", best)) if o},
           "cluster_vs_default": S8.cluster(pick, "diff", (DEFAULT, lv))}
    store = {c: [] for c in ("naive", lv)}
    for r in rows:
        for c, d in (("naive", S12.dir_of(*dirs, "naive")), (lv, dsel / f"{lv}_T0")):
            arrs, meta = BS.load(d, r["stem"])
            if bool(r[c]) is not bool(meta["success"]):
                raise SystemExit(f"STOP: {r['stem']} {c} success mismatch")
            store[c].append(BS.jumps(arrs))
    thr = BS.pct(np.concatenate([x[1] for x in store["naive"]]), 99)
    seam = BS.seam_block(store, ("naive", lv), thr, len(rows))
    ct = seam[lv]["cmd_trans"]
    full = ct["p90"] / ct["rest_p90"] if ct["p90"] and ct["rest_p90"] else None
    opn = m1["blocks"][model]["open_ratio"].get(lv, {}).get("ratio")
    blk["seam"] = seam
    blk["boundary_ratio"] = {"full": full, "method": opn,
                             "agree": None if full is None or opn is None else bool((full <= RATIO_CUT) == (opn <= RATIO_CUT))}
    return blk


def report(res: dict) -> None:
    f = lambda v: "—" if v is None else f"{v:+.1f}"  # noqa: E731
    for m, b in res["blocks"].items():
        lv = b["selected"]
        print(f"== {m}  選んだ設定 {lv}  総当たりの最良 {b['brute_best']}  pairs_pick {b['pairs_pick']}  excluded {json.dumps(b['excluded'], ensure_ascii=False)}")
        print("  success (pick): " + "  ".join(f"{c} {100 * v['p']:.1f}" for c, v in b["rate_pick"].items() if v["p"] is not None))
        for o, v in b["vs_pick"].items():
            ci = v["ci95_pt"]
            print(f"  {lv} - {o:8s} diff {f(v['diff_pt'])} [{f(ci[0]) if ci else '—'}, {f(ci[1]) if ci else '—'}]  only_{o} {v['only_ref']}  only_{lv} {v['only_new']}  p {v['mcnemar_p']:.4g}")
        br = b["boundary_ratio"]
        print(f"  境界の比：フルロールアウト {br['full'] and round(br['full'], 3)}  選定法 {br['method'] and round(br['method'], 3)}  1.10 の側の一致 {br['agree']}")
    for m, v in res["skipped"].items():
        print(f"== {m}  集計しない：{v}")


def selftest() -> int:
    ok = True
    m1 = {"blocks": {"pi05": {"E": {"select_by_exec_max": "E10b5"}}, "sv": {"E": {"select_by_exec_max": "E12b5"}}}}
    ok &= selected(m1, "pi05")[0] is None and selected(m1, "sv")[0] == "E12b5"
    ok &= selected({"blocks": {"sv": {"E": {"select_by_exec_max": "E20b5"}}}}, "sv")[0] is None
    ok &= selected({"blocks": {}}, "sv")[0] is None
    seam = {c: {"cmd_trans": {"p90": 1.0, "rest_p90": 1.0}} for c in S12.CONDS}
    seam["E44b5"]["cmd_trans"]["p90"] = 2.0
    rate = {c: {"p": 0.5} for c in S12.CONDS}
    rate["E44b5"]["p"], rate["E10b5"]["p"] = 0.9, 0.6
    ok &= brute_best({"blocks": {"pi05": {"trial": {"seam": seam}, "rate_pick": rate}}}, "pi05") == "E10b5"
    ok &= set(EXTRA_OK).isdisjoint(S12.CONDS)
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    m1 = json.loads(M1.read_text(encoding="utf-8")) if M1.exists() else None
    cn = counts(m1)
    if a.counts:
        print(json.dumps(cn, ensure_ascii=False, indent=1))
        return 0
    if m1 is None or not S12J.exists():
        raise SystemExit("STOP: m1_analysis.json と s12_analysis.json が要る")
    if OUT.exists():
        raise SystemExit(f"STOP: {OUT} が既にある（本実行は 1 回）")
    todo = {m: v["selected"] for m, v in cn.items() if v["selected"]}
    if not todo:
        raise SystemExit("集計する方策がない（どちらも追加のフルロールアウトの対象でない）")
    short = {m: v["trials"] for m, v in cn.items() if v["selected"] and v["trials"] != N_TRIALS}
    if short:
        raise SystemExit(f"STOP: 記録がそろっていない: {short}")
    s12 = json.loads(S12J.read_text(encoding="utf-8"))
    plan = F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    res = {"script": "scripts/conf/sel_analysis.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "counts": cn, "blocks": {}, "skipped": {m: v["why"] for m, v in cn.items() if not v["selected"]}}
    for m, lv in todo.items():
        t0 = time.time()
        res["blocks"][m] = model_block(m, lv, m1, s12, plan)
        print(f"{m}: done ({time.time() - t0:.0f} s)", flush=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
