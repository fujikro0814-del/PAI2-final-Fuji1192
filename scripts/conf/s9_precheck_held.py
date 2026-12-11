"""把持後停止と空把持（目標近傍・目標から離れた）が、分岐点の前後の連続量でどれだけ分かれるかを数える。

読む記録：s8_analysis.b1_rows の分岐点（9 設定の分岐ロールアウトがそろった試行）と、その基準ロールアウト（<dir>/front）・
E44b5 の分岐ロールアウト（<dir>/E44b5_B1）。c ＝ 最初の失敗した把持の閉じ始めのステップ、cut ＝ 分岐点のステップ。
量（ステップ t の直前、20 Hz）：g(t) ＝ グリッパの開度 [m]、s5(t) ＝ t − 4〜t の手先の速さの平均（0.25 s）[m/s]、
d(t) ＝ 手先と目標の物体の距離 [m]。phi_pre・M_pre・T_pre ＝ 基準ロールアウトで cut までの最後の 3 つのチャンク境界の持続の量
（s8_persistence.py の式）、M_post・phi_post ＝ E44b5 の分岐の後の最初の 3 つの境界の同じ量。
at_time・pre_persist・q3（中央値と四分位）は s9_analysis.py も使う。
集計（outputs/libero/s9_precheck_held.json）：c からの時刻ごとと cut での量の中央値・四分位、把持後停止 対 空把持の AUC
（課題を単位にしたブートストラップの 95 % 区間）、分岐点の量の 3 分位ごとの分岐後の成功率と ZEROSb5 との対応のある比較・Spearman の順位相関。

  python scripts\\conf\\s9_precheck_held.py              集計して json を書く
  python scripts\\conf\\s9_precheck_held.py --selftest   作った記録で量の計算を確かめる
  python scripts\\conf\\s9_precheck_held.py --report     書いた json を表にして表示する"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "libero"))
import famL_analysis as F  # noqa: E402
import s4_analysis as S4  # noqa: E402
import s8_analysis as S8  # noqa: E402
import s8_continuous_state as CS  # noqa: E402  読み込み・状態の量・チャンク境界の量・区切り・Spearman
import s8_persistence as P  # noqa: E402  持続の量

LIB = CS.LIB
OUT = LIB / "s9_precheck_held.json"
H = CS.H
N_BOOT, SEED = 2000, 20261122
OFFS = (-10, 0, 10, 20, 40, 60)
TIMES = tuple(f"c{o:+d}" for o in OFFS) + ("cut",)
NOW = ("g_cut", "s5_cut", "d_cut", "phi_pre", "M_pre", "T_pre")      # 分岐点の時点で得られる量
LATE = ("M_post", "phi_post")                                         # E44b5 の分岐の後に測る量
SHOWC = ("naive", "ZEROSb5", "E44b5", "H44b5", "R44b5")
REF = "ZEROSb5"
GR = ("held", "near", "far")
DEPS = ("s9_precheck_held.py", "s8_persistence.py", "s8_continuous_state.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py")


# ------------------------------------------------------------------ 量

def at_time(d, g, s, t: int) -> dict | None:
    """ステップ t の g・s5・d を返す（t < 5 か範囲の外なら None）。d・g・s は s8_continuous_state.states の返り値（s[0] は nan）。"""
    n = len(g)
    if t < 5 or t >= n:
        return None
    return {"g": float(g[t]), "s5": float(np.nanmean(s[t - 4:t + 1])), "d": float(d[t]) if np.isfinite(d[t]) else None}


def pre_persist(arrs: dict, tape: dict | None, cut: int) -> dict | None:
    """基準ロールアウトのチャンク境界のうち、次の境界が cut 以下のものの最後の 3 個から M・T・φ を返す（数えられなければ None）。"""
    ch = np.asarray(arrs["exec_chunk"])
    live = ch[:, 0] >= 0
    ks = np.nonzero(live[1:] & live[:-1] & (ch[1:, 0] != ch[:-1, 0]))[0] + 1
    ks = ks[ks <= cut]
    if len(ks) < 2:
        return None
    p = P.persist_table(arrs, tape, "post", ks)
    ok = np.nonzero(p["pvalid"])[0]
    if not len(ok):
        return None
    sel = ok[-3:]
    return P.state_mtp(p["q"][sel], p["e"][sel])


def state_rows(mname: str, plan) -> list:
    out = []
    for dn in S8.MODELS[mname]["dirs"]:
        d = LIB / dn
        rows, _, fronts = S4.type_rows(d, plan, outcome=True)
        r1, _ = S8.b1_rows(d, dn.rsplit("_", 1)[-1], rows, fronts, S8.LEVELS)
        for r in r1:
            st = r["stem"]
            c, cut = int(rows[st]["failure"]["c"]), int(r["cut"])
            arrs, _, tape = CS.load(d / "front", st, tape=True)
            dd, g, s = CS.states(arrs, CS.targets(fronts[st]))
            x = {"cut_minus_c": cut - c}
            for nm, t in zip(TIMES, [c + o for o in OFFS] + [cut]):
                x[nm] = at_time(dd, g, s, t)
            pre = pre_persist(arrs, tape, cut)
            post = None
            pa = d / "E44b5_B1"
            if (pa / f"{st}.npz").exists():
                a2, m2, t2 = CS.load(pa, st, tape=True)
                if m2.get("t_cut_step") is not None and t2 is not None and "shadow_post" in t2:
                    sm = CS.seam_table(a2, CS.targets(fronts[st]), t2, "shadow_post", cut=int(m2["t_cut_step"]))
                    pp = P.persist_table(a2, t2, "shadow_post", sm["k"])
                    post = P.state_mtp(pp["q"], pp["e"], 3)
            cur = x["cut"] or {}
            v = {"g_cut": cur.get("g"), "s5_cut": cur.get("s5"), "d_cut": cur.get("d"),
                 "phi_pre": None if pre is None else pre["phi"], "M_pre": None if pre is None else pre["M"], "T_pre": None if pre is None else pre["T"],
                 "M_post": None if post is None else post["M"], "phi_post": None if post is None else post["phi"]}
            out.append({**r, "seed_dir": dn, "x": x, "v": {k: (None if (val is None or not np.isfinite(val)) else float(val)) for k, val in v.items()}})
    return out


# ------------------------------------------------------------------ 数え方

def auc(xh, xn) -> float | None:
    xh, xn = np.asarray(xh, float), np.asarray(xn, float)
    if not len(xh) or not len(xn):
        return None
    r = rankdata(np.concatenate([xh, xn]))
    return float((r[:len(xh)].sum() - len(xh) * (len(xh) + 1) / 2) / (len(xh) * len(xn)))


def auc_boot(vals, held, task, rng) -> dict:
    vals, held, task = np.asarray(vals, float), np.asarray(held, bool), np.asarray(task)
    ok = np.isfinite(vals)
    vals, held, task = vals[ok], held[ok], task[ok]
    est = auc(vals[held], vals[~held])
    by = defaultdict(list)
    for i, t in enumerate(task):
        by[t].append(i)
    ts = sorted(by)
    bs = []
    for _ in range(N_BOOT):
        ii = np.concatenate([by[ts[q]] for q in rng.integers(0, len(ts), len(ts))]) if ts else np.zeros(0, int)
        a = auc(vals[ii][held[ii]], vals[ii][~held[ii]])
        if a is not None:
            bs.append(a)
    return {"n_held": int(held.sum()), "n_other": int((~held).sum()), "auc": est,
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None}


def q3(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not x.size:
        return {"n": 0}
    return {"n": int(x.size), "q25": float(np.percentile(x, 25)), "med": float(np.median(x)), "q75": float(np.percentile(x, 75))}


def get(r, tm, nm):
    a = r["x"].get(tm)
    return None if a is None else a.get(nm)


def part(rows: list, rng) -> dict:
    out = {"counts": dict(Counter(r["group"] for r in rows)), "A": {}, "B": {}, "C": {}}
    out["A"]["cut_minus_c"] = {g: q3([r["x"]["cut_minus_c"] for r in rows if r["group"] == g]) for g in GR}
    for tm in TIMES:
        out["A"][tm] = {nm: {g: q3([get(r, tm, nm) for r in rows if r["group"] == g]) for g in GR} for nm in ("g", "s5", "d")}
    held = [r["group"] == "held" for r in rows]
    task = [r["task"] for r in rows]
    for tm in TIMES:
        for nm in ("g", "s5", "d"):
            out["B"][f"{nm}@{tm}"] = auc_boot([np.nan if get(r, tm, nm) is None else get(r, tm, nm) for r in rows], held, task, rng)
    for nm in ("phi_pre", "M_pre", "T_pre") + LATE:
        out["B"][nm] = auc_boot([np.nan if r["v"][nm] is None else r["v"][nm] for r in rows], held, task, rng)
    for nm in NOW:
        vals = np.array([np.nan if r["v"][nm] is None else r["v"][nm] for r in rows], float)
        e = CS.edges_of(vals, [1 / 3, 2 / 3])
        b = CS.bin_of(vals, e)
        blk = {"edges": e.tolist(), "bins": [], "spearman": {}}
        for i in range(3):
            rs = [r for r, bb in zip(rows, b) if bb == i]
            blk["bins"].append({"n": len(rs), "group": dict(Counter(r["group"] for r in rs)),
                                "rate": {c: CS.fm([bool(r[c]) for r in rs if r.get(c) is not None]) for c in SHOWC},
                                "vs_" + REF: {c: S4.compare(rs, REF, c) for c in ("E44b5", "H44b5", "R44b5")}})
        for lv in ("E44b5", "H44b5"):
            for sub, keep in (("all", lambda r: True), ("held", lambda r: r["group"] == "held")):
                rs = [(v, r) for v, r in zip(vals, rows) if keep(r)]
                y = [np.nan if (r.get(lv) is None or r.get(REF) is None) else float(bool(r[lv])) - float(bool(r[REF])) for _, r in rs]
                blk["spearman"][f"{lv}_minus_{REF}_{sub}"] = CS.spearman_boot([v for v, _ in rs], y, [r["task"] for _, r in rs], rng)
        out["C"][nm] = blk
    return out


# ------------------------------------------------------------------ 表示

def f3(x, n=3):
    return "  -  " if x is None else f"{x:.{n}f}"


def report(res: dict) -> None:
    for m, R in res["libero"].items():
        print(f"\n================ {m}  counts {R['counts']}")
        cm = R["A"]["cut_minus_c"]
        print("cut - c [steps] median (q25-q75): " + "  ".join(f"{g} {f3(cm[g].get('med'), 0)} ({f3(cm[g].get('q25'), 0)}-{f3(cm[g].get('q75'), 0)})" for g in GR))
        print("A/B: median by group (held / near / far) and AUC held vs non-held [95%]")
        for nm in ("g", "s5", "d"):
            for tm in TIMES:
                a = R["A"][tm][nm]
                b = R["B"][f"{nm}@{tm}"]
                ci = b["ci95"] or [None, None]
                print(f"  {nm:3s}@{tm:5s} " + " / ".join(f3(a[g].get("med"), 4) for g in GR)
                      + f"   AUC {f3(b['auc'], 2)} [{f3(ci[0], 2)}, {f3(ci[1], 2)}]  n {b['n_held']}/{b['n_other']}")
        for nm in ("phi_pre", "M_pre", "T_pre") + LATE:
            b = R["B"][nm]
            ci = b["ci95"] or [None, None]
            print(f"  {nm:9s}  AUC {f3(b['auc'], 2)} [{f3(ci[0], 2)}, {f3(ci[1], 2)}]  n {b['n_held']}/{b['n_other']}")
        print("C: tertiles (rates naive/Z/E44/H44/R44 %, E44-Z diff pt [CI])")
        for nm in NOW:
            blk = R["C"][nm]
            print(f"  {nm} edges {[round(e, 4) for e in blk['edges']]}")
            for i, bn in enumerate(blk["bins"]):
                rt = "/".join("-" if bn["rate"][c] is None else f"{100 * bn['rate'][c]:.0f}" for c in SHOWC)
                cp = bn["vs_" + REF]["E44b5"]
                ci = cp["ci95_pt"] or [None, None]
                hp = bn["vs_" + REF]["H44b5"]
                print(f"    T{i + 1} n {bn['n']:3d} {bn['group']}  {rt}  E44-Z {f3(cp['diff_pt'], 1)} [{f3(ci[0], 1)}, {f3(ci[1], 1)}]  H44-Z {f3(hp['diff_pt'], 1)}")
            for k, sp in blk["spearman"].items():
                ci = sp["ci95"] or [None, None]
                print(f"    rho {k}: {f3(sp['rho'], 3)} [{f3(ci[0], 3)}, {f3(ci[1], 3)}] n {sp['n']}")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def selftest() -> int:
    ok = True
    ok &= abs(auc([2, 3], [0, 1]) - 1.0) < 1e-12 and abs(auc([0], [1]) - 0.0) < 1e-12 and abs(auc([1], [1]) - 0.5) < 1e-12
    n = 30
    eef = np.zeros((n + 1, 3))
    eef[1:, 0] = np.cumsum(np.full(n, 0.005))                 # 0.1 m/s
    g = np.linspace(0.08, 0.02, n + 1)
    s = np.full(n + 1, np.nan)
    s[1:] = np.linalg.norm(np.diff(eef, axis=0), axis=1) / 0.05
    a = at_time(np.full(n + 1, 0.3), g, s, 10)
    ok &= abs(a["s5"] - 0.1) < 1e-9 and abs(a["g"] - g[10]) < 1e-12 and at_time(np.full(n + 1, 0.3), g, s, 3) is None
    L = 50
    post = np.zeros((5, L, 7))
    post[:, :, 6] = -1.0
    post[1, :, 0] = 1.0
    ch = np.array([[0, r] for r in range(10)] + [[j, r] for j in (1, 2, 3, 4) for r in range(4, 10)])
    arrs = {"action": post[ch[:, 0], ch[:, 1]], "exec_chunk": ch}
    pp = pre_persist(arrs, {"post": post}, 22)              # チャンク境界 10・16・22 → 組は (10,16)・(16,22)
    ok &= pp is not None and pp["n"] == 2 and abs(pp["phi"] - 0.0) < 1e-9
    rng = np.random.default_rng(0)
    b = auc_boot([3, 4, 0, 1], [True, True, False, False], ["a", "b", "a", "b"], rng)
    ok &= abs(b["auc"] - 1.0) < 1e-12
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.report:
        report(json.loads(OUT.read_text(encoding="utf-8")))
        return 0
    plan = F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    rng = np.random.default_rng(SEED)
    res = {"script": "scripts/conf/s9_precheck_held.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": "事後・記述。A・B は成否なし、C は開封済みの成否。定義は docstring（2026-11-22、計算の前に固定）", "libero": {}}
    for m in ("pi05", "sv"):
        t0 = time.time()
        rows = state_rows(m, plan)
        print(f"{m}: rows {len(rows)} ({time.time() - t0:.0f} s)", flush=True)
        res["libero"][m] = part(rows, rng)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
