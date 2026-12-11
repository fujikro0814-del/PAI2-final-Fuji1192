"""把持後停止の試みの分岐点から各設定で実行した分岐ロールアウトを解析し、outputs/libero/s9_analysis.json を書く。

読む記録：outputs/libero/s9_pi05_<9000〜17000>・s9_sv_<5000〜9000>。front は基準ロールアウト（libero_10 の 7 課題 × 初期状態 50、
ガイダンスなし）、<設定>_B1 は把持後停止の分岐点からの 9 設定の分岐ロールアウト。試行の組と除外は s8_analysis.b1_rows と同じ。
json の decision に、H1（E44b5 対 ZEROSb5）と H2（H44b5 対 R44b5）の分岐後の成功率の差（McNemar の正確検定、Newcombe の 95 % 区間）と、
T4（全次元に同じ範囲でかける 7 設定で、当初の指標 X_S8 に対する分岐後の成功の傾向。分岐点の状態を層にしたスコア検定、2 方策を合わせた z）を書く。
verdict は両側 p < 0.05 での向き（H2 は H1 が「支持」のときだけ判定する）。blocks には各設定 対 ZEROSb5 の差（課題を単位にした
ブートストラップの区間つき）と、s8_analysis.MODELS の記録の把持後停止（old_85）との合算。held_rows・old_held は s9_posthoc.py も使う。

  python scripts\\conf\\s9_analysis.py --counts     成否を読まずに記録の数を数える
  python scripts\\conf\\s9_analysis.py              解析して json を書く（記録がそろっていなければ止まる）
  python scripts\\conf\\s9_analysis.py --selftest   検定の手続きを作った行で確かめる"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "libero"))
import famL_analysis as F  # noqa: E402
import s4_analysis as S4  # noqa: E402
import s8_analysis as S8  # noqa: E402
import s8_continuous_state as CS  # noqa: E402
import s9_precheck_held as PH  # noqa: E402  連続量の定義

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "s9_analysis.json"
SUITES = ("libero_10",)
TASKS, INITS = "0,3,4,6,7,8,9", "0-49"
N_FRONT = 350
SEEDS = {"pi05": tuple(range(9000, 17001, 1000)), "sv": tuple(range(5000, 9001, 1000))}
DIRS = {m: tuple(f"s9_{m}_{s}" for s in v) for m, v in SEEDS.items()}
LEVELS = tuple(S8.LEVELS)
A, Z0 = "E44b5", "ZEROSb5"
ALPHA = 0.05
N_BOOT, SEED = 10000, 20261122
DEPS = ("s9_analysis.py", "s9_precheck_held.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py", "main_analysis.py", "s8_continuous_state.py")
# 傾向の検定の横軸 x：方策ごと・設定ごとの当初の指標（目標近傍の空把持の分岐点で測った、1〜2 s 先の並進の追従度の中央値）。
#   outputs/libero/s8_types.json の pull_fixed と同じ値（check_x_s8 で確かめる）。成否を使わない値。
X_S8 = {
    "pi05": {"E44b5": 0.3880484306088656, "ZEROSb5": 0.025749291942788965, "E10b5": 0.04417845032177101, "E20b5": 0.1018270408610043,
             "E30b5": 0.22823684257643223, "E44b1": 0.12813936642654167, "E10Lb10": 0.08632371212383365, "H44b5": 0.05361334482314721,
             "R44b5": 0.3648357713331182},
    "sv": {"E44b5": 0.3856110291017598, "ZEROSb5": 0.037325013861854626, "E10b5": 0.06560172363728033, "E20b5": 0.13064723238327566,
           "E30b5": 0.2255500570102088, "E44b1": 0.1192149941882326, "E10Lb10": 0.11570608197560225, "H44b5": 0.06895846031647358,
           "R44b5": 0.3626632009900305},
}
T4_LEVELS = (Z0, "E10b5", "E10Lb10", "E20b5", "E44b1", "E30b5", A)   # 全次元に同じ範囲でガイダンスをかける 7 設定
T4_SEED = 20261123


# ------------------------------------------------------------------ 把持後停止の行

def held_rows(d: Path, plan) -> tuple[list, dict]:
    rows, miss, fronts = S4.type_rows(d, plan, outcome=True)
    r1, drop = S8.b1_rows(d, d.name.rsplit("_", 1)[-1], rows, fronts, LEVELS)
    held_all = sum(1 for r in rows.values() if S4.group(r) == "held")
    out = []
    for r in r1:
        if r["group"] != "held":
            continue
        st = r["stem"]
        c, cut = int(rows[st]["failure"]["c"]), int(r["cut"])
        arrs, _, tape = CS.load(d / "front", st, tape=True)
        dd, g, s = CS.states(arrs, CS.targets(fronts[st]))
        a_cut, a_c20 = PH.at_time(dd, g, s, cut), PH.at_time(dd, g, s, c + 20)
        pre = PH.pre_persist(arrs, tape, cut)
        nb = d / "naive_B1" / f"{st}.json"
        ident = F.read_json(nb).get("identical_to_front_all") if nb.exists() else None
        out.append({**r, "dir": d.name, "naive_identical": ident,
                    "s5_cut": None if a_cut is None else a_cut["s5"], "g_c20": None if a_c20 is None else a_c20["g"],
                    "phi_pre": None if pre is None else pre["phi"], "M_pre": None if pre is None else pre["M"]})
    held_b1 = sum(1 for r in r1 if r["group"] == "held")
    return out, {"held_in_type_table": held_all, "held_with_all_arms": held_b1, "dropped": drop, "front_missing": dict(miss)}


# ------------------------------------------------------------------ 検定と集計

def judge(cmp: dict, hi: str, lo: str) -> str:
    """s4_analysis.compare(rows, lo, hi) の結果 cmp から判定を返す：p < ALPHA で hi だけ成功の組が多ければ「支持」、
    lo だけ成功の組が多ければ「逆向き」、それ以外は「支持されない」。"""
    if cmp["n"] == 0:
        return "判定不能（対なし）"
    b, c = cmp[f"only_{lo}"], cmp[f"only_{hi}"]
    if cmp["mcnemar_p"] < ALPHA and c > b:
        return "支持"
    if cmp["mcnemar_p"] < ALPHA and b > c:
        return "逆向き"
    return "支持されない"


def task_boot(rows: list, lo: str, hi: str, rng) -> list | None:
    by = defaultdict(list)
    for r in rows:
        if r.get(lo) is not None and r.get(hi) is not None:
            by[r["task"]].append(float(bool(r[hi])) - float(bool(r[lo])))
    ts = sorted(by)
    if not ts:
        return None
    S = np.array([sum(by[t]) for t in ts])
    N = np.array([len(by[t]) for t in ts])
    idx = rng.integers(0, len(ts), (N_BOOT, len(ts)))
    v = 100 * S[idx].sum(axis=1) / N[idx].sum(axis=1)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def steps_median(rows: list, lv: str):
    x = [r["steps"][lv] for r in rows if r.get(lv) is True and r["steps"].get(lv) is not None]
    return {"n_success": len(x), "median": float(np.median(x)) if x else None}


def block(rows: list, rng) -> dict:
    out = {"n": len(rows), "rate": {c: CS.fm([bool(r[c]) for r in rows if r.get(c) is not None]) for c in ("naive",) + LEVELS},
           "vs_" + Z0: {}, "task_boot_ci95_pt": {}, "steps_to_success": {c: steps_median(rows, c) for c in LEVELS}}
    for c in ("naive",) + LEVELS:
        if c != Z0:
            out["vs_" + Z0][c] = S4.compare(rows, Z0, c)
            out["task_boot_ci95_pt"][c] = task_boot(rows, Z0, c, rng)
    out["H44b5_vs_R44b5"] = S4.compare(rows, "R44b5", "H44b5")
    return out


def tertiles(rows: list, nm: str) -> dict:
    vals = np.array([np.nan if r.get(nm) is None else r[nm] for r in rows], float)
    e = CS.edges_of(vals, [1 / 3, 2 / 3])
    b = CS.bin_of(vals, e)
    return {"edges": e.tolist(), "bins": [S4.compare([r for r, bb in zip(rows, b) if bb == i], Z0, A) for i in range(3)]}


def trend_uv(rows: list, levels) -> tuple:
    """行ごとのスコア検定の (U, V) を返す。横軸は行の方策の X_S8（s8_analysis.trend_parts の式）。"""
    U, V = np.zeros(len(rows)), np.zeros(len(rows))
    for m in X_S8:
        idx = [i for i, r in enumerate(rows) if r["model"] == m]
        if idx:
            U[idx], V[idx] = S8.trend_parts([rows[i] for i in idx], levels, X_S8[m])
    return U, V


def trend_stat(U, V) -> dict:
    u, v = float(np.sum(U)), float(np.sum(V))
    if v <= 0:
        return {"z": None, "p": None, "slope": None, "informative_rows": 0}
    z = u / math.sqrt(v)
    return {"z": z, "p": float(math.erfc(abs(z) / math.sqrt(2))), "slope": u / v, "informative_rows": int(np.sum(np.asarray(V) > 0))}


def judge_trend(t: dict) -> str:
    if t["z"] is None:
        return "判定不能（情報のある状態なし）"
    if t["p"] < ALPHA and t["z"] > 0:
        return "支持"
    if t["p"] < ALPHA and t["z"] < 0:
        return "逆向き"
    return "支持されない"


def trend_block(rows: list, levels, boot: bool) -> dict:
    """当初の指標 x に対する分岐後の成功の傾向のスコア検定（2 方策を合わせた z・p・傾き）、方策ごとの値、x の順の設定ごとの成功率を返す。
    levels の成否がそろった行だけを使う。boot なら課題を単位にしたブートストラップの傾きの 95 % 区間も求める。"""
    rows = [r for r in rows if all(r.get(lv) is not None for lv in levels)]
    U, V = trend_uv(rows, levels)
    out = {"levels": list(levels), "n": len(rows), "want": "z > 0", **trend_stat(U, V), "by_model": {}}
    out["p_bonferroni2"] = None if out["p"] is None else min(1.0, 2 * out["p"])
    for m in X_S8:
        ix = [i for i, r in enumerate(rows) if r["model"] == m]
        order = sorted(levels, key=lambda lv: X_S8[m][lv])
        out["by_model"][m] = {"n": len(ix), **trend_stat(U[ix], V[ix]),
                              "rate_by_x": [{"level": lv, "x": X_S8[m][lv], "rate": CS.fm([bool(rows[i][lv]) for i in ix])} for lv in order]}
    if boot:
        by = defaultdict(lambda: np.zeros(2))
        for r, u, v in zip(rows, U, V):
            by[r["task"]] += (u, v)
        S = np.array([by[t] for t in sorted(by)])
        ci = None
        if len(S) >= 2:
            idx = np.random.default_rng(T4_SEED).integers(0, len(S), (N_BOOT, len(S)))
            tot = S[idx].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                sl = tot[:, 0] / tot[:, 1]
            sl = sl[np.isfinite(sl)]
            ci = [float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))] if len(sl) else None
        out["slope_task_boot_ci95"], out["tasks"] = ci, len(S)
    return out


def decide(new: list) -> dict:
    h1c = S4.compare(new, Z0, A)
    h1 = judge(h1c, A, Z0)
    h2c = S4.compare(new, "R44b5", "H44b5")
    h2 = judge(h2c, "H44b5", "R44b5") if h1 == "支持" else "判定しない（H1 が支持されないので記述）"
    t4 = trend_block(new, T4_LEVELS, boot=True)
    return {"H1": {"verdict": h1, **h1c}, "H2": {"verdict": h2, **h2c}, "T4": {"verdict": judge_trend(t4), **t4}}


def check_x_s8() -> str:
    """X_S8 が outputs/libero/s8_types.json の pull_fixed と同じかを確かめる（ファイルがなければ定数のまま）。合わなければ止める。"""
    p = LIB / "s8_types.json"
    if not p.exists():
        return "s8_types.json なし（定数のまま）"
    fx = json.loads(p.read_text(encoding="utf-8"))["pull_fixed"]
    for m, xs in X_S8.items():
        for lv, v in xs.items():
            if abs(fx[m][lv] - v) > 1e-12:
                raise SystemExit(f"STOP: X_S8 が s8_types.json と合わない: {m} {lv} {v} {fx[m][lv]}")
    return "s8_types.json と一致"


def old_held(plan_old) -> list:
    out = []
    for m in ("pi05", "sv"):
        for dn in S8.MODELS[m]["dirs"]:
            d = LIB / dn
            rows, _, fronts = S4.type_rows(d, plan_old, outcome=True)
            r1, _ = S8.b1_rows(d, dn.rsplit("_", 1)[-1], rows, fronts, LEVELS)
            out += [{**r, "model": m} for r in r1 if r["group"] == "held"]
    return out


# ------------------------------------------------------------------ 記録の数え（成否を読まない）

def counts(dirs: dict, plan) -> dict:
    out = {}
    for m, ds in dirs.items():
        for dn in ds:
            d = LIB / dn
            if not (d / "front").exists():
                out[dn] = {"front": 0}
                continue
            rows, miss, _ = S4.type_rows(d, plan, outcome=False)
            g = Counter(S4.group(r) for r in rows.values())
            sf = d / "stems_held.txt"
            stems = [x.strip() for x in sf.read_text(encoding="utf-8").splitlines() if x.strip()] if sf.exists() else None
            arms = {lv: sum((d / f"{lv}_B1" / f"{st}.json").exists() for st in (stems or [])) for lv in LEVELS + ("naive",)}
            out[dn] = {"front": len(list((d / "front").glob("*.json"))), "groups": {k: g.get(k, 0) for k in ("held", "near", "far", "other_obj")},
                       "stems_held": None if stems is None else len(stems), "arms_json": arms, "front_missing": dict(miss)}
    return out


def complete(cn: dict) -> bool:
    return all(v.get("front") == N_FRONT and v.get("stems_held") is not None and all(n == v["stems_held"] for n in v["arms_json"].values())
               for v in cn.values())


# ------------------------------------------------------------------ 表示

def f1(x):
    return "  -  " if x is None else f"{x:+.1f}"


def line(nm: str, c: dict) -> str:
    ci = c.get("ci95_pt") or [None, None]
    ks = [k for k in c if k.startswith("only_")]
    return (f"  {nm:22s} n {c['n']:3d}  {ks[0]} {c[ks[0]]:3d}  {ks[1]} {c[ks[1]]:3d}  diff {f1(c['diff_pt'])} [{f1(ci[0])}, {f1(ci[1])}]"
            f"  p {c['mcnemar_p']:.4f}")


def report(res: dict) -> None:
    print("counts:", json.dumps(res["counts_summary"], ensure_ascii=False))
    for k in ("H1", "H2"):
        h = res["decision"][k]
        print(f"{k}: {h['verdict']}")
        print(line("", h))
    for k in ("T4", "T4_all9_descriptive"):
        t = res["decision"][k] if k == "T4" else res.get(k)
        if not t:
            continue
        fz = lambda v, nd=3: "-" if v is None else f"{v:+.{nd}f}"  # noqa: E731
        print(f"{k}: {t.get('verdict', '（記述）')}  n {t['n']} informative {t['informative_rows']}  z {fz(t['z'])}  p {fz(t['p'], 4)}"
              f"  p x2 {fz(t['p_bonferroni2'], 4)}  slope {fz(t['slope'])} task-boot {t.get('slope_task_boot_ci95')}")
        for m, b in t["by_model"].items():
            print(f"   {m}: n {b['n']} z {fz(b['z'])} slope {fz(b['slope'])}  "
                  + " ".join(f"{q['level']}({q['x']:.2f}) {'-' if q['rate'] is None else round(100 * q['rate'], 1)}" for q in b["rate_by_x"]))
    for nm, blk in res["blocks"].items():
        print(f"\n== {nm}  n {blk['n']}  rates " + " ".join(f"{c} {'-' if v is None else round(100 * v, 1)}" for c, v in blk["rate"].items()))
        for c, cmp in blk["vs_" + Z0].items():
            tb = blk["task_boot_ci95_pt"].get(c) or [None, None]
            print(line(f"{c} vs {Z0}", cmp) + f"  task-boot [{f1(tb[0])}, {f1(tb[1])}]")
        print(line("H44b5 vs R44b5", blk["H44b5_vs_R44b5"]))
    if res.get("tertiles_s5_cut"):
        t = res["tertiles_s5_cut"]
        print(f"\nE44b5 - ZEROSb5 by tertile of s5(cut) (new held) edges {[round(e, 4) for e in t['edges']]}")
        for i, c in enumerate(t["bins"]):
            print(line(f"T{i + 1}", c))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def selftest() -> int:
    ok = True

    def mk(a, b, c, d):
        rs = [{Z0: True, A: True}] * a + [{Z0: True, A: False}] * b + [{Z0: False, A: True}] * c + [{Z0: False, A: False}] * d
        return [{**r, "R44b5": r[Z0], "H44b5": r[A], "task": "t"} for r in rs]
    ok &= decide(mk(40, 2, 14, 40))["H1"]["verdict"] == "支持"
    ok &= decide(mk(40, 2, 14, 40))["H2"]["verdict"] == "支持"
    ok &= decide(mk(40, 14, 2, 40))["H1"]["verdict"] == "逆向き"
    r = decide(mk(40, 8, 12, 40))
    ok &= r["H1"]["verdict"] == "支持されない" and r["H2"]["verdict"].startswith("判定しない")
    ok &= abs(S4.compare(mk(40, 8, 12, 40), Z0, A)["diff_pt"] - 4.0) < 1e-9
    rng = np.random.default_rng(0)
    ci = task_boot(mk(1, 0, 1, 0), Z0, A, rng)
    ok &= ci is not None and abs(ci[0] - 50) < 1e-9 and abs(ci[1] - 50) < 1e-9
    ok &= complete({"x": {"front": N_FRONT, "stems_held": 2, "arms_json": {lv: 2 for lv in LEVELS}}})
    ok &= not complete({"x": {"front": N_FRONT, "stems_held": 2, "arms_json": {**{lv: 2 for lv in LEVELS}, A: 1}}})
    ok &= len(DIRS["pi05"]) == 9 and len(DIRS["sv"]) == 5 and DIRS["pi05"][-1] == "s9_pi05_17000" and DIRS["sv"][0] == "s9_sv_5000"

    # 傾向の検定の確かめ：x の小さい方から k 設定が失敗し残りが成功（上がる）／その逆（下がる）／x と無関係
    def tr(kind, n=40):
        rs, g = [], np.random.default_rng(1)
        for i in range(n):
            m = "pi05" if i % 2 else "sv"
            order = sorted(LEVELS, key=lambda lv: X_S8[m][lv])
            k = 2 + i % 5
            if kind == "up":
                y = {lv: j >= k for j, lv in enumerate(order)}
            elif kind == "down":
                y = {lv: j < k for j, lv in enumerate(order)}
            else:
                y = {lv: bool(g.integers(0, 2)) for lv in order}
            rs.append({**y, "model": m, "task": f"t{i % 4}"})
        return rs
    up, dn, fl = (trend_block(tr(k), T4_LEVELS, True) for k in ("up", "down", "flat"))
    ok &= judge_trend(up) == "支持" and up["slope_task_boot_ci95"][0] > 0
    ok &= judge_trend(dn) == "逆向き" and abs(up["z"] + dn["z"]) < 1e-9
    ok &= judge_trend(fl) == "支持されない"
    one = [r for r in tr("flat") if r["model"] == "pi05"]
    z_ma, p_ma = S8.MA.score_trend(np.array([[r[lv] for lv in T4_LEVELS] for r in one], float), np.array([X_S8["pi05"][lv] for lv in T4_LEVELS]))
    t1 = trend_block(one, T4_LEVELS, False)
    ok &= abs(t1["z"] - z_ma) < 1e-9 and abs(t1["p"] - p_ma) < 1e-12 and t1["by_model"]["sv"]["z"] is None
    ok &= judge_trend(trend_block([{**{lv: True for lv in LEVELS}, "model": "sv", "task": "t"}], T4_LEVELS, True)).startswith("判定不能")
    ok &= len(T4_LEVELS) == 7 and set(T4_LEVELS) == set(LEVELS) - {"H44b5", "R44b5"} and set(X_S8["pi05"]) == set(LEVELS) == set(X_S8["sv"])
    d = decide([{**r, "R44b5": r[Z0], "H44b5": r[A]} for r in tr("up")])
    ok &= d["T4"]["verdict"] == "支持" and d["T4"]["p_bonferroni2"] <= 1.0
    print("X_S8:", check_x_s8())
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dev", action="store_true", help="道筋の確かめ（--dirs・--tasks・--init と一緒。判定しない、json は書かない）")
    ap.add_argument("--dirs", default="")
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--init", default=INITS)
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    plan = F.make_plan(list(SUITES), a.tasks, a.init)
    dirs = DIRS
    if a.dirs:
        if not a.dev:
            raise SystemExit("--dirs は --dev と一緒に使う")
        ds = [x for x in a.dirs.split(",") if x]
        dirs = {m: tuple(x for x in ds if f"_{m}_" in x) for m in ("pi05", "sv")}
    cn = counts(dirs, plan)
    summary = {"dirs": len(cn), "front": sum(v.get("front", 0) for v in cn.values()),
               "stems_held": sum(v.get("stems_held") or 0 for v in cn.values()),
               "held_in_type_table": sum(v.get("groups", {}).get("held", 0) for v in cn.values()), "complete": complete(cn)}
    if a.counts:
        print(json.dumps({"summary": summary, "by_dir": cn}, ensure_ascii=False, indent=1))
        return 0
    if not a.dev and not summary["complete"]:
        print(json.dumps(summary, ensure_ascii=False))
        raise SystemExit("STOP: 記録がそろっていない（--counts で確かめる。残りを報告して進めるときは作者の承認の後に台本で扱いを決める）")
    rng = np.random.default_rng(SEED)
    x_check = check_x_s8()
    new, per_dir, pull_new = [], {}, {}
    for m, ds in dirs.items():
        dr = []
        for dn in ds:
            rs, info = held_rows(LIB / dn, plan)
            new += [{**r, "model": m} for r in rs]
            per_dir[dn] = info
            dr.append((LIB / dn, S4.type_rows(LIB / dn, plan, outcome=False)[0]))
        pull_new[m] = S8.pull_table(dr, LEVELS)["held"]          # 把持後停止の分岐点での追従度の中央値（_tape.npz だけを読み、成否を読まない）
    res = {"script": "scripts/conf/s9_analysis.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "counts_summary": summary, "per_dir": per_dir, "decision": decide(new), "blocks": {},
           "x_s8": {"values": X_S8, "check": x_check}, "T4_all9_descriptive": trend_block(new, LEVELS, boot=True),
           "pull_new_held": pull_new}
    res["blocks"]["new_both"] = block(new, rng)
    for m in ("pi05", "sv"):
        res["blocks"][f"new_{m}"] = block([r for r in new if r["model"] == m], rng)
    res["tertiles_s5_cut"] = tertiles(new, "s5_cut")
    res["naive_identical"] = dict(Counter(str(r["naive_identical"]) for r in new))
    res["continuous"] = {nm: {m: PH.q3([r[nm] for r in new if r["model"] == m]) for m in ("pi05", "sv")} for nm in ("s5_cut", "g_c20", "phi_pre", "M_pre")}
    if not a.dev:
        old = old_held(F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS))
        tasks7 = {f"libero_10_t{t}" for t in (0, 3, 4, 6, 7, 8, 9)}
        res["blocks"]["old_85"] = block(old, rng)
        res["blocks"]["old_7tasks"] = block([r for r in old if r["task"] in tasks7], rng)
        res["blocks"]["new_plus_old"] = block(new + old, rng)
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
        print(f"wrote {OUT}")
    report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
