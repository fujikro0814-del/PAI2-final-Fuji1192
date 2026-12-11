"""成功率の差を最初の把持の成否で分け、分岐点で測った追従度を区間・次元ごとに求め、指標の候補と成功率の低下を並べる（検定はしない）。

A：フルロールアウトの運搬課題の組（s11_analysis.rows_of）を、2 つの試行の最初の把持の成否で 4 層（new_fcf・ref_fcf・both_fcf・none_fcf）に分け、
   層ごとに片方だけ成功した組の数と差（ポイント。課題を単位にしたブートストラップの 95 % 区間）を求める。相手はガイダンスなしと ZEROSb5。
B：分岐点（π0.5 633、SmolVLA 709）の推論で、ガイダンス付きのチャンク g・参照チャンク u・前チャンクの未実行部分 p から
   追従度 κ ＝ Σ(g − u)(p − u) / Σ(p − u)² を、区間（delay 0〜3 ＝ 推論遅延の区間、exec 4〜9 ＝ 実行区間、near 4〜19、far 20〜39 ＝ 1〜2 s 先）と
   次元（trans ＝ 並進、rot ＝ 回転、arm ＝ 並進・回転、grip ＝ グリッパ、all ＝ 全次元）ごとに求め、設定ごとに分岐点の中央値をとる。ステップごとの追従度（0〜39）も求める。
C：指標の候補 8 つ（INDICES）と、開発用の 6 設定の成功率の低下（loss）・最初の把持の失敗率の差（fcf）・空把持の割合の差（miss）の
   Spearman の順位相関、順が逆の組の数、1 設定を除いて当てはめた直線の誤差、もう一方の方策への当てはめの誤差を求める。
   開発用に入らない E20b5・E30b5・R44b5 は、指標の値と 6 設定の直線から求めた低下を並べる。
結果は outputs/libero/s11_posthoc_channels.json に書く（原稿の表「LIBERO のフルロールアウト」の κ_exec は、B の exec_arm・exec_grip の中央値）。

  python scripts\\conf\\s11_posthoc_channels.py --counts    記録の数だけ数える
  python scripts\\conf\\s11_posthoc_channels.py             解析して json を書く（outputs/libero/s11_analysis.json を読む）
  python scripts\\conf\\s11_posthoc_channels.py --selftest"""
from __future__ import annotations

import argparse
import hashlib
import json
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
import s8_t1t2 as T  # noqa: E402  chunk_terms・spearman・分岐点の状態の選び方
import s11_analysis as S11  # noqa: E402  rows_of・dir_of・X_S8
import sw0_libero as SW  # noqa: E402  attempts・load_full・boot_task

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "s11_posthoc_channels.json"
CONDS = S11.CONDS                                         # naive・ZEROSb5・E10b5・H44b5・E10Lb10・E44b1・E44b5（ガイダンスなしと開発用の 6 設定）
GUIDED = tuple(c for c in CONDS if c != "naive")
REFS = ("naive", "ZEROSb5")
FAIL = SW.FAIL                                            # 失敗とする把持の試みの結果（掴み損ね＝空把持、握ったまま止まった＝把持後停止）
STRATA = ("new_fcf", "ref_fcf", "both_fcf", "none_fcf")
WIN = {"delay": (0, 4), "exec": (4, 10), "near": (4, 20), "far": (20, 40)}
DIMG = {"trans": [0, 1, 2], "rot": [3, 4, 5], "arm": [0, 1, 2, 3, 4, 5], "grip": [6], "all": [0, 1, 2, 3, 4, 5, 6]}
N_ROWS = 40
UNUSED = ("E20b5", "E30b5", "R44b5")
ROWS_RULE = {"ZEROSb5": 4, "E10b5": 10, "E10Lb10": 10, "E44b1": 44, "E44b5": 44, "H44b5": 44, "E20b5": 20, "E30b5": 30, "R44b5": 44}
INDICES = ("x_s8", "far_trans", "near_all", "exec_arm", "exec_grip", "exec_all", "exec_max", "rows")
TARGETS = ("loss", "fcf", "miss")
N_STATES = {"pi05": 633, "sv": 709}
DEPS = ("s11_posthoc_channels.py", "s11_analysis.py", "sw0_libero.py", "s8_t1t2.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py")


# ------------------------------------------------------------------ A：最初の把持の成否による成功率の差の内訳

def trial_events(meta, arrs) -> dict:
    at = SW.attempts(meta, arrs)
    return {"fcf": bool(at) and at[0]["result"] != "掴めた",
            "later_fail": any(x["result"] in FAIL for x in at[1:]),
            "n_attempts": len(at)}


def stratum(f_ref: bool, f_new: bool) -> str:
    return "both_fcf" if f_ref and f_new else "new_fcf" if f_new else "ref_fcf" if f_ref else "none_fcf"


def decompose(pick, ev, ref: str, new: str) -> dict:
    n = len(pick)
    tasks = [r["task"] for r in pick]
    contrib = {s: np.zeros(n) for s in STRATA}
    cnt = {s: Counter() for s in STRATA}
    later = Counter()
    for i, r in enumerate(pick):
        st = r["stem"]
        s = stratum(ev[ref][st]["fcf"], ev[new][st]["fcf"])
        a, b = bool(r[ref]), bool(r[new])
        cnt[s]["pairs"] += 1
        if a and not b:
            cnt[s]["only_ref"] += 1
            contrib[s][i] = -1.0
            if s == "none_fcf":
                later["only_ref|new_later_fail" if ev[new][st]["later_fail"] else "only_ref|new_no_failed_attempt"] += 1
        elif b and not a:
            cnt[s]["only_new"] += 1
            contrib[s][i] = 1.0
            if s == "none_fcf":
                later["only_new|ref_later_fail" if ev[ref][st]["later_fail"] else "only_new|ref_no_failed_attempt"] += 1
    total = sum(cnt[s]["only_new"] - cnt[s]["only_ref"] for s in STRATA)
    out = {"n": n, "ref": ref, "new": new, "total_net": total, "total_pt": 100.0 * total / n,
           "only_ref": sum(cnt[s]["only_ref"] for s in STRATA), "only_new": sum(cnt[s]["only_new"] for s in STRATA),
           "strata": {}, "none_fcf_split": dict(later)}
    for s in STRATA:
        net = cnt[s]["only_new"] - cnt[s]["only_ref"]
        out["strata"][s] = {"pairs": cnt[s]["pairs"], "only_ref": cnt[s]["only_ref"], "only_new": cnt[s]["only_new"], "net": net,
                            "pt": 100.0 * net / n, "ci95_pt": SW.boot_task(contrib[s], tasks),
                            "share_of_total": (net / total) if total else None}
    return out


def part_a(m: str, plan) -> dict:
    cfg = S11.MODELS[m]
    d8, d10, d11 = LIB / cfg["s8"], LIB / cfg["s10"], LIB / cfg["s11"]
    rows, excl = S11.rows_of(d8, d10, d11, plan)
    pick = [r for r in rows if r["pick"]]
    ev = {c: {} for c in CONDS}
    for r in pick:
        st = r["stem"]
        for c in CONDS:
            arrs, meta, _ = SW.load_full(S11.dir_of(d8, d10, d11, c), st, False)
            if bool(meta["success"]) is not bool(r[c]):
                raise SystemExit(f"STOP: {st} {c} success mismatch")
            ev[c][st] = trial_events(meta, arrs)
    blk = {"pairs_pick": len(pick), "excluded": excl,
           "fcf_rate_pt": {c: 100.0 * float(np.mean([ev[c][r["stem"]]["fcf"] for r in pick])) for c in CONDS},
           "later_fail_rate_pt": {c: 100.0 * float(np.mean([ev[c][r["stem"]]["later_fail"] for r in pick])) for c in CONDS},
           "vs": {ref: {new: decompose(pick, ev, ref, new) for new in GUIDED if new != ref} for ref in REFS}}
    return blk


def check_a(m: str, blk: dict, ref_json: dict) -> None:
    vn = ref_json["blocks"][m]["vs_naive_pick"]
    for c, d in blk["vs"]["naive"].items():
        if sum(d["strata"][s]["net"] for s in STRATA) != d["total_net"]:
            raise SystemExit(f"STOP: {m} {c} の層の差の和が全体と違う")
        if (d["only_ref"], d["only_new"]) != (vn[c]["only_ref"], vn[c]["only_new"]):
            raise SystemExit(f"STOP: {m} {c} の不一致の数 {(d['only_ref'], d['only_new'])} が s11_analysis.json と違う")


# ------------------------------------------------------------------ B：分岐点で測った区間・次元ごとの追従度

def ratio(num, den, win: str, dg: str):
    a, b = WIN[win]
    n = num.shape[0]
    s = den[a:min(b, n)][:, DIMG[dg]].sum()
    return float(num[a:min(b, n)][:, DIMG[dg]].sum() / s) if s > 1e-12 else None


def summarize(vals: list) -> dict:
    v = np.array([x for x in vals if x is not None], float)
    return {"median": float(np.median(v)) if len(v) else None, "mean": float(v.mean()) if len(v) else None, "n": int(len(v))}


def part_b(pol: str) -> dict:
    plan = F.make_plan(list(S4.SUITES), "0-9", "0-49")
    per = {lv: defaultdict(lambda: defaultdict(list)) for lv in T.LEVELS}      # 設定 → 群（all と near・far・held）→ "区間_次元" → 分岐点ごとの追従度
    prof = {lv: {dg: [np.zeros(N_ROWS), np.zeros(N_ROWS)] for dg in ("arm", "grip")} for lv in T.LEVELS}
    n_states, skipped = 0, Counter()
    for dn in T.MODELS[pol]:
        d = LIB / dn
        rows, _, _ = S4.type_rows(d, plan, outcome=False)
        for st, r in rows.items():
            g = S4.group(r)
            if g not in T.GROUPS or r["cat"] == F.PRIOR_DROP:
                continue
            b1 = int(r["B1"])
            terms = {}
            for lv in T.LEVELS:
                t = T.chunk_terms(d / f"{lv}_B1" / f"{st}_tape.npz", b1)
                if t is None:
                    skipped[f"no_shadow_{lv}"] += 1
                    terms = None
                    break
                terms[lv] = t
            if terms is None:
                continue
            n_states += 1
            for lv, (num, den) in terms.items():
                for w in WIN:
                    for dg in DIMG:
                        x = ratio(num, den, w, dg)
                        per[lv]["all"][f"{w}_{dg}"].append(x)
                        per[lv][g][f"{w}_{dg}"].append(x)
                k = min(N_ROWS, num.shape[0])
                for dg in ("arm", "grip"):
                    prof[lv][dg][0][:k] += num[:k][:, DIMG[dg]].sum(1)
                    prof[lv][dg][1][:k] += den[:k][:, DIMG[dg]].sum(1)
    out = {"n_states": n_states, "skipped": dict(skipped), "levels": {}, "row_profile": {}}
    for lv in T.LEVELS:
        out["levels"][lv] = {g: {k: summarize(v) for k, v in sorted(d.items())} for g, d in per[lv].items()}
        out["row_profile"][lv] = {dg: [float(a / b) if b > 1e-12 else None for a, b in zip(*prof[lv][dg])] for dg in ("arm", "grip")}
    return out


# ------------------------------------------------------------------ C：指標の候補と成功率の低下などの並び

def index_values(pol: str, b: dict) -> dict:
    med = lambda lv, k: b["levels"][lv]["all"][k]["median"]
    xs8 = json.loads((LIB / "s8_types.json").read_text(encoding="utf-8"))["pull_fixed"][pol]
    for lv, v in S11.X_S8[pol].items():
        if abs(xs8[lv] - v) > 1e-12:
            raise SystemExit(f"STOP: x_s8 {pol} {lv} が s11_analysis.X_S8 と違う")
    out = {}
    for lv in T.LEVELS:
        ea, eg = med(lv, "exec_arm"), med(lv, "exec_grip")
        out[lv] = {"x_s8": xs8.get(lv), "far_trans": med(lv, "far_trans"), "near_all": med(lv, "near_all"),
                   "exec_arm": ea, "exec_grip": eg, "exec_all": med(lv, "exec_all"),
                   "exec_max": None if ea is None or eg is None else max(ea, eg), "rows": float(ROWS_RULE[lv])}
    return out


def targets(pol: str, ref_json: dict) -> dict:
    blk = ref_json["blocks"][pol]
    ev = blk["seam"]["events"]
    rate = lambda c, k: 100.0 * ev[c][k]["k"] / ev[c][k]["n"]
    return {c: {"loss": -blk["vs_naive_pick"][c]["diff_pt"],
                "fcf": rate(c, "first_close_failed") - rate("naive", "first_close_failed"),
                "miss": rate(c, "grasp_miss") - rate("naive", "grasp_miss")} for c in GUIDED}


def discordant(x, y) -> int:
    n = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if (x[i] - x[j]) * (y[i] - y[j]) < 0:
                n += 1
    return n


def fit_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) < 1e-12:
        return float(y.mean()), 0.0
    b = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())
    return float(y.mean() - b * x.mean()), b


def loo_rmse(x, y) -> float:
    e = []
    for i in range(len(x)):
        k = [j for j in range(len(x)) if j != i]
        a, b = fit_line([x[j] for j in k], [y[j] for j in k])
        e.append(a + b * x[i] - y[i])
    return float(np.sqrt(np.mean(np.square(e))))


def part_c(idx: dict, tg: dict) -> dict:
    out = {"per_policy": {}, "cross_policy": {}, "unused": {}}
    for pol in idx:
        out["per_policy"][pol] = {}
        out["unused"][pol] = {}
        for ix in INDICES:
            x = [idx[pol][c][ix] for c in GUIDED]
            if any(v is None for v in x):
                continue
            out["per_policy"][pol][ix] = {}
            for t in TARGETS:
                y = [tg[pol][c][t] for c in GUIDED]
                a, b = fit_line(x, y)
                out["per_policy"][pol][ix][t] = {"spearman": T.spearman(x, y), "discordant_of_15": discordant(x, y),
                                                 "loo_rmse_pt": loo_rmse(x, y), "fit_a": a, "fit_b": b}
            a, b = fit_line(x, [tg[pol][c]["loss"] for c in GUIDED])
            out["unused"][pol][ix] = {c: {"index": idx[pol][c][ix], "loss_from_line_pt": None if idx[pol][c][ix] is None else a + b * idx[pol][c][ix]}
                                      for c in UNUSED}
    pols = list(idx)
    for ix in INDICES:
        res = {}
        for src in pols:
            for dst in pols:
                if src == dst:
                    continue
                xs, xd = [idx[src][c][ix] for c in GUIDED], [idx[dst][c][ix] for c in GUIDED]
                if any(v is None for v in xs + xd):
                    continue
                for t in TARGETS:
                    a, b = fit_line(xs, [tg[src][c][t] for c in GUIDED])
                    e = [a + b * xd[i] - tg[dst][c][t] for i, c in enumerate(GUIDED)]
                    res.setdefault(t, {})[f"{src}->{dst}"] = float(np.sqrt(np.mean(np.square(e))))
        out["cross_policy"][ix] = res
    return out


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def counts() -> dict:
    out = {"full_rollouts": S11.counts(), "branch_tapes": {}}
    for pol, dirs in T.MODELS.items():
        out["branch_tapes"][pol] = {dn: {lv: sum(1 for _ in (LIB / dn / f"{lv}_B1").glob("*_tape.npz")) for lv in T.LEVELS} for dn in dirs}
    return out


def report(res: dict) -> None:
    for m, a in res["A"].items():
        print(f"== A {m}  pairs {a['pairs_pick']}")
        print("  fcf %: " + "  ".join(f"{c} {a['fcf_rate_pt'][c]:.1f}" for c in CONDS))
        print("  later_fail %: " + "  ".join(f"{c} {a['later_fail_rate_pt'][c]:.1f}" for c in CONDS))
        for ref in REFS:
            for new, d in a["vs"][ref].items():
                s = d["strata"]
                print(f"  {new:8s} - {ref:8s} total {d['total_pt']:+.2f} pt ({d['total_net']:+d}) | "
                      + " | ".join(f"{k} {s[k]['pt']:+.2f} [{s[k]['ci95_pt'][0]:+.2f},{s[k]['ci95_pt'][1]:+.2f}] ({s[k]['only_ref']}:{s[k]['only_new']}, n {s[k]['pairs']})" for k in STRATA)
                      + f" | none_fcf split {json.dumps(d['none_fcf_split'], ensure_ascii=False)}")
    for pol, b in res["B"].items():
        print(f"== B {pol}  states {b['n_states']}  skipped {b['skipped']}")
        keys = ("delay_arm", "exec_arm", "exec_trans", "exec_rot", "exec_grip", "near_all", "far_trans", "far_arm")
        print("  median (all states): " + " ".join(f"{k:>10s}" for k in keys))
        for lv in T.LEVELS:
            v = b["levels"][lv]["all"]
            print(f"  {lv:8s}            " + " ".join("%10s" % ("—" if v[k]["median"] is None else f"{v[k]['median']:.3f}") for k in keys))
        for lv in T.LEVELS:
            p = b["row_profile"][lv]["arm"]
            print(f"  rows arm {lv:8s} " + " ".join("—" if x is None else f"{x:.2f}" for x in p[:20]))
    c = res["C"]
    for pol in c["per_policy"]:
        print(f"== C {pol}")
        tg = res["targets"][pol]
        print("  targets: " + "  ".join(f"{k} loss {tg[k]['loss']:+.2f} fcf {tg[k]['fcf']:+.2f} miss {tg[k]['miss']:+.2f}" for k in GUIDED))
        for ix, d in c["per_policy"][pol].items():
            vals = " ".join(f"{k} {res['indices'][pol][k][ix]:.3f}" for k in GUIDED)
            print(f"  {ix:10s} [{vals}]")
            rs = lambda v: "—" if v is None else f"{v:+.2f}"
            print("             " + "  ".join(f"{t}: rs {rs(d[t]['spearman'])} disc {d[t]['discordant_of_15']} loo {d[t]['loo_rmse_pt']:.2f}" for t in TARGETS))
            u = c["unused"][pol][ix]
            print("             unused: " + "  ".join(f"{k} idx {u[k]['index']:.3f} loss {u[k]['loss_from_line_pt']:+.2f}" for k in UNUSED if u[k]["index"] is not None))
    print("== C cross-policy RMSE (pt)")
    for ix, d in c["cross_policy"].items():
        print(f"  {ix:10s} " + "  ".join(f"{t} {json.dumps({k: round(v, 2) for k, v in d[t].items()})}" for t in d))


def selftest() -> int:
    ok = True
    ok &= stratum(True, True) == "both_fcf" and stratum(False, True) == "new_fcf" and stratum(True, False) == "ref_fcf" and stratum(False, False) == "none_fcf"
    pick = [{"stem": f"s{i}", "task": f"t{i % 3}", "A": a, "B": b} for i, (a, b) in enumerate([(1, 0), (1, 0), (0, 1), (1, 1), (0, 0), (1, 0)])]
    ev = {"A": {f"s{i}": {"fcf": f, "later_fail": False} for i, f in enumerate([0, 0, 1, 0, 1, 0])},
          "B": {f"s{i}": {"fcf": f, "later_fail": i == 5} for i, f in enumerate([1, 0, 0, 0, 1, 0])}}
    d = decompose(pick, ev, "A", "B")
    ok &= d["total_net"] == -2 and d["strata"]["new_fcf"]["net"] == -1 and d["strata"]["ref_fcf"]["net"] == 1
    ok &= d["strata"]["none_fcf"]["net"] == -2 and d["strata"]["both_fcf"]["net"] == 0
    ok &= d["none_fcf_split"] == {"only_ref|new_no_failed_attempt": 1, "only_ref|new_later_fail": 1}
    num, den = np.ones((44, 7)), 2 * np.ones((44, 7))
    num[4:10, 6] = 0.0
    ok &= abs(ratio(num, den, "exec", "arm") - 0.5) < 1e-12 and abs(ratio(num, den, "exec", "grip")) < 1e-12
    ok &= abs(ratio(num, den, "exec", "all") - 6 / 14) < 1e-12 and ratio(num, 0 * den, "far", "all") is None
    ok &= summarize([1.0, None, 3.0]) == {"median": 2.0, "mean": 2.0, "n": 2}
    ok &= discordant([1, 2, 3], [1, 3, 2]) == 1 and discordant([1, 2, 3], [3, 2, 1]) == 3
    a, b = fit_line([0, 1, 2], [1, 3, 5])
    ok &= abs(a - 1) < 1e-12 and abs(b - 2) < 1e-12 and loo_rmse([0, 1, 2, 3], [1, 3, 5, 7]) < 1e-9
    ok &= set(ROWS_RULE) == set(T.LEVELS) and set(GUIDED) | set(UNUSED) == set(T.LEVELS)
    ok &= WIN["exec"] == (T.D, T.D + T.S_EXEC)
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    cn = counts()
    if a.counts:
        print(json.dumps(cn, ensure_ascii=False, indent=1))
        return 0
    if OUT.exists():
        raise SystemExit(f"STOP: {OUT} が既にある（本実行は 1 回）")
    ref_json = json.loads((LIB / "s11_analysis.json").read_text(encoding="utf-8"))
    plan = F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    res = {"script": "scripts/conf/s11_posthoc_channels.py", "sha256": {f: sha(HERE / f) for f in DEPS},
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "counts": cn, "A": {}, "B": {}, "indices": {}, "targets": {}}
    for m in S11.MODELS:
        t0 = time.time()
        res["A"][m] = part_a(m, plan)
        check_a(m, res["A"][m], ref_json)
        print(f"A {m}: done ({time.time() - t0:.0f} s)", flush=True)
    for pol in T.MODELS:
        t0 = time.time()
        res["B"][pol] = part_b(pol)
        if res["B"][pol]["n_states"] != N_STATES[pol]:
            raise SystemExit(f"STOP: {pol} の状態の数 {res['B'][pol]['n_states']} が {N_STATES[pol]} と違う")
        res["indices"][pol] = index_values(pol, res["B"][pol])
        res["targets"][pol] = targets(pol, ref_json)
        print(f"B {pol}: done ({time.time() - t0:.0f} s)", flush=True)
    res["C"] = part_c(res["indices"], res["targets"])
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
