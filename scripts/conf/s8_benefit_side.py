"""ガイダンス範囲の長い設定（E44b5）にしかない利点が既存の記録に表れるかを、最も短い設定（ZEROSb5）と並べて数える（差と区間を示し、判定はしない）。

数える量（outputs/libero/s8_benefit_side.json に書く）
  チャンク境界での変化（jumps・seam_block）：隣り合う行動 k − 1・k がどちらもチャンクから出ているときの並進の指令の変化
    |action[k, 0:3] − action[k − 1, 0:3]|（LIBERO の行動の単位）、回転の指令の変化（3:6）、手先の速度の変化 |v_k − v_{k−1}|
    （v_k = (eef[k + 1] − eef[k]) / 0.05 s）。推論の番号が替わる k をチャンク境界とし、境界と境界以外のステップのパーセンタイル、
    大きい変化（ガイダンスなしの境界以外の 99 パーセンタイルを超える）の割合、試行ごとの平均の ZEROSb5 との差を求める。
  把持の出来事（events。運搬課題のフルロールアウト、定義は analyze_libero_survey）：掴み損ね・把持後停止（握ったまま止まる）・
    最初の閉じで掴めない・運搬中に開く・落下。各設定とガイダンスなし・ZEROSb5 との対応のある比較（Newcombe の 95 % 区間、McNemar の正確検定）。
  分岐ロールアウトの類型ごとの成功率と比較（compare_block）、分岐点以後のチャンク境界での変化、
    別の操作課題（MuJoCo の立方体の箱入れ）の同じ比較（own_part）。
読む記録：outputs/libero/ のフルロールアウト（s8_analysis.through_rows と同じ組）と分岐ロールアウト（s8_analysis.b1_rows と同じ組）、
  別の操作課題の outputs/conf/eval/MAIN。load・jumps・events・seam_block・paired・pct・wilson はほかのスクリプトも使う。

  python scripts\\conf\\s8_benefit_side.py
  python scripts\\conf\\s8_benefit_side.py --selftest   変化の数え方を作った記録で確かめる"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "libero"))
import analyze_libero_survey as AN  # noqa: E402  把持の試み・運搬中に開く・落下の判定
import famL_analysis as F  # noqa: E402
import main_analysis as MA  # noqa: E402
import s4_analysis as S4  # noqa: E402
import s8_analysis as S8  # noqa: E402

LIB = ROOT / "outputs" / "libero"
MAIN = ROOT / "outputs" / "conf" / "eval" / "MAIN"
DT = 0.05
N_BOOT, SEED = 2000, 20261122
THROUGH = ("naive",) + tuple(S8.THROUGH)                       # ガイダンスなしと、フルロールアウトの ZEROSb5・E10Lb10・E44b5
B1_ARMS = ("naive",) + tuple(S8.LEVELS)                        # naive_B1 と 9 設定（分岐ロールアウト）
REF = "ZEROSb5"
EVENTS = ("success", "grasp_miss", "stall", "first_close_failed", "carry_open", "drop")
DEPS = ("s8_benefit_side.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py", "main_analysis.py")


# ------------------------------------------------------------------ 数え方

def jumps(arrs: dict, cut: int = 0):
    """チャンク境界と境界以外のステップでの、隣り合う行動の間の変化を返す：並進の指令（境界, 境界以外）、回転の指令（同）、手先の速度（同）の
    6 つの配列。どちらの行動もチャンクから出ているときだけ数え、cut > 0 なら行動 k ≥ cut だけを数える。"""
    a = np.asarray(arrs["action"], float)
    ch = np.asarray(arrs["exec_chunk"])[:, 0]
    n = len(a)
    if n < 2:
        z = np.zeros(0)
        return z, z, z, z, z, z
    live = ch >= 0
    ok = live[1:] & live[:-1]                     # 添字 j は行動 k = j + 1
    if cut > 0:
        ok[:max(cut - 1, 0)] = False
    seam = (ch[1:] != ch[:-1]) & ok
    rest = ok & ~seam
    jt = np.linalg.norm(a[1:, :3] - a[:-1, :3], axis=1)
    jr = np.linalg.norm(a[1:, 3:6] - a[:-1, 3:6], axis=1)
    eef = np.asarray(arrs["eef"], float)
    v = (eef[1:n + 1] - eef[:n]) / DT
    jv = np.linalg.norm(v[1:] - v[:-1], axis=1)
    return jt[seam], jt[rest], jr[seam], jr[rest], jv[seam], jv[rest]


def events(meta: dict, arrs: dict) -> dict:
    rec = {"objects": meta["objects"], "goal_targets": meta["goal_targets"], "success": meta["success"], "n_steps": meta["n_steps"]}
    at = [x for x in AN.attempts_of(rec, arrs) if x["result"] != "短い閉じ（跳ね）"]
    ops = AN.carry_opens(rec, arrs)
    return {"grasp_miss": any(x["result"] == "掴み損ね" for x in at), "stall": any(x["result"] == "握ったまま止まった" for x in at),
            "first_close_failed": bool(at) and at[0]["result"] != "掴めた", "carry_open": bool(ops),
            "drop": any(x["dropped"] for x in ops)}


def load(dirp: Path, st: str):
    with np.load(dirp / f"{st}.npz") as z:
        arrs = {k: z[k] for k in ("eef", "action", "exec_chunk", "obj_pos", "pad_l", "pad_r")}
    return arrs, F.read_json(dirp / f"{st}.json")


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def wilson(k: int, n: int):
    if n == 0:
        return None
    z, p = 1.959964, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def paired(x: dict, y: dict) -> dict:
    """同じ試行の成否 x（比べる相手）と y（設定）の対応のある比較：率、片方だけの数、差（ポイント、y − x）と Newcombe の 95 % 区間、McNemar の p。"""
    ks = sorted(set(x) & set(y))
    a = sum(x[k] and y[k] for k in ks)
    b = sum(x[k] and not y[k] for k in ks)
    c = sum(y[k] and not x[k] for k in ks)
    d = len(ks) - a - b - c
    ci = MA.newcombe_paired(a, b, c, d) if ks else None
    n = len(ks)
    return {"n": n, "rate_ref": (a + b) / n if n else None, "rate_cond": (a + c) / n if n else None, "only_ref": b, "only_cond": c,
            "diff_pt": 100.0 * (c - b) / n if n else None, "ci95_pt": [100.0 * ci[1], 100.0 * ci[2]] if ci else None,
            "mcnemar_p": MA.mcnemar(b, c)}


def boot_mean_diff(vals: dict, tasks: list, ref: str) -> dict:
    """試行ごとの値（nan 可）の設定ごとの平均と ref との差を、課題を単位にしたブートストラップの 95 % 区間とともに返す。
    vals[設定] は試行の順の配列、tasks は各試行の課題。"""
    by = {}
    for i, t in enumerate(tasks):
        by.setdefault(t, []).append(i)
    ts = sorted(by)
    rng = np.random.default_rng(SEED)
    draws = {c: [] for c in vals}
    for _ in range(N_BOOT):
        idx = np.concatenate([by[ts[j]] for j in rng.integers(0, len(ts), len(ts))])
        for c in vals:
            draws[c].append(np.nanmean(vals[c][idx]))
    out = {}
    for c in vals:
        m = float(np.nanmean(vals[c]))
        dd = np.array(draws[c]) - np.array(draws[ref])
        out[c] = {"mean": m, "ci95": [float(np.percentile(draws[c], 2.5)), float(np.percentile(draws[c], 97.5))],
                  "minus_ref": m - float(np.nanmean(vals[ref])), "minus_ref_ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}
    return out


def seam_block(store: dict, conds, big_thr: float, n_trials: int) -> dict:
    """設定ごとに、チャンク境界と境界以外のステップでの変化のパーセンタイル（境界の比の元になる 90 パーセンタイルを含む）、
    境界の 90 パーセンタイルの超過、big_thr を超える境界の割合とそれがあった試行の割合を求める。store[設定] は試行ごとの jumps() の結果のリスト。"""
    out = {}
    for c in conds:
        st, sn, rt, rn, vt, vn = (np.concatenate([x[i] for x in store[c]]) if store[c] else np.zeros(0) for i in range(6))
        big = [int((x[0] > big_thr).sum()) for x in store[c]]
        out[c] = {"n_seams": int(st.size), "seams_per_trial": st.size / max(n_trials, 1),
                  "cmd_trans": {"p50": pct(st, 50), "p90": pct(st, 90), "p99": pct(st, 99), "rest_p50": pct(sn, 50), "rest_p90": pct(sn, 90), "rest_p99": pct(sn, 99)},
                  "cmd_rot": {"p50": pct(rt, 50), "p90": pct(rt, 90), "rest_p50": pct(rn, 50), "rest_p90": pct(rn, 90)},
                  "eef_vel": {"p50": pct(vt, 50), "p90": pct(vt, 90), "p99": pct(vt, 99), "rest_p50": pct(vn, 50), "rest_p90": pct(vn, 90), "rest_p99": pct(vn, 99)},
                  "excess_p90_cmd_trans": (pct(st, 90) - pct(sn, 90)) if st.size and sn.size else None,
                  "big_share": float((st > big_thr).mean()) if st.size else None,
                  "trials_with_big": float(np.mean([b > 0 for b in big])) if big else None}
    return out


# ------------------------------------------------------------------ LIBERO

def through_part(mname: str, plan) -> dict:
    td = LIB / S8.MODELS[mname]["through"]
    rows, _, fronts = S4.type_rows(td, plan, outcome=True)
    tr, drt = S8.through_rows(td, plan, rows, fronts, S8.THROUGH)
    store = {c: [] for c in THROUGH}
    ev = {c: {e: {} for e in EVENTS} for c in THROUGH}
    steps = {c: {} for c in THROUGH}
    per_trial = {c: [] for c in THROUGH}
    tasks, clean = [], []
    for r in tr:
        st = r["stem"]
        tasks.append(r["task"])
        clean.append(all(r["type"][c] in (F.NOFAIL, F.NONPICK) for c in THROUGH))
        for c in THROUGH:
            arrs, meta = load(td / ("front" if c == "naive" else f"{c}_T0"), st)
            j = jumps(arrs)
            store[c].append(j)
            per_trial[c].append(float(j[0].mean()) if j[0].size else np.nan)
            ok = bool(r["naive"] if c == "naive" else r[c])
            if ok is not bool(meta["success"]):
                raise SystemExit(f"STOP: {st} {c} success mismatch")
            steps[c][st] = int(meta["n_steps"])
            if r["pick"]:
                e = events(meta, arrs)
                e["success"] = ok
                for k in EVENTS:
                    ev[c][k][st] = bool(e[k])
    thr = pct(np.concatenate([x[1] for x in store["naive"]]), 99)
    vals = {c: np.array(per_trial[c], float) for c in THROUGH}
    cl = np.array(clean)
    out = {"dir": td.name, "trials": len(tr), "excluded": drt, "pick_trials": int(sum(r["pick"] for r in tr)),
           "big_threshold_cmd_trans": thr,
           "seam": seam_block(store, THROUGH, thr, len(tr)),
           "seam_trial_mean_cmd_trans": boot_mean_diff(vals, tasks, REF),
           "seam_clean": {"trials": int(cl.sum()),
                          **seam_block({c: [x for x, k in zip(store[c], cl) if k] for c in THROUGH}, THROUGH, thr, int(cl.sum()))},
           "events": {}, "steps_to_success": {}}
    for c in THROUGH:
        out["events"][c] = {"rate": {k: {"k": int(sum(ev[c][k].values())), "n": len(ev[c][k]),
                                         "p": float(np.mean(list(ev[c][k].values()))) if ev[c][k] else None,
                                         "wilson95": wilson(int(sum(ev[c][k].values())), len(ev[c][k]))} for k in EVENTS}}
        if c != "naive":
            out["events"][c]["vs_naive"] = {k: paired(ev["naive"][k], ev[c][k]) for k in EVENTS}
        if c not in ("naive", REF):
            out["events"][c]["vs_" + REF] = {k: paired(ev[REF][k], ev[c][k]) for k in EVENTS}
    both = [r["stem"] for r in tr if r["naive"] and all(r[c] for c in S8.THROUGH)]
    out["steps_to_success"] = {"n_all_success": len(both), **{c: float(np.median([steps[c][s] for s in both])) if both else None for c in THROUGH}}
    return out


def b1_part(mname: str, plan) -> tuple[dict, list]:
    rows_all, store = [], {g: {c: [] for c in B1_ARMS} for g in ("near", "far", "held")}
    for dn in S8.MODELS[mname]["dirs"]:
        d = LIB / dn
        rows, _, fronts = S4.type_rows(d, plan, outcome=True)
        r1, _ = S8.b1_rows(d, dn.rsplit("_", 1)[-1], rows, fronts, S8.LEVELS)
        for r in r1:
            r["model"] = mname
            for c in B1_ARMS:
                if not (d / f"{c}_B1" / f"{r['stem']}.npz").exists():     # naive_B1 の記録がない分岐点は、その条件だけ数えない
                    continue
                arrs, meta = load(d / f"{c}_B1", r["stem"])
                if meta.get("t_cut_step") is None:
                    continue
                store[r["group"]][c].append(jumps(arrs, int(meta["t_cut_step"])))
        rows_all += r1
    out = {"counts": dict(Counter(r["group"] for r in rows_all)), "compare": {}, "seam_after_branch": {}}
    for g in ("near", "far", "held"):
        rs = [r for r in rows_all if r["group"] == g]
        out["compare"][g] = compare_block(rs)
        thr = pct(np.concatenate([x[1] for x in store[g]["naive"]]), 99) if store[g]["naive"] else None
        out["seam_after_branch"][g] = {"big_threshold_cmd_trans": thr, **(seam_block(store[g], B1_ARMS, thr, len(rs)) if rs else {})}
    return out, rows_all


def compare_block(rs: list) -> dict:
    """分岐ロールアウトの組（基準ロールアウト・naive_B1・9 設定・Ze の成否）から、成功率（Wilson の区間）と、
    各設定と ZEROSb5・ガイダンスなしとの対応のある比較を求める。"""
    cols = ("naive", "nB1") + tuple(S8.LEVELS) + ("Ze",)
    out = {"n": len(rs), "rate": {}, "vs_" + REF: {}, "vs_naive": {}}
    for c in cols:
        v = [r[c] for r in rs if r.get(c) is not None]
        out["rate"][c] = {"k": int(sum(v)), "n": len(v), "p": float(np.mean(v)) if v else None, "wilson95": wilson(int(sum(v)), len(v))}
        if c != REF:
            out["vs_" + REF][c] = S4.compare(rs, REF, c)
        if c != "naive":
            out["vs_naive"][c] = S4.compare(rs, "naive", c)
    return out


# ------------------------------------------------------------------ 別の操作課題（MuJoCo の立方体の箱入れ）

def own_part() -> dict:
    S = MA.load_scores("MAIN")
    R = [f"confR{s}hv2" for s in range(1000, 1005)]
    base, _ = MA.pairs(S, R, "E44b5_NAT")
    types = {p["key"]: MA.classify("MAIN", p["key"][0], "naive_NAT", p["key"][1], p["key"][2]) for p in base}
    grp = {"empty": {k for k, t in types.items() if t in MA.EMPTY_TYPES}, "held": {k for k, t in types.items() if t in MA.HELD_TYPES}}
    arms = ["naive_NAT", "ZEROSb5_NAT", "E10b5_NAT", "E20b5_NAT", "E10Lb10_NAT", "E44b1_NAT", "E44b5_NAT", "E44b5grip_NAT", "E44b5arm_NAT"]
    Y = {}
    for a in arms:
        if a == "naive_NAT":
            Y[a] = {p["key"]: bool(p["y0"]) for p in base}
        else:
            ps, _ = MA.pairs(S, R, a)
            Y[a] = {p["key"]: bool(p["y1"]) for p in ps}
    out = {"n": {g: len(k) for g, k in grp.items()}, "compare": {}}
    for g, keys in grp.items():
        blk = {"rate": {}, "vs_ZEROSb5": {}, "vs_E44b5": {}}
        for a in arms:
            ya = {k: v for k, v in Y[a].items() if k in keys}
            blk["rate"][a] = {"k": int(sum(ya.values())), "n": len(ya), "p": float(np.mean(list(ya.values()))) if ya else None}
            for refn in ("ZEROSb5_NAT", "E44b5_NAT"):
                if a != refn:
                    blk["vs_" + refn[:-4]][a] = paired({k: v for k, v in Y[refn].items() if k in keys}, ya)
        out["compare"][g] = blk
    ph = MAIN / "posthoc_range_phase.json"
    if ph.exists():
        o = json.loads(ph.read_text(encoding="utf-8"))
        out["rollout_20261113"] = {c: {"trials": v["trials"], "success60": v["success60"]["p"], "drop_1plus": v["drop_1plus"]["p"],
                                       "grasp_miss_1plus": v["grasp_miss_1plus"]["p"], "first_close_failed": v["first_close_failed"]["p"],
                                       "seam_trans_p90_m_s": v["seam"]["trans_p90"], "rest_trans_p90_m_s": v["seam"]["trans_elsewhere_p90"],
                                       "seam_big_share": v["seam"]["big_share"]["p"], "trials_with_big": v["seam"]["trials_with_big"]["p"],
                                       "vs_ZEROSb5": v.get("vs_ZEROSb5")} for c, v in o["rollout"].items()}
    return out


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def selftest() -> int:
    ok = True
    a = np.zeros((8, 7))
    a[:, 0] = [0, 0, 1, 1, 1, 3, 3, 3]            # 行動 2 と 5 で指令が変わる（どちらもチャンク境界）
    ch = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [2, 0], [-1, -1], [2, 1]])
    eef = np.cumsum(np.vstack([np.zeros((1, 3)), a[:, :3] * 0.01]), axis=0)
    st, sn, _, _, vt, vn = jumps({"action": a, "exec_chunk": ch, "eef": eef})
    ok &= np.allclose(sorted(st), [1.0, 2.0]) and len(sn) == 3 and np.allclose(sn, 0)      # 行動 6・7 はチャンクのない行動 6 を含むので数えない
    ok &= np.allclose(sorted(vt), [0.2, 0.4])
    st2, sn2, *_ = jumps({"action": a, "exec_chunk": ch, "eef": eef}, cut=4)
    ok &= np.allclose(st2, [2.0]) and len(sn2) == 1
    p = paired({1: True, 2: True, 3: False, 4: False}, {1: True, 2: False, 3: True, 4: True})
    ok &= p["only_ref"] == 1 and p["only_cond"] == 2 and abs(p["diff_pt"] - 25.0) < 1e-9 and p["ci95_pt"][0] < 25.0 < p["ci95_pt"][1]
    b = boot_mean_diff({"ZEROSb5": np.array([1.0, 1.0, np.nan, 1.0]), "E44b5": np.array([0.5, 0.5, 0.5, 0.5])}, ["a", "a", "b", "b"], "ZEROSb5")
    ok &= abs(b["E44b5"]["minus_ref"] + 0.5) < 1e-9
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    plan = F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    res = {"script": "scripts/conf/s8_benefit_side.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": "事後・記述（成否は S8 の登録した解析で開封済み）。定義は docstring（2026-11-22、計算の前に固定）", "libero": {}}
    held_all = []
    for m in ("pi05", "sv"):
        t0 = time.time()
        thr = through_part(m, plan)
        print(f"{m}: through done ({time.time() - t0:.0f} s)", flush=True)
        b1, rows = b1_part(m, plan)
        print(f"{m}: B1 done ({time.time() - t0:.0f} s)", flush=True)
        held_all += [r for r in rows if r["group"] == "held"]
        res["libero"][m] = {"through": thr, "b1": b1}
    res["libero"]["held_pooled"] = compare_block(held_all)
    res["own"] = own_part()
    (LIB / "s8_benefit_side.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {LIB / 's8_benefit_side.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
