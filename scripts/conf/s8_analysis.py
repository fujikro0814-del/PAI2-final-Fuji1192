"""分岐ロールアウトを解析する：把持の試みの類型ごとの分岐後の成功率と、追従度の大きい設定ほど成功が少ないかの検定。

読む記録：outputs/libero/ の s4_pi05_<種>（π0.5）・s8_sv_<種>（SmolVLA）の front（基準ロールアウト）、<設定>_B1（分岐点から 9 設定で
  実行した分岐ロールアウト。_tape.npz に参照チャンク＝同じ観測と雑音から作ったガイダンスなしのチャンクを含む）、naive_B1（分岐点から
  ガイダンスなしで実行し直した記録）、<設定>_T0（フルロールアウト）、s8_lim2_pi05_7000（試行の上限のステップ数を 2 倍にして実行し直した記録）。
類型 near・far・held ＝ 目標近傍の空把持・目標から離れた空把持・把持後停止。分岐点は、基準ロールアウトで後に失敗した把持の試みで
  グリッパが閉じ始めた後の最初の推論。当初の指標 x ＝ 分岐点の推論での 1〜2 s 先の並進の追従度の、目標近傍の空把持での中央値。
目標近傍の空把持で、E44b5・ZEROSb5 以外の 7 設定の x と成功の傾向のスコア検定、R44b5 対 H44b5・E44b1 対 E44b5 の McNemar の正確検定
  （2 方策の 6 つを Holm 法で調整、family_S8）、ZEROSb5 と E44b5 を通る直線による予測の比べ（family_S8P）、運搬課題のフルロールアウトでの
  E44b5 とガイダンスなしの比較（family_S8T）、類型ごとの成功率などを求め、outputs/libero/s8_analysis.json に書く。
through_rows・b1_rows（フルロールアウト・分岐ロールアウトの組）、cluster（課題を単位にした感度）、ratio_ci などはほかのスクリプトも使う。

  python scripts\\conf\\s8_analysis.py --counts-only   件数と追従度だけを求めて s8_types.json に書く（成否は読まない）
  python scripts\\conf\\s8_analysis.py                 解析する（記録のそろいと、s8_types.json の追従度との一致を確かめてから）
  python scripts\\conf\\s8_analysis.py --selftest      統計の関数を作った表で確かめる"""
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
import famL_analysis as F  # noqa: E402  類型の表・分岐ロールアウトの組（collect_pairs）
import main_analysis as MA  # noqa: E402  McNemar・Newcombe・Holm 法・傾向のスコア検定
import s2_analysis as S2  # noqa: E402  追従度の計算（proj）
import s4_analysis as S4  # noqa: E402  5 cm での類型の分け方（group）・対応のある比較（compare）・Ze

LIB_OUT = ROOT / "outputs" / "libero"
MODELS = {
    "pi05": {"dirs": tuple(f"s4_pi05_{s}" for s in (3000, 4000, 5000, 6000, 7000, 8000)), "new_seeds": ("6000", "7000", "8000"),
             "through": "s4_pi05_7000", "lim2": ("s8_lim2_pi05_7000", "s4_pi05_7000")},
    "sv": {"dirs": ("s8_sv_3000", "s8_sv_4000"), "new_seeds": ("4000",), "through": "s8_sv_4000", "lim2": None},
}
A, Z0 = "E44b5", "ZEROSb5"
NEW = ("E10b5", "E20b5", "E30b5", "E44b1", "E10Lb10", "H44b5", "R44b5")
LEVELS = (A, Z0) + NEW
RANGE_SEQ = ("E10b5", "E20b5", "E30b5", A)
THROUGH = (Z0, "E10Lb10", A)
LIM2 = (A, Z0)
SUITES = S4.SUITES
TASKS, INITS = "0-9", "0-49"
ROWS = 20                       # 1 s 分のステップ数（20 Hz）
MARGIN = 0.75
LINE = (1.094, -0.934)          # 別の操作課題で当てはめた直線：成功の比 = 1.094 − 0.934 × 1〜2 s 先の並進の追従度
MIN_RECOV = 10
ALPHA = 0.05
N_BOOT, BOOT_SEED = 10000, 20261116
TIME_GRID = (50, 100, 150, 200, 300, 400)   # 分岐点からのステップ数（20 Hz で 2.5〜20 s）
Z95 = 1.959964
DEPS = ("s8_analysis.py", "s4_analysis.py", "famL_analysis.py", "main_analysis.py", "s2_analysis.py")
GROUPS = ("near", "far", "held")


# ------------------------------------------------------------------ 追従度（成否を読まない）

def pull_b1(tape: Path, b1: int) -> dict | None:
    """分岐ロールアウトの記録（_tape.npz）から、分岐点の推論での追従度を求める（並進 xyz とグリッパ、0〜1 s 先と 1〜2 s 先）。参照チャンクがなければ None。"""
    if not tape.exists():
        return None
    with np.load(tape) as z:
        if "shadow_post" not in z.files or b1 < 1 or b1 >= len(z["post"]):
            return None
        g, u = z["post"][b1].astype(float), z["shadow_post"][b1].astype(float)
        if not np.isfinite(u).all():
            return None
        sh = int(z["k_obs"][b1] - z["k_obs"][b1 - 1])
        p = z["post"][b1 - 1].astype(float)
    out = {}
    for nm, a, b in (("0_1s", 0, ROWS), ("1_2s", ROWS, 2 * ROWS)):
        if sh + b <= len(p):
            out[f"xyz_{nm}"] = S2.proj(g[a:b], u[a:b], p[sh + a:sh + b], [0, 1, 2])
            out[f"grip_{nm}"] = S2.proj(g[a:b], u[a:b], p[sh + a:sh + b], [6])
    return out


def pull_table(dirs_rows, levels) -> dict:
    """類型・設定ごとに、分岐点での追従度の件数と中央値を求める。dirs_rows は [(フォルダ, 類型の表)]。_tape.npz だけを読み、成否は読まない。"""
    vals = {g: {lv: defaultdict(list) for lv in levels} for g in GROUPS}
    for d, rows in dirs_rows:
        for st, r in rows.items():
            g = S4.group(r)
            if g not in GROUPS or r["cat"] == F.PRIOR_DROP:
                continue
            for lv in levels:
                pl = pull_b1(d / f"{lv}_B1" / f"{st}_tape.npz", int(r["B1"]))
                if pl:
                    for k, v in pl.items():
                        vals[g][lv][k].append(v)
    out = {}
    for g in GROUPS:
        out[g] = {}
        for lv in levels:
            v = vals[g][lv]
            out[g][lv] = {"n": len(v.get("xyz_0_1s", [])), **{f"median_{k}": (float(np.median(x)) if x else None) for k, x in sorted(v.items())}}
    return out


def x_of(pt: dict, levels) -> dict:
    """傾向の検定の横軸（当初の指標）：目標近傍の空把持での 1〜2 s 先の並進の追従度の中央値。"""
    return {lv: pt["near"][lv].get("median_xyz_1_2s") for lv in levels}


# ------------------------------------------------------------------ 組

def b1_rows(d: Path, seed: str, rows, fronts, levels):
    """分岐ロールアウトの組を作る（3 類型の分岐点のうち、levels の全設定の記録がそろったものだけ）。返り値は (行のリスト, 除いた理由ごとの数)。
    行の naive は基準ロールアウト、nB1 は naive_B1、Ze は E44b5_S6Ze（E44b5 で分岐し、閉じ始めから 1.0 s 以後の最初の推論で ZEROSb5 に
    切り替えた実行）の成否。steps は分岐点から終わりまでのステップ数。"""
    pr = {lv: {p["stem"]: p for p in F.collect_pairs(d, rows, fronts, "B1", lv)[0]} for lv in levels}
    nb = {p["stem"]: p for p in F.collect_pairs(d, rows, fronts, "B1", "naive")[0]}
    out, drop = [], Counter()
    for st, r in sorted(rows.items()):
        g = S4.group(r)
        if g not in GROUPS or r["cat"] == F.PRIOR_DROP:
            continue
        bad = next((lv for lv in levels if st not in pr[lv]), None)
        if bad is not None:
            drop[f"{bad}_invalid"] += 1
            continue
        p0 = pr[levels[0]][st]
        row = {"seed": seed, "stem": st, "group": g, "suite": r["suite"], "task": f"{r['suite']}_t{r['task_id']}", "dxy": r["dxy"],
               "naive": p0["y0"], "nB1": nb[st]["y1"] if st in nb else None, "cut": p0["cut"],
               "steps": {"naive": int(fronts[st]["n_steps"]) - p0["cut"]}}
        for lv in levels:
            row[lv] = pr[lv][st]["y1"]
            row["steps"][lv] = int(pr[lv][st]["arm_n_steps"]) - pr[lv][st]["cut"]
        row["Ze"] = S4.ze_of(d, st, int(r["B1"]), row[A])[0] if A in levels else None
        out.append(row)
    return out, dict(drop)


def through_rows(d: Path, plan, rows, fronts, levels):
    """フルロールアウトの組を作る（基準ロールアウトと levels の全設定の記録がそろい、ガイダンスが働く前の記録が基準ロールアウトと一致した試行だけ）。
    pick は運搬課題か、type はガイダンスなしと各設定の最初の失敗の類型。返り値は (行のリスト, 除いた理由ごとの数)。"""
    out, drop = [], Counter()
    for su, tid, k in plan:
        st = F.stem_of(su, tid, k)
        if st not in rows:
            drop["front_missing"] += 1
            continue
        y0 = fronts[st].get("success")
        if not isinstance(y0, bool):
            drop["front_success_missing"] += 1
            continue
        row = {"stem": st, "suite": su, "task": f"{su}_t{tid}", "pick": rows[st]["cat"] != F.NONPICK, "naive": y0,
               "type": {"naive": rows[st]["cat"]}}
        why = None
        for lv in levels:
            j = d / f"{lv}_T0" / f"{st}.json"
            if not j.exists():
                why = f"{lv}_missing"
                break
            m = F.read_json(j)
            if m.get("point") != "T0" or m.get("level") != lv or m.get("front_success") is not y0:
                why = f"{lv}_front_mismatch"
                break
            if m.get("prefix_identical") is not True:
                why = f"{lv}_prefix_not_identical"
                break
            if not isinstance(m.get("success"), bool):
                why = f"{lv}_success_missing"
                break
            row[lv] = m["success"]
            ff = m.get("failure")
            cat = F.NONPICK if not m.get("goal_targets") else F.NOFAIL if ff is None else F.type_of(ff)
            if cat == F.EMPTY:
                with np.load(d / f"{lv}_T0" / f"{st}.npz") as z:
                    dx = S4.d_xy({"failure": ff, "objects": m.get("objects"), "goal_targets": m.get("goal_targets")},
                                 {kk: z[kk] for kk in ("eef", "obj_pos")})
                cat = "非把持型（5 cm 未満）" if (dx is not None and dx < S4.NEAR) else "非把持型（5 cm 以上）"
            row["type"][lv] = cat
        if why:
            drop[why] += 1
            continue
        out.append(row)
    return out, dict(drop)


# ------------------------------------------------------------------ 統計

def trend_parts(rows, levels, x):
    """組ごとの、傾向のスコア統計量 U と分散 V への寄与を返す（main_analysis.score_trend と同じ式）。"""
    xs = np.array([x[lv] for lv in levels], float)
    xb, n = xs.mean(), len(levels)
    sxx = float(((xs - xb) ** 2).sum())
    U, V = np.zeros(len(rows)), np.zeros(len(rows))
    for i, r in enumerate(rows):
        y = np.array([bool(r[lv]) for lv in levels], float)
        m = y.sum()
        if 0 < m < n:
            U[i] = float((y * xs).sum() - m * xb)
            V[i] = float(m * (n - m) / (n * (n - 1)) * sxx)
    return U, V


def trend(rows, levels, x, undetermined: bool) -> dict:
    res = {"levels": list(levels), "x": {lv: x.get(lv) for lv in levels}, "n": len(rows), "want": "z < 0",
           "rate": {lv: (sum(bool(r[lv]) for r in rows) / len(rows) if rows else None) for lv in levels}}
    if not rows or any(x.get(lv) is None for lv in levels):
        return {**res, "z": None, "p": None, "slope": None, "undetermined": True, "direction_ok": False}
    U, V = trend_parts(rows, levels, x)
    Y = np.array([[bool(r[lv]) for lv in levels] for r in rows], float)
    z, p = MA.score_trend(Y, np.array([x[lv] for lv in levels], float))
    z2 = float(U.sum() / math.sqrt(V.sum())) if V.sum() > 0 else 0.0
    assert abs(z - z2) < 1e-9, (z, z2)
    return {**res, "z": z, "p": None if undetermined else p, "p_raw": p, "slope": float(U.sum() / V.sum()) if V.sum() > 0 else None,
            "informative_rows": int((V > 0).sum()), "undetermined": bool(undetermined), "direction_ok": bool(z < 0)}


def abc(rows, ref, lv):
    rr = [r for r in rows if r.get(ref) is not None and r.get(lv) is not None]
    a = sum(bool(r[ref]) and bool(r[lv]) for r in rr)
    b = sum(bool(r[ref]) and not r[lv] for r in rr)
    c = sum(bool(r[lv]) and not r[ref] for r in rr)
    return len(rr), a, b, c


def ratio_ci(rows, ref, lv) -> dict:
    """組での成功の比（lv ÷ ref）と、比の対数の Wald の 95 % 区間を返す。下限が MARGIN（0.75）を超えれば「許容内」、上限が下回れば「害あり」、
    ほかは「判定不能」。どちらかの成功が 0 なら a・b・c に 0.5 を足す。"""
    n, a, b, c = abc(rows, ref, lv)
    res = {"n": n, "both": a, f"only_{ref}": b, f"only_{lv}": c, "ratio": None, "ci95": None, "class": "判定不能", "added_half": False}
    if n == 0 or (a + b == 0 and a + c == 0):
        return res
    if a + b == 0 or a + c == 0:
        a, b, c = a + 0.5, b + 0.5, c + 0.5
        res["added_half"] = True
    rr = (a + c) / (a + b)
    se = math.sqrt((b + c) / ((a + b) * (a + c)))
    lo, hi = rr * math.exp(-Z95 * se), rr * math.exp(Z95 * se)
    res.update(ratio=rr, ci95=[lo, hi], **{"class": "許容内" if lo > MARGIN else "害あり" if hi < MARGIN else "判定不能"})
    return res


def range_sequence(rows, ref, seq) -> dict:
    """seq の順（範囲の短い設定から）に ratio_ci で分け、「許容内」でなくなった所で止める。最後に許容内だった設定も返す。"""
    out, stopped, last_ok = {}, False, None
    for lv in seq:
        if stopped:
            out[lv] = {"tested": False}
            continue
        r = ratio_ci(rows, ref, lv)
        out[lv] = {"tested": True, **r}
        if r["class"] == "許容内":
            last_ok = lv
        else:
            stopped = True
    return {"steps": out, "longest_within_margin": last_ok}


def _stat_vec(rows, kind, arg):
    """課題ごとに足し合わせられる量を返す（a 両方成功・b 前者だけ成功・c 後者だけ成功）。
    kind: diff（arg = (x, y)）→ [n, b, c]、ratio（arg = (ref, lv)）→ [a + b, a + c]、trend（arg = (levels, x)）→ [U, V]。"""
    if kind == "trend":
        U, V = trend_parts(rows, *arg)
        return np.array([U.sum(), V.sum()])
    n, a, b, c = abc(rows, *arg)
    return np.array([n, b, c], float) if kind == "diff" else np.array([a + b, a + c], float)


def _est(v, kind):
    v = np.atleast_2d(v).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "diff":
            return 100.0 * (v[:, 2] - v[:, 1]) / v[:, 0]
        return v[:, 1] / v[:, 0] if kind == "ratio" else v[:, 0] / v[:, 1]


def cluster(rows, kind, arg) -> dict:
    """課題を単位にした感度：課題を 1 つずつ除いた値の範囲と向き、課題を単位にしたブートストラップの 95 % 区間を返す。
    kind は diff（差、ポイント、y − x）・ratio（成功の比）・trend（傾き U / V。負なら追従度の大きい設定ほど成功が少ない）。"""
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    tasks = sorted(by)
    if len(tasks) < 2:
        return {"tasks": len(tasks), "leave_one_out": None, "boot_ci95": None}
    S = np.array([_stat_vec(by[t], kind, arg) for t in tasks])
    full = float(_est(S.sum(0), kind)[0])
    loo = {t: float(_est(S.sum(0) - S[i], kind)[0]) for i, t in enumerate(tasks)}
    ok = [v for v in loo.values() if math.isfinite(v)]
    null = 1.0 if kind == "ratio" else 0.0
    same = None if not (ok and math.isfinite(full)) else bool(all((v - null) * (full - null) > 0 for v in ok))
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(tasks), size=(N_BOOT, len(tasks)))
    est = _est(S[idx].sum(1), kind)
    fin = est[np.isfinite(est)]
    ci = [float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))] if len(fin) else None
    return {"tasks": len(tasks), "estimate": full, "leave_one_out_range": [min(ok), max(ok)] if ok else None,
            "leave_one_out_same_direction": same, "boot_ci95": ci, "boot_nonfinite": int(N_BOOT - len(fin)),
            "largest_task_share": max(len(v) for v in by.values()) / len(rows)}


def time_curve(rows, arms) -> dict:
    """条件ごとに、分岐点からのステップ数（TIME_GRID）までの累積の成功の割合と、成功した試行のステップ数の中央値を求める。"""
    out = {}
    for c in arms:
        rr = [r for r in rows if r.get(c) is not None]
        t = [r["steps"][c] for r in rr if r[c]]
        out[c] = {"n": len(rr), "success": len(t), "median_steps_of_success": float(np.median(t)) if t else None,
                  "cum_success": {str(g): (sum(1 for v in t if v <= g) / len(rr) if rr else None) for g in TIME_GRID}}
    return out


def by_task_table(rows, arms) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    return {t: {"n": len(v), **{c: sum(bool(r[c]) for r in v if r.get(c) is not None) for c in arms}} for t, v in sorted(by.items())}


# ------------------------------------------------------------------ 予測
# ZEROSb5 と E44b5 の、目標近傍の空把持での成功の比（設定 ÷ ガイダンスなし）を定数で与え、ほかの 7 設定の比を予測する。
#   π0.5：種 3000〜5000 の 75 組（成功はガイダンスなし 37、ZEROSb5 42、E44b5 19）→ 42 ÷ 37、19 ÷ 37
#   SmolVLA：種 3000 の 174 組（成功はガイダンスなし 38、ZEROSb5 36、E44b5 19）→ 36 ÷ 38、19 ÷ 38
ANCHORS = {"pi05": {Z0: 42 / 37, A: 19 / 37}, "sv": {Z0: 36 / 38, A: 19 / 38}}
# 範囲の規則：成功の比はガイダンスの掛かるステップ数 h（execution_horizon）で決まるとする予測。
# ZEROSb5 は推論遅延の区間の 4、次元ごとに範囲が違う H44b5・R44b5 は 44 とする。
H_ROWS = {Z0: 4, A: 44, "E10b5": 10, "E20b5": 20, "E30b5": 30, "E44b1": 44, "E10Lb10": 10, "H44b5": 44, "R44b5": 44}


def predictions(model: str, x: dict) -> dict:
    """ほかの 7 設定の成功の比を、ANCHORS の 2 点（ZEROSb5・E44b5）を通る直線で予測する。横軸を当初の指標 x にしたもの（pull_rule、
    追従度の規則）と、ガイダンス範囲のステップ数 h にしたもの（range_rule、範囲の規則）。"""
    r0, r1 = ANCHORS[model][Z0], ANCHORS[model][A]
    out = {}
    for lv in NEW:
        pull = None if None in (x.get(lv), x.get(Z0), x.get(A)) or x[A] == x[Z0] else r0 + (r1 - r0) * (x[lv] - x[Z0]) / (x[A] - x[Z0])
        rng = r0 + (r1 - r0) * (H_ROWS[lv] - H_ROWS[Z0]) / (H_ROWS[A] - H_ROWS[Z0])
        out[lv] = {"pull_rule": pull, "range_rule": rng}
    return out


def predict_test(near, pred: dict) -> dict:
    """2 つの規則の二乗誤差の和の差 delta（範囲の規則 − 追従度の規則）を求める。観測は目標近傍の空把持の組での成功の比（設定 ÷ ガイダンスなし）。
    95 % 区間と両側の p は、課題を単位にしたブートストラップ（予測はそのままで、観測だけ引き直す）から求める。"""
    lv = [k for k in NEW if pred[k]["pull_rule"] is not None]
    res = {"levels": lv, "anchors": None, "want": "delta > 0（範囲の規則の誤差 − 引き戻しの規則の誤差）"}
    if len(lv) != len(NEW) or not near:
        return {**res, "p": None, "undetermined": True, "direction_ok": False}
    by = defaultdict(list)
    for r in near:
        by[r["task"]].append(r)
    tasks = sorted(by)
    S = np.array([[_stat_vec(by[t], "ratio", ("naive", k)) for k in lv] for t in tasks])   # (課題, 設定, [ガイダンスなしの成功数, 設定の成功数])
    pp = np.array([pred[k]["pull_rule"] for k in lv])
    pr = np.array([pred[k]["range_rule"] for k in lv])

    def delta(tot):
        with np.errstate(divide="ignore", invalid="ignore"):
            obs = tot[..., 1] / tot[..., 0]
        return ((obs - pr) ** 2).sum(-1) - ((obs - pp) ** 2).sum(-1), obs
    d0, obs0 = delta(S.sum(0))
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(tasks), size=(N_BOOT, len(tasks)))
    db, _ = delta(S[idx].sum(1))
    db = db[np.isfinite(db)]
    p = min(1.0, 2 * min((db <= 0).mean(), (db >= 0).mean())) if len(db) else None
    p = None if p is None else max(p, 1.0 / N_BOOT)
    ci = {k: ratio_ci(near, "naive", k) for k in lv}
    return {**res, "observed": dict(zip(lv, map(float, obs0))), "pred": {k: pred[k] for k in lv}, "delta": float(d0),
            "sse_pull_rule": float(((obs0 - pp) ** 2).sum()), "sse_range_rule": float(((obs0 - pr) ** 2).sum()),
            "boot_ci95": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))] if len(db) else None,
            "boot_n": int(len(db)), "p": p, "undetermined": p is None, "direction_ok": bool(d0 > 0),
            "pull_rule_inside_ci95": {k: (ci[k]["ci95"] is not None and ci[k]["ci95"][0] <= pred[k]["pull_rule"] <= ci[k]["ci95"][1]) for k in lv},
            "abs_err_pull_rule": {k: abs(float(o) - pred[k]["pull_rule"]) for k, o in zip(lv, obs0)},
            "abs_err_range_rule": {k: abs(float(o) - pred[k]["range_rule"]) for k, o in zip(lv, obs0)}}


def model_block(b1, x, levels, new_seeds, model="") -> dict:
    """1 つの方策の分岐ロールアウトをまとめる：目標近傍の空把持での 3 つの検定（x との傾向、R44b5 対 H44b5、E44b1 対 E44b5）と予測の比べ、
    ガイダンスなしとの成功の比（no_harm）、課題を単位にした感度、類型ごとの成功率・成功までのステップ数・課題ごとの表。"""
    near = [r for r in b1 if r["group"] == "near"]
    n_ok = sum(bool(r["naive"]) for r in near)
    und = n_ok < MIN_RECOV
    new_lv = tuple(lv for lv in NEW if lv in levels)
    res = {"near_pairs": len(near), "near_naive_success": n_ok, "hyp": {}, "sensitivity": {}, "describe": {}}
    if len(new_lv) == len(NEW):
        tr = trend(near, new_lv, x, und)
        hr = S4.mcn(S4.compare(near, "H44b5", "R44b5"), "H44b5", "R44b5", False, min_recov_on=n_ok)
        e1 = S4.mcn(S4.compare(near, A, "E44b1"), A, "E44b1", True, min_recov_on=n_ok)
        res["hyp"] = {"trend": tr, "R_lt_H": hr, "E44b1_gt_E44b5": e1}
        nw = [r for r in near if r["seed"] in new_seeds]
        if model in ANCHORS:
            pd = predictions(model, x)
            pt = predict_test(near, pd)
            pt["anchors"] = {k: float(v) for k, v in ANCHORS[model].items()}
            if und:
                pt.update(p=None, undetermined=True)
            res["hyp"]["predict"] = pt
            res["sensitivity"]["predict_new_seeds_only"] = predict_test(nw, pd)
        res["sensitivity"] = {**res["sensitivity"],
            "cluster_trend": cluster(near, "trend", (new_lv, x)),
            "cluster_R_minus_H": cluster(near, "diff", ("H44b5", "R44b5")),
            "cluster_E44b1_minus_E44b5": cluster(near, "diff", (A, "E44b1")),
            "new_seeds_only_E44b1_vs_E44b5": {"seeds": list(new_seeds), **S4.compare(nw, A, "E44b1")},
            "new_seeds_only_trend": trend(nw, new_lv, x, False),
            "trend_all_levels_descriptive": trend(near, levels, x, False)}
    seq = tuple(lv for lv in RANGE_SEQ if lv in levels)
    res["no_harm"] = {"margin": MARGIN, "reference": "naive", "range_sequence": range_sequence(near, "naive", seq),
                      "all_levels_descriptive": {lv: ratio_ci(near, "naive", lv) for lv in levels},
                      "reference_Z0_descriptive": {lv: ratio_ci(near, Z0, lv) for lv in levels if lv != Z0} if Z0 in levels else None,
                      "cluster_ratio": {lv: cluster(near, "ratio", ("naive", lv)) for lv in levels}}
    arms = ("naive",) + tuple(levels)
    for g in GROUPS:
        rr = [r for r in b1 if r["group"] == g]
        if not rr:
            res["describe"][g] = {"n": 0}
            continue
        res["describe"][g] = {"n": len(rr), "rate": S4.rates(rr, arms + ("Ze", "nB1")),
                              "minus_naive": {lv: S4.compare(rr, "naive", lv) for lv in levels},
                              "nB1_vs_front_noise_floor": S4.compare(rr, "naive", "nB1")}
    res["describe"]["near_line"] = {lv: {"x": x.get(lv), "ratio": ratio_ci(near, "naive", lv)["ratio"],
                                         "line": None if x.get(lv) is None else LINE[0] + LINE[1] * x[lv]} for lv in levels}
    res["describe"]["near_time_to_success"] = time_curve(near, arms)
    res["describe"]["near_by_task"] = by_task_table(near, arms)
    res["describe"]["near_by_suite"] = {su: {"n": len(v), **{c: sum(bool(r[c]) for r in v) for c in arms}}
                                        for su in SUITES for v in [[r for r in near if r["suite"] == su]] if v}
    return res


def through_block(rows) -> dict:
    pick = [r for r in rows if r["pick"]]
    cmp = S4.compare(pick, "naive", A)
    hyp = S4.mcn(cmp, "naive", A, False)
    arms = ("naive",) + THROUGH
    return {"pairs_all": len(rows), "pairs_pick": len(pick), "hyp": hyp,
            "rate_pick": S4.rates(pick, arms), "rate_all": S4.rates(rows, arms),
            "minus_naive_pick": {lv: S4.compare(pick, "naive", lv) for lv in THROUGH},
            "ratio_pick": {lv: ratio_ci(pick, "naive", lv) for lv in THROUGH},
            "cluster_A_minus_naive": cluster(pick, "diff", ("naive", A)),
            "first_failure_types_pick": {c: dict(Counter(r["type"][c] for r in pick)) for c in arms},
            "by_suite_pick": {su: {"n": len(v), **{c: sum(bool(r[c]) for r in v) for c in arms}}
                              for su in SUITES for v in [[r for r in pick if r["suite"] == su]] if v}}


def lim2_block(d2: Path, d1: Path, levels) -> dict:
    """上限のステップ数を 2 倍にして実行し直した記録（d2）で、元の上限（d1 の基準ロールアウトの max_steps）までの成功と 2 倍までの成功を
    類型ごとに数え、ガイダンスなしと比べる。"""
    stems = [x.strip() for x in (d2 / "stems_b1.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    plan = []
    for st in stems:
        su, rest = st.rsplit("_t", 1)
        tid, k = rest.split("_k")
        plan.append((su, int(tid), int(k)))
    rows, miss, fronts = S4.type_rows(d2, plan, outcome=True)
    pr = {lv: {p["stem"]: p for p in F.collect_pairs(d2, rows, fronts, "B1", lv)[0]} for lv in levels}
    out, drop = [], Counter()
    for st, r in sorted(rows.items()):
        g = S4.group(r)
        if g not in GROUPS or r["cat"] == F.PRIOR_DROP:
            continue
        if any(st not in pr[lv] for lv in levels):
            drop["arm_invalid"] += 1
            continue
        m1 = F.read_json(d1 / "front" / f"{st}.json")
        lim1 = int(m1["max_steps"])
        row = {"stem": st, "group": g, "task": f"{r['suite']}_t{r['task_id']}", "limit1": lim1, "limit2": int(fronts[st]["max_steps"]),
               "naive_x2": fronts[st]["success"], "naive_x1": bool(fronts[st]["success"] and fronts[st]["n_steps"] <= lim1)}
        for lv in levels:
            p = pr[lv][st]
            row[f"{lv}_x2"] = p["y1"]
            row[f"{lv}_x1"] = bool(p["y1"] and p["arm_n_steps"] <= lim1)
        out.append(row)
    res = {"stems": len(stems), "front_missing": miss, "excluded": dict(drop), "pairs": dict(Counter(r["group"] for r in out))}
    for g in GROUPS:
        rr = [r for r in out if r["group"] == g]
        if not rr:
            continue
        res[g] = {"n": len(rr)}
        for tag in ("x1", "x2"):
            res[g][tag] = {"rate": S4.rates(rr, tuple(f"{c}_{tag}" for c in ("naive",) + tuple(levels))),
                           **{f"{lv}_vs_naive": {**S4.compare(rr, f"naive_{tag}", f"{lv}_{tag}"),
                                                 "ratio": ratio_ci(rr, f"naive_{tag}", f"{lv}_{tag}")} for lv in levels}}
    return res


def holm_family(fam: dict) -> dict:
    ps = {k: (1.0 if v.get("p") is None else v["p"]) for k, v in fam.items()}
    rej = MA.holm(ps, ALPHA)
    for k, v in fam.items():
        v["p_for_holm"] = ps[k]
        v["holm_threshold"] = MA.holm_threshold(ps, ALPHA, k)
        v["verdict"] = S4.verdict(v, rej[k])
    return {**fam, "holm_0.05": rej, "members": sorted(fam)}


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def count_json(p: Path) -> int:
    return sum(1 for _ in p.glob("*.json")) if p.exists() else 0


def selftest() -> int:
    rng = np.random.default_rng(1)
    lv = ("L1", "L2", "L3", "L4")
    x = {"L1": 0.0, "L2": 0.1, "L3": 0.3, "L4": 0.5}
    rows = []
    for i in range(400):
        base = rng.random() < 0.5
        r = {"task": f"t{i % 8}", "seed": "1", "naive": bool(base), "steps": {}}
        for k in lv:
            r[k] = bool(base and rng.random() < (1.0 - 1.2 * x[k]))
        rows.append(r)
    t = trend(rows, lv, x, False)
    assert t["z"] < -3 and t["p"] < 0.01 and t["direction_ok"], t
    c = cluster(rows, "trend", (lv, x))
    assert c["estimate"] < 0 and c["boot_ci95"][1] < 0 and c["leave_one_out_same_direction"], c
    n, a, b, cc = abc(rows, "naive", "L1")
    r1, r4 = ratio_ci(rows, "naive", "L1"), ratio_ci(rows, "naive", "L4")
    assert r1["class"] == "許容内" and abs(r1["ratio"] - 1.0) < 1e-12 and b == 0, r1
    assert r4["class"] == "害あり" and r4["ratio"] < 0.6, r4
    # 手計算：a = 30, b = 10, c = 5 → 比 35 ÷ 40 = 0.875、se = sqrt(15 / (40 × 35))
    hand = [{"task": "t", "naive": True, "L": True}] * 30 + [{"task": "t", "naive": True, "L": False}] * 10 + [{"task": "t", "naive": False, "L": True}] * 5 \
        + [{"task": "t", "naive": False, "L": False}] * 55
    h = ratio_ci(hand, "naive", "L")
    se = math.sqrt(15 / (40 * 35))
    assert abs(h["ratio"] - 0.875) < 1e-12 and abs(h["ci95"][0] - 0.875 * math.exp(-Z95 * se)) < 1e-12 and h["class"] == "判定不能", h
    z0 = ratio_ci([{"task": "t", "naive": True, "L": False}] * 20, "naive", "L")
    assert z0["added_half"] and z0["class"] == "害あり", z0
    s = range_sequence(rows, "naive", lv)
    assert s["steps"]["L1"]["tested"] and s["longest_within_margin"] in ("L1", "L2") and not s["steps"]["L4"].get("tested", False), s
    d = cluster(rows, "diff", ("L1", "L4"))
    assert d["estimate"] < 0 and d["boot_ci95"][1] < 0, d
    # 予測：観測が追従度の規則どおりなら delta > 0 になる。課題 40、組 1,200（ガイダンスなしの成功 600）
    xs = {Z0: 0.03, A: 0.39, "E10b5": 0.05, "E20b5": 0.12, "E30b5": 0.25, "E44b1": 0.02, "E10Lb10": 0.08, "H44b5": 0.03, "R44b5": 0.38}
    pdx = predictions("pi05", xs)
    assert abs(pdx["E44b1"]["range_rule"] - ANCHORS["pi05"][A]) < 1e-12 and abs(pdx["R44b5"]["pull_rule"] - (ANCHORS["pi05"][Z0] + (ANCHORS["pi05"][A] - ANCHORS["pi05"][Z0]) * 0.35 / 0.36)) < 1e-12
    rows2 = []
    for i in range(1200):
        r = {"task": f"t{i % 40}", "naive": i % 2 == 0}
        for k in NEW:
            q = min(max(pdx[k]["pull_rule"], 0.0), 1.0)
            r[k] = bool(r["naive"] and rng.random() < q)
        rows2.append(r)
    pt = predict_test(rows2, pdx)
    assert pt["delta"] > 0 and pt["p"] < 0.01 and pt["direction_ok"], pt
    fam = holm_family({"a": {"p": 0.001, "direction_ok": True}, "b": {"p": 0.03, "direction_ok": True}, "c": {"p": None, "undetermined": True}})
    assert fam["a"]["verdict"] == "支持" and fam["b"]["verdict"] == "支持されない" and fam["c"]["verdict"] == "判定不能", fam
    print("selftest ok")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dev", action="store_true", help="開発用：記録のそろいと s8_types.json の x との一致を確かめず、フルロールアウトとステップ数の上限 2 倍の記録を読まない")
    ap.add_argument("--models", default="pi05,sv")
    ap.add_argument("--dirs", default="", help="開発用：読む置き場所（, 区切り。--models は 1 つ）")
    ap.add_argument("--levels", default=",".join(LEVELS), help="開発用：分岐点（B1）からの分岐ロールアウトの設定（, 区切り）")
    ap.add_argument("--out", default="", help="開発用：出力の置き場所")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    levels = tuple(x for x in a.levels.split(",") if x)
    models = [m for m in a.models.split(",") if m]
    dev = a.dev
    if (a.dirs or a.out or levels != LEVELS or models != ["pi05", "sv"]) and not dev:
        raise SystemExit("--dirs・--levels・--models・--out は --dev（開発用）のときだけ")
    plan = F.make_plan(list(SUITES), TASKS, INITS)
    full = not a.counts_only
    out_dir = Path(a.out) if a.out else LIB_OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"script": "s8_analysis.py", "sha256": {n: sha(HERE / n) for n in DEPS}, "argv": sys.argv[1:] if argv is None else argv,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "dev": dev, "levels": list(levels), "plan_per_dir": len(plan), "models": {}}
    loaded, incomplete = {}, []
    for mname in models:
        cfg = MODELS[mname]
        dirs = [LIB_OUT / x for x in (a.dirs.split(",") if a.dirs else cfg["dirs"])]
        blk = {"dirs": {}}
        dr = []
        for d in dirs:
            if not (d / "front").exists():
                incomplete.append(f"{d.name}: front なし")
                continue
            rows, miss, fronts = S4.type_rows(d, plan, outcome=full)
            arms = {lv: count_json(d / f"{lv}_B1") for lv in levels + ("naive",)}
            blk["dirs"][d.name] = {"front_present": len(rows), "missing": miss, "counts": S4.counts(rows), "arm_json": arms,
                                   "near_by_task": dict(Counter(f"{r['suite']}_t{r['task_id']}" for r in rows.values() if S4.group(r) == "near"))}
            if len(rows) != len(plan) or miss:
                incomplete.append(f"{d.name}: front {len(rows)}/{len(plan)}")
            incomplete += [f"{d.name}: {lv}_B1 {n}/{len(plan)}" for lv, n in arms.items() if n != len(plan)]
            dr.append((d, rows))
            loaded[d] = (rows, fronts)
        blk["counts_total"] = {k: sum(v["counts"][k] for v in blk["dirs"].values()) for k in ("near_B1", "far_B1", "held_B1")}
        blk["pull"] = pull_table(dr, levels)
        blk["x"] = x_of(blk["pull"], levels)
        if not dev:
            td = LIB_OUT / cfg["through"]
            blk["through_json"] = {lv: count_json(td / f"{lv}_T0") for lv in THROUGH}
            incomplete += [f"{td.name}: {lv}_T0 {n}/{len(plan)}" for lv, n in blk["through_json"].items() if n != len(plan)]
            if cfg["lim2"]:
                d2 = LIB_OUT / cfg["lim2"][0]
                sf = d2 / "stems_b1.txt"
                ns = len([x for x in sf.read_text(encoding="utf-8").splitlines() if x.strip()]) if sf.exists() else None
                blk["lim2_json"] = {"stems": ns, "front": count_json(d2 / "front"), **{lv: count_json(d2 / f"{lv}_B1") for lv in LIM2 + ("naive",)}}
                incomplete += [f"{d2.name}: {k} {n}/{ns}" for k, n in blk["lim2_json"].items() if k != "stems" and (ns is None or n != ns)]
        res["models"][mname] = blk
    res["incomplete"] = incomplete
    if a.counts_only:
        res["pull_fixed"] = {m: res["models"][m]["x"] for m in models}
        (out_dir / "s8_types.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
        show = {m: {"dirs": {k: {"counts": v["counts"], "arm_json": v["arm_json"]} for k, v in b["dirs"].items()},
                    "counts_total": b["counts_total"], "pull": b["pull"], "x": b["x"],
                    **{k: b[k] for k in ("through_json", "lim2_json") if k in b}} for m, b in res["models"].items()}
        print(json.dumps({"models": show, "incomplete": incomplete}, ensure_ascii=False, indent=1, default=float)[:30000])
        return 0
    if not dev:
        if incomplete:
            raise SystemExit(f"STOP: 記録がそろっていない: {incomplete}")
        fx = out_dir / "s8_types.json"
        if not fx.exists():
            raise SystemExit("STOP: 先に --counts-only を実行して、当初の指標 x を outputs/libero/s8_types.json に書く")
        fixed = json.loads(fx.read_text(encoding="utf-8"))
        if fixed.get("incomplete"):
            raise SystemExit("STOP: s8_types.json は記録がそろう前のもの。--counts-only をやり直す")
        for m in models:
            for lv in levels:
                v0, v1 = fixed["pull_fixed"][m][lv], res["models"][m]["x"][lv]
                if v0 is None or v1 is None or abs(v0 - v1) > 1e-9:
                    raise SystemExit(f"STOP: s8_types.json の x と合わない: {m} {lv} {v0} {v1}")
        res["pull_fixed_matches"] = True
    fam, famT, famP, all_b1 = {}, {}, {}, []
    names = {"pi05": ("S8a", "S8c", "S8e", "S8g", "S8i"), "sv": ("S8b", "S8d", "S8f", "S8h", "S8j")}
    for mname in models:
        cfg, blk = MODELS[mname], res["models"][mname]
        b1 = []
        for d, (rows, fronts) in loaded.items():
            if d.name not in blk["dirs"]:
                continue
            r1, dr1 = b1_rows(d, d.name.rsplit("_", 1)[-1], rows, fronts, levels)
            blk["dirs"][d.name].update(b1_pairs=dict(Counter(r["group"] for r in r1)), b1_excluded=dr1)
            b1 += r1
        all_b1 += b1
        mb = model_block(b1, blk["x"], levels, cfg["new_seeds"], mname)
        blk["b1"] = mb
        if mb["hyp"]:
            fam[names[mname][0]] = mb["hyp"]["trend"]
            fam[names[mname][1]] = mb["hyp"]["R_lt_H"]
            fam[names[mname][2]] = mb["hyp"]["E44b1_gt_E44b5"]
            if "predict" in mb["hyp"]:
                famP[names[mname][4]] = mb["hyp"]["predict"]
        if not dev:
            td = LIB_OUT / cfg["through"]
            rows, fronts = loaded[td]
            tr, drt = through_rows(td, plan, rows, fronts, THROUGH)
            blk["through"] = {"dir": td.name, "excluded": drt, **through_block(tr)}
            famT[names[mname][3]] = blk["through"]["hyp"]
            if cfg["lim2"]:
                blk["lim2"] = lim2_block(LIB_OUT / cfg["lim2"][0], LIB_OUT / cfg["lim2"][1], LIM2)
    if fam:
        res["family_S8"] = holm_family(fam)
    if famT:
        res["family_S8T"] = holm_family(famT)
    if famP:
        res["family_S8P"] = holm_family(famP)
    held = [r for r in all_b1 if r["group"] == "held"]          # 把持後停止は件数が少ないので、2 方策を合わせた値も出す
    res["held_pooled"] = {"n": len(held), "rate": S4.rates(held, ("naive",) + tuple(levels)),
                          "minus_naive": {lv: S4.compare(held, "naive", lv) for lv in levels}}
    (out_dir / "s8_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    show = {k: res[k] for k in ("family_S8", "family_S8T", "family_S8P") if k in res}
    show["no_harm"] = {m: res["models"][m]["b1"]["no_harm"]["range_sequence"] for m in models}
    print(json.dumps(show, ensure_ascii=False, indent=1, default=float)[:30000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
