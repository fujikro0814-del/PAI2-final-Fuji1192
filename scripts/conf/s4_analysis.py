"""π0.5 の LIBERO の分岐ロールアウトを読み、失敗の類型の群ごとに、ガイダンスなしと設定の成否を対で比べる。

ほかのスクリプトが使う関数：type_rows（失敗の類型の表に、空把持の手先と目標の距離・計画の種類を足す）、group（near＝目標近傍の空把持、
far＝目標から離れた空把持、held＝把持後停止、other_obj＝別の物体を握った）、counts、compare（同じ試行の 2 条件の対応のある比較）、
rates（成功率と Wilson の区間）、mcn・verdict（McNemar の正確検定の判定）、plan_kind・plan_shares（前チャンクと新しいチャンクの計画の比べ）。

読む記録：outputs/libero/s4_pi05_<シード>/front（基準ロールアウト）、E44b5_B1・ZEROSb5_B1・naive_B1（分岐点 B1 からの分岐ロールアウト）、
E44b5_BO、E44b5_S6Ze（E44b5 の分岐ロールアウトと同じ経過から、閉じ始め c の 1.0 s 後以後の最初の推論で ZEROSb5 に切り替えたもの）。
near・held・BO の試行の数が NEED_NEAR・NEED_FAMILY に届くまで、シード 3000〜7000 のフォルダを順に足す。
near でのガイダンスなし対 E44b5 と E44b5 対 E44b5_S6Ze の McNemar の正確検定、n* で閉じたままか・距離の群による成功の失い方の
Fisher の正確検定などを Holm 法で調整し（出力の family_S4）、記述（describe）とともに outputs/libero/s4_analysis.json に書く。

  python scripts\\conf\\s4_analysis.py --counts-only   類型・分岐点・計画の種類の数だけを s4_types.json に書く（成否は読まない）
  python scripts\\conf\\s4_analysis.py"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import famL_analysis as F  # noqa: E402  失敗の類型の表、B1・BO の対
import main_analysis as MA  # noqa: E402  McNemar・Newcombe・Holm
import s2_analysis as S2  # noqa: E402  n*・閉じたままか・閉じたままが続いた時間・追従度

LIB_OUT = ROOT / "outputs" / "libero"
SEED_DIRS = ("s4_pi05_3000", "s4_pi05_4000", "s4_pi05_5000", "s4_pi05_6000", "s4_pi05_7000")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TASKS, INITS = "0-9", "0-49"
NEAR = 0.05
NEED_NEAR, NEED_FAMILY = 60, 20
ROWS, S, HZ, ROT = 20, 6, 20.0, (3, 4, 5)
WIN_STEPS = 60
LIFT = 0.2
MIN_RECOV, MIN_CELL, MIN_DISC = 10, 5, 8
ALPHA = 0.05
KEY_TASK = "libero_10_t2"
ARMS_B1 = {"A": "E44b5", "Z0": "ZEROSb5", "nB1": "naive"}
ZE_DIR = "E44b5_S6Ze"
FAM_M = LIB_OUT / "famM"
DEPS = ("s4_analysis.py", "famL_analysis.py", "main_analysis.py", "s2_analysis.py", "famM_confirm.py")


# ------------------------------------------------------------------ 基準ロールアウトの記録だけから求める量

def d_xy(row, arrs) -> float | None:
    """閉じ始め c の次のステップでの、手先と目標の物体（複数なら近い方）の根元の水平距離（m）。"""
    ff = row["failure"]
    names, tg = row["objects"] or [], row["goal_targets"] or []
    idx = [names.index(n) for n in tg if n in names]
    if ff is None or not idx:
        return None
    k = min(int(ff["c"]) + 1, len(arrs["eef"]) - 1)
    eef, pos = arrs["eef"][k], arrs["obj_pos"][k]
    return float(min(np.hypot(*(eef[:2] - pos[i, :2])) for i in idx))


def first_open(c):
    i = np.nonzero(np.asarray(c)[:, 6] < 0)[0]
    return int(i[0]) if len(i) else None


def onset_row(c, thr=LIFT):
    i = np.nonzero(np.cumsum(np.asarray(c, float)[:, 2]) >= thr)[0]
    return int(i[0]) if len(i) else None


def opens_plan(c) -> bool:
    return int((np.asarray(c)[:ROWS, 6] < 0).sum()) >= ROWS / 2


def plan_kind(post, k_obs, b) -> list[str]:
    """推論ごとのチャンク post で、推論 b（B1）から観測の時刻が 3 s（WIN_STEPS）以内の各推論 j について、前チャンクの未実行部分 p と
    新しいチャンク u の計画を比べる。計画は最初の 1 s（20 ステップ）の半分以上でグリッパを開けば「開く」、そうでなければ「閉じたまま」。
    返り値は推論ごとの replace（計画が変わった）・postpone（同じ計画で、始まりのステップが u の方が遅い）・other の一覧。始まりは、開く計画では最初に開くステップ、
    閉じたままの計画では z の指令の累計が LIFT（0.2。OSC の指令の倍率 0.05 m で 1 cm）に達するステップ。"""
    out = []
    if b is None or b >= len(post):
        return out
    for j in range(max(b, 1), len(post)):
        if k_obs[j] - k_obs[b] > WIN_STEPS:
            break
        if not (np.isfinite(post[j]).all() and np.isfinite(post[j - 1]).all()):
            continue
        sh = int(k_obs[j] - k_obs[j - 1])
        p, u = post[j - 1].astype(float)[sh:], post[j].astype(float)
        if len(p) < ROWS:
            continue
        tp, tu = opens_plan(p), opens_plan(u)
        if tp != tu:
            out.append("replace")
            continue
        ep, eu = (first_open(p), first_open(u)) if tu else (onset_row(p), onset_row(u))
        out.append("postpone" if (ep is not None and eu is not None and eu > ep) else "other")
    return out


def type_rows(d: Path, plan, outcome: bool):
    """famL_analysis.types_table の類型の表の各行に、空把持の手先と目標の水平距離（dxy）・5 cm 未満か（near）・計画の種類（plan_kinds）を足す。
    outcome=False なら成否を持たない。"""
    rows, miss, fronts = F.types_table(d, plan, outcome=outcome)
    for st, r in rows.items():
        r["near"] = r["dxy"] = None
        r["plan_kinds"] = []
        if r["cat"] not in (F.EMPTY, F.HELD):
            continue
        with np.load(d / "front" / f"{st}.npz") as z:
            arrs = {k: z[k] for k in ("eef", "obj_pos")}
        if r["cat"] == F.EMPTY:
            r["dxy"] = d_xy(r, arrs)
            r["near"] = r["dxy"] is not None and r["dxy"] < NEAR
        tp = d / "front" / f"{st}_tape.npz"
        if r["B1"] is not None and r["recompute_ok"] and tp.exists():
            with np.load(tp) as z:
                r["plan_kinds"] = plan_kind(z["post"], z["k_obs"], int(r["B1"]))
    return rows, miss, fronts


def group(r) -> str | None:
    """解析の群を返す：near（目標近傍の空把持、5 cm 未満）・far（目標から離れた空把持）・held（把持後停止）・other_obj（別の物体を握った）。
    分岐点 B1 がないか、類型の計算し直しが一致しなければ None。"""
    if r["B1"] is None or not r["recompute_ok"]:
        return None
    if r["cat"] == F.EMPTY:
        return "near" if r["near"] else "far"
    return {F.HELD: "held", F.OTHER_OBJ: "other_obj"}.get(r["cat"])


def counts(rows) -> dict:
    g = Counter(group(r) for r in rows.values())
    return {"near_B1": g.get("near", 0), "far_B1": g.get("far", 0), "held_B1": g.get("held", 0), "other_obj_B1": g.get("other_obj", 0),
            "BO": sum(1 for r in rows.values() if r["BO"] is not None and r["recompute_ok"] and r["cat"] != F.NONPICK),
            "recompute_mismatch": sum(1 for r in rows.values() if not r["recompute_ok"])}


def plan_shares(rows) -> dict:
    out = {}
    for gname in ("near", "held"):
        ks = [k for r in rows if group(r) == gname for k in r["plan_kinds"]]
        n = len(ks)
        c = Counter(ks)
        rep, post = (c["replace"] / n if n else None), (c["postpone"] / n if n else None)
        pred = "A で減る" if (rep is not None and rep > 0.5) else "A で増える" if (post is not None and post > 0.5) else None
        out[gname] = {"trials": sum(1 for r in rows if group(r) == gname), "pairs": n, "replace": c["replace"], "postpone": c["postpone"],
                      "other": c["other"], "replace_share": rep, "postpone_share": post, "prediction": pred}
    return out


# ------------------------------------------------------------------ 対

def ze_of(d: Path, st: str, b1: int, yA: bool):
    """E44b5_S6Ze（途中で ZEROSb5 に切り替えた分岐ロールアウト）の成否、除く理由、切り替えの前に終わったかを返す。
    切り替えの前に終わった試行の成否は E44b5 と同じとする。"""
    j = d / ZE_DIR / f"{st}.json"
    if not j.exists():
        return None, "Ze_missing", False
    m = F.read_json(j)
    if m.get("reason") == "ended_before_switch":
        return yA, None, True
    if m.get("branch_at") != b1 or m.get("A_prefix_identical") is not True:
        return None, "Ze_branch_or_A_prefix", False
    if m.get("prefix_identical_to_A") is not True or m.get("replayed_chunks_same_as_A") is not True:
        return None, "Ze_prefix_not_identical_to_A", False
    if not isinstance(m.get("success"), bool) or not (d / ZE_DIR / f"{st}.npz").exists():
        return None, "Ze_success_or_arrays_missing", False
    return m["success"], None, False


def b1_rows(d: Path, seed: str, rows, fronts):
    pr = {k: {p["stem"]: p for p in F.collect_pairs(d, rows, fronts, "B1", lv)[0]} for k, lv in ARMS_B1.items()}
    out, drop, ended = [], Counter(), 0
    for st, r in sorted(rows.items()):
        gname = group(r)
        if gname is None or r["cat"] == F.PRIOR_DROP:
            continue
        if st not in pr["A"]:
            drop["A_invalid"] += 1
            continue
        if st not in pr["Z0"]:
            drop["Z0_invalid"] += 1
            continue
        yA = pr["A"][st]["y1"]
        ze, why, end = ze_of(d, st, int(r["B1"]), yA)
        if why:
            drop[why] += 1
            continue
        ended += int(end)
        su, tid = r["suite"], r["task_id"]
        row = {"seed": seed, "stem": st, "group": gname, "suite": su, "task": f"{su}_t{tid}", "dxy": r["dxy"],
               "naive": pr["A"][st]["y0"], "A": yA, "Z0": pr["Z0"][st]["y1"], "Ze": ze,
               "nB1": pr["nB1"][st]["y1"] if st in pr["nB1"] else None}
        tp = d / "E44b5_B1" / f"{st}_tape.npz"
        with np.load(tp) as z:
            if "shadow_post" in z.files:
                row.update(S2.measures(z["post"], z["shadow_post"], z["k_obs"], int(r["B1"]), ROWS, S, HZ, ROT))
            else:
                row["n_star"] = "shadow_missing"
        out.append(row)
    return out, dict(drop), ended


def bo_rows(d: Path, seed: str, rows, fronts):
    ps, excl = F.collect_bo(d, rows, fronts, "E44b5")
    return [{"seed": seed, "stem": p["stem"], "naive": p["y0"], "A_BO": p["y1"]} for p in ps], excl


# ------------------------------------------------------------------ 統計

def compare(rows, x, y) -> dict:
    """同じ試行の 2 つの条件 x と y の成否を比べる（diff_pt は y − x、ポイント）。
    Newcombe の 95 % 区間、McNemar の正確検定、ratio_measures の尺度も返す。"""
    rows = [r for r in rows if r.get(x) is not None and r.get(y) is not None]
    a = sum(r[x] and r[y] for r in rows)
    b = sum(r[x] and not r[y] for r in rows)
    c = sum(r[y] and not r[x] for r in rows)
    dd = len(rows) - a - b - c
    ci = MA.newcombe_paired(a, b, c, dd) if rows else None
    return {"n": len(rows), f"only_{x}": b, f"only_{y}": c, "diff_pt": 100.0 * (c - b) / len(rows) if rows else None,
            "ci95_pt": [100.0 * ci[1], 100.0 * ci[2]] if ci else None, "mcnemar_p": MA.mcnemar(b, c),
            **ratio_measures(b, c, dd)}


def _num(v: float):
    """json に書ける値（無限大は文字列）。"""
    return v if math.isfinite(v) else ("inf" if v > 0 else "-inf")


def ratio_measures(b: int, c: int, dd: int) -> dict:
    """対応のある比較の 2 つの比の尺度を返す（判定には使わない）。b = x だけ成功、c = y だけ成功、dd = どちらも失敗。
    cond_or：条件付きオッズ比 c / b（> 1 なら y が良い）。95 % 区間は c /(b + c) の Clopper-Pearson の正確な区間を π /(1 − π) に写したもの
      （McNemar の正確検定と同じ条件付けで、対の数で幅が決まる）。
    fail_ratio：失敗の率の比（y の失敗 ÷ x の失敗 ＝ (b + dd) /(c + dd)、< 1 なら y の失敗が少ない）。
      95 % 区間は対の比の対数の Wald の区間（Var(log) ＝ (b + c) /((dd + b)(dd + c))、Agresti の対の比の式）。"""
    from scipy.stats import binomtest
    out = {"cond_or": None, "cond_or_ci95": None, "fail_ratio": None, "fail_ratio_ci95": None}
    if b + c > 0:
        lo, hi = binomtest(c, b + c).proportion_ci(confidence_level=0.95, method="exact")
        odds = (lambda p: p / (1.0 - p) if p < 1.0 else math.inf)
        out["cond_or"] = _num(c / b) if b else "inf"
        out["cond_or_ci95"] = [_num(odds(lo)), _num(odds(hi))]
    fx, fy = c + dd, b + dd
    if fx > 0 and fy > 0:
        r = fy / fx
        se = math.sqrt((b + c) / (fx * fy))
        out["fail_ratio"] = r
        out["fail_ratio_ci95"] = [r * math.exp(-1.959964 * se), r * math.exp(1.959964 * se)]
    return out


def rates(rows, arms) -> dict:
    out = {}
    for c in arms:
        v = [r[c] for r in rows if r.get(c) is not None]
        out[c] = {"k": int(sum(v)), "n": len(v), "p": (sum(v) / len(v)) if v else None, "wilson95": F.wilson(int(sum(v)), len(v))}
    return out


def loss_table(rows, sel, arm="A"):
    """ガイダンスなしが成功した対を sel で 2 群に分け、[[arm で失敗, arm で成功]（sel が真の群）, [同じ（偽の群）]] を返す。"""
    ok = [r for r in rows if r["naive"] and r.get(arm) is not None]
    g1, g0 = [r for r in ok if sel(r)], [r for r in ok if not sel(r)]
    return [[sum(not r[arm] for r in g1), sum(r[arm] for r in g1)], [sum(not r[arm] for r in g0), sum(r[arm] for r in g0)]]


def fisher(t, want_or_gt1: bool) -> dict:
    from scipy.stats import fisher_exact
    n1, n0 = sum(t[0]), sum(t[1])
    res = {"table_lost_kept": t, "naive_ok": [n1, n0], "lost_rate": [t[0][0] / n1 if n1 else None, t[1][0] / n0 if n0 else None]}
    if n1 < MIN_CELL or n0 < MIN_CELL:
        return {**res, "p": None, "odds_ratio": None, "undetermined": True}
    orr, p = fisher_exact(t)
    return {**res, "p": float(p), "odds_ratio": float(orr), "undetermined": False, "want": "OR > 1" if want_or_gt1 else "OR < 1"}


def mcn(cmp, x, y, want_y_more: bool, min_recov_on=None) -> dict:
    res = dict(cmp)
    res["want"] = f"only_{y} > only_{x}" if want_y_more else f"only_{x} > only_{y}"
    res["undetermined"] = bool(cmp["n"] == 0 or (min_recov_on is not None and min_recov_on < MIN_RECOV))
    res["p"] = None if res["undetermined"] else cmp["mcnemar_p"]
    res["direction_ok"] = (cmp[f"only_{y}"] > cmp[f"only_{x}"]) if want_y_more else (cmp[f"only_{x}"] > cmp[f"only_{y}"])
    return res


def s4d(rows, shares) -> dict:
    out = {"by_type": {}}
    ok = True
    for gname in ("near", "held"):
        rr = [r for r in rows if r["group"] == gname]
        c = compare(rr, "naive", "A")
        pred = shares[gname]["prediction"]
        disc = c["only_naive"] + c["only_A"]
        dir_ok = None if pred is None else (c["only_naive"] > c["only_A"]) if pred == "A で減る" else (c["only_A"] > c["only_naive"])
        out["by_type"][gname] = {**c, "prediction": pred, "discordant": disc, "direction_ok": dir_ok}
        ok = ok and pred is not None and disc >= MIN_DISC
    out["undetermined"] = not ok
    out["p"] = max(v["mcnemar_p"] for v in out["by_type"].values()) if ok else None
    out["direction_ok"] = ok and all(v["direction_ok"] for v in out["by_type"].values())
    return out


def verdict(h, rej) -> str:
    if h.get("undetermined") or h.get("p") is None:
        return "判定不能"
    if not rej:
        return "支持されない"
    if "odds_ratio" in h:
        good = h["odds_ratio"] > 1 if h["want"] == "OR > 1" else h["odds_ratio"] < 1
    else:
        good = h["direction_ok"]
    return "支持" if good else "支持されない（逆向き）"


def family(b1, bo, shares, inc_d, inc_f) -> dict:
    near = [r for r in b1 if r["group"] == "near"]
    emp = [r for r in b1 if r["group"] in ("near", "far")]
    nstar = [r for r in near if isinstance(r.get("n_star"), int)]
    fam = {"S4a": mcn(compare(near, "naive", "A"), "naive", "A", False, min_recov_on=sum(r["naive"] for r in near)),
           "S4b": fisher(loss_table(nstar, lambda r: r["held"]), True),
           "S4c": mcn(compare(near, "A", "Ze"), "A", "Ze", True),
           "S4e": fisher(loss_table(emp, lambda r: r["group"] == "far"), False)}
    fam["S4b"]["excluded_no_n_star"] = sum(1 for r in near if r.get("n_star") is None)
    fam["S4b"]["excluded_shadow_missing"] = sum(1 for r in near if r.get("n_star") == "shadow_missing")
    if inc_d:
        fam["S4d"] = s4d(b1, shares)
    if inc_f:
        fam["S4f"] = mcn(compare(bo, "naive", "A_BO"), "naive", "A_BO", True)
    ps = {k: (1.0 if v.get("p") is None else v["p"]) for k, v in fam.items()}
    rej = MA.holm(ps, ALPHA)
    for k, v in fam.items():
        v["p_for_holm"] = ps[k]
        v["holm_threshold"] = MA.holm_threshold(ps, ALPHA, k)
        v["verdict"] = verdict(v, rej[k])
    return {**fam, "holm_0.05": rej, "members": sorted(fam)}


def describe(b1, bo, fronts_all) -> dict:
    res = {}
    ys = [m.get("success") for m in fronts_all]
    res["front_success"] = {"k": sum(y is True for y in ys), "n": len(ys)}
    for gname in ("near", "far", "held", "other_obj"):
        rr = [r for r in b1 if r["group"] == gname]
        if not rr:
            res[gname] = {"n": 0}
            continue
        res[gname] = {"n": len(rr), "rate": rates(rr, ("naive", "A", "Z0", "Ze", "nB1")),
                      "A_minus_naive": compare(rr, "naive", "A"), "Z0_minus_naive": compare(rr, "naive", "Z0"),
                      "Z0_minus_A": compare(rr, "A", "Z0"), "Ze_minus_A": compare(rr, "A", "Ze"),
                      "nB1_vs_front_noise_floor": compare(rr, "naive", "nB1")}
    near = [r for r in b1 if r["group"] == "near"]
    by = defaultdict(list)
    for r in near:
        by[("suite", r["suite"])].append(r)
        by[("task", r["task"])].append(r)
    arms = ("naive", "A", "Z0", "Ze")
    res["near_by_suite"] = {k[1]: {"n": len(v), **{c: sum(bool(r[c]) for r in v) for c in arms}} for k, v in sorted(by.items()) if k[0] == "suite"}
    res["near_by_task"] = {k[1]: {"n": len(v), **{c: sum(bool(r[c]) for r in v) for c in arms}} for k, v in sorted(by.items()) if k[0] == "task"}
    ex = [r for r in near if r["task"] != KEY_TASK]
    res["near_excluding_libero_10_t2"] = {"n": len(ex), "A_minus_naive": compare(ex, "naive", "A"), "Ze_minus_A": compare(ex, "A", "Ze")}
    res["near_n_star"] = S2.describe([r for r in near if isinstance(r.get("n_star"), int)])
    res["bo"] = {"n": len(bo), "rate": rates(bo, ("naive", "A_BO")), "A_BO_minus_naive": compare(bo, "naive", "A_BO")}
    return res


def famM_types(plan) -> dict | None:
    """SmolVLA の基準ロールアウト（outputs/libero/famM。同じ試行とシード 3000）の類型の構成を数える（成否は読まない）。"""
    if not (FAM_M / "front").exists():
        return None
    rows, miss, _ = type_rows(FAM_M, plan, outcome=False)
    return {"types": F.summarize_types(rows)["all"]["types"], "counts": counts(rows), "missing": miss}


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts-only", action="store_true")
    ap.add_argument("--dirs", default=None, help="開発用：読む置き場所（カンマ区切り）。既定は、件数が足りるまでシードのフォルダを順に足して決める")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--init", default=INITS)
    ap.add_argument("--no-rule", action="store_true", help="開発用：件数が足りるまでフォルダを足す規則を当てず、--dirs をそのまま使う")
    ap.add_argument("--no-famM", action="store_true", help="開発用：SmolVLA の基準ロールアウト（famM）の類型の構成を数えない")
    a = ap.parse_args(argv)
    plan = F.make_plan(a.suites.split(","), a.tasks, a.init)
    full = not a.counts_only
    cand = [Path(x) if Path(x).is_absolute() else ROOT / x for x in a.dirs.split(",")] if a.dirs else [LIB_OUT / x for x in SEED_DIRS]
    res = {"script": "s4_analysis.py", "sha256": {n: sha(HERE / n) for n in DEPS}, "argv": sys.argv[1:] if argv is None else argv,
           "plan_per_dir": len(plan), "dirs": {}}
    used, cum, rule = [], {"near_B1": 0, "held_B1": 0, "BO": 0}, {"complete": True}
    loaded = {}
    def enough(c):  # 3 つの件数がすべて届いたら、シードのフォルダを足すのをやめる
        return c["near_B1"] >= NEED_NEAR and c["held_B1"] >= NEED_FAMILY and c["BO"] >= NEED_FAMILY

    for d in cand:
        if not a.no_rule and used and enough(cum):
            break
        if not (d / "front").exists():
            rule["complete"] = False
            rule["missing_dir"] = d.name
            break
        rows, miss, fronts = type_rows(d, plan, outcome=full)
        cnt = counts(rows)
        complete = len(rows) == len(plan) and not miss
        res["dirs"][d.name] = {"front_present": len(rows), "missing": miss, "complete": complete, "counts": cnt,
                               "types": F.summarize_types(rows)}
        if not complete:
            rule["complete"] = False
        used.append(d)
        loaded[d] = (rows, fronts)
        for k in cum:
            cum[k] += cnt[k]
        if not complete:
            break
    rule.update(used=[d.name for d in used], cumulative=cum,
                enough_near=cum["near_B1"] >= NEED_NEAR, enough_all=enough(cum),
                next_needed=(None if (a.no_rule or enough(cum) or len(used) == len(cand)) else cand[len(used)].name),
                S4d_in_family=cum["held_B1"] >= NEED_FAMILY, S4f_in_family=cum["BO"] >= NEED_FAMILY)
    if not a.no_rule and not rule["enough_all"] and rule["complete"] and len(used) < len(cand):
        rule["complete"] = False
    res["rule_22_12_22_13"] = rule
    all_rows = [r for d in used for r in loaded[d][0].values()]
    res["S4d_prediction"] = plan_shares(all_rows)
    if not a.no_famM:
        res["famM_smolvla_types"] = famM_types(plan)
    out_dir = LIB_OUT if a.dirs is None else used[0] if used else LIB_OUT
    if a.counts_only:
        (out_dir / "s4_types.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
        print(json.dumps({k: res[k] for k in ("dirs", "rule_22_12_22_13", "S4d_prediction")}, ensure_ascii=False, indent=1, default=float)[:20000])
        return 0
    if not rule["complete"] and not a.no_rule:
        raise SystemExit(f"STOP: 件数の規則で使う基準ロールアウトの記録がそろっていない: {rule}")
    b1, bo, fronts_all = [], [], []
    for d in used:
        rows, fronts = loaded[d]
        seed = d.name.rsplit("_", 1)[-1]
        r1, dr1, en = b1_rows(d, seed, rows, fronts)
        r2, dr2 = bo_rows(d, seed, rows, fronts)
        res["dirs"][d.name].update(b1_pairs=Counter(r["group"] for r in r1), b1_excluded=dr1, ze_ended_before_switch=en,
                                   bo_pairs=len(r2), bo_excluded=dr2)
        b1 += r1
        bo += r2
        fronts_all += [m for st, m in fronts.items() if loaded[d][0][st]["cat"] != F.NONPICK]
    res["family_S4"] = family(b1, bo, res["S4d_prediction"], rule["S4d_in_family"], rule["S4f_in_family"])
    res["describe"] = describe(b1, bo, fronts_all)
    (out_dir / "s4_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("rule_22_12_22_13", "family_S4")}, ensure_ascii=False, indent=1, default=float)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
