"""LIBERO の 2 方策で、分岐後の成功の比と追従度の直線が方策によって違うかを調べ、一方の方策で当てはめた直線でもう一方を予測する。

記録：libero/branch_libero.py の分岐ロールアウト（s8_analysis.b1_rows と同じく、9 設定がそろった状態だけ）。near（主）は目標近傍の空把持、
  held（副）は把持後停止の分岐点。状態の数が既存の解析（near 151・339、held 66・58）と合わなければ止まる。
y ＝ 設定で成功した状態の数 ÷ ガイダンスなしで成功した状態の数（方策ごと・母集団ごと。設定は s8_analysis.LEVELS の 9 つ）。
x ＝ 当初の指標（分岐点で測った、1〜2 s 先の並進の追従度の中央値。outputs/libero/s8_types.json の pull_fixed と照合する X）。held でも同じ x を使う。
h ＝ ガイダンス範囲のステップ数（s8_analysis.H_ROWS）。
予測：元の方策の 9 点に重みなしの最小二乗で当てはめ、対象の方策の 9 設定を予測する。追従度の規則（pull：y ＝ a ＋ b・x）、範囲の規則（range：h の直線）、
  設定の写し（copy：元の方策の同じ設定の比）、効果なし（none：1）。誤差は 2 方向（π0.5 → SmolVLA、SmolVLA → π0.5）の 18 点の二乗誤差の和。
読み（95 % 区間は、2 方策で同じ課題を引き直す、課題を単位にしたブートストラップ 10,000 回。ガイダンスなしの成功が 0 の回は除く）：
  R1 ＝ 2 方策の追従度の直線の、x の両端（18 点の最小・最大）での差（π0.5 − SmolVLA）。どちらかの区間が 0 を含まなければ「方策の差が検出された」。
  R2 ＝ 相手の誤差 − 追従度の規則の誤差（delta）。区間が 0 より上なら「追従度の規則の方が誤差が小さい」、下なら「相手の方が誤差が小さい」。
  summary ＝ R1 で差が検出されれば「方策ごとの係数が要る」、検出されず none との delta が 0 より上で copy との delta が 0 より下でなければ
  「1 本の式で説明できる」、ほかは「判定できない」。
記述として、設定ごとの表（観測の比と対数の Wald の 95 % 区間、各予測）と、H44b5・R44b5 を除く 7 設定（sub7）での同じ値も出す。
出力は outputs/libero/t5_cross_policy.json（既にあれば止まる）。直線・区間・読みの関数は t5_own_seeds.py も使う。

  python scripts\\conf\\t5_cross_policy.py --counts    成否を読まずに x の照合と記録の数を出す
  python scripts\\conf\\t5_cross_policy.py
  python scripts\\conf\\t5_cross_policy.py --selftest  作った行で式・区間・読みを確かめる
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
import famL_analysis as F  # noqa: E402  試行の計画
import s4_analysis as S4  # noqa: E402  失敗の類型の表・群
import s8_analysis as S8  # noqa: E402  分岐ロールアウトの行（b1_rows）・比の区間（ratio_ci）・ガイダンス範囲（H_ROWS）

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "t5_cross_policy.json"
POLICIES = ("pi05", "sv")
A, Z0 = S8.A, S8.Z0
LEVELS = tuple(S8.LEVELS)
ARMS = ("naive",) + LEVELS
SUB7 = (Z0, "E10b5", "E10Lb10", "E20b5", "E44b1", "E30b5", A)   # 全次元に同じ範囲でガイダンスをかける 7 設定（H44b5・R44b5 を除く）
POPS = {
    "near": {"group": "near", "suites": tuple(S8.SUITES), "tasks": S8.TASKS, "inits": S8.INITS,
             "dirs": {m: tuple(S8.MODELS[m]["dirs"]) for m in POLICIES}, "expect": {"pi05": 151, "sv": 339}},
    "held": {"group": "held", "suites": ("libero_10",), "tasks": "0,3,4,6,7,8,9", "inits": "0-49",
             "dirs": {"pi05": tuple(f"s9_pi05_{s}" for s in range(9000, 17001, 1000)),
                      "sv": tuple(f"s9_sv_{s}" for s in range(5000, 9001, 1000))}, "expect": {"pi05": 66, "sv": 58}},
}
# 当初の指標（分岐点で測った、1〜2 s 先の並進の追従度の中央値）。outputs/libero/s8_types.json の pull_fixed と同じ値（check_x で照合する）
X = {
    "pi05": {"E44b5": 0.3880484306088656, "ZEROSb5": 0.025749291942788965, "E10b5": 0.04417845032177101, "E20b5": 0.1018270408610043,
             "E30b5": 0.22823684257643223, "E44b1": 0.12813936642654167, "E10Lb10": 0.08632371212383365, "H44b5": 0.05361334482314721,
             "R44b5": 0.3648357713331182},
    "sv": {"E44b5": 0.3856110291017598, "ZEROSb5": 0.037325013861854626, "E10b5": 0.06560172363728033, "E20b5": 0.13064723238327566,
           "E30b5": 0.2255500570102088, "E44b1": 0.1192149941882326, "E10Lb10": 0.11570608197560225, "H44b5": 0.06895846031647358,
           "R44b5": 0.3626632009900305},
}
H_ROWS = dict(S8.H_ROWS)
RIVALS = ("range", "copy", "none")                      # 範囲の規則・設定の写し・効果なし
N_BOOT, SEED = 10000, 20261124
DEPS = ("t5_cross_policy.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py", "main_analysis.py", "s2_analysis.py")
READ_GAP = ("方策の差が検出された", "方策の差は検出されない")
READ_DELTA = ("追従度の規則の方が誤差が小さい", "相手の方が誤差が小さい", "区別できない")
READ_ALL = ("方策ごとの係数が要る", "1 本の式で説明できる（この母集団・この 9 条件の範囲で）", "判定できない")


# ------------------------------------------------------------------ 式

def ols(x, Y):
    """Y（…, n）を x（n）の直線に重みなしの最小二乗で当てはめる。返り値は（切片, 傾き）。"""
    x = np.asarray(x, float)
    xb = x.mean()
    sxx = float(((x - xb) ** 2).sum())
    yb = Y.mean(-1)
    b = ((Y - yb[..., None]) * (x - xb)).sum(-1) / sxx
    return yb - b * xb, b


def chain(tot: dict, levels) -> dict:
    """tot[方策]＝（回, 設定の数 ＋ 1）の成功の数（列 0 がガイダンスなし、列は ARMS の順）。回ごとの比・係数・2 方向の予測と誤差・方策の差を返す。"""
    li = [ARMS.index(lv) for lv in levels]
    h = np.array([H_ROWS[lv] for lv in levels], float)
    xs = {m: np.array([X[m][lv] for lv in levels], float) for m in POLICIES}
    x_lo = min(float(v.min()) for v in xs.values())
    x_hi = max(float(v.max()) for v in xs.values())
    with np.errstate(divide="ignore", invalid="ignore"):
        y = {m: tot[m][:, li] / tot[m][:, [0]] for m in POLICIES}
    fx = {m: ols(xs[m], y[m]) for m in POLICIES}
    fh = {m: ols(h, y[m]) for m in POLICIES}
    out = {"y": y, "a": {m: fx[m][0] for m in POLICIES}, "b": {m: fx[m][1] for m in POLICIES}, "x_lo": x_lo, "x_hi": x_hi,
           "pred": {}, "sse": {}, "within": {}}
    tot_sse = {k: 0.0 for k in ("pull",) + RIVALS}
    for s, t in (("pi05", "sv"), ("sv", "pi05")):
        pred = {"pull": fx[s][0][:, None] + fx[s][1][:, None] * xs[t], "range": fh[s][0][:, None] + fh[s][1][:, None] * h,
                "copy": y[s], "none": np.ones_like(y[t])}
        sse = {k: ((y[t] - v) ** 2).sum(-1) for k, v in pred.items()}
        out["pred"][f"{s}->{t}"], out["sse"][f"{s}->{t}"] = pred, sse
        out["within"][t] = ((y[t] - (fx[t][0][:, None] + fx[t][1][:, None] * xs[t])) ** 2).sum(-1)
        for k in tot_sse:
            tot_sse[k] = tot_sse[k] + sse[k]
    out["sse_total"] = tot_sse
    out["delta"] = {k: tot_sse[k] - tot_sse["pull"] for k in RIVALS}
    p, q = "pi05", "sv"
    out["gap_lo"] = (out["a"][p] + out["b"][p] * x_lo) - (out["a"][q] + out["b"][q] * x_lo)
    out["gap_hi"] = (out["a"][p] + out["b"][p] * x_hi) - (out["a"][q] + out["b"][q] * x_hi)
    out["d_a"], out["d_b"] = out["a"][p] - out["a"][q], out["b"][p] - out["b"][q]
    return out


def ci95(v, keep):
    v = np.asarray(v, float)[keep]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None


def read_gap(c_lo, c_hi) -> str:
    out = any(c is not None and (c[0] > 0 or c[1] < 0) for c in (c_lo, c_hi))
    return READ_GAP[0] if out else READ_GAP[1]


def read_delta(c) -> str:
    if c is None:
        return READ_DELTA[2]
    return READ_DELTA[0] if c[0] > 0 else READ_DELTA[1] if c[1] < 0 else READ_DELTA[2]


def read_all(gap: str, d_none, d_copy) -> str:
    if gap == READ_GAP[0]:
        return READ_ALL[0]
    if d_none is not None and d_none[0] > 0 and d_copy is not None and not d_copy[1] < 0:
        return READ_ALL[1]
    return READ_ALL[2]


def task_counts(rows, tasks) -> np.ndarray:
    idx = {t: i for i, t in enumerate(tasks)}
    K = np.zeros((len(tasks), len(ARMS)))
    for r in rows:
        K[idx[r["task"]]] += [float(bool(r[c])) for c in ARMS]
    return K


def analyze(rows: dict, levels, seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    """rows[方策]＝行（task と ARMS の成否）。点推定と、課題を単位にしたブートストラップの 95 % 区間と、読み（R1・R2・summary）を返す。"""
    tasks = sorted({r["task"] for m in POLICIES for r in rows[m]})
    K = {m: task_counts(rows[m], tasks) for m in POLICIES}
    pt = chain({m: K[m].sum(0, keepdims=True) for m in POLICIES}, levels)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    bt = chain({m: K[m][idx].sum(1) for m in POLICIES}, levels)
    keep = np.isfinite(bt["sse_total"]["pull"]) & np.isfinite(bt["sse_total"]["copy"])
    one = lambda v: float(np.asarray(v).reshape(-1)[0])  # noqa: E731
    res = {"levels": list(levels), "tasks": len(tasks), "boot_n": int(keep.sum()), "boot_dropped": int((~keep).sum()),
           "x_lo": pt["x_lo"], "x_hi": pt["x_hi"], "policy": {}, "direction": {}}
    for m in POLICIES:
        tot = K[m].sum(0)
        res["policy"][m] = {
            "n": len(rows[m]), "naive_success": int(tot[0]), "success": {lv: int(tot[ARMS.index(lv)]) for lv in levels},
            "ratio": {lv: float(pt["y"][m][0, i]) for i, lv in enumerate(levels)},
            "ratio_ci95": {lv: S8.ratio_ci(rows[m], "naive", lv)["ci95"] for lv in levels},
            "x": {lv: X[m][lv] for lv in levels},
            "line": {"a": one(pt["a"][m]), "b": one(pt["b"][m]), "a_ci95": ci95(bt["a"][m], keep), "b_ci95": ci95(bt["b"][m], keep)},
            "within_sse": one(pt["within"][m]), "within_rmse": float(np.sqrt(one(pt["within"][m]) / len(levels))),
            "noise_sse": float(np.nanvar(bt["y"][m][keep], axis=0).sum()) if keep.any() else None}
    for d in pt["pred"]:
        s, t = d.split("->")
        ci = res["policy"][t]["ratio_ci95"]
        tab = {}
        for i, lv in enumerate(levels):
            pr = {k: float(pt["pred"][d][k][0, i]) for k in ("pull",) + RIVALS}
            tab[lv] = {"x": X[t][lv], "h": H_ROWS[lv], "observed": float(pt["y"][t][0, i]), "ci95": ci[lv], "pred": pr,
                       "inside_ci95": {k: (ci[lv] is not None and ci[lv][0] <= v <= ci[lv][1]) for k, v in pr.items()}}
        res["direction"][d] = {
            "sse": {k: one(v) for k, v in pt["sse"][d].items()},
            "rmse": {k: float(np.sqrt(one(v) / len(levels))) for k, v in pt["sse"][d].items()},
            "inside_ci95_count": {k: int(sum(tab[lv]["inside_ci95"][k] for lv in levels)) for k in ("pull",) + RIVALS},
            "by_level": tab}
    gl, gh = ci95(bt["gap_lo"], keep), ci95(bt["gap_hi"], keep)
    dl = {k: ci95(bt["delta"][k], keep) for k in RIVALS}
    g = read_gap(gl, gh)
    res["R1"] = {"gap_at_x_lo": one(pt["gap_lo"]), "gap_at_x_lo_ci95": gl, "gap_at_x_hi": one(pt["gap_hi"]), "gap_at_x_hi_ci95": gh,
                 "d_intercept": one(pt["d_a"]), "d_intercept_ci95": ci95(bt["d_a"], keep),
                 "d_slope": one(pt["d_b"]), "d_slope_ci95": ci95(bt["d_b"], keep), "sign": "π0.5 − SmolVLA", "reading": g}
    res["R2"] = {"sse_total": {k: one(v) for k, v in pt["sse_total"].items()},
                 "rmse_total": {k: float(np.sqrt(one(v) / (2 * len(levels)))) for k, v in pt["sse_total"].items()},
                 "delta": {k: {"value": one(pt["delta"][k]), "ci95": dl[k], "reading": read_delta(dl[k])} for k in RIVALS}}
    res["summary"] = read_all(g, dl["none"], dl["copy"])
    return res


# ------------------------------------------------------------------ 記録

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_x() -> dict:
    fx = LIB / "s8_types.json"
    fixed = json.loads(fx.read_text(encoding="utf-8"))["pull_fixed"]
    bad = [(m, lv) for m in POLICIES for lv in LEVELS if abs(fixed[m][lv] - X[m][lv]) > 1e-12]
    if bad:
        raise SystemExit(f"STOP: X が s8_types.json の pull_fixed と合わない: {bad}")
    return {"file": fx.name, "sha256": sha(fx), "matches": True}


def load_rows(pop: str, m: str):
    cfg = POPS[pop]
    plan = F.make_plan(list(cfg["suites"]), cfg["tasks"], cfg["inits"])
    out, info = [], {}
    for name in cfg["dirs"][m]:
        d = LIB / name
        if name.startswith("s11") or not (d / "front").exists():
            raise SystemExit(f"STOP: 記録がない、または読まない記録: {name}")
        rows, miss, fronts = S4.type_rows(d, plan, outcome=True)
        r1, drop = S8.b1_rows(d, name.rsplit("_", 1)[-1], rows, fronts, LEVELS)
        keep = [dict(r, model=m, dir=name) for r in r1 if r["group"] == cfg["group"]]
        info[name] = {"pairs": len(keep), "dropped": drop, "front_missing": int(sum(dict(miss).values()))}
        out += keep
    return out, info


def counts() -> int:
    res = {"script": "t5_cross_policy.py", "mode": "counts", "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "x_fixed": check_x(),
           "x": X, "h_rows": H_ROWS, "levels": list(LEVELS), "sub7": list(SUB7), "pops": {}}
    for pop, cfg in POPS.items():
        plan = F.make_plan(list(cfg["suites"]), cfg["tasks"], cfg["inits"])
        blk = {"group": cfg["group"], "plan_per_dir": len(plan), "expect_pairs": cfg["expect"], "dirs": {}}
        for m in POLICIES:
            for name in cfg["dirs"][m]:
                d = LIB / name
                if not (d / "front").exists():
                    blk["dirs"][name] = {"policy": m, "front": "なし"}
                    continue
                rows, miss, _ = S4.type_rows(d, plan, outcome=False)
                blk["dirs"][name] = {"policy": m, "front_present": len(rows), "states_in_type_table": S4.counts(rows)[f"{cfg['group']}_B1"],
                                     "arm_json": {lv: S8.count_json(d / f"{lv}_B1") for lv in ARMS}}
            blk[f"states_total_{m}"] = sum(v.get("states_in_type_table", 0) for v in blk["dirs"].values() if v["policy"] == m)
        res["pops"][pop] = blk
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    return 0


def report(res: dict) -> str:
    L = []
    for pop, b in res["pops"].items():
        L.append(f"==== {pop}（{POPS[pop]['group']}） まとめ：{b['all9']['summary']}")
        for key, nm in (("all9", "9 条件"), ("sub7", "7 条件（H44b5・R44b5 を除く、記述）")):
            a = b[key]
            L.append(f"-- {nm}  課題 {a['tasks']}  引き直し {a['boot_n']}（除いた {a['boot_dropped']}）")
            for m in POLICIES:
                p = a["policy"][m]
                L.append(f"  {m}: 状態 {p['n']}・ガイダンスなしの成功 {p['naive_success']}  直線 y = {p['line']['a']:.3f} + ({p['line']['b']:.3f})x"
                         f"  傾きの区間 {fmt(p['line']['b_ci95'])}  当てはめの RMSE {p['within_rmse']:.3f}")
            r1 = a["R1"]
            L.append(f"  R1 {r1['reading']}：差（π0.5 − SmolVLA）x_lo {r1['gap_at_x_lo']:+.3f} {fmt(r1['gap_at_x_lo_ci95'])}・"
                     f"x_hi {r1['gap_at_x_hi']:+.3f} {fmt(r1['gap_at_x_hi_ci95'])}・傾きの差 {r1['d_slope']:+.3f} {fmt(r1['d_slope_ci95'])}")
            r2 = a["R2"]
            L.append("  R2 誤差（18 点の RMSE）：" + "・".join(f"{k} {r2['rmse_total'][k]:.3f}" for k in ("pull",) + RIVALS))
            for k in RIVALS:
                dd = r2["delta"][k]
                L.append(f"     delta（{k} − pull）{dd['value']:+.4f} {fmt(dd['ci95'])} → {dd['reading']}")
            if key == "all9":
                for d, v in a["direction"].items():
                    L.append(f"  {d}: 区間の内（9 条件中）" + "・".join(f"{k} {v['inside_ci95_count'][k]}" for k in ("pull",) + RIVALS))
                    for lv, t in v["by_level"].items():
                        L.append(f"     {lv:8s} x {t['x']:.3f}  観測 {t['observed']:.3f} {fmt(t['ci95'])}  追従度 {t['pred']['pull']:.3f}"
                                 f"  範囲 {t['pred']['range']:.3f}  写し {t['pred']['copy']:.3f}")
    return "\n".join(L)


def fmt(c) -> str:
    return "〔—〕" if c is None else f"〔{c[0]:+.3f}, {c[1]:+.3f}〕"


# ------------------------------------------------------------------ 確かめ

def synth(rng, line: dict, n_tasks: int = 12, per_task: int = 30, p0: float = 0.4) -> dict:
    """確かめ用の行を作る：方策 m・設定 c の成功の確率 ＝ p0 ×（line[m] の直線の x での値）。"""
    rows = {}
    for m in POLICIES:
        a, b = line[m]
        rr = []
        for t in range(n_tasks):
            for _ in range(per_task):
                r = {"task": f"t{t}", "naive": bool(rng.random() < p0)}
                for lv in LEVELS:
                    r[lv] = bool(rng.random() < p0 * (a + b * X[m][lv]))
                rr.append(r)
        rows[m] = rr
    return rows


def selftest() -> int:
    ok = True
    a, b = ols([0.0, 1.0, 2.0], np.array([[1.0, 3.0, 5.0], [2.0, 2.0, 2.0]]))
    ok &= bool(np.allclose(a, [1.0, 2.0]) and np.allclose(b, [2.0, 0.0]))
    ok &= read_gap([-0.1, 0.1], [-0.2, 0.3]) == READ_GAP[1] and read_gap([-0.1, 0.1], [0.05, 0.3]) == READ_GAP[0]
    ok &= read_delta([0.1, 0.2]) == READ_DELTA[0] and read_delta([-0.2, -0.1]) == READ_DELTA[1] and read_delta([-0.1, 0.1]) == READ_DELTA[2]
    ok &= read_all(READ_GAP[0], [0.1, 0.2], [0.0, 0.1]) == READ_ALL[0]
    ok &= read_all(READ_GAP[1], [0.1, 0.2], [-0.1, 0.1]) == READ_ALL[1]
    ok &= read_all(READ_GAP[1], [-0.1, 0.2], [-0.1, 0.1]) == READ_ALL[2] and read_all(READ_GAP[1], [0.1, 0.2], [-0.2, -0.1]) == READ_ALL[2]
    # 2 方策が厳密に同じ直線に乗る数え（雑音なし）→ 予測の誤差 0、方策の差 0
    tot = {}
    for m in POLICIES:
        y = np.array([1.1 - 1.5 * X[m][lv] for lv in LEVELS])
        tot[m] = np.concatenate([[1000.0], 1000.0 * y])[None, :]
    c = chain(tot, LEVELS)
    ok &= bool(abs(float(c["sse_total"]["pull"][0])) < 1e-18 and abs(float(c["gap_lo"][0])) < 1e-9 and abs(float(c["gap_hi"][0])) < 1e-9)
    ok &= bool(float(c["delta"]["none"][0]) > 0 and float(c["delta"]["range"][0]) > 0 and float(c["delta"]["copy"][0]) > 0)
    rng = np.random.default_rng(1)
    same = analyze(synth(rng, {"pi05": (1.1, -1.5), "sv": (1.1, -1.5)}, per_task=120), LEVELS, seed=2, n_boot=2000)
    ok &= same["R1"]["reading"] == READ_GAP[1] and same["R2"]["delta"]["none"]["reading"] == READ_DELTA[0]
    ok &= same["summary"] == READ_ALL[1]
    diff = analyze(synth(rng, {"pi05": (1.1, -2.4), "sv": (1.1, -0.2)}, per_task=120), LEVELS, seed=2, n_boot=2000)
    ok &= diff["R1"]["reading"] == READ_GAP[0] and diff["summary"] == READ_ALL[0]
    sub = analyze(synth(rng, {"pi05": (1.1, -1.5), "sv": (1.1, -1.5)}, per_task=40), SUB7, seed=2, n_boot=500)
    ok &= len(sub["levels"]) == 7 and len(sub["direction"]["pi05->sv"]["by_level"]) == 7
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.counts:
        return counts()
    if OUT.exists():
        raise SystemExit(f"STOP: 出力が既にある（上書きしない）: {OUT}")
    res = {"script": "t5_cross_policy.py", "sha256": {n: sha(HERE / n) for n in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": "事後・探索（登録の外）。S8・S9 の結果を見た後に定義した。S11 の記録は読まない。",
           "x_fixed": check_x(), "x": X, "h_rows": H_ROWS, "n_boot": N_BOOT, "seed": SEED, "pops": {}}
    for pop, cfg in POPS.items():
        rows, info = {}, {}
        for m in POLICIES:
            rows[m], info[m] = load_rows(pop, m)
            if len(rows[m]) != cfg["expect"][m]:
                raise SystemExit(f"STOP: {pop} {m} の状態の数 {len(rows[m])} が既存の解析 {cfg['expect'][m]} と合わない")
        res["pops"][pop] = {"dirs": info, "all9": analyze(rows, LEVELS), "sub7": analyze(rows, SUB7)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
