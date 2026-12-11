"""別の操作課題（MuJoCo の立方体の箱入れ）の 5 方策で、空把持からの分岐ロールアウトの成功の比と追従度の直線がどれだけばらつくかを調べる。

方策：outputs/conf/eval/MAIN の confR1000hv2〜confR1004hv2（通常の教示と回復の教示から学習した SmolVLA。学習シードだけが違う）。
分岐ロールアウト：<方策>/<設定>_NAT（基準ロールアウト naive_NAT で最初に失敗した把持の直後の推論 branch_at から、その設定で続けた試行）。
状態：naive_NAT の失敗が自然な掴み損ね（induce が NAT_GM）で、失敗の類型（main_analysis.classify）が空把持のもの。8 設定すべてで分岐までが
  一致し、監査の違反がなく、成否がある状態だけを使う（main_analysis.pairs と同じ確かめ。除いた数は理由ごとに出す）。成否は score.csv の success60。
設定：主は LIBERO と同じ定義の 6 つ（ZEROSb5・E10b5・E20b5・E44b1・E10Lb10・E44b5）。E44b5grip（グリッパだけ重複区間全体、並進・回転は
  ガイダンスなし）と E44b5arm（その逆）は記述だけ。ガイダンス範囲 h は s8_analysis.H_ROWS。
追従度 x（成否を使わない）：分岐点の推論 b で、g ＝ 設定の b 番目のチャンク、u ＝ naive_NAT の b 番目のチャンク（参照チャンクの代わり。
  E44b5 では 399 試行すべてで参照チャンクと一致した）、p ＝ naive_NAT の b − 1 番目のチャンクを sh ＝ k_obs[b] − k_obs[b − 1] だけずらしたもの
  として、1〜2 s 先（第 10〜19 ステップ）の並進の追従度（s2_analysis.proj）を求め、方策ごとに中央値をとる（sh ＋ 20 が 50 を超える状態は除く）。
  --counts で求めて t5_own_x.json に書き、本体は計算し直して一致を確かめる。
y ＝ 設定で成功した状態の数 ÷ ガイダンスなしで成功した状態の数。方策ごとに主の 6 設定で直線 y ＝ a ＋ b・x を当てはめる。
読み（95 % 区間は、5 方策で同じ初期状態のシード（3 色の目標をまとめた 100 個）を引き直すブートストラップ 10,000 回）：
  Q1 ＝ 5 つの傾きの不均一性（Cochran の Q、自由度 4）と方策の間の標準偏差 τ（DerSimonian–Laird）。p ＜ 0.05 なら「シードで傾きが違う」。
  Q2 ＝ 1 方策を除いた 4 方策の 24 点の直線で、除いた方策の 6 設定を予測した誤差（5 方策で 30 点）。範囲の規則・設定の写し（4 方策の平均）・
  効果なしと比べ、t5_cross_policy と同じく delta の区間で読む。
  Q3 ＝ LIBERO の 2 方策の同じ 6 設定での傾きの差 D（t5_cross_policy の記録と式）を、シードだけが違う 2 方策の差の目安 1.96·√2·τ と比べる
  （τ ＞ 0 で |D| がこれ以下なら「範囲の内」）。
出力は outputs/conf/eval/MAIN/t5_own_seeds.json（既にあれば止まる）。

  python scripts\\conf\\t5_own_seeds.py --counts    成否を読まずに状態の数と分岐点までの一致を確かめ、x を t5_own_x.json に書く
  python scripts\\conf\\t5_own_seeds.py
  python scripts\\conf\\t5_own_seeds.py --selftest
"""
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
import main_analysis as MA  # noqa: E402  score.csv・類型・確かめ
import s2_analysis as S2  # noqa: E402  追従度（proj）
import s8_analysis as S8  # noqa: E402  ガイダンス範囲（H_ROWS）
import t5_cross_policy as T5  # noqa: E402  直線・読み・LIBERO の行

MAIN = MA.EVAL / "MAIN"
OUT = MAIN / "t5_own_seeds.json"
XFILE = MAIN / "t5_own_x.json"
MODELS = tuple(f"confR{s}hv2" for s in range(1000, 1005))
COMMON = ("ZEROSb5", "E10b5", "E20b5", "E44b1", "E10Lb10", "E44b5")
DESC = ("E44b5grip", "E44b5arm")
CONDS = COMMON + DESC
ARMS = ("naive",) + CONDS
H_ROWS = {lv: S8.H_ROWS[lv] for lv in COMMON}
ROWS = 10                                   # 1 s（10 Hz）
XYZ = [0, 1, 2]
N_BOOT, SEED = 10000, 20261124
RIVALS = T5.RIVALS
DEPS = ("t5_own_seeds.py", "t5_cross_policy.py", "main_analysis.py", "s2_analysis.py", "s8_analysis.py")
READ_Q1 = ("シードで傾きが違う", "シードの違いは検出されない")
READ_Q3 = ("シードのばらつきが検出されず、比べられない", "LIBERO の 2 方策の差は、シードだけ違う方策の差の範囲の内",
           "LIBERO の 2 方策の差は、シードだけ違う方策の差の範囲の外")


# ------------------------------------------------------------------ 状態と追従度（成否を読まない）

def states(S) -> tuple[dict, dict]:
    """方策ごとの空把持の状態の鍵と、除いた理由の数を返す。8 設定の記録の確かめは成否を読まずに行う（成否の欠けは outcome_rows で数える）。"""
    out, drop = {m: [] for m in MODELS}, Counter()
    for key, conds in sorted(S.items()):
        m = key[0]
        if m not in MODELS or "naive_NAT" not in conds or conds["naive_NAT"]["induce"] != "NAT_GM":
            continue
        t = MA.classify("MAIN", m, "naive_NAT", key[1], key[2])
        if t not in MA.EMPTY_TYPES:
            drop["not_empty" if t is not None else "type_unknown"] += 1
            continue
        if not MA.audit_ok(conds["naive_NAT"]):
            drop["front_audit"] += 1
            continue
        why = None
        for lv in CONDS:
            r = conds.get(f"{lv}_NAT")
            if r is None:
                why = why or f"{lv}_missing"
            elif str(r.get("prefix_identical")) != "True":
                why = why or f"{lv}_prefix_not_identical"
            elif not MA.audit_ok(r):
                why = why or f"{lv}_audit"
        if why:
            drop[why] += 1
            continue
        bs = {int(conds[f"{lv}_NAT"]["branch_at"]) for lv in CONDS}
        if len(bs) != 1:
            drop["branch_at_differs"] += 1
            continue
        out[m].append({"key": list(key), "b": bs.pop()})
    return out, dict(drop)


def chunk(m: str, cond: str, key) -> dict:
    with np.load(MAIN / m / cond / f"{key[1]}_{key[2]}_chunks.npz") as z:
        return {k: z[k] for k in ("post", "k_obs")}


def adherence(m: str, st: dict) -> tuple[dict, dict]:
    """状態 1 つについて、各設定の追従度と、分岐点より前のチャンクが naive_NAT と同じかの確かめを返す。"""
    b = st["b"]
    nv = chunk(m, "naive_NAT", st["key"])
    u, p = nv["post"][b].astype(float), nv["post"][b - 1].astype(float)
    sh = int(nv["k_obs"][b] - nv["k_obs"][b - 1])
    xs, chk = {}, {"prefix_same": True, "fits": sh + 2 * ROWS <= len(p)}
    for lv in CONDS:
        c = chunk(m, f"{lv}_NAT", st["key"])
        chk["prefix_same"] &= bool(len(c["post"]) > b and all(np.array_equal(c["post"][j], nv["post"][j]) for j in range(b)))
        if lv == "E44b5":
            chk["E44b5_differs_at_b"] = bool(len(c["post"]) > b and not np.array_equal(c["post"][b], nv["post"][b]))
        if chk["fits"]:
            g = c["post"][b].astype(float)
            xs[lv] = S2.proj(g[ROWS:2 * ROWS], u[ROWS:2 * ROWS], p[sh + ROWS:sh + 2 * ROWS], XYZ)
    return xs, chk


def x_table(sts: dict) -> tuple[dict, dict]:
    x, info = {}, {}
    for m in MODELS:
        vals = {lv: [] for lv in CONDS}
        bad, nofit, same_b = 0, 0, 0
        for st in sts[m]:
            xs, chk = adherence(m, st)
            bad += not chk["prefix_same"]
            nofit += not chk["fits"]
            same_b += not chk.get("E44b5_differs_at_b", False)
            for lv, v in xs.items():
                vals[lv].append(v)
        x[m] = {lv: float(np.median(v)) if v else None for lv, v in vals.items()}
        info[m] = {"states": len(sts[m]), "prefix_mismatch": bad, "window_out": nofit, "n_x": len(vals[COMMON[0]]),
                   "E44b5_same_as_naive_at_b": same_b}
    return x, info


# ------------------------------------------------------------------ 式

def chain(tot: dict, x: dict) -> dict:
    """tot[方策]＝（回, 1 ＋ 設定の数）の成功の数（列は ARMS の順）。主の 6 設定で、方策ごとの直線と、1 方策を除いた予測の誤差を返す。"""
    li = [ARMS.index(lv) for lv in COMMON]
    h = np.array([H_ROWS[lv] for lv in COMMON], float)
    xs = {m: np.array([x[m][lv] for lv in COMMON], float) for m in MODELS}
    with np.errstate(divide="ignore", invalid="ignore"):
        y = {m: tot[m][:, li] / tot[m][:, [0]] for m in MODELS}
    fit = {m: T5.ols(xs[m], y[m]) for m in MODELS}
    sse = {k: 0.0 for k in ("pull",) + RIVALS}
    per = {}
    for m in MODELS:
        oth = [o for o in MODELS if o != m]
        X = np.concatenate([xs[o] for o in oth])
        Y = np.concatenate([y[o] for o in oth], axis=-1)
        a, b = T5.ols(X, Y)
        ar, br = T5.ols(np.tile(h, len(oth)), Y)
        pred = {"pull": a[:, None] + b[:, None] * xs[m], "range": ar[:, None] + br[:, None] * h,
                "copy": np.mean([y[o] for o in oth], axis=0), "none": np.ones_like(y[m])}
        per[m] = {k: ((y[m] - v) ** 2).sum(-1) for k, v in pred.items()}
        per[m]["pred"] = pred
        for k in sse:
            sse[k] = sse[k] + per[m][k]
    return {"y": y, "a": {m: fit[m][0] for m in MODELS}, "b": {m: fit[m][1] for m in MODELS}, "sse": sse,
            "delta": {k: sse[k] - sse["pull"] for k in RIVALS}, "per": per}


def cochran(b: np.ndarray, v: np.ndarray) -> dict:
    """傾きの不均一性（Cochran の Q）と DerSimonian–Laird の τ。"""
    w = 1.0 / v
    bw = float((w * b).sum() / w.sum())
    q = float((w * (b - bw) ** 2).sum())
    df = len(b) - 1
    c = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    from scipy.stats import chi2
    return {"Q": q, "df": df, "p": float(chi2.sf(q, df)), "tau": math.sqrt(tau2), "weighted_mean_slope": bw}


def read_q3(d: float, tau: float) -> str:
    if tau <= 0:
        return READ_Q3[0]
    return READ_Q3[1] if abs(d) <= 1.96 * math.sqrt(2) * tau else READ_Q3[2]


def group_counts(rows: dict) -> tuple[dict, list]:
    gs = sorted({r["key"][1] for m in MODELS for r in rows[m]})
    gi = {g: i for i, g in enumerate(gs)}
    K = {}
    for m in MODELS:
        k = np.zeros((len(gs), len(ARMS)))
        for r in rows[m]:
            k[gi[r["key"][1]]] += [float(bool(r[c])) for c in ARMS]
        K[m] = k
    return K, gs


def analyze(rows: dict, x: dict, seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    K, gs = group_counts(rows)
    pt = chain({m: K[m].sum(0, keepdims=True) for m in MODELS}, x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gs), size=(n_boot, len(gs)))
    bt = chain({m: K[m][idx].sum(1) for m in MODELS}, x)
    keep = np.isfinite(bt["sse"]["pull"]) & np.all([np.isfinite(bt["b"][m]) for m in MODELS], axis=0)
    one = lambda v: float(np.asarray(v).reshape(-1)[0])  # noqa: E731
    res = {"groups": len(gs), "boot_n": int(keep.sum()), "boot_dropped": int((~keep).sum()), "policy": {}}
    b_pt = np.array([one(pt["b"][m]) for m in MODELS])
    b_var = np.array([float(np.var(bt["b"][m][keep], ddof=1)) for m in MODELS])
    for i, m in enumerate(MODELS):
        tot = K[m].sum(0)
        res["policy"][m] = {
            "n": len(rows[m]), "naive_success": int(tot[0]), "success": {c: int(tot[ARMS.index(c)]) for c in CONDS},
            "ratio": {c: (float(tot[ARMS.index(c)] / tot[0]) if tot[0] else None) for c in CONDS},
            "x": x[m], "line": {"a": one(pt["a"][m]), "b": float(b_pt[i]), "a_ci95": T5.ci95(bt["a"][m], keep),
                                "b_ci95": T5.ci95(bt["b"][m], keep), "b_boot_var": float(b_var[i])},
            "loo_sse": {k: one(pt["per"][m][k]) for k in ("pull",) + RIVALS},
            "loo_pred": {k: {lv: float(pt["per"][m]["pred"][k][0, j]) for j, lv in enumerate(COMMON)} for k in ("pull",) + RIVALS}}
    res["Q1"] = {**cochran(b_pt, b_var), "slopes": dict(zip(MODELS, map(float, b_pt)))}
    res["Q1"]["reading"] = READ_Q1[0] if res["Q1"]["p"] < 0.05 else READ_Q1[1]
    res["Q1"]["pairwise_slope_diff"] = {f"{MODELS[i]}-{MODELS[j]}": float(b_pt[i] - b_pt[j])
                                        for i in range(len(MODELS)) for j in range(i + 1, len(MODELS))}
    dl = {k: T5.ci95(bt["delta"][k], keep) for k in RIVALS}
    res["Q2"] = {"sse_total": {k: one(v) for k, v in pt["sse"].items()},
                 "rmse_total": {k: float(np.sqrt(one(v) / (len(MODELS) * len(COMMON)))) for k, v in pt["sse"].items()},
                 "delta": {k: {"value": one(pt["delta"][k]), "ci95": dl[k], "reading": T5.read_delta(dl[k])} for k in RIVALS}}
    return res


# ------------------------------------------------------------------ 記録

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def outcome_rows(S, sts: dict) -> tuple[dict, dict]:
    """状態の鍵に成否を付ける（main_analysis.pairs と同じ確かめ）。"""
    ok = {}
    for lv in CONDS:
        pr, _ = MA.pairs(S, MODELS, f"{lv}_NAT")
        ok[lv] = {tuple(p["key"]): p for p in pr}
    rows, drop = {m: [] for m in MODELS}, Counter()
    for m in MODELS:
        for st in sts[m]:
            k = tuple(st["key"])
            miss = next((lv for lv in CONDS if k not in ok[lv]), None)
            if miss:
                drop[f"{miss}_success_missing"] += 1
                continue
            r = {"key": st["key"], "naive": ok[CONDS[0]][k]["y0"]}
            r.update({lv: ok[lv][k]["y1"] for lv in CONDS})
            rows[m].append(r)
    return rows, dict(drop)


def libero_common() -> dict:
    """LIBERO の 2 方策の、主の 6 設定だけの直線と傾きの差を返す（t5_cross_policy の式と記録、目標近傍の空把持）。"""
    rows = {}
    for m in T5.POLICIES:
        rows[m], _ = T5.load_rows("near", m)
        if len(rows[m]) != T5.POPS["near"]["expect"][m]:
            raise SystemExit(f"STOP: LIBERO {m} の状態の数 {len(rows[m])}")
    r = T5.analyze(rows, COMMON)
    return {"policy_lines": {m: r["policy"][m]["line"] for m in T5.POLICIES}, "d_slope": r["R1"]["d_slope"],
            "d_slope_ci95": r["R1"]["d_slope_ci95"], "R1": r["R1"]["reading"], "boot_n": r["boot_n"]}


def counts() -> int:
    S = MA.load_scores("MAIN")
    sts, drop = states(S)
    x, info = x_table(sts)
    bad = {m: v for m, v in info.items() if v["prefix_mismatch"]}
    res = {"script": "t5_own_seeds.py", "mode": "counts", "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "sha256": sha(HERE / "t5_own_seeds.py"),
           "states": {m: len(v) for m, v in sts.items()}, "states_total": sum(len(v) for v in sts.values()), "dropped": drop,
           "x_info": info, "x": x, "prefix_mismatch_policies": bad}
    if not bad:
        XFILE.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    return 0 if not bad else 2


def report(res: dict) -> str:
    L = ["==== 自作環境の 5 方策（空把持、主の 6 条件）"]
    a = res["own"]
    L.append(f"  初期状態のシード {a['groups']}  引き直し {a['boot_n']}（除いた {a['boot_dropped']}）")
    for m, p in a["policy"].items():
        L.append(f"  {m}: 状態 {p['n']}・ガイダンスなしの成功 {p['naive_success']}  直線 y = {p['line']['a']:.3f} + ({p['line']['b']:.3f})x"
                 f"  傾きの区間 {T5.fmt(p['line']['b_ci95'])}")
        L.append("     " + "  ".join(f"{lv} x {p['x'][lv]:.3f} y {p['ratio'][lv]:.3f}" for lv in CONDS))
    q1 = a["Q1"]
    L.append(f"  Q1 {q1['reading']}：Q {q1['Q']:.2f}（自由度 {q1['df']}）p {q1['p']:.3f}・τ {q1['tau']:.3f}・重みつきの平均の傾き {q1['weighted_mean_slope']:.3f}")
    L.append("     10 組の傾きの差：" + "・".join(f"{v:+.2f}" for v in q1["pairwise_slope_diff"].values()))
    q2 = a["Q2"]
    L.append("  Q2 方策を除いた予測（30 点の RMSE）：" + "・".join(f"{k} {q2['rmse_total'][k]:.3f}" for k in ("pull",) + RIVALS))
    for k in RIVALS:
        d = q2["delta"][k]
        L.append(f"     delta（{k} − pull）{d['value']:+.4f} {T5.fmt(d['ci95'])} → {d['reading']}")
    lb, q3 = res["libero_common6"], res["Q3"]
    L.append(f"==== LIBERO（目標近傍の空把持、同じ 6 条件）：傾き π0.5 {lb['policy_lines']['pi05']['b']:.3f}・SmolVLA {lb['policy_lines']['sv']['b']:.3f}"
             f"  差 D {lb['d_slope']:+.3f} {T5.fmt(lb['d_slope_ci95'])}（{lb['R1']}）")
    L.append(f"  Q3 {q3['reading']}：|D| {abs(q3['D']):.3f} 対 1.96·√2·τ {q3['seed_band']:.3f}")
    return "\n".join(L)


# ------------------------------------------------------------------ 確かめ

def selftest() -> int:
    ok = True
    c = cochran(np.array([-1.0, -1.0, -1.0, -1.0, -1.0]), np.array([0.1] * 5))
    ok &= abs(c["Q"]) < 1e-12 and c["tau"] == 0.0 and abs(c["p"] - 1.0) < 1e-12
    c = cochran(np.array([-3.0, -1.0, 0.0, 1.0, -2.0]), np.array([0.01] * 5))
    ok &= c["p"] < 1e-6 and c["tau"] > 1.0
    ok &= read_q3(0.5, 0.0) == READ_Q3[0] and read_q3(0.5, 0.3) == READ_Q3[1] and read_q3(1.0, 0.3) == READ_Q3[2]
    rng = np.random.default_rng(3)
    x = {m: {lv: v for lv, v in zip(CONDS, (0.03, 0.06, 0.12, 0.12, 0.10, 0.39, 0.05, 0.36))} for m in MODELS}
    rows = {}
    for m in MODELS:
        rr = []
        for s in range(100):
            for col in ("red", "green", "blue"):
                r = {"key": [m, str(300000 + s), col], "naive": bool(rng.random() < 0.4)}
                for lv in CONDS:
                    r[lv] = bool(rng.random() < 0.4 * (1.05 - 1.6 * x[m][lv]))
                rr.append(r)
        rows[m] = rr
    a = analyze(rows, x, seed=2, n_boot=1000)
    ok &= a["Q1"]["reading"] == READ_Q1[1] and a["Q2"]["delta"]["none"]["reading"] == T5.READ_DELTA[0]
    ok &= len(a["Q1"]["pairwise_slope_diff"]) == 10
    tot = {m: np.concatenate([[1000.0], [1000.0 * (1.0 - 1.5 * x[m][lv]) for lv in CONDS]])[None, :] for m in MODELS}
    ch = chain(tot, x)
    ok &= abs(float(ch["sse"]["pull"][0])) < 1e-18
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
    if not XFILE.exists():
        raise SystemExit("STOP: 先に --counts を実行して、追従度を t5_own_x.json に書く")
    fixed = json.loads(XFILE.read_text(encoding="utf-8"))
    S = MA.load_scores("MAIN")
    sts, drop = states(S)
    x, info = x_table(sts)
    for m in MODELS:
        for lv in CONDS:
            v0, v1 = fixed["x"][m][lv], x[m][lv]
            if v0 is None or v1 is None or abs(v0 - v1) > 1e-12:
                raise SystemExit(f"STOP: t5_own_x.json の追従度と合わない: {m} {lv} {v0} {v1}")
    rows, drop2 = outcome_rows(S, sts)
    res = {"script": "t5_own_seeds.py", "sha256": {n: sha(HERE / n) for n in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": "事後・探索（登録の外）。5 方策を合わせた成功率は既に見ている。S11・SW1 の記録は読まない。",
           "x_fixed": {"file": XFILE.name, "sha256": sha(XFILE)}, "dropped_states": drop, "dropped_outcome": drop2, "x_info": info,
           "h_rows": H_ROWS, "n_boot": N_BOOT, "seed": SEED, "own": analyze(rows, x)}
    res["libero_common6"] = libero_common()
    tau, d = res["own"]["Q1"]["tau"], res["libero_common6"]["d_slope"]
    res["Q3"] = {"D": d, "D_ci95": res["libero_common6"]["d_slope_ci95"], "tau": tau, "seed_band": 1.96 * math.sqrt(2) * tau,
                 "reading": read_q3(d, tau)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
