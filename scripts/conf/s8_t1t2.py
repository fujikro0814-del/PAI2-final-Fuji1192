"""分岐点の推論の行動チャンクから、追従度を RTC の更新の簡単なモデル K_i(ρ) で説明できるかを調べる（成否は読まない）。

モデル（k_rows）：LeRobot 0.6.1 の RTC（J = I、Euler 法の 10 段）で、推定した最終のチャンク Â¹ の生成途中のチャンク A^τ への感度を
  ∂Â¹/∂A^τ ＝ ρI とおいたときのステップ i の追従度。ρ = 1（速度場が A^τ によらない）で 1 − Π(1 − Δ g_j W_i)、ρ = 0（Â¹ が A^τ によらない）で Δ g_9 W_i。
測る量（chunk_terms）：ステップ・次元ごとの分子 (g − u)(p − u) と分母 (p − u)²（正規化空間の 7 次元）。区間 delay（第 0〜3 ステップ）・
  near（第 4〜19）・far（第 20〜39）ごとに分子と分母を別に足して割る。モデルの予測も同じ分母で重みをつけて平均する。
出力のキー T1：分岐点ごとの ρ を E44b5・ZEROSb5 の delay・near に当てはめ、ほかの 7 設定を予測した RMSE を、方策で 1 つの ρ・ρ = 1・ρ = 0 と比べる。
出力のキー T2：分岐点以後で参照チャンクが初めてグリッパを開いた推論で、実行したチャンクが閉じたままだった割合（捕捉、capture）と、
  K の第 0〜19 ステップの平均との順位相関、2 方策をまとめたロジスティック回帰に方策の項を足したときの尤度比の検定。
読む記録：outputs/libero/<dir>/<設定>_B1/<試行>_tape.npz（9 設定）と基準ロールアウトの類型の表。出力：outputs/libero/s8_t1t2.json。
chunk_terms・spearman・capture・k_table・collect はほかのスクリプトも使う。

  python scripts\\conf\\s8_t1t2.py
  python scripts\\conf\\s8_t1t2.py --selftest   K の表と回帰を確かめる"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import famL_analysis as F  # noqa: E402  類型の表で除く印（PRIOR_DROP）・試行の一覧（make_plan）
import s2_analysis as S2  # noqa: E402  捕捉（measures）
import s4_analysis as S4  # noqa: E402  類型の表（outcome=False）・5 cm での分け方（group）

LIB = ROOT / "outputs" / "libero"
MODELS = {"pi05": tuple(f"s4_pi05_{s}" for s in (3000, 4000, 5000, 6000, 7000, 8000)), "sv": ("s8_sv_3000", "s8_sv_4000")}
LEVELS = {"E44b5": (44, "EXP", 5.0), "ZEROSb5": (44, "ZEROS", 5.0), "E10b5": (10, "EXP", 5.0), "E20b5": (20, "EXP", 5.0),
          "E30b5": (30, "EXP", 5.0), "E44b1": (44, "EXP", 1.0), "E10Lb10": (10, "LINEAR", 10.0),
          "H44b5": (44, "EXP", 5.0), "R44b5": (44, "EXP", 5.0)}
ANCHORS = ("E44b5", "ZEROSb5")
NEW = ("E10b5", "E20b5", "E30b5", "E44b1", "E10Lb10", "H44b5", "R44b5")
# H44b5 はグリッパ（次元 6）だけ、R44b5 は並進・回転（次元 0〜5）だけ範囲 44。ほかの次元は推論遅延の区間だけ（ZEROS）。
PARTIAL = {"H44b5": [6], "R44b5": [0, 1, 2, 3, 4, 5]}
D, H, DT = 4, 50, 0.1
DIMS = list(range(7))
WIN = {"delay": (0, 4), "near": (4, 20), "far": (20, 40)}
PRIMARY = ("delay", "near")
GRID = np.round(np.linspace(0.0, 1.0, 101), 2)
ROWS, HZ, S_EXEC, ROT = 20, 20.0, 6, (3, 4, 5)
N_BOOT, BOOT_SEED, N_PERM = 2000, 20261121, 20000
GROUPS = ("near", "far", "held")
DEPS = ("s8_t1t2.py", "s4_analysis.py", "famL_analysis.py", "s2_analysis.py")


# ------------------------------------------------------------------ 追従度のモデル

def weights(end: int, sched: str) -> np.ndarray:
    w = np.zeros(H)
    w[:D] = 1.0
    if sched != "ZEROS":
        for i in range(D, min(end, H)):
            lin = (end - i) / (end - D + 1)
            w[i] = lin if sched == "LINEAR" else lin * math.expm1(lin) / (math.e - 1)
    return w


def gsched(beta: float) -> np.ndarray:
    return np.array([beta if j == 0 else min(beta, ((j / 10) ** 2 + (1 - j / 10) ** 2) / ((j / 10) * (1 - j / 10))) for j in range(10)])


def k_rows(w: np.ndarray, beta: float, rho: float) -> np.ndarray:
    """ステップごとの K_i(ρ) を Euler 法の 10 段で求める（w はステップごとの重み W_i）。Δ = 0.1、t_j = 1 − j/10、τ = j/10 として
    δ_0 = 0、δ_{j+1} = [1 − Δ(1 − ρ)/t_j − Δ g_j W_i ρ] δ_j + Δ g_j W_i、K_i = δ_10。g_j = min(β, (τ² + (1 − τ)²)/(τ(1 − τ)))（τ = 0 では β）。"""
    g = gsched(beta)
    delta = np.zeros_like(w, dtype=float)
    for j in range(10):
        t = 1.0 - j / 10
        delta = (1.0 - DT * (1.0 - rho) / t - DT * g[j] * w * rho) * delta + DT * g[j] * w
    return delta


def level_weights(lv: str) -> np.ndarray:
    """設定の (ステップ, 次元) ごとの重み W を返す。H44b5・R44b5 は次元によって範囲が違う（PARTIAL）。"""
    end, sched, _ = LEVELS[lv]
    full, zero = weights(end, sched), weights(end, "ZEROS")
    w = np.repeat(full[:, None], 7, axis=1)
    if lv in PARTIAL:
        w = np.repeat(zero[:, None], 7, axis=1)
        w[:, PARTIAL[lv]] = full[:, None]
    return w


def k_table() -> dict:
    """全設定の K を ρ の格子（GRID：0〜1、0.01 刻み）で求める。返り値は {設定: 配列 [ρ, ステップ, 次元]}。"""
    out = {}
    for lv, (_, _, beta) in LEVELS.items():
        w = level_weights(lv)
        out[lv] = np.stack([k_rows(w, beta, r) for r in GRID])
    return out


# ------------------------------------------------------------------ 記録（成否を読まない）

def chunk_terms(tape: Path, b1: int):
    """分岐点の推論の、ステップ × 次元ごとの追従度の分子 (g − u)(p − u) と分母 (p − u)² を返す（正規化空間の raw、前チャンクと重なるステップ）。
    参照チャンクがなければ None。"""
    if not tape.exists():
        return None
    with np.load(tape) as z:
        if "shadow_raw" not in z.files or b1 < 1 or b1 >= len(z["raw"]):
            return None
        g, u = z["raw"][b1][:, DIMS].astype(float), z["shadow_raw"][b1][:, DIMS].astype(float)
        if not np.isfinite(u).all():
            return None
        sh = int(z["k_obs"][b1] - z["k_obs"][b1 - 1])
        p = z["raw"][b1 - 1][sh:, DIMS].astype(float)
    n = min(len(p), H - sh)
    return (g[:n] - u[:n]) * (p[:n] - u[:n]), (p[:n] - u[:n]) ** 2


def capture(tape: Path, b1: int) -> dict | None:
    if not tape.exists():
        return None
    with np.load(tape) as z:
        if "shadow_post" not in z.files:
            return None
        m = S2.measures(z["post"], z["shadow_post"], z["k_obs"], b1, ROWS, S_EXEC, HZ, ROT)
    return {"n_star": m["n_star"], "held": m.get("held"), "lock_s": m.get("lock_s")}


def win_obs(num, den) -> dict:
    out = {}
    for k, (a, b) in WIN.items():
        s = den[a:b].sum()
        out[k] = float(num[a:b].sum() / s) if s > 1e-12 else None
    return out


def win_pred(kt: np.ndarray, den: np.ndarray) -> dict:
    """区間ごとに、ρ の格子ごとの K の予測を分母 (p − u)² の重みで平均する。kt は [ρ, ステップ, 次元]。返り値は {区間: 配列}。"""
    out = {}
    n = den.shape[0]
    for k, (a, b) in WIN.items():
        dd = den[a:b]
        s = dd.sum()
        out[k] = (kt[:, a:min(b, n), :] * dd[None]).sum((1, 2)) / s if s > 1e-12 else None
    return out


# ------------------------------------------------------------------ 統計

def spearman(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankavg(x), rankavg(y))[0, 1])


def rankavg(v: np.ndarray) -> np.ndarray:
    """順位を返す（同点は平均の順位）。"""
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[o] = np.arange(len(v), dtype=float)
    for val in np.unique(v):
        m = v == val
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def perm_p(x, y, n=N_PERM, seed=BOOT_SEED) -> float | None:
    r0 = spearman(x, y)
    if r0 is None:
        return None
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    hits = sum((spearman(x, rng.permutation(y)) or -2) >= r0 - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def wilson(k: int, n: int) -> list | None:
    if n == 0:
        return None
    z, p = 1.959964, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def logit_fit(X: np.ndarray, y: np.ndarray, iters=50):
    """ロジスティック回帰を IRLS で当てはめ、係数・対数尤度・標準誤差を返す。"""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p * (1 - p) + 1e-9
        Hm = X.T @ (X * W[:, None])
        step = np.linalg.solve(Hm, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-X @ b)), 1e-12, 1 - 1e-12)
    ll = float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))))
    return b, ll, se


def chi2_sf1(x: float) -> float:
    return math.erfc(math.sqrt(max(x, 0) / 2))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ 本体

def collect(kt: dict) -> dict:
    plan = F.make_plan(list(S4.SUITES), "0-9", "0-49")
    data = {}
    for pol, dirs in MODELS.items():
        states, skipped = [], defaultdict(int)
        for dn in dirs:
            d = LIB / dn
            rows, _, _ = S4.type_rows(d, plan, outcome=False)
            for st, r in rows.items():
                g = S4.group(r)
                if g not in GROUPS or r["cat"] == F.PRIOR_DROP:
                    continue
                b1 = int(r["B1"])
                rec = {"stem": f"{dn}/{st}", "group": g, "task": f"{r['suite']}_t{r['task_id']}", "obs": {}, "pred": {}, "cap": {}}
                ok = True
                for lv in LEVELS:
                    tp = d / f"{lv}_B1" / f"{st}_tape.npz"
                    t = chunk_terms(tp, b1)
                    if t is None:
                        ok = False
                        skipped[f"no_shadow_{lv}"] += 1
                        break
                    num, den = t
                    rec["obs"][lv] = win_obs(num, den)
                    rec["pred"][lv] = win_pred(kt[lv], den)
                    rec["cap"][lv] = capture(tp, b1)
                if ok:
                    states.append(rec)
        data[pol] = {"states": states, "skipped": dict(skipped)}
    return data


def sse_vec(rec, levels, wins) -> np.ndarray:
    """ρ の格子ごとに、levels・wins の観測と予測の二乗誤差の和を返す。"""
    s = np.zeros(len(GRID))
    for lv in levels:
        for w in wins:
            o, p = rec["obs"][lv][w], rec["pred"][lv][w]
            if o is not None and p is not None:
                s += (p - o) ** 2
    return s


def t1(states: list) -> dict:
    fit = [sse_vec(r, ANCHORS, PRIMARY) for r in states]
    i_pol = int(np.argmin(np.sum(fit, 0)))
    for r, f in zip(states, fit):
        r["i_state"] = int(np.argmin(f))
    i0, i1 = 0, len(GRID) - 1
    models = {"state_rho": lambda r: r["i_state"], "policy_rho": lambda r: i_pol, "rho_1": lambda r: i1, "rho_0": lambda r: i0}
    out = {"policy_rho": float(GRID[i_pol]),
           "state_rho": {"median": float(np.median([GRID[r["i_state"]] for r in states])),
                         "iqr": [float(v) for v in np.percentile([GRID[r["i_state"]] for r in states], [25, 75])],
                         "share_at_0": float(np.mean([r["i_state"] == 0 for r in states])),
                         "share_at_1": float(np.mean([r["i_state"] == i1 for r in states]))}}
    # 分岐点ごとの二乗誤差（ほかの 7 設定）
    per = {m: [] for m in models}
    for r in states:
        for m, f in models.items():
            i = f(r)
            e = {w: [(r["pred"][lv][w][i] - r["obs"][lv][w]) ** 2 for lv in NEW
                     if r["obs"][lv][w] is not None and r["pred"][lv][w] is not None] for w in WIN}
            per[m].append(e)
    rm = {}
    for m in models:
        rm[m] = {w: float(np.sqrt(np.mean([x for e in per[m] for x in e[w]]))) for w in WIN}
        rm[m]["primary"] = float(np.sqrt(np.mean([x for e in per[m] for w in PRIMARY for x in e[w]])))
        rm[m]["primary_by_group"] = {g: float(np.sqrt(np.mean([x for e, r in zip(per[m], states) if r["group"] == g for w in PRIMARY for x in e[w]])))
                                     for g in GROUPS if any(r["group"] == g for r in states)}
    out["rmse_new_levels"] = rm
    # 課題を単位にしたブートストラップ：RMSE（方策で 1 つの ρ）− RMSE（分岐点ごとの ρ）
    tasks = sorted({r["task"] for r in states})
    by_t = {t: [i for i, r in enumerate(states) if r["task"] == t] for t in tasks}
    sse = {m: np.array([sum(sum(e[w]) for w in PRIMARY) for e in per[m]]) for m in ("state_rho", "policy_rho")}
    cnt = np.array([sum(len(e[w]) for w in PRIMARY) for e in per["state_rho"]])
    rng = np.random.default_rng(BOOT_SEED)
    diffs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([by_t[t] for t in rng.choice(tasks, len(tasks))])
        n = cnt[idx].sum()
        diffs.append(math.sqrt(sse["policy_rho"][idx].sum() / n) - math.sqrt(sse["state_rho"][idx].sum() / n))
    d0 = rm["policy_rho"]["primary"] - rm["state_rho"]["primary"]
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    out["primary_diff_policy_minus_state"] = {"value": d0, "ci95": ci, "n_tasks": len(tasks),
                                              "verdict": "支持" if ci[0] > 0 else ("不支持" if ci[1] < 0 else "判定不能")}
    # 設定・区間ごとの偏り（観測 − 予測）と、分岐点をまたいだ観測と予測の順位相関
    desc = {}
    for lv in NEW:
        b = {}
        for w in WIN:
            pr = [(r["pred"][lv][w][r["i_state"]], r["obs"][lv][w]) for r in states if r["obs"][lv][w] is not None and r["pred"][lv][w] is not None]
            if pr:
                b[w] = {"n": len(pr), "obs_mean": float(np.mean([o for _, o in pr])), "pred_mean": float(np.mean([p for p, _ in pr])),
                        "bias_obs_minus_pred": float(np.mean([o - p for p, o in pr])), "spearman_state": spearman([p for p, _ in pr], [o for _, o in pr])}
        desc[lv] = b
    out["by_level_state_rho"] = desc
    return out


def kmean_0_19(kt_lv: np.ndarray, i: int) -> float:
    return float(kt_lv[i, :ROWS, :].mean())


def t2(data: dict, kt: dict, t1res: dict) -> dict:
    out = {"by_policy": {}}
    X, y, pol_ind, per_pol = [], [], [], {}
    for k, (pol, blk) in enumerate(data.items()):
        states = blk["states"]
        i_pol = int(round(t1res[pol]["policy_rho"] * 100))
        rows = {}
        for lv in LEVELS:
            cs = [(r, r["cap"][lv]) for r in states if r["cap"][lv] and r["cap"][lv]["n_star"] is not None]
            held = [bool(c["held"]) for _, c in cs]
            rows[lv] = {"n_states": len(states), "n_with_n_star": len(cs), "captured": int(sum(held)),
                        "rate": (sum(held) / len(cs)) if cs else None, "wilson95": wilson(int(sum(held)), len(cs)),
                        "lock_s_median_captured": (float(np.median([c["lock_s"] for _, c in cs if c["held"]])) if any(held) else None),
                        "strength_policy_rho": kmean_0_19(kt[lv], i_pol)}
            for r, c in cs:
                X.append(kmean_0_19(kt[lv], r["i_state"]))
                y.append(1.0 if c["held"] else 0.0)
                pol_ind.append(float(k))
        lv_ok = [lv for lv in LEVELS if rows[lv]["rate"] is not None]
        sx, sy = [rows[lv]["strength_policy_rho"] for lv in lv_ok], [rows[lv]["rate"] for lv in lv_ok]
        rho_s = spearman(sx, sy)
        p = perm_p(sx, sy)
        out["by_policy"][pol] = {"levels": rows, "spearman_rate_vs_strength": rho_s, "perm_p_one_sided": p,
                                 "verdict_order": "支持" if (rho_s is not None and rho_s > 0 and p is not None and p < 0.05) else "支持せず"}
        per_pol[pol] = k
    X, y, pi = np.array(X), np.array(y), np.array(pol_ind)
    b1, ll1, se1 = logit_fit(np.column_stack([np.ones_like(X), X]), y)
    b2, ll2, se2 = logit_fit(np.column_stack([np.ones_like(X), X, pi]), y)
    lr = 2 * (ll2 - ll1)
    pv = chi2_sf1(lr)
    out["pooled_logit"] = {"n": int(len(y)), "policy_code": per_pol,
                           "held_on_K": {"coef": [float(v) for v in b1], "se": [float(v) for v in se1], "loglik": ll1},
                           "held_on_K_plus_policy": {"coef": [float(v) for v in b2], "se": [float(v) for v in se2], "loglik": ll2},
                           "lr_stat": float(lr), "p": float(pv),
                           "verdict_policy_explained_by_rho": "ρ で説明できる" if pv >= 0.05 else "ρ だけでは説明できない"}
    return out


def selftest() -> int:
    tab = {(5.0, 1.0): (0.50, 0.62, 0.74, 0.86, 0.99), (5.0, 0.6): (0.30, 0.41, 0.55, 0.71, 0.91), (5.0, 0.3): (0.15, 0.22, 0.33, 0.47, 0.68),
           (1.0, 1.0): (0.10, 0.18, 0.29, 0.44, 0.65), (1.0, 0.6): (0.06, 0.11, 0.19, 0.30, 0.46), (10.0, 1.0): (0.91, 0.93, 0.96, 0.98, 1.00)}
    bad = 0
    for (beta, w), want in tab.items():
        got = [float(k_rows(np.array([w]), beta, r)[0]) for r in (0, 0.25, 0.5, 0.75, 1.0)]
        okk = all(abs(a - b) <= 0.011 for a, b in zip(got, want))
        bad += not okk
        print(f"beta={beta:4.1f} W={w:.1f} got {' '.join(f'{v:.2f}' for v in got)} want {' '.join(f'{v:.2f}' for v in want)} {'ok' if okk else 'NG'}")
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    yy = (rng.random(4000) < 1 / (1 + np.exp(-(0.5 + 1.5 * x)))).astype(float)
    b, _, _ = logit_fit(np.column_stack([np.ones_like(x), x]), yy)
    okl = abs(b[0] - 0.5) < 0.15 and abs(b[1] - 1.5) < 0.2
    bad += not okl
    print(f"logit coef {b[0]:.2f} {b[1]:.2f} (want 0.5 1.5) {'ok' if okl else 'NG'}")
    print(f"spearman {spearman([1, 2, 3, 4], [1, 3, 2, 4]):.2f} (want 0.80), chi2_sf1(3.841) {chi2_sf1(3.841):.3f} (want 0.050)")
    print("SELFTEST", "OK" if not bad else f"NG {bad}")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    kt = k_table()
    data = collect(kt)
    res = {"script": "s8_t1t2.py", "sha256": {n: sha(HERE / n) for n in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": "探索（登録の外）。腕の json（成否）は読まない。基準は回す前に冒頭の説明で固定。", "skipped": {}, "T1": {}}
    for pol, blk in data.items():
        res["skipped"][pol] = {"states_used": len(blk["states"]), **blk["skipped"]}
        res["T1"][pol] = t1(blk["states"])
    res["T2"] = t2(data, kt, res["T1"])
    out = LIB / "s8_t1t2.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    for pol, r in res["T1"].items():
        rm = r["rmse_new_levels"]
        d = r["primary_diff_policy_minus_state"]
        print(f"T1 {pol}: states {res['skipped'][pol]['states_used']} policy rho {r['policy_rho']:.2f} state rho med {r['state_rho']['median']:.2f} "
              f"iqr {r['state_rho']['iqr'][0]:.2f}-{r['state_rho']['iqr'][1]:.2f}")
        for m in ("state_rho", "policy_rho", "rho_1", "rho_0"):
            print(f"   rmse {m:10s} primary {rm[m]['primary']:.3f}  delay {rm[m]['delay']:.3f} near {rm[m]['near']:.3f} far {rm[m]['far']:.3f}")
        print(f"   diff policy-state {d['value']:.4f} ci {d['ci95'][0]:.4f}..{d['ci95'][1]:.4f} -> {d['verdict']}")
        for lv, b in r["by_level_state_rho"].items():
            print("   " + lv.ljust(8) + " ".join(f"{w}: obs {x['obs_mean']:.2f} pred {x['pred_mean']:.2f} rs {x['spearman_state'] if x['spearman_state'] is None else round(x['spearman_state'], 2)}"
                                          for w, x in b.items()))
    for pol, r in res["T2"]["by_policy"].items():
        print(f"T2 {pol}: spearman {r['spearman_rate_vs_strength']} p {r['perm_p_one_sided']} -> {r['verdict_order']}")
        for lv, x in r["levels"].items():
            print(f"   {lv:8s} strength {x['strength_policy_rho']:.3f} captured {x['captured']}/{x['n_with_n_star']} (states {x['n_states']})")
    pl = res["T2"]["pooled_logit"]
    print(f"T2 pooled: n {pl['n']} coef K {pl['held_on_K']['coef'][1]:.2f}  +policy coef {pl['held_on_K_plus_policy']['coef'][2]:.2f} "
          f"LR {pl['lr_stat']:.2f} p {pl['p']:.4f} -> {pl['verdict_policy_explained_by_rho']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
