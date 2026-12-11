"""チャンク境界の量と状態の連続量を記録から求め、その区切りごとに、ガイダンスによる境界での指令の変化の減少と成功率の低下を数える。

読み込み（load・targets）・状態の量（states）・チャンク境界の量（seam_table）・区切りとブートストラップ（edges_of・bin_of・grip_class・
boot_ratio・spearman_boot）は、s8_persistence.py・s9_precheck_held.py・s9_analysis.py も使う。
  状態（行動 k を実行する直前）：d ＝ 手先と目標の物体の距離 [m]、g ＝ グリッパの開度 [m]、s ＝ 手先の速さ [m/s]。
  チャンク境界（新しいチャンクの実行が始まる行動 k）：実行区間の 6 ステップで、ガイダンスなしのチャンク U（基準ロールアウトは post、
  分岐ロールアウトは参照チャンク shadow_post）と前チャンクの未実行部分 P を比べる。J ＝ 実行した並進の指令の変化 |a[k, 0:3] − a[k−1, 0:3]|、
  Jc・base ＝ a[k−1] から U・P の最初のステップへの同じ変化、Darm ＝ U と P の並進の差の平均、Dgrip ＝ 開閉（> 0 が閉）が U と P で違うステップの割合、
  change ＝ 開閉の多数決が U と P で違う、suppressed ＝ change があるのに実行したチャンクの開閉が P と同じ（抑え込み）。
集計（outputs/libero/s8_continuous_state.json）：基準ロールアウトと ZEROSb5・E10Lb10・E44b5 のフルロールアウトでの d・g・s の 5 分位ごとの J と
最初の把持の失敗の割合、分岐点の状態の区切りごとの分岐後の成功率、分岐の後の Jc − J と抑え込みの率（区間は課題を単位にしたブートストラップ）。

  python scripts\\conf\\s8_continuous_state.py              集計して json を書く
  python scripts\\conf\\s8_continuous_state.py --selftest   作った記録でチャンク境界の量を確かめる
  python scripts\\conf\\s8_continuous_state.py --report     書いた json を表にして表示する"""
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
import analyze_libero_survey as AN  # noqa: E402  把持の試みの定義
import famL_analysis as F  # noqa: E402
import s4_analysis as S4  # noqa: E402
import s8_analysis as S8  # noqa: E402
import s8_benefit_side as B  # noqa: E402  対応のある比較（paired）・パーセンタイル

LIB = B.LIB
OUT = LIB / "s8_continuous_state.json"
DT = 0.05
H = 6                                   # 推論の間隔 s（1 回の推論で実行されるステップ数、0.3 s）
NB = 5
N_BOOT, SEED = 2000, 20261122
THROUGH = B.THROUGH                     # 基準ロールアウト（naive）と、フルロールアウトの ZEROSb5・E10Lb10・E44b5
LEVELS = tuple(S8.LEVELS)
REF = "ZEROSb5"
XS = ("d", "g", "s")
DIFFS = (("ZEROSb5", "E44b5"), ("naive", "ZEROSb5"), ("ZEROSb5", "E10Lb10"))
KEYS = ("eef", "action", "exec_chunk", "obj_pos", "pad_l", "pad_r", "grip_q")
SEAM_F = ("J", "d", "g", "s", "Jc", "base", "Darm", "Dgrip")
SEAM_B = ("change", "to_open", "suppressed", "valid")
DEPS = ("s8_continuous_state.py", "s8_benefit_side.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py", "main_analysis.py")


# ------------------------------------------------------------------ 読み込みとチャンク境界の量

def load(dirp: Path, st: str, tape: bool = False):
    with np.load(dirp / f"{st}.npz") as z:
        arrs = {k: z[k] for k in KEYS}
    tp = None
    p = dirp / f"{st}_tape.npz"
    if tape and p.exists():
        with np.load(p) as z:
            tp = {k: z[k] for k in ("post", "shadow_post") if k in z.files}
    return arrs, F.read_json(dirp / f"{st}.json"), tp


def targets(meta: dict) -> list:
    names = meta.get("objects") or []
    return [names.index(n) for n in (meta.get("goal_targets") or []) if n in names]


def states(arrs: dict, tgt: list):
    """行動 k を実行する直前の d・g・s の配列を返す（長さは行動の数。目標の物体がなければ d は nan、s[0] は nan）。"""
    n = len(arrs["action"])
    eef, gq = np.asarray(arrs["eef"], float), np.asarray(arrs["grip_q"], float)
    if tgt:
        pos = np.asarray(arrs["obj_pos"], float)[:n][:, tgt, :]
        d = np.linalg.norm(eef[:n, None, :] - pos, axis=2).min(axis=1)
    else:
        d = np.full(n, np.nan)
    g = np.abs(gq[:n, 0] - gq[:n, 1])
    s = np.full(n, np.nan)
    s[1:] = np.linalg.norm(eef[1:n] - eef[:n - 1], axis=1) / DT
    return d, g, s


def seam_table(arrs: dict, tgt: list, tape: dict | None = None, ctrl: str = "post", cut: int = 0) -> dict:
    """チャンク境界ごとの量（J・Jc・base・Darm・Dgrip・change・suppressed など。定義はモジュールの docstring）と、
    境界以外のステップの値（rest_*）を返す。ctrl はガイダンスなしのチャンクのキー（post か shadow_post）。cut > 0 なら行動 k ≥ cut だけ。"""
    a = np.asarray(arrs["action"], float)
    ch = np.asarray(arrs["exec_chunk"])
    n = len(a)
    d, g, s = states(arrs, tgt)
    out = {"_d": d, "_g": g, "_s": s}
    if n < 2:
        ks = kr = np.zeros(0, int)
        jt = np.zeros(0)
    else:
        live = ch[:, 0] >= 0
        ok = live[1:] & live[:-1]                 # 添字 i は行動 k = i + 1
        if cut > 0:
            ok[:max(cut - 1, 0)] = False
        sm = (ch[1:, 0] != ch[:-1, 0]) & ok
        ks, kr = np.nonzero(sm)[0] + 1, np.nonzero(ok & ~sm)[0] + 1
        jt = np.linalg.norm(a[1:, :3] - a[:-1, :3], axis=1)
    m = len(ks)
    out.update({"k": ks, "J": jt[ks - 1] if m else np.zeros(0), "d": d[ks], "g": g[ks], "s": s[ks],
                "rest_J": jt[kr - 1] if len(kr) else np.zeros(0), "rest_d": d[kr], "rest_g": g[kr], "rest_s": s[kr]})
    for nm in ("Jc", "base", "Darm", "Dgrip"):
        out[nm] = np.full(m, np.nan)
    for nm in SEAM_B:
        out[nm] = np.zeros(m, bool)
    if tape is None or ctrl not in tape or m == 0:
        return out
    post, u_all = np.asarray(tape["post"], float), np.asarray(tape[ctrl], float)
    L = post.shape[1]
    j, r0, jp, rp = ch[ks, 0], ch[ks, 1], ch[ks - 1, 0], ch[ks - 1, 1]
    idx = np.nonzero((r0 + H <= L) & (rp + 1 + H <= L) & (j < len(post)) & (jp < len(post)))[0]
    if not len(idx):
        return out
    rr = np.arange(H)
    U = u_all[j[idx, None], r0[idx, None] + rr]
    G = post[j[idx, None], r0[idx, None] + rr]
    P = post[jp[idx, None], rp[idx, None] + 1 + rr]
    fin = np.isfinite(U).all(axis=(1, 2)) & np.isfinite(G).all(axis=(1, 2)) & np.isfinite(P).all(axis=(1, 2))
    idx, U, G, P = idx[fin], U[fin], G[fin], P[fin]
    pa = a[ks[idx] - 1, :3]
    out["Jc"][idx] = np.linalg.norm(U[:, 0, :3] - pa, axis=1)
    out["base"][idx] = np.linalg.norm(P[:, 0, :3] - pa, axis=1)
    out["Darm"][idx] = np.linalg.norm(U[:, :, :3] - P[:, :, :3], axis=2).mean(axis=1)
    out["Dgrip"][idx] = ((U[:, :, 6] > 0) != (P[:, :, 6] > 0)).mean(axis=1)
    oc, og, op = ((X[:, :, 6] <= 0).mean(axis=1) >= 0.5 for X in (U, G, P))
    out["change"][idx] = oc != op
    out["to_open"][idx] = (oc != op) & oc
    out["suppressed"][idx] = (oc != op) & (og == op)
    out["valid"][idx] = True
    return out


# ------------------------------------------------------------------ 数え方の部品

def fm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else None


def cat(A: dict, nm: str):
    return np.concatenate(A[nm]) if A[nm] else np.zeros(0)


def edges_of(x, qs):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return np.quantile(x, qs) if x.size else np.full(len(qs), np.nan)


def bin_of(x, edges):
    x = np.asarray(x, float)
    b = np.searchsorted(edges, x, side="right")
    b[~np.isfinite(x)] = -1
    return b


def grip_class(x):
    """Dgrip を 3 つに分けた番号を返す：0（0）・1（0 より大きく 0.5 未満）・2（0.5 以上）、nan は −1。"""
    x = np.asarray(x, float)
    b = np.where(x <= 0, 0, np.where(x < 0.5, 1, 2))
    b[~np.isfinite(x)] = -1
    return b


def boot_ratio(num, den, task, n_tasks: int, rng) -> dict:
    """Σ num ÷ Σ den と、課題を単位にしたブートストラップの 95 % 区間を返す。"""
    num, den, task = np.asarray(num, float), np.asarray(den, float), np.asarray(task, int)
    S = np.bincount(task, weights=num, minlength=n_tasks)
    C = np.bincount(task, weights=den, minlength=n_tasks)
    if C.sum() == 0:
        return {"est": None, "ci95": None}
    idx = rng.integers(0, n_tasks, (N_BOOT, n_tasks))
    s, c = S[idx].sum(axis=1), C[idx].sum(axis=1)
    v = s[c != 0] / c[c != 0]
    return {"est": float(S.sum() / C.sum()), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}


def spearman_boot(x, y, task, rng) -> dict:
    x, y, task = np.asarray(x, float), np.asarray(y, float), np.asarray(task)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, task = x[ok], y[ok], task[ok]

    def rho(i):
        if len(i) < 3 or np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            return np.nan
        return float(np.corrcoef(rankdata(x[i]), rankdata(y[i]))[0, 1])
    by = defaultdict(list)
    for i, t in enumerate(task):
        by[t].append(i)
    ts = sorted(by)
    if len(x) < 3 or not ts:
        return {"n": int(len(x)), "rho": None, "ci95": None}
    dr = [rho(np.concatenate([by[ts[q]] for q in rng.integers(0, len(ts), len(ts))])) for _ in range(N_BOOT)]
    dr = np.array(dr)[np.isfinite(dr)]
    r = rho(np.arange(len(x)))
    return {"n": int(len(x)), "rho": None if np.isnan(r) else r,
            "ci95": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))] if dr.size else None}


# ------------------------------------------------------------------ 基準ロールアウトとフルロールアウトの集計

def seam_by_state(acc: dict, n_tasks: int, thr: float, rng) -> dict:
    out = {}
    for x in XS:
        edges = edges_of(cat(acc["naive"], x), [0.2, 0.4, 0.6, 0.8])
        blk = {"edges": edges.tolist(), "cond": {}, "diff": {}}
        SC = {}
        for c in THROUGH:
            J, tk = cat(acc[c], "J"), cat(acc[c], "task").astype(int)
            b, rJ, rb = bin_of(cat(acc[c], x), edges), cat(acc[c], "rest_J"), bin_of(cat(acc[c], "rest_" + x), edges)
            big = J > thr
            n_big = max(int(big[b >= 0].sum()), 1)
            S, C, rows = np.zeros((n_tasks, NB)), np.zeros((n_tasks, NB)), []
            for q in range(NB):
                mq, rq = b == q, rb == q
                row = {"n": int(mq.sum()), "mean": fm(J[mq]), "p90": B.pct(J[mq], 90), "rest_n": int(rq.sum()), "rest_mean": fm(rJ[rq]),
                       "rest_p90": B.pct(rJ[rq], 90), "big_share": fm(big[mq]), "share_of_big": float(big[mq].sum() / n_big)}
                if c == "naive":
                    dg, da, va = cat(acc[c], "Dgrip"), cat(acc[c], "Darm"), cat(acc[c], "valid").astype(bool)
                    row["decision_seam_share"] = fm(dg[mq & va] > 0)
                    row["Darm_mean"] = fm(da[mq & va])
                rows.append(row)
                S[:, q] = np.bincount(tk[mq], weights=J[mq], minlength=n_tasks)
                C[:, q] = np.bincount(tk[mq], minlength=n_tasks)
            blk["cond"][c], SC[c] = rows, (S, C)
        idx = rng.integers(0, n_tasks, (N_BOOT, n_tasks))
        with np.errstate(invalid="ignore", divide="ignore"):
            for a_, b_ in DIFFS:
                dd = SC[a_][0][idx].sum(axis=1) / SC[a_][1][idx].sum(axis=1) - SC[b_][0][idx].sum(axis=1) / SC[b_][1][idx].sum(axis=1)
                est = SC[a_][0].sum(axis=0) / SC[a_][1].sum(axis=0) - SC[b_][0].sum(axis=0) / SC[b_][1].sum(axis=0)
                blk["diff"][f"{a_}_minus_{b_}"] = [{"est": float(est[q]) if np.isfinite(est[q]) else None,
                                                    "ci95": [float(np.nanpercentile(dd[:, q], 2.5)), float(np.nanpercentile(dd[:, q], 97.5))]
                                                    if np.isfinite(dd[:, q]).any() else None} for q in range(NB)]
        out[x] = blk
    return out


def naive_by_grip(A: dict, thr: float) -> dict:
    J, va = cat(A, "J"), cat(A, "valid").astype(bool)
    cl, base = grip_class(cat(A, "Dgrip")), cat(A, "base")
    big = J > thr
    n, n_big = max(int(va.sum()), 1), max(int(big[va].sum()), 1)
    return {"n_valid": int(va.sum()),
            "class": [{"n": int((va & (cl == q)).sum()), "share": float((va & (cl == q)).sum() / n), "J_mean": fm(J[va & (cl == q)]),
                       "base_mean": fm(base[va & (cl == q)]), "big_share": fm(big[va & (cl == q)]),
                       "share_of_big": float(big[va & (cl == q)].sum() / n_big)} for q in range(3)]}


def first_grasp(first: dict, fcf: dict, cov: dict, n_tasks: int, rng) -> dict:
    out = {"dist": {}, "by_state": {}, "by_naive_cov": {}}
    for c in THROUGH:                                             # 設定ごとの閉じ始め c・d・s の中央値と ZEROSb5 との差
        v = first[c]
        blk = {"n": len(v), "fail_rate": fm([x["fail"] for x in v.values()]),
               **{f"median_{q}": (float(np.nanmedian([x[q] for x in v.values()])) if v else None) for q in ("c", "d", "s")}}
        if c != REF:
            ks = sorted(set(v) & set(first[REF]))
            tk = np.array([v[k]["task"] for k in ks], int)
            for q in ("c", "d", "s"):
                df = np.array([v[k][q] - first[REF][k][q] for k in ks], float)
                okq = np.isfinite(df)
                blk[f"minus_{REF}_{q}"] = {"n": int(okq.sum()), **boot_ratio(df[okq], np.ones(int(okq.sum())), tk[okq], n_tasks, rng)}
        out["dist"][c] = blk
    for q in ("d", "s"):                                          # 閉じ始めの d・s の 5 分位ごとの、最初の把持の失敗の割合
        edges = edges_of([x[q] for x in first["naive"].values()], [0.2, 0.4, 0.6, 0.8])
        blk = {"edges": edges.tolist(), "cond": {}}
        for c in THROUGH:
            xs = np.array([x[q] for x in first[c].values()], float)
            fl = np.array([x["fail"] for x in first[c].values()], bool)
            b = bin_of(xs, edges)
            blk["cond"][c] = [{"n": int((b == i).sum()), "share": float((b == i).mean()) if len(b) else None, "fail_rate": fm(fl[b == i])} for i in range(NB)]
        out["by_state"][q] = blk
    for nm, qs in (("Dpre", [1 / 3, 2 / 3]), ("Dclose", None)):  # 基準ロールアウトの Dpre（閉じ始めより前の Darm の平均）・Dclose（閉じ始めの Dgrip）の区切りごと
        vals = {k: v[nm] for k, v in cov.items()}
        edges = edges_of(list(vals.values()), qs) if qs else None
        cls = {k: (int(bin_of([v], edges)[0]) if qs else (-1 if not np.isfinite(v) else int(v > 0))) for k, v in vals.items()}
        blk = {"edges": edges.tolist() if qs else "0 / >0", "bins": []}
        for i in range(3 if qs else 2):
            keys = {k for k, b in cls.items() if b == i}
            row = {"n": len(keys), "rate": {c: fm([fcf[c][k] for k in keys if k in fcf[c]]) for c in THROUGH}, "vs_" + REF: {}}
            for c in THROUGH:
                if c != REF:
                    row["vs_" + REF][c] = B.paired({k: v for k, v in fcf[REF].items() if k in keys}, {k: v for k, v in fcf[c].items() if k in keys})
            blk["bins"].append(row)
        out["by_naive_cov"][nm] = blk
    return out


def through_part(mname: str, plan, tix: dict, rng) -> dict:
    td = LIB / S8.MODELS[mname]["through"]
    rows, _, fronts = S4.type_rows(td, plan, outcome=True)
    tr, drt = S8.through_rows(td, plan, rows, fronts, S8.THROUGH)
    acc = {c: defaultdict(list) for c in THROUGH}
    first, fcf, cov = {c: {} for c in THROUGH}, {c: {} for c in THROUGH}, {}
    for r in tr:
        st, ti = r["stem"], tix[r["task"]]
        for c in THROUGH:
            arrs, meta, tape = load(td / ("front" if c == "naive" else f"{c}_T0"), st, tape=(c == "naive"))
            tgt = targets(meta)
            t = seam_table(arrs, tgt, tape, "post")
            A = acc[c]
            for nm in ("J", "d", "g", "s", "rest_J", "rest_d", "rest_g", "rest_s"):
                A[nm].append(t[nm])
            A["task"].append(np.full(len(t["J"]), ti))
            if c == "naive":
                for nm in ("Darm", "Dgrip", "base", "valid"):
                    A[nm].append(t[nm])
            if not r["pick"]:
                continue
            rec = {"objects": meta["objects"], "goal_targets": meta["goal_targets"], "success": meta["success"], "n_steps": meta["n_steps"]}
            at = [x for x in AN.attempts_of(rec, arrs) if x["result"] != "短い閉じ（跳ね）"]
            fcf[c][st] = bool(at) and at[0]["result"] != "掴めた"
            if not at:
                continue
            c1 = int(at[0]["c"])
            first[c][st] = {"c": float(c1), "d": float(t["_d"][c1]), "s": float(t["_s"][c1]), "fail": at[0]["result"] != "掴めた", "task": ti}
            if c == "naive":
                pre = (t["k"] < c1) & t["valid"]
                i = np.nonzero(t["k"] <= c1)[0]
                cov[st] = {"Dpre": float(t["Darm"][pre].mean()) if pre.any() else np.nan,
                           "Dclose": float(t["Dgrip"][i[-1]]) if len(i) and t["valid"][i[-1]] else np.nan}
    thr = B.pct(cat(acc["naive"], "rest_J"), 99)
    return {"dir": td.name, "trials": len(tr), "excluded": drt, "pick_trials": int(sum(r["pick"] for r in tr)), "big_threshold_cmd_trans": thr,
            "seam_by_state": seam_by_state(acc, len(tix), thr, rng), "naive_by_Dgrip": naive_by_grip(acc["naive"], thr),
            "first_grasp": first_grasp(first, fcf, cov, len(tix), rng)}


# ------------------------------------------------------------------ 分岐ロールアウトの集計

def level_block(A: dict, n_tasks: int, rng, edges: dict) -> dict:
    """1 つの設定の分岐ロールアウトで、分岐の後のチャンク境界（参照チャンクのあるもの）を集計する。A は試行を連結した配列。"""
    n = len(A["J"])
    if n == 0:
        return {"n": 0}
    ben, tk, chg, sup, opn = A["Jc"] - A["J"], A["task"].astype(int), A["change"], A["suppressed"], A["to_open"]
    one = np.ones(n)

    def rate(mask):
        return {"n_change": int((chg & mask).sum()), "suppressed": int((sup & mask).sum()), "rate": fm(sup[chg & mask])}
    out = {"n": n, "trials": int(A["n_trials"]), "Jc_mean": fm(A["Jc"]), "J_mean": fm(A["J"]), "base_mean": fm(A["base"]),
           "benefit_mean": boot_ratio(ben, one, tk, n_tasks, rng), "change_share": fm(chg),
           "suppress": {**rate(np.ones(n, bool)), **{k: v for k, v in boot_ratio(sup & chg, chg, tk, n_tasks, rng).items() if k == "ci95"}},
           "suppress_to_open": rate(opn), "suppress_to_close": rate(chg & ~opn),
           "benefit_share_no_change": boot_ratio(ben * ~chg, ben, tk, n_tasks, rng),
           "benefit_share_Dgrip0": boot_ratio(ben * (A["Dgrip"] <= 0), ben, tk, n_tasks, rng),
           "by_group": {g: {"n": int((A["group"] == g).sum()), "benefit_mean": fm(ben[A["group"] == g]), **rate(A["group"] == g)}
                        for g in S8.GROUPS}, "bins": {}}
    for x in XS + ("Darm", "Dgrip"):
        b = grip_class(A[x]) if x == "Dgrip" else bin_of(A[x], edges[x])
        out["bins"][x] = [{"n": int((b == q).sum()), "Jc_mean": fm(A["Jc"][b == q]), "J_mean": fm(A["J"][b == q]), "base_mean": fm(A["base"][b == q]),
                           "benefit_mean": fm(ben[b == q]), "benefit_share": float(ben[b == q].sum() / ben[b >= 0].sum()) if ben[b >= 0].sum() else None,
                           **rate(b == q)} for q in range(3 if x == "Dgrip" else NB)]
    return out


def state_block(rows: list, rng) -> dict:
    """分岐点の状態の量（d・g・s・Darm・dxy・Dgrip）の区切りごとに、各設定の分岐後の成功率、ZEROSb5 との対応のある比較、
    成否の差との Spearman の順位相関を求める。"""
    arms = ("naive",) + LEVELS
    out = {"n": len(rows), "n_with_cov": sum(1 for r in rows if r["cov"] is not None), "x": {}}
    for x in ("d", "g", "s", "Darm", "dxy", "Dgrip"):
        vals = np.array([np.nan if r["cov"] is None or r["cov"].get(x) is None else r["cov"][x] for r in rows], float)
        if x == "Dgrip":
            edges, b, nb = "0 / >0", np.where(np.isfinite(vals), (vals > 0).astype(int), -1), 2
        else:
            e = edges_of(vals, [1 / 3, 2 / 3])
            edges, b, nb = e.tolist(), bin_of(vals, e), 3
        blk = {"edges": edges, "n_finite": int(np.isfinite(vals).sum()), "bins": [], "spearman": {}}
        for q in range(nb):
            rs = [r for r, bb in zip(rows, b) if bb == q]
            blk["bins"].append({"n": len(rs), "group": dict(Counter(r["group"] for r in rs)),
                                "rate": {c: fm([bool(r[c]) for r in rs if r.get(c) is not None]) for c in arms},
                                "vs_" + REF: {c: S4.compare(rs, REF, c) for c in arms if c != REF}})
        for lv in ("E44b5", "E10b5", "R44b5", "H44b5"):
            y = np.array([np.nan if (r.get(lv) is None or r.get(REF) is None) else float(bool(r[lv])) - float(bool(r[REF])) for r in rows])
            blk["spearman"][f"{lv}_minus_{REF}"] = spearman_boot(vals, y, [r["task"] for r in rows], rng)
        out["x"][x] = blk
    return out


def b1_part(mname: str, plan, tix: dict, rng) -> dict:
    acc = {lv: defaultdict(list) for lv in LEVELS}
    n_tr = Counter()
    rows_all = []
    for dn in S8.MODELS[mname]["dirs"]:
        d = LIB / dn
        rows, _, fronts = S4.type_rows(d, plan, outcome=True)
        r1, _ = S8.b1_rows(d, dn.rsplit("_", 1)[-1], rows, fronts, S8.LEVELS)
        for r in r1:
            st, ti = r["stem"], tix[r["task"]]
            tgt = targets(fronts[st])
            arrs, _, tape = load(d / "front", st, tape=True)
            t = seam_table(arrs, tgt, tape, "post")
            i = np.nonzero(t["k"] == int(r["cut"]))[0]
            r["cov"] = None
            if len(i) and t["valid"][i[0]]:
                r["cov"] = {x: float(t[x][i[0]]) for x in ("d", "g", "s", "Darm", "Dgrip")}
                r["cov"]["dxy"] = r["dxy"]
            for lv in LEVELS:
                if not (d / f"{lv}_B1" / f"{st}.npz").exists():
                    continue
                arrs, meta, tape = load(d / f"{lv}_B1", st, tape=True)
                if meta.get("t_cut_step") is None or tape is None or "shadow_post" not in tape:
                    continue
                t = seam_table(arrs, tgt, tape, "shadow_post", cut=int(meta["t_cut_step"]))
                v = t["valid"]
                A = acc[lv]
                for nm in SEAM_F + ("change", "to_open", "suppressed"):
                    A[nm].append(t[nm][v])
                A["task"].append(np.full(int(v.sum()), ti))
                A["group"].append(np.full(int(v.sum()), r["group"], dtype=object))
                n_tr[lv] += 1
        rows_all += r1
    arr = {}
    for lv in LEVELS:
        arr[lv] = {nm: cat(acc[lv], nm) for nm in SEAM_F + ("change", "to_open", "suppressed", "task", "group")}
        for nm in ("change", "to_open", "suppressed"):
            arr[lv][nm] = arr[lv][nm].astype(bool)
        arr[lv]["n_trials"] = n_tr[lv]
    edges = {x: edges_of(arr[REF][x], [0.2, 0.4, 0.6, 0.8]) for x in XS + ("Darm",)}
    return {"counts": dict(Counter(r["group"] for r in rows_all)), "edges_from_" + REF: {k: v.tolist() for k, v in edges.items()},
            "state": state_block(rows_all, rng), "seams": {lv: level_block(arr[lv], len(tix), rng, edges) for lv in LEVELS}}


# ------------------------------------------------------------------ 表示

def f3(x, n=3):
    return "  -  " if x is None else f"{x:.{n}f}"


def pc(x):
    return "  - " if x is None else f"{100 * x:.1f}"


def report(res: dict) -> None:
    for m in ("pi05", "sv"):
        t, b = res["libero"][m]["through"], res["libero"][m]["b1"]
        print(f"\n########## {m}  through {t['dir']} trials {t['trials']} (pick {t['pick_trials']}) big_thr {f3(t['big_threshold_cmd_trans'])}")
        for x, blk in t["seam_by_state"].items():
            print(f"== A. seam jump by {x}  edges {[round(e, 4) for e in blk['edges']]}")
            for c, rows in blk["cond"].items():
                print(f"   {c:8s} mean " + " ".join(f3(r["mean"]) for r in rows) + " | rest_mean " + " ".join(f3(r["rest_mean"]) for r in rows)
                      + " | big% " + " ".join(pc(r["big_share"]) for r in rows) + " | of_big% " + " ".join(pc(r["share_of_big"]) for r in rows))
                if c == "naive":
                    print("            decision-seam% " + " ".join(pc(r["decision_seam_share"]) for r in rows) + " | Darm " + " ".join(f3(r["Darm_mean"]) for r in rows)
                          + " | n " + " ".join(str(r["n"]) for r in rows))
            for k, rows in blk["diff"].items():
                print(f"   {k:22s} " + " ".join(f"{f3(r['est'])}[{f3(r['ci95'][0]) if r['ci95'] else '-'},{f3(r['ci95'][1]) if r['ci95'] else '-'}]" for r in rows))
        ng = t["naive_by_Dgrip"]
        print(f"== A. naive seams by D_grip (0 / 0-0.5 / >=0.5), valid {ng['n_valid']}: " + " | ".join(
            f"share {pc(r['share'])} J {f3(r['J_mean'])} base {f3(r['base_mean'])} big {pc(r['big_share'])} of_big {pc(r['share_of_big'])}" for r in ng["class"]))
        fg = t["first_grasp"]
        print("== B-3 (i) first closure: n / fail% / median c, d, s ; minus ZEROSb5 (c, d, s)")
        for c, v in fg["dist"].items():
            ex = "" if c == REF else " ; " + " ".join(
                f"{q} {f3(v[f'minus_{REF}_{q}']['est'], 4)}[{f3(v[f'minus_{REF}_{q}']['ci95'][0], 4)},{f3(v[f'minus_{REF}_{q}']['ci95'][1], 4)}]" for q in ("c", "d", "s"))
            print(f"   {c:8s} {v['n']} / {pc(v['fail_rate'])} / {f3(v['median_c'], 1)} {f3(v['median_d'], 4)} {f3(v['median_s'], 4)}{ex}")
        for q, blk in fg["by_state"].items():
            print(f"== B-3 (ii) first-closure fail% by {q} at closure, edges {[round(e, 4) for e in blk['edges']]}")
            for c, rows in blk["cond"].items():
                print(f"   {c:8s} fail% " + " ".join(pc(r["fail_rate"]) for r in rows) + " | share% " + " ".join(pc(r["share"]) for r in rows))
        for nm, blk in fg["by_naive_cov"].items():
            print(f"== B-3 (iii) first-close-failed by naive-trial {nm}, edges {blk['edges']}")
            for i, r in enumerate(blk["bins"]):
                print(f"   bin{i} n {r['n']} rate% " + " ".join(f"{c} {pc(v)}" for c, v in r["rate"].items()) + " | vs ZEROSb5 " + " ".join(
                    f"{c} {x['diff_pt']:+.1f}[{x['ci95_pt'][0]:+.1f},{x['ci95_pt'][1]:+.1f}]" for c, x in r["vs_" + REF].items() if x["n"]))
        print(f"\n########## {m}  B1 counts {b['counts']}  states with covariates {b['state']['n_with_cov']}/{b['state']['n']}")
        for x, blk in b["state"]["x"].items():
            print(f"== B-1 recovery by {x} at B1, edges {blk['edges']} (finite {blk['n_finite']})")
            for i, r in enumerate(blk["bins"]):
                print(f"   bin{i} n {r['n']} {r['group']} rate% " + " ".join(f"{c} {pc(r['rate'][c])}" for c in ("naive", "ZEROSb5", "E10b5", "E44b5", "R44b5", "H44b5"))
                      + " | vs ZEROSb5 " + " ".join(f"{c} {r['vs_' + REF][c]['diff_pt']:+.1f}[{r['vs_' + REF][c]['ci95_pt'][0]:+.1f},{r['vs_' + REF][c]['ci95_pt'][1]:+.1f}]"
                                                    for c in ("E10b5", "E44b5", "R44b5", "H44b5") if r["vs_" + REF][c]["n"]))
            print("   spearman " + " ".join(f"{k} {f3(v['rho'])}[{f3(v['ci95'][0]) if v['ci95'] else '-'},{f3(v['ci95'][1]) if v['ci95'] else '-'}](n {v['n']})"
                                            for k, v in blk["spearman"].items()))
        print("== B-2 seams after branch (with control chunk): n / Jc J base / benefit [CI] / change% / suppressed% [CI] (open, close) / benefit share at no-change [CI]")
        for lv, s in b["seams"].items():
            if not s["n"]:
                continue
            bm, sp, sh = s["benefit_mean"], s["suppress"], s["benefit_share_no_change"]
            print(f"   {lv:8s} {s['n']} / {f3(s['Jc_mean'])} {f3(s['J_mean'])} {f3(s['base_mean'])} / {f3(bm['est'])}[{f3(bm['ci95'][0])},{f3(bm['ci95'][1])}] / {pc(s['change_share'])} / "
                  f"{pc(sp['rate'])}[{pc(sp['ci95'][0]) if sp.get('ci95') else '-'},{pc(sp['ci95'][1]) if sp.get('ci95') else '-'}] "
                  f"(open {pc(s['suppress_to_open']['rate'])} n {s['suppress_to_open']['n_change']}, close {pc(s['suppress_to_close']['rate'])} n {s['suppress_to_close']['n_change']}) / "
                  f"{pc(sh['est'])}[{pc(sh['ci95'][0]) if sh['ci95'] else '-'},{pc(sh['ci95'][1]) if sh['ci95'] else '-'}]")
        for lv in ("ZEROSb5", "E10b5", "E44b5", "R44b5", "H44b5"):
            s = b["seams"][lv]
            if not s["n"]:
                continue
            print(f"   -- {lv} by bins (benefit mean | benefit share% | n_change | suppressed%)")
            for x, rows in s["bins"].items():
                print(f"      {x:6s} " + " ".join(f3(r["benefit_mean"]) for r in rows) + " | " + " ".join(pc(r["benefit_share"]) for r in rows)
                      + " | " + " ".join(str(r["n_change"]) for r in rows) + " | " + " ".join(pc(r["rate"]) for r in rows))


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def selftest() -> int:
    ok = True
    n, L = 22, 50
    post = np.zeros((3, L, 7))
    post[:, :, 6] = -1.0                                  # 開
    post[1, :, 0] = 1.0                                   # 推論 1 は並進が 1 だけずれる
    post[1, 6:, 6] = 1.0                                  # 推論 1 は行 6 から閉
    post[2, :, 0] = 1.0
    post[2, :, 6] = 1.0
    ch = np.array([[0, r] for r in range(10)] + [[1, r] for r in range(4, 10)] + [[2, r] for r in range(4, 10)])
    a = post[ch[:, 0], ch[:, 1]]
    eef = np.zeros((n + 1, 3))
    eef[:, 0] = 0.01 * np.arange(n + 1)
    arrs = {"action": a, "exec_chunk": ch, "eef": eef, "grip_q": np.tile([0.04, -0.04], (n + 1, 1)),
            "obj_pos": np.tile([[[0.0, 0.3, 0.0], [0.0, 0.0, 0.4]]], (n + 1, 1, 1))}
    t = seam_table(arrs, [0, 1], {"post": post}, "post")
    ok &= list(t["k"]) == [10, 16] and np.allclose(t["J"], [1, 0]) and np.allclose(t["Jc"], t["J"]) and np.allclose(t["base"], [0, 0])
    ok &= np.allclose(t["Darm"], [1, 0]) and np.allclose(t["Dgrip"], [4 / 6, 0]) and list(t["change"]) == [True, False]
    ok &= list(t["to_open"]) == [False, False] and list(t["suppressed"]) == [False, False] and len(t["rest_J"]) == 19
    ok &= np.allclose(t["g"], 0.08) and np.allclose(t["s"], 0.2) and abs(t["d"][0] - np.hypot(0.1, 0.3)) < 1e-9
    sh = post.copy()
    sh[1, :, 0] = 3.0
    sh[1, :, 6] = 1.0                                     # 参照チャンクは閉じる。実行したチャンク（post[1]）は行 4・5 が開、6〜9 が閉
    post2 = post.copy()
    post2[1, :, 6] = -1.0                                 # 実行したチャンクは開のまま＝抑え込み
    a2 = post2[ch[:, 0], ch[:, 1]]
    t2 = seam_table({**arrs, "action": a2}, [0], {"post": post2, "shadow_post": sh}, "shadow_post", cut=10)
    ok &= list(t2["k"]) == [10, 16] and np.allclose(t2["Jc"][0], 3) and np.allclose(t2["J"][0], 1) and bool(t2["change"][0]) and bool(t2["suppressed"][0])
    ok &= not t2["to_open"][0] and abs(t2["Darm"][0] - 3) < 1e-9 and abs(t2["Dgrip"][0] - 1) < 1e-9
    ok &= list(bin_of([0.1, 0.5, np.nan, 0.9], [0.2, 0.6])) == [0, 1, -1, 2] and list(grip_class([0, 0.2, 0.5, np.nan])) == [0, 1, 2, -1]
    rng = np.random.default_rng(0)
    br = boot_ratio([1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 1, 1], 2, rng)
    ok &= abs(br["est"] - 0.5) < 1e-9 and br["ci95"][0] == 0.0 and br["ci95"][1] == 1.0
    sp = spearman_boot([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], ["a", "a", "b", "b", "c", "c"], rng)
    ok &= abs(sp["rho"] - 1) < 1e-9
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
    tix = {t: i for i, t in enumerate(sorted({f"{su}_t{tid}" for su, tid, _ in plan}))}
    rng = np.random.default_rng(SEED)
    res = {"script": "scripts/conf/s8_continuous_state.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": "事後・記述（成否は開封済み）。定義は docstring（2026-11-22、計算の前に固定）", "libero": {}}
    for m in ("pi05", "sv"):
        t0 = time.time()
        thr = through_part(m, plan, tix, rng)
        print(f"{m}: through done ({time.time() - t0:.0f} s)", flush=True)
        b1 = b1_part(m, plan, tix, rng)
        print(f"{m}: B1 done ({time.time() - t0:.0f} s)", flush=True)
        res["libero"][m] = {"through": thr, "b1": b1}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
