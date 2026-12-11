"""前チャンクの未実行部分と新しいガイダンスなしの予測との食い違いが、次の推論でも続くか（持続）を数える。

持続の量（persist_table・state_mtp。s9_precheck_held.py も使う）：チャンク境界 k で推論 j のチャンクの実行が始まり、次の境界 k' で
推論 j+1 のチャンクに替わるとき、k' からの 6 ステップについて、A ＝ 前チャンク（推論 j−1）、U_j・U_n ＝ 推論 j・j+1 のガイダンスなしの
チャンク（基準ロールアウトは post、分岐ロールアウトは参照チャンク shadow_post）の、同じ時刻のステップを取る。
δ ＝ U_j − A、ε ＝ U_n − A（並進 3 成分 × 6 ステップ）、e ＝ <δ, δ>、q ＝ <ε, δ>、持続の割合 φ ＝ (2q − e) / e
（次の予測が新しい予測の側にあれば +1、前チャンクの側に戻れば −1、3 つが独立で同じ大きさの雑音だけなら 0）。試行ごとには Q ＝ Σq、E ＝ Σe、
n ＝ 境界の数として、M ＝ (2Q − E) / (6n)（次の推論でも続いた食い違い）、T ＝ 2(E − Q) / (6n)（続かなかった食い違い）、φ ＝ (2Q − E) / E。
集計（outputs/libero/s8_persistence.json）：基準ロールアウトの境界の φ（状態の区切りごと）、分岐ロールアウトの設定ごとの φ、分岐の後の
M・T・φ の 3 分位ごとの分岐後の成功率、最初の把持の前の M・T・φ の 3 分位ごとの最初の把持の失敗の割合（区間は課題を単位にしたブートストラップ）。

  python scripts\\conf\\s8_persistence.py              集計して json を書く
  python scripts\\conf\\s8_persistence.py --selftest   作った記録で持続の量を確かめる
  python scripts\\conf\\s8_persistence.py --report     書いた json を表にして表示する"""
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
import analyze_libero_survey as AN  # noqa: E402  把持の試みの定義
import famL_analysis as F  # noqa: E402
import s4_analysis as S4  # noqa: E402
import s8_analysis as S8  # noqa: E402
import s8_benefit_side as B  # noqa: E402
import s8_continuous_state as CS  # noqa: E402  チャンク境界の量・区切り・ブートストラップ

LIB = B.LIB
OUT = LIB / "s8_persistence.json"
H, NB = CS.H, CS.NB
SEED = 20261122
THROUGH = B.THROUGH
LEVELS = tuple(S8.LEVELS)
REF = "ZEROSb5"
MEAS = ("E44b5", "ZEROSb5")             # 分岐の後の M・T・φ を測る分岐ロールアウトの設定
KS = (3, 6)                             # 分岐の後に数えるチャンク境界の数（主と感度。3 個で約 1 s）
SHOW = ("E10b5", "E44b5", "R44b5", "H44b5")
Q5, Q3 = [0.2, 0.4, 0.6, 0.8], [1 / 3, 2 / 3]
DEPS = ("s8_persistence.py", "s8_continuous_state.py", "s8_benefit_side.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py", "main_analysis.py")


# ------------------------------------------------------------------ 持続の量

def persist_table(arrs: dict, tape: dict | None, ctrl: str, ks) -> dict:
    """チャンク境界 ks（昇順）ごとの q・e と、グリッパの開閉の多数決が U_j と A で違うか（gchange）、そのうえで U_n も U_j と同じか
    （gpersist）を返す。次の境界がないものは pvalid ＝ False。"""
    ch = np.asarray(arrs["exec_chunk"])
    ks = np.asarray(ks, int)
    m = len(ks)
    out = {"q": np.full(m, np.nan), "e": np.full(m, np.nan), "gchange": np.zeros(m, bool), "gpersist": np.zeros(m, bool), "pvalid": np.zeros(m, bool)}
    if tape is None or ctrl not in tape or m < 2:
        return out
    post, u_all = np.asarray(tape["post"], float), np.asarray(tape[ctrl], float)
    L = post.shape[1]
    k0, k1 = ks[:-1], ks[1:]
    off = k1 - k0
    j, r0, jp, rp = ch[k0, 0], ch[k0, 1], ch[k0 - 1, 0], ch[k0 - 1, 1]
    jn, rn = ch[k1, 0], ch[k1, 1]
    good = ((ch[k1 - 1, 0] == j) & (rp + 1 + off + H <= L) & (r0 + off + H <= L) & (rn + H <= L)
            & (j < len(post)) & (jp < len(post)) & (jn < len(post)) & (jp >= 0) & (j >= 0) & (jn >= 0))
    idx = np.nonzero(good)[0]
    if not len(idx):
        return out
    rr = np.arange(H)
    A = post[jp[idx, None], (rp + 1 + off)[idx, None] + rr]
    Uj = u_all[j[idx, None], (r0 + off)[idx, None] + rr]
    Un = u_all[jn[idx, None], rn[idx, None] + rr]
    fin = np.isfinite(A).all(axis=(1, 2)) & np.isfinite(Uj).all(axis=(1, 2)) & np.isfinite(Un).all(axis=(1, 2))
    idx, A, Uj, Un = idx[fin], A[fin], Uj[fin], Un[fin]
    dl, ep = Uj[:, :, :3] - A[:, :, :3], Un[:, :, :3] - A[:, :, :3]
    out["q"][idx] = (ep * dl).sum(axis=(1, 2))
    out["e"][idx] = (dl * dl).sum(axis=(1, 2))
    oa, oj, on = ((X[:, :, 6] <= 0).mean(axis=1) >= 0.5 for X in (A, Uj, Un))
    out["gchange"][idx] = oj != oa
    out["gpersist"][idx] = (oj != oa) & (on == oj)
    out["pvalid"][idx] = True
    return out


def phi_k(q, e):
    q, e = np.asarray(q, float), np.asarray(e, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(e > 0, (2 * q - e) / e, np.nan)


def phi_pool(q, e, tk, n_tasks: int, rng, mask=None) -> dict:
    """Σ(2q − e) ÷ Σe（まとめた φ）と課題を単位にしたブートストラップの 95 % 区間、数、食い違いの 2 乗平均の平方根、φ_k > 0 の割合を返す。"""
    q, e, tk = np.asarray(q, float), np.asarray(e, float), np.asarray(tk, int)
    ok = np.isfinite(q) & np.isfinite(e)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    if not ok.any():
        return {"n": 0, "phi": None, "ci95": None, "rms": None, "pos_share": None}
    r = CS.boot_ratio((2 * q - e)[ok], e[ok], tk[ok], n_tasks, rng)
    return {"n": int(ok.sum()), "phi": r["est"], "ci95": r["ci95"], "rms": float(np.sqrt(e[ok].mean() / H)), "pos_share": CS.fm(phi_k(q[ok], e[ok]) > 0)}


def state_mtp(q, e, K: int | None = None) -> dict | None:
    """1 つの試行の q・e（境界の順）から M・T・φ を返す（数えられる境界がなければ None）。K があれば最初の K 個の境界だけを使う。"""
    q, e = np.asarray(q, float), np.asarray(e, float)
    if K is not None:
        q, e = q[:K], e[:K]
    ok = np.isfinite(q) & np.isfinite(e)
    n = int(ok.sum())
    if n == 0:
        return None
    Q, E = float(q[ok].sum()), float(e[ok].sum())
    return {"n": n, "M": (2 * Q - E) / (H * n), "T": 2 * (E - Q) / (H * n), "phi": (2 * Q - E) / E if E > 0 else np.nan}


def by_bins(A: dict, x, edges, nb: int, n_tasks: int, rng, klass=None) -> list:
    b = klass if klass is not None else CS.bin_of(x, edges)
    return [phi_pool(A["q"], A["e"], A["task"], n_tasks, rng, b == i) for i in range(nb)]


def grip_rate(A: dict, n_tasks: int, rng) -> dict:
    gc, gp = A["gchange"].astype(bool), A["gpersist"].astype(bool)
    r = CS.boot_ratio(gp & gc, gc, A["task"].astype(int), n_tasks, rng)
    return {"n_change": int(gc.sum()), "persist_rate": r["est"], "ci95": r["ci95"]}


# ------------------------------------------------------------------ 基準ロールアウトとフルロールアウトの集計

def cov_bins(cov: dict, nm: str, fcf: dict) -> dict:
    vals = {k: v[nm] for k, v in cov.items() if v is not None}
    edges = CS.edges_of(list(vals.values()), Q3)
    cls = {k: int(CS.bin_of([v], edges)[0]) for k, v in vals.items()}
    blk = {"edges": edges.tolist(), "bins": []}
    for i in range(3):
        keys = {k for k, b in cls.items() if b == i}
        row = {"n": len(keys), "rate": {c: CS.fm([fcf[c][k] for k in keys if k in fcf[c]]) for c in THROUGH}, "vs_" + REF: {}}
        for c in THROUGH:
            if c != REF:
                row["vs_" + REF][c] = B.paired({k: v for k, v in fcf[REF].items() if k in keys}, {k: v for k, v in fcf[c].items() if k in keys})
        blk["bins"].append(row)
    return blk


def through_part(mname: str, plan, tix: dict, rng) -> dict:
    td = LIB / S8.MODELS[mname]["through"]
    rows, _, fronts = S4.type_rows(td, plan, outcome=True)
    tr, drt = S8.through_rows(td, plan, rows, fronts, S8.THROUGH)
    acc = defaultdict(list)
    fcf, cov = {c: {} for c in THROUGH}, {}
    for r in tr:
        st, ti = r["stem"], tix[r["task"]]
        arrs, meta, tape = CS.load(td / "front", st, tape=True)
        tgt = CS.targets(meta)
        t = CS.seam_table(arrs, tgt, tape, "post")
        p = persist_table(arrs, tape, "post", t["k"])
        for nm in ("J", "d", "g", "s", "Darm", "Dgrip", "rest_J"):
            acc[nm].append(t[nm])
        for nm in ("q", "e", "gchange", "gpersist", "pvalid"):
            acc[nm].append(p[nm])
        acc["task"].append(np.full(len(t["J"]), ti))
        if not r["pick"]:
            continue
        for c in THROUGH:
            if c == "naive":
                a_c, m_c = arrs, meta
            else:
                a_c, m_c, _ = CS.load(td / f"{c}_T0", st)
            rec = {"objects": m_c["objects"], "goal_targets": m_c["goal_targets"], "success": m_c["success"], "n_steps": m_c["n_steps"]}
            at = [x for x in AN.attempts_of(rec, a_c) if x["result"] != "短い閉じ（跳ね）"]
            fcf[c][st] = bool(at) and at[0]["result"] != "掴めた"
            if c == "naive" and at:
                pre = t["k"] < int(at[0]["c"])
                cov[st] = state_mtp(p["q"][pre], p["e"][pre])
    A = {nm: CS.cat(acc, nm) for nm in ("J", "d", "g", "s", "Darm", "Dgrip", "q", "e", "gchange", "gpersist", "pvalid", "task")}
    thr = B.pct(CS.cat(acc, "rest_J"), 99)
    pv = A["pvalid"].astype(bool)
    n_tasks = len(tix)
    big = A["J"] > thr
    ph = phi_k(A["q"], A["e"])
    rms = np.sqrt(A["e"] / H)
    out = {"dir": td.name, "trials": len(tr), "excluded": drt, "seams": int(len(pv)), "seams_valid": int(pv.sum()), "big_threshold_cmd_trans": thr,
           "all": phi_pool(A["q"], A["e"], A["task"], n_tasks, rng), "grip": grip_rate(A, n_tasks, rng),
           "big": {"big": phi_pool(A["q"], A["e"], A["task"], n_tasks, rng, big), "not_big": phi_pool(A["q"], A["e"], A["task"], n_tasks, rng, ~big),
                   "pos_share_of_big": CS.boot_ratio((big & pv & (ph > 0)).astype(float), (big & pv).astype(float), A["task"], n_tasks, rng)},
           "rms_vs_Darm": CS.spearman_boot(rms, A["Darm"], A["task"], rng), "bins": {}}
    for nm, x in (("rms", rms), ("d", A["d"]), ("s", A["s"]), ("g", A["g"])):
        edges = CS.edges_of(x[pv], Q5)
        out["bins"][nm] = {"edges": edges.tolist(), "rows": by_bins(A, x, edges, NB, n_tasks, rng)}
    out["bins"]["Dgrip"] = {"edges": "0 / 0-0.5 / >=0.5", "rows": by_bins(A, None, None, 3, n_tasks, rng, klass=CS.grip_class(A["Dgrip"]))}
    out["first_grasp"] = {"n_cov": sum(1 for v in cov.values() if v is not None), "n_pick": len(fcf["naive"]),
                          **{nm: cov_bins(cov, nm, fcf) for nm in ("M", "T", "phi")}}
    return out


# ------------------------------------------------------------------ 分岐ロールアウトの集計

def level_block(A: dict, n_tasks: int, rng, edges: dict) -> dict:
    n = len(A["q"])
    if n == 0:
        return {"n": 0}
    ben, tk = A["Jc"] - A["J"], A["task"].astype(int)
    pos = phi_k(A["q"], A["e"]) > 0
    out = {"n": n, "trials": int(A["n_trials"]), "all": phi_pool(A["q"], A["e"], tk, n_tasks, rng), "grip": grip_rate(A, n_tasks, rng),
           "benefit_share_pos": CS.boot_ratio(ben * pos, ben, tk, n_tasks, rng), "benefit_mean_pos": CS.fm(ben[pos]), "benefit_mean_nonpos": CS.fm(ben[~pos]),
           "bins": {x: by_bins(A, A[x], edges[x], NB, n_tasks, rng) for x in ("Darm", "d", "s")}}
    return out


def state_block(rows: list, rng) -> dict:
    out = {"n": len(rows), "x": {}}
    for arm in MEAS:
        for K in KS:
            for nm in ("M", "T", "phi"):
                key = f"{nm}_{arm}_K{K}"
                vals = np.array([np.nan if r["pcov"].get((arm, K)) is None else r["pcov"][(arm, K)][nm] for r in rows], float)
                e = CS.edges_of(vals, Q3)
                b = CS.bin_of(vals, e)
                blk = {"edges": e.tolist(), "n_finite": int(np.isfinite(vals).sum()), "bins": [], "spearman": {}}
                for i in range(3):
                    rs = [r for r, bb in zip(rows, b) if bb == i]
                    blk["bins"].append({"n": len(rs), "group": dict(Counter(r["group"] for r in rs)),
                                        "rate": {c: CS.fm([bool(r[c]) for r in rs if r.get(c) is not None]) for c in ("naive", REF) + SHOW},
                                        "vs_" + REF: {c: S4.compare(rs, REF, c) for c in SHOW}})
                for lv in ("E44b5", "R44b5"):
                    y = np.array([np.nan if (r.get(lv) is None or r.get(REF) is None) else float(bool(r[lv])) - float(bool(r[REF])) for r in rows])
                    blk["spearman"][f"{lv}_minus_{REF}"] = CS.spearman_boot(vals, y, [r["task"] for r in rows], rng)
                out["x"][key] = blk
    return out


def b1_part(mname: str, plan, tix: dict, rng) -> dict:
    names = ("q", "e", "gchange", "gpersist", "J", "Jc", "Darm", "d", "s")
    acc = {lv: defaultdict(list) for lv in LEVELS}
    n_tr = Counter()
    rows_all = []
    for dn in S8.MODELS[mname]["dirs"]:
        d = LIB / dn
        rows, _, fronts = S4.type_rows(d, plan, outcome=True)
        r1, _ = S8.b1_rows(d, dn.rsplit("_", 1)[-1], rows, fronts, S8.LEVELS)
        for r in r1:
            st, ti = r["stem"], tix[r["task"]]
            tgt = CS.targets(fronts[st])
            r["pcov"] = {}
            for lv in LEVELS:
                if not (d / f"{lv}_B1" / f"{st}.npz").exists():
                    continue
                arrs, meta, tape = CS.load(d / f"{lv}_B1", st, tape=True)
                if meta.get("t_cut_step") is None or tape is None or "shadow_post" not in tape:
                    continue
                t = CS.seam_table(arrs, tgt, tape, "shadow_post", cut=int(meta["t_cut_step"]))
                p = persist_table(arrs, tape, "shadow_post", t["k"])
                v = p["pvalid"] & t["valid"]
                A = acc[lv]
                for nm in names:
                    A[nm].append((p[nm] if nm in p else t[nm])[v])
                A["task"].append(np.full(int(v.sum()), ti))
                n_tr[lv] += 1
                if lv in MEAS:
                    for K in KS:
                        r["pcov"][(lv, K)] = state_mtp(p["q"], p["e"], K)
        rows_all += r1
    arr = {}
    for lv in LEVELS:
        arr[lv] = {nm: CS.cat(acc[lv], nm) for nm in names + ("task",)}
        arr[lv]["n_trials"] = n_tr[lv]
    edges = {x: CS.edges_of(arr[REF][x], Q5) for x in ("Darm", "d", "s")}
    return {"counts": dict(Counter(r["group"] for r in rows_all)), "edges_from_" + REF: {k: v.tolist() for k, v in edges.items()},
            "seams": {lv: level_block(arr[lv], len(tix), rng, edges) for lv in LEVELS}, "state": state_block(rows_all, rng)}


# ------------------------------------------------------------------ 表示

def f3(x, n=3):
    return "  -  " if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def pc(x):
    return "  - " if x is None else f"{100 * x:.1f}"


def ph(r: dict) -> str:
    ci = r.get("ci95")
    return f"{f3(r['phi'], 2)}[{f3(ci[0], 2) if ci else '-'},{f3(ci[1], 2) if ci else '-'}]"


def report(res: dict) -> None:
    for m in ("pi05", "sv"):
        t, b = res["libero"][m]["through"], res["libero"][m]["b1"]
        print(f"\n########## {m}  P1 naive through {t['dir']} trials {t['trials']} seams {t['seams']} valid {t['seams_valid']}")
        a = t["all"]
        print(f"== all: phi {ph(a)} rms {f3(a['rms'])} pos% {pc(a['pos_share'])} | grip change n {t['grip']['n_change']} persist% {pc(t['grip']['persist_rate'])}"
              f" | rms~Darm rho {f3(t['rms_vs_Darm']['rho'])}")
        bg = t["big"]
        print(f"== big seams: phi {ph(bg['big'])} n {bg['big']['n']} pos% {pc(bg['big']['pos_share'])} | not big: phi {ph(bg['not_big'])} n {bg['not_big']['n']} "
              f"pos% {pc(bg['not_big']['pos_share'])}")
        for nm, blk in t["bins"].items():
            e = blk["edges"] if isinstance(blk["edges"], str) else [round(x, 4) for x in blk["edges"]]
            print(f"== phi by {nm}  edges {e}")
            print("   phi  " + " ".join(ph(r) for r in blk["rows"]))
            print("   n " + " ".join(str(r["n"]) for r in blk["rows"]) + " | rms " + " ".join(f3(r["rms"]) for r in blk["rows"])
                  + " | pos% " + " ".join(pc(r["pos_share"]) for r in blk["rows"]))
        fg = t["first_grasp"]
        print(f"== P4 first-close-failed by naive-trial pre-closure persistence (states with cov {fg['n_cov']}/{fg['n_pick']})")
        for nm in ("M", "T", "phi"):
            blk = fg[nm]
            print(f"   {nm} edges {[float(f'{x:.3g}') for x in blk['edges']]}")
            for i, r in enumerate(blk["bins"]):
                print(f"      bin{i} n {r['n']} rate% " + " ".join(f"{c} {pc(v)}" for c, v in r["rate"].items()) + " | vs ZEROSb5 " + " ".join(
                    f"{c} {x['diff_pt']:+.1f}[{x['ci95_pt'][0]:+.1f},{x['ci95_pt'][1]:+.1f}]" for c, x in r["vs_" + REF].items() if x["n"]))
        print(f"\n########## {m}  P2 seams after branch, B1 counts {b['counts']}")
        print("   level: n / phi [CI] / rms / pos% / grip change n, persist% [CI] / benefit share at phi_k>0 [CI] / benefit mean pos, nonpos")
        for lv, s in b["seams"].items():
            if not s["n"]:
                continue
            g, bs = s["grip"], s["benefit_share_pos"]
            print(f"   {lv:8s} {s['n']} / {ph(s['all'])} / {f3(s['all']['rms'])} / {pc(s['all']['pos_share'])} / {g['n_change']}, {pc(g['persist_rate'])}"
                  f"[{pc(g['ci95'][0]) if g['ci95'] else '-'},{pc(g['ci95'][1]) if g['ci95'] else '-'}] / "
                  f"{pc(bs['est'])}[{pc(bs['ci95'][0]) if bs['ci95'] else '-'},{pc(bs['ci95'][1]) if bs['ci95'] else '-'}] / {f3(s['benefit_mean_pos'])} {f3(s['benefit_mean_nonpos'])}")
        for lv in ("ZEROSb5", "E10b5", "E44b5", "R44b5", "H44b5"):
            s = b["seams"][lv]
            if not s["n"]:
                continue
            for x, rows in s["bins"].items():
                print(f"   -- {lv:8s} phi by {x:5s} " + " ".join(ph(r) for r in rows) + " | n " + " ".join(str(r["n"]) for r in rows))
        print(f"== P3 recovery by state-level persistence after the branch (states {b['state']['n']})")
        for key, blk in b["state"]["x"].items():
            print(f"   {key} edges {[float(f'{x:.3g}') for x in blk['edges']]} (finite {blk['n_finite']})")
            for i, r in enumerate(blk["bins"]):
                print(f"      bin{i} n {r['n']} rate% " + " ".join(f"{c} {pc(r['rate'][c])}" for c in ("naive", REF) + SHOW) + " | vs ZEROSb5 " + " ".join(
                    f"{c} {r['vs_' + REF][c]['diff_pt']:+.1f}[{r['vs_' + REF][c]['ci95_pt'][0]:+.1f},{r['vs_' + REF][c]['ci95_pt'][1]:+.1f}]"
                    for c in SHOW if r["vs_" + REF][c]["n"]))
            print("      spearman " + " ".join(f"{k} {f3(v['rho'])}[{f3(v['ci95'][0]) if v['ci95'] else '-'},{f3(v['ci95'][1]) if v['ci95'] else '-'}](n {v['n']})"
                                               for k, v in blk["spearman"].items()))


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def selftest() -> int:
    ok = True
    L = 50
    post = np.zeros((4, L, 7))
    post[:, :, 6] = -1.0                                  # 開
    post[1, :, 0] = 1.0                                   # 推論 1 だけ並進が 1 ずれ、推論 2 で戻る
    post[1, :, 6] = 1.0                                   # 推論 1 は閉、推論 2 で開に戻る
    ch = np.array([[0, r] for r in range(10)] + [[j, r] for j in (1, 2, 3) for r in range(4, 10)])
    arrs = {"action": post[ch[:, 0], ch[:, 1]], "exec_chunk": ch}
    p = persist_table(arrs, {"post": post}, "post", [10, 16, 22])
    ok &= list(p["pvalid"]) == [True, True, False]
    ok &= np.allclose(p["e"][:2], [6, 6]) and np.allclose(p["q"][:2], [0, 6]) and np.allclose(phi_k(p["q"], p["e"])[:2], [-1, 1])
    ok &= list(p["gchange"]) == [True, True, False] and list(p["gpersist"]) == [False, True, False]
    sh = post.copy()
    sh[1, :, 0], sh[2, :, 0] = 2.0, 1.0                   # 参照チャンクは推論 1 で 2、推論 2 で 1。実行したチャンクは 0 のまま（ガイダンスで抑えられた場合）
    post0 = np.zeros((4, L, 7))
    p2 = persist_table({"action": post0[ch[:, 0], ch[:, 1]], "exec_chunk": ch}, {"post": post0, "shadow_post": sh}, "shadow_post", [10, 16, 22])
    ok &= np.allclose(p2["e"][:2], [24, 6]) and np.allclose(p2["q"][:2], [12, 0]) and np.allclose(phi_k(p2["q"], p2["e"])[:2], [0, -1])
    s = state_mtp(p2["q"], p2["e"], 3)
    ok &= s["n"] == 2 and abs(s["M"] - (24 - 30) / 12) < 1e-9 and abs(s["T"] - 2 * (30 - 12) / 12) < 1e-9 and abs(s["M"] + s["T"] - 30 / 12) < 1e-9
    ok &= state_mtp([np.nan], [np.nan]) is None and state_mtp(p2["q"], p2["e"], 1)["n"] == 1
    rng = np.random.default_rng(0)
    pp = phi_pool([6, 0], [6, 6], [0, 1], 2, rng)
    ok &= abs(pp["phi"] - 0.0) < 1e-9 and pp["n"] == 2 and abs(pp["pos_share"] - 0.5) < 1e-9 and abs(pp["rms"] - 1) < 1e-9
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
    res = {"script": "scripts/conf/s8_persistence.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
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
