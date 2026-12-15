"""別の操作課題（MuJoCo の立方体の箱入れ、SmolVLA 5 方策）で、記録からの選定を sel_eval.py と同じ物差しで評価する。

読む順（依存の順）
  1. フルロールアウト（正解）                                     full_rows() → truth_own()
       試行ごとの成否（60 s 以内に成功）と監査（関節の制限の違反 g1・世界の停止 g2）。数え方は s7_analysis.py と同じ。
       境界の変化：実行系の記録（_rt.json）の行動のステップ（10 Hz）ごとの並進の速さの変化（s7_analysis.py の seams と同じ）。
       Δ（ガイダンスなしとの対の成功率の差）、境界の比、F（比 ≤ 1.10）、c*（F の中で Δ が最大の設定）。
  2. 記録の再生の推論ごとの量（own_sample.py の出力）              rec_table()
       κ（実行区間＝第 d〜d + 7 ステップの並進・回転とグリッパ）、最初のステップの追従度（第 d ステップの並進・回転）、
       それ以降の追従度（第 d + 1〜d + 7 ステップ）、記録による境界の変化（境界と、実行区間の中の 7 つの差）。
  3. LIBERO と同じ評価（sel_eval.py の関数）：選び方 M1〜M7・O1〜O4、記録の再抽出（試行を単位、2,000 回）、順位相関、
     閉ループで確かめる場合の試算（事後）、境目の感度
  4. 最初のステップの追従度による判定の確かめ（H1・H2）           prospective()
       閾値 0.50 は LIBERO と T1（予備の模擬課題）の記録で決めたもので、この課題の記録は閾値を決めるのに使っていない。
       H1：最初のステップの追従度が 0.50 以上の設定は、フルロールアウトの境界の比が 1.10 以下になるか（8 設定で当たった数）。
       H2：最初のステップの追従度が 0.50 以上の設定のうち κmax が最小の設定を選ぶ選定法（最初のステップによる選定法）が、
           正しい選定をするか（8 設定、全記録と記録の再抽出）。15 候補で選ぶ設定も出す（15 候補には成功率の正解がない）。
  5. 記述：最初のステップ・それ以降・実行区間の追従度と、成功率の低下の順位相関    windows_block()
  6. 表の材料（記述）：各設定とガイダンスなしの対の差（Newcombe の 95 % 区間、McNemar の正確検定、8 設定で Holm 法）と、
     範囲 44 の設定どうしなどの差                                  paired_block()
記録：outputs/conf/eval の MAIN（naive・ZEROSb5・E10b5・E20b5・E44b5）、S7（E10Lb10・H44b5・R44b5）、SEL（E44b1）の <設定>_measured
（各 300 試行）と、SEL/<方策>/sample（記録の再生、120 試行）。--check では、既存の 8 つの記録の成功の数と境界の変化の 90 パーセンタイルが
s7_analysis.json（outputs/conf/eval/S7）と一致するかを確かめる。
出力：outputs/libero/sel_eval_own.json（既存の sel_eval.json は変えない）。

  python scripts\\conf\\sel_eval_own.py --selftest
  python scripts\\conf\\sel_eval_own.py --check     件数と既存の集計との一致だけ確かめる
  python scripts\\conf\\sel_eval_own.py             評価して json を書く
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
ROOT = HERE.parents[1]                                   # リポジトリの根
sys.path.insert(0, str(HERE))
import sel_eval as SE  # noqa: E402  （sys.path に libero も足される）

EVAL = ROOT / "outputs" / "conf" / "eval"
OUT = ROOT / "outputs" / "libero" / "sel_eval_own.json"
S7_JSON = EVAL / "S7" / "s7_analysis.json"
CASE = "own"                                             # sel_eval の NAMES・COND に足す場合の名前
S = 8                                                    # 実行の区切り s（branch_check.MEASURED_S と同じ）
WINDOW_S = 60.0                                          # 成功の数え方（s7_analysis.py と同じ。60 s 以内に成功）
MODELS = tuple(f"confR{s}hv2" for s in range(1000, 1005))
SEEDS = tuple(range(302000, 302020))
COLORS = ("red", "green", "blue")
ARM, GRIP = [0, 1, 2, 3, 4, 5], [6]
FIRST_CUT = 0.50                                         # 最初のステップの追従度の閾値（LIBERO と T1 の記録で決めた）

# 共通の 8 設定の呼び名（sel_eval と同じ）と、記録の置き場所（実験の名前, 条件の名前）
NAMES8 = dict(SE.NAMES["libero"])                        # delay→ZEROSb5、E10→E10b5、…、full→E44b5、grip→H44b5、arm→R44b5
FULL_DIRS = {"naive": ("MAIN", "naive_measured"), "ZEROSb5": ("MAIN", "ZEROSb5_measured"), "E10b5": ("MAIN", "E10b5_measured"),
             "E20b5": ("MAIN", "E20b5_measured"), "E44b5": ("MAIN", "E44b5_measured"), "E10Lb10": ("S7", "E10Lb10_measured"),
             "H44b5": ("S7", "H44b5_measured"), "R44b5": ("S7", "R44b5_measured"), "E44b1": ("SEL", "E44b1_measured")}
S7_ARM = {"naive": "base", "ZEROSb5": "Z", "E10b5": "E10", "E20b5": "E20", "E44b5": "main", "E10Lb10": "D", "H44b5": "H", "R44b5": "R"}   # s7_analysis.json での名前


# ------------------------------------------------------------------ 1. フルロールアウト

def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def audit_ok(meta) -> bool:
    """s7_analysis.py と同じ：関節の制限の違反が 0、世界の停止が 0。"""
    try:
        return int(meta["audit"]["g1"]["violations"]) == 0 and int(meta["audit"]["g2"]["world_stops"]) == 0
    except (KeyError, TypeError, ValueError):
        return False


def seams(rt) -> tuple:
    """s7_analysis.py の seams と同じ：行動のステップごとの並進の速さ v = a[:3] / 0.1 の変化。チャンクが替わったステップが境界。
    保持の行動とチャンクのない行動は除く。返り値は（境界での変化, それ以外での変化）。"""
    acts = rt["runtime"]["actions"]
    if len(acts) < 2:
        return np.zeros(0), np.zeros(0)
    a = np.array([x["a"] for x in acts], float)
    ch = [x["chunk"] for x in acts]
    live = np.array([c is not None and not x["held"] for c, x in zip(ch, acts)])
    v = a[:, :3] / 0.1
    jump = np.linalg.norm(v[1:] - v[:-1], axis=1)
    ok = live[1:] & live[:-1]
    sm = np.array([ch[k] != ch[k - 1] for k in range(1, len(ch))]) & ok
    return jump[sm], jump[ok & ~sm]


def measure(d: Path, seed: int, tgt: str) -> dict:
    """1 試行の状態（ok・missing〔記録の欠け〕・audit〔監査の違反〕）と、ok なら成否と境界の変化を返す。"""
    meta = read_json(d / f"{seed}_{tgt}.json")
    rtp = d / f"{seed}_{tgt}_rt.json"
    if meta is None or "success" not in meta or not (d / f"{seed}_{tgt}.npz").is_file() or not rtp.is_file():
        return {"state": "missing"}
    if not audit_ok(meta):
        return {"state": "audit"}
    ts = meta.get("t_success")
    s, e = seams(read_json(rtp))
    return {"state": "ok", "success": bool(ts is not None and ts <= WINDOW_S + 1e-9), "seam": s, "else": e}


def full_rows(names=tuple(FULL_DIRS)) -> dict:
    """{(方策, 種, 色): {設定: measure の結果}}（5 方策 × 20 種 × 3 色 ＝ 300 試行）。"""
    keys = [(m, s, t) for m in MODELS for s in SEEDS for t in COLORS]
    rows = {k: {} for k in keys}
    for nm in names:
        exp, cond = FULL_DIRS[nm]
        for k in keys:
            rows[k][nm] = measure(EVAL / exp / k[0] / cond, k[1], k[2])
    return rows


def counts_of(rows) -> dict:
    names = list(next(iter(rows.values())))
    return {nm: {st: sum(r[nm]["state"] == st for r in rows.values()) for st in ("ok", "missing", "audit")} for nm in names}


def check_vs_s7(rows) -> list:
    """既存の 8 つの記録：成功の数と境界の変化の 90 パーセンタイルが s7_analysis.json と一致するか。違う項目の一覧を返す（空なら一致）。"""
    s7 = json.loads(S7_JSON.read_text(encoding="utf-8"))["describe"]
    bad = []
    for nm, arm in S7_ARM.items():
        ks = [k for k in rows if rows[k][nm]["state"] == "ok"]
        k_succ = sum(rows[k][nm]["success"] for k in ks)
        ref = s7["rate"][arm]["success"]
        if (k_succ, len(ks)) != (ref["k"], ref["n"]):
            bad.append(f"{nm} success {k_succ}/{len(ks)} vs {ref['k']}/{ref['n']}")
        sm = np.concatenate([rows[k][nm]["seam"] for k in ks])
        el = np.concatenate([rows[k][nm]["else"] for k in ks])
        for key, val in (("p90", np.percentile(sm, 90)), ("else_p90", np.percentile(el, 90))):
            r = s7["seam"][arm][key]
            if abs(float(val) - r) > 1e-12 * max(1.0, abs(r)):
                bad.append(f"{nm} seam {key} {float(val)} vs {r}")
    return bad


def truth_own(rows) -> tuple:
    """正解を返す。対は 9 つの記録（ガイダンスなしと 8 設定）のすべてで記録が揃い、監査を通った試行（同じ方策・種・色）。"""
    keys = [k for k in rows if all(rows[k][nm]["state"] == "ok" for nm in FULL_DIRS)]
    base = np.array([rows[k]["naive"]["success"] for k in keys], bool)
    succ, delta, per = {}, {}, {}
    for c, nm in NAMES8.items():
        a = np.array([rows[k][nm]["success"] for k in keys], bool)
        succ[c] = a
        delta[c] = 100.0 * (a.mean() - base.mean())
        per[c] = [(rows[k][nm]["seam"], rows[k][nm]["else"]) for k in keys]
    rfull = {c: SE.pooled_ratio(per[c]) for c in NAMES8}
    tr = SE.truth_from(delta, rfull, succ)
    per_base = [(rows[k]["naive"]["seam"], rows[k]["naive"]["else"]) for k in keys]
    tr.update({"pairs": len(keys), "rate_naive": float(base.mean()), "rate": {c: float(succ[c].mean()) for c in NAMES8},
               "rfull_naive": SE.pooled_ratio(per_base)})
    return tr, per


def paired_block(rows) -> dict:
    """表の材料（記述）：各設定とガイダンスなしの対の差（Newcombe の 95 % 区間、McNemar の正確検定、8 設定で Holm 法）と、
    範囲 44 の設定どうし（β = 1・グリッパのみ・並進・回転のみ と 重複区間全体）、範囲 10 と LeRobot 既定・範囲 20・遅延区間のみの差。"""
    import sel_stats as ST
    keys = [k for k in rows if all(rows[k][nm]["state"] == "ok" for nm in FULL_DIRS)]

    def arr(nm):
        return np.array([rows[k][nm]["success"] for k in keys], bool)

    def cmp(x_nm, y_nm) -> dict:
        """y − x（y を設定 1 にして newcombe_pair に渡す。区間は p_y − p_x）。"""
        x, y = arr(x_nm), arr(y_nm)
        a11, a10, a01, a00 = int((y & x).sum()), int((y & ~x).sum()), int((~y & x).sum()), int((~y & ~x).sum())
        ci = ST.newcombe_pair(a11, a10, a01, a00)
        return {"n": len(keys), "rate_x": float(x.mean()), "rate_y": float(y.mean()), "only_y": a10, "only_x": a01,
                "diff_pt": 100.0 * (y.mean() - x.mean()), "ci95_pt": [100.0 * ci[0], 100.0 * ci[1]], "p": ST.exact_two_sided(a10, a01)}
    vs_none = {c: cmp("naive", nm) for c, nm in NAMES8.items()}
    hl = ST.holm({c: v["p"] for c, v in vs_none.items()})
    for c in vs_none:
        vs_none[c].update(p_holm=hl[c]["p_holm"], rejected=hl[c]["rejected"])
    within = {"beta1_minus_full": cmp("E44b5", "E44b1"), "grip_minus_full": cmp("E44b5", "H44b5"), "arm_minus_full": cmp("E44b5", "R44b5"),
              "E10_minus_default": cmp("E10Lb10", "E10b5"), "E10_minus_E20": cmp("E20b5", "E10b5"), "E10_minus_delay": cmp("ZEROSb5", "E10b5")}
    return {"vs_none": vs_none, "within": within}


# ------------------------------------------------------------------ 2. 記録の再生

def kappa(g, u, p, a, b, dims):
    """追従度 κ ＝ Σ(g − u)(p − u) ÷ Σ(p − u)²（第 a〜b − 1 ステップ、nan のステップは数えない）。m1_analysis.kappa と同じ式。"""
    gg, uu, pp = g[a:b, dims], u[a:b, dims], p[a:b, dims]
    ok = np.isfinite(gg).all(1) & np.isfinite(uu).all(1) & np.isfinite(pp).all(1)
    if not ok.any():
        return None
    num = float(((gg[ok] - uu[ok]) * (pp[ok] - uu[ok])).sum())
    den = float(((pp[ok] - uu[ok]) ** 2).sum())
    return num / den if den > 1e-12 else None


def jumps(g_post, left_post, d):
    """s = 8 での境界の変化 ‖g_post[d] − left_post[d − 1]‖（並進）と、第 d〜d + 7 ステップの隣り合う差 7 つ。"""
    b = float(np.linalg.norm(g_post[d, :3] - left_post[d - 1, :3]))
    r = [float(np.linalg.norm(g_post[k + 1, :3] - g_post[k, :3])) for k in range(d, d + S - 1)]
    return b, r


def rec_table() -> tuple:
    """試行ごとの推論の表（m1_cost_reliability.aggregate が読む形：ka・kg [推論, 設定]、b [推論, 設定 + 1]、r [推論, 設定 + 1, 7]。
    最後の列はガイダンスなし）に、kf（最初のステップ）・kr（それ以降）[推論, 設定] と d [推論] を足す。
    実行し直した試行が元の記録と一致しなかった試行は外す。"""
    conds, tab, excl, n_json = None, [], [], 0
    for m in MODELS:
        dd = EVAL / "SEL" / m / "sample"
        for js in sorted(dd.glob("3020*_*.json")):
            meta = json.loads(js.read_text(encoding="utf-8"))
            n_json += 1
            if conds is None:
                conds = list(meta["cands"])
            elif list(meta["cands"]) != conds:
                raise SystemExit(f"STOP: {js} の候補の並びが違う")
            if not (meta["rerun_same"] and meta["u_same_all"] and meta["u_vs_record_all"]):
                excl.append(f"{m}/{js.stem}")
                continue
            if not meta["n_points"]:
                tab.append({"stem": f"{m}/{js.stem}", "task": f"{m}/{js.stem}", "n_points": 0})
                continue
            with np.load(js.with_suffix(".npz")) as z:
                A = {k: z[k] for k in z.files}
            P, C = len(A["points"]), len(conds)
            ka, kg, kf, kr = (np.full((P, C), np.nan) for _ in range(4))
            b, r = np.full((P, C + 1), np.nan), np.full((P, C + 1, S - 1), np.nan)
            for pi in range(P):
                d = int(A["d"][pi])
                p, u = A["left_raw"][pi].astype(float), A["u_raw"][pi].astype(float)
                for ci in range(C):
                    g = A["g_raw"][ci, pi].astype(float)
                    for arr, (lo, hi), dims in ((ka, (d, d + S), ARM), (kg, (d, d + S), GRIP), (kf, (d, d + 1), ARM), (kr, (d + 1, d + S), ARM)):
                        v = kappa(g, u, p, lo, hi, dims)
                        if v is not None:
                            arr[pi, ci] = v
                    bb, rr = jumps(A["g_post"][ci, pi].astype(float), A["left_post"][pi].astype(float), d)
                    if np.isfinite(bb) and np.isfinite(rr).all():
                        b[pi, ci], r[pi, ci] = bb, rr
                bb, rr = jumps(A["u_post"][pi].astype(float), A["left_post"][pi].astype(float), d)
                if np.isfinite(bb) and np.isfinite(rr).all():
                    b[pi, C], r[pi, C] = bb, rr
            tab.append({"stem": f"{m}/{js.stem}", "task": f"{m}/{js.stem}", "n_points": P, "ka": ka, "kg": kg, "kf": kf, "kr": kr,
                        "b": b, "r": r, "d": np.asarray(A["d"], int)})
    tab = [t for t in tab if t["n_points"]]                # 測った推論のない試行（前チャンクのある推論が 1 つもない）は数えない
    return conds, tab, {"n_json": n_json, "excluded_rerun": excl, "n_trials_used": len(tab)}


def d_distribution(tab) -> dict:
    """記録の推論遅延 d（ステップ）の分布 {d: 割合}。"""
    d = np.concatenate([t["d"] for t in tab])
    vals, cnt = np.unique(d, return_counts=True)
    return {int(v): float(c) / d.size for v, c in zip(vals, cnt)}


def window_medians(tab, idx, conds) -> dict:
    """設定ごとの推論の中央値：first（第 d ステップ）、rest（第 d + 1〜d + 7 ステップ）、exec（実行区間。並進・回転）。"""
    idx = list(idx)
    out = {}
    for key in ("kf", "kr", "ka"):
        a = np.concatenate([tab[i][key] for i in idx])
        for ci, c in enumerate(conds):
            v = a[:, ci][np.isfinite(a[:, ci])]
            out.setdefault(c, {})[{"kf": "first", "kr": "rest", "ka": "exec"}[key]] = float(np.median(v)) if v.size else None
    return out


# ------------------------------------------------------------------ 4. 最初のステップの追従度による判定の確かめ（H1・H2）

def h2_select(first: dict, kmax: dict, cands) -> dict:
    """最初のステップによる選定法：最初のステップの追従度 ≥ 0.50 の設定のうち、κmax が最小のもの（同点は等分）。"""
    ok = [c for c in cands if first.get(c) is not None and first[c] >= FIRST_CUT]
    return SE.pick_min(ok, kmax)


def prospective(tab, conds, truth: dict, rng) -> dict:
    """H1（8 設定での判定の当たり）と H2（最初のステップによる選定法の選択と物差し。全記録と記録の再抽出）を求める。"""
    import m1_cost_reliability as MC
    names8 = NAMES8
    inv = {v: k for k, v in names8.items()}
    win = window_medians(tab, range(len(tab)), conds)
    med, _ = MC.aggregate(tab, range(len(tab)), conds)
    # H1：8 設定で、最初のステップの追従度 ≥ 0.50 ⇔ フルロールアウトの境界の比 ≤ 1.10 か
    h1 = {}
    for c, v in names8.items():
        f = win[v]["first"]
        pred = f is not None and f >= FIRST_CUT
        h1[c] = {"first": f, "rfull": truth["rfull"][c], "pred_pass": pred, "full_pass": truth["rfull"][c] <= SE.CUT,
                 "hit": pred == (truth["rfull"][c] <= SE.CUT)}
    n_hit = sum(v["hit"] for v in h1.values())
    sep = None
    fails = [h1[c]["first"] for c in h1 if not h1[c]["full_pass"] and h1[c]["first"] is not None]
    passes = [h1[c]["first"] for c in h1 if h1[c]["full_pass"] and h1[c]["first"] is not None]
    if fails and passes:
        sep = {"max_first_among_fail": max(fails), "min_first_among_pass": min(passes), "separable": max(fails) < min(passes)}
    # H2：8 設定に当てる（全記録と再抽出）、15 候補での選択（全記録と再抽出）
    first8 = {c: win[v]["first"] for c, v in names8.items()}
    kmax8 = {c: med[v]["all"]["exec_max"] for c, v in names8.items()}
    sel8 = h2_select(first8, kmax8, list(names8))
    first15 = {c: win[c]["first"] for c in conds}
    kmax15 = {c: med[c]["all"]["exec_max"] for c in conds}
    sel15 = h2_select(first15, kmax15, conds)
    acc8, acc15, h1_all = {}, {}, 0
    for _ in range(SE.N_DRAW):
        idx = list(rng.choice(len(tab), size=len(tab), replace=True))
        w = window_medians(tab, idx, conds)
        m_, _ = MC.aggregate(tab, idx, conds)
        f8 = {c: w[v]["first"] for c, v in names8.items()}
        s8 = h2_select(f8, {c: m_[v]["all"]["exec_max"] for c, v in names8.items()}, list(names8))
        for c, p in s8.items():
            acc8[c] = acc8.get(c, 0.0) + p / SE.N_DRAW
        s15 = h2_select({c: w[c]["first"] for c in conds}, {c: m_[c]["all"]["exec_max"] for c in conds}, conds)
        for c, p in s15.items():
            acc15[c] = acc15.get(c, 0.0) + p / SE.N_DRAW
        h1_all += all((f8[c] is not None and f8[c] >= FIRST_CUT) == (truth["rfull"][c] <= SE.CUT) for c in names8)
    return {"first_cut": FIRST_CUT,
            "H1": {"by_setting": h1, "n_hit": n_hit, "n": len(h1), "separation": sep, "boot_p_all_hit": h1_all / SE.N_DRAW},
            "H2": {"point_8": {"selection": sel8, **SE.metrics(sel8, truth)},
                   "boot_8": {"dist": dict(sorted(acc8.items(), key=lambda kv: -kv[1])), **SE.metrics(acc8, truth)},
                   "point_15": {"selection": sel15, "selection_common": {inv.get(c, c): p for c, p in sel15.items()}},
                   "boot_15": {"dist": dict(sorted(acc15.items(), key=lambda kv: -kv[1]))},
                   "first_15": first15, "kmax_15": kmax15}}


# ------------------------------------------------------------------ 5. 記述

def windows_block(tab, conds, truth: dict) -> dict:
    """設定ごとの最初のステップ・それ以降・実行区間の追従度と、成功率の低下（−Δ）との順位相関（8 設定と F の中）。"""
    win = window_medians(tab, range(len(tab)), conds)
    names8 = NAMES8
    loss = {c: -truth["delta"][c] for c in names8}
    out = {"by_setting": {c: {**win[v], "rfull": truth["rfull"][c], "delta": truth["delta"][c]} for c, v in names8.items()},
           "all_candidates": win, "spearman_loss": {}}
    for sub_name, sub in (("all8", list(names8)), ("F", list(truth["F"]))):
        out["spearman_loss"][sub_name] = {w: SE.spearman([win[names8[c]][w] for c in sub], [loss[c] for c in sub]) for w in ("first", "rest", "exec")}
        out["spearman_loss"][sub_name]["n"] = len(sub)
    return out


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(check_only: bool) -> int:
    """記録の件数と既存の集計との一致を確かめ、check_only でなければ評価して OUT に書く。"""
    t0 = time.time()
    rows = full_rows()
    cnt = counts_of(rows)
    bad = check_vs_s7(rows)
    print(f"full rollouts: {json.dumps(cnt)}", flush=True)
    if bad:
        raise SystemExit("STOP: s7_analysis.json と違う: " + "; ".join(bad))
    print("check vs s7_analysis.json: ok (success counts, seam p90)", flush=True)
    conds, tab, rec_info = rec_table()
    print(f"record replay: {rec_info['n_json']} trials, used {rec_info['n_trials_used']}, excluded (rerun) {len(rec_info['excluded_rerun'])}, "
          f"points {sum(t['n_points'] for t in tab)}  ({time.time() - t0:.0f} s)", flush=True)
    if check_only:
        return 0
    if OUT.exists():
        raise SystemExit(f"STOP: {OUT} が既にある（上書きしない）")
    if cnt["E44b1"]["ok"] + cnt["E44b1"]["audit"] != len(rows) or rec_info["n_json"] != 120:
        raise SystemExit(f"STOP: 記録が揃っていない（E44b1 {cnt['E44b1']}、記録の再生 {rec_info['n_json']}/120）")
    dist = d_distribution(tab)
    SE.COND[CASE] = {"s": S, "d": dist}                    # 設定値から求めた強さは、s = 8 と記録の d の分布で求める
    SE.NAMES[CASE] = NAMES8
    truth, per = truth_own(rows)
    print(f"truth: F {truth['F']}  best {truth['best']}", flush=True)
    ev = SE.eval_block(CASE, tab, conds, truth, np.random.default_rng([SE.SEED, 10, 0]))
    res = {"script": "rtc_exp/scripts/conf/sel_eval_own.py", "plan": "docs/計画_自作環境での選定の評価_20261214.md", "seed": SE.SEED,
           "n_draw": SE.N_DRAW, "cut": SE.CUT, "s": S, "window_s": WINDOW_S,
           "sha256": {f: sha(HERE / f) for f in ("sel_eval_own.py", "sel_eval.py", "m1_cost_reliability.py", "own_sample.py")},
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "counts_full": cnt, "record": {**rec_info, "d_distribution": dist,
                                                                                       "n_points": int(sum(t["n_points"] for t in tab))},
           "conds": conds, "names8": NAMES8, "truth": truth, "eval": ev, "rank": SE.rank_block(CASE, truth, ev),
           "closed_loop": SE.closed_loop_block(CASE, per, ev, truth, np.random.default_rng([SE.SEED, 10, 1])),
           "threshold": SE.threshold_block(CASE, tab, conds, truth),
           "prospective": prospective(tab, conds, truth, np.random.default_rng([SE.SEED, 10, 2])),
           "windows": windows_block(tab, conds, truth), "paired": paired_block(rows)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    report(res)
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")
    return 0


def report(res: dict) -> None:
    """結果の要約を画面に出す。"""
    t, e = res["truth"], res["eval"]
    print(f"== own  pairs {t['pairs']}  naive {100 * t['rate_naive']:.1f}%  F {t['F']}  best {t['best']}  runner-up {t['runner_up']}  gap {t.get('best_vs_runner_up')}")
    print("  delta: " + "  ".join(f"{c} {t['delta'][c]:+.1f}" for c in t["delta"]))
    print("  rfull: " + "  ".join(f"{c} {t['rfull'][c]:.2f}" for c in t["rfull"]) + f"  (naive {t['rfull_naive']:.2f})")
    print("  record ratio: " + "  ".join(f"{c} {e['rec_ratio'][c]:.2f}" for c in e["rec_ratio"]) + f"  (none {e['rec_ratio_none']:.2f})")
    print("  kappa arm/grip/max: " + "  ".join(f"{c} {e['kappa'][c]['exec_arm']:.2f}/{e['kappa'][c]['exec_grip']:.2f}/{e['kappa'][c]['exec_max']:.2f}" for c in e["kappa"]))
    print("  strength: " + "  ".join(f"{c} {v:.3f}" for c, v in e["strength"].items()))
    print(f"  record pass {e['rec_pass']}  false exclusion {e['false_exclusion']}  false inclusion {e['false_inclusion']}")
    for m in e["point"]:
        p, bs = e["point"][m], e["bootstrap"][m]
        print(f"  {m}: all-record {p['selection']}  | boot none {bs['p_none']:.2f} infeas {bs['p_infeasible']:.2f} best {bs['p_best']:.2f} "
              f"correct(1pt) {bs['p_correct_d1']:.2f}")
    print("  rank: " + "  ".join(f"{k}: " + ", ".join(f"{s}={v if v is None or isinstance(v, int) else round(v, 2)}" for s, v in r.items()) for k, r in res["rank"].items()))
    for n, v in res["closed_loop"]["by_n"].items():
        print(f"  closed n={n}: best {v['p_best']:.2f} infeas {v['p_infeasible']:.2f} correct(1pt) {v['p_correct_d1']:.2f} trials {v['mean_closed_trials']:.0f}  "
              + "  ".join(f"{c} {p:.2f}" for c, p in v["p_pass"].items()))
    pr = res["prospective"]
    print(f"  H1: hits {pr['H1']['n_hit']}/{pr['H1']['n']}  separation {pr['H1']['separation']}  boot all-hit {pr['H1']['boot_p_all_hit']:.2f}")
    for c, v in pr["H1"]["by_setting"].items():
        print(f"     {c:8s} first {v['first']:.2f}  rfull {v['rfull']:.2f}  pred {'pass' if v['pred_pass'] else 'fail'}  full {'pass' if v['full_pass'] else 'fail'}  {'hit' if v['hit'] else 'MISS'}")
    h2 = pr["H2"]
    print(f"  H2 (8): {h2['point_8']['selection']}  correct(1pt) {h2['point_8']['p_correct_d1']:.2f}  | boot correct(1pt) {h2['boot_8']['p_correct_d1']:.2f}  dist {h2['boot_8']['dist']}")
    print(f"  H2 (15): {h2['point_15']['selection']}  boot {h2['boot_15']['dist']}")
    w = res["windows"]
    print("  windows first/rest/exec: " + "  ".join(f"{c} {v['first']:.2f}/{v['rest']:.2f}/{v['exec']:.2f}" for c, v in w["by_setting"].items()))
    print(f"  spearman(loss, ·): {w['spearman_loss']}")
    pb = res["paired"]
    for c, v in pb["vs_none"].items():
        print(f"  vs none {c:8s} {100 * v['rate_y']:.1f}%  {v['diff_pt']:+.1f} [{v['ci95_pt'][0]:+.1f}, {v['ci95_pt'][1]:+.1f}]  p {v['p']:.2g}  holm {v['p_holm']:.2g} {'*' if v['rejected'] else ''}")
    for c, v in pb["within"].items():
        print(f"  {c:18s} {v['diff_pt']:+.1f} [{v['ci95_pt'][0]:+.1f}, {v['ci95_pt'][1]:+.1f}]  p {v['p']:.2g}")


def selftest() -> int:
    import sel_stats as ST
    rng = np.random.default_rng(0)
    g, u, p = rng.normal(size=(3, 50, 7))
    p[45:] = np.nan
    for a, b, dims in ((3, 11, ARM), (3, 4, ARM), (4, 12, GRIP), (44, 50, ARM)):
        x, y = kappa(g, u, p, a, b, dims), ST.kappa(g, u, p, a, b, dims)
        assert (x is None and y is None) or abs(x - y) < 1e-12, (a, b, x, y)
    # 境界の変化：s = 8 では隣り合う差は 7 つ
    gp = np.zeros((50, 7))
    gp[:, 0] = np.arange(50) * 0.01
    lp = np.zeros((50, 7))
    bb, rr = jumps(gp, lp, 3)
    assert abs(bb - 0.03) < 1e-12 and len(rr) == 7 and all(abs(v - 0.01) < 1e-12 for v in rr)
    # 境界の変化：s7_analysis.py と同じ数え方（保持の行動・チャンクのない行動を除く）
    rt = {"runtime": {"actions": [{"chunk": None, "held": True, "a": [0] * 7}, {"chunk": 0, "held": False, "a": [0.01, 0, 0, 0, 0, 0, -1]},
                                  {"chunk": 0, "held": False, "a": [0.02, 0, 0, 0, 0, 0, -1]}, {"chunk": 1, "held": False, "a": [0.05, 0, 0, 0, 0, 0, -1]}]}}
    s_, e_ = seams(rt)
    assert len(s_) == 1 and abs(s_[0] - 0.3) < 1e-12 and len(e_) == 1 and abs(e_[0] - 0.1) < 1e-12
    # 最初のステップによる選定法：最初のステップの追従度 ≥ 0.50 の中で κmax が最小
    assert h2_select({"a": 0.6, "b": 0.4, "c": 0.9}, {"a": 0.5, "b": 0.1, "c": 0.3}, ["a", "b", "c"]) == {"c": 1.0}
    assert h2_select({"a": 0.2}, {"a": 0.1}, ["a"]) == {}
    # 設定値から求めた強さ：s = 6・d = 4 では sel_eval の LIBERO の値と同じ（関数の使い回しの確かめ）
    SE.COND["own_test"] = {"s": 6, "d": {4: 1.0}}
    for v in NAMES8.values():
        assert abs(SE.strength(v, "own_test") - SE.strength(v, "libero")) < 1e-12
    del SE.COND["own_test"]
    assert set(NAMES8.values()) <= set(FULL_DIRS) and set(S7_ARM) <= set(FULL_DIRS)
    # 対の差の向き：y − x で、区間は y − x を含む
    succ = {nm: [False] * 10 for nm in FULL_DIRS}
    succ["naive"] = [True] * 5 + [False] * 5
    succ["E44b5"] = [True] * 3 + [False] * 7
    succ["E44b1"] = [True] * 8 + [False] * 2
    fake = {i: {nm: {"state": "ok", "success": succ[nm][i]} for nm in FULL_DIRS} for i in range(10)}
    pb = paired_block(fake)
    v = pb["within"]["beta1_minus_full"]
    assert abs(v["diff_pt"] - 50.0) < 1e-9 and v["ci95_pt"][0] < 50.0 < v["ci95_pt"][1] and v["only_y"] == 5 and v["only_x"] == 0
    v = pb["vs_none"]["full"]
    assert abs(v["diff_pt"] + 20.0) < 1e-9 and v["ci95_pt"][0] < -20.0 < v["ci95_pt"][1]
    print("selftest ok")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check", action="store_true", help="件数と既存の集計との一致を確かめるだけ（物差しは計算しない）")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    return run(check_only=a.check)


if __name__ == "__main__":
    sys.exit(main())
