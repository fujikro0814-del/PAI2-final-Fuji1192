"""記録からの選定の正しさを、共通の 8 設定で評価する（LIBERO の π0.5・SmolVLA と T1）。新しい試行はせず、既存の記録だけを読む。

正解はフルロールアウトから決める：Δ（ガイダンスなしとの対の成功率の差、ポイント）、フルロールアウトの境界の比、
F（境界の比が 1.10 以下の設定＝基準を満たす設定）、c*（F の中で Δ が最大の設定）。
選び方（M1〜M7・O1〜O4。select_all を参照）ごとに、全記録での選択と、記録の再抽出（2,000 回）での選択の分布を求め、
正しい選定（F に入り、Δ が c* から 1 ポイント以内）の割合などの物差し（metrics）で比べる。
読む順（依存の順）
  1. 正解（フルロールアウト）                                   truth_libero()・truth_t1()
  2. 記録の推論ごとの量（κ と境界の変化）を試行ごとの表にする    rec_table_libero()・rec_table_t1()
       → m1_cost_reliability.aggregate で設定ごとの値にまとめる
  3. 選び方 M1〜M7・O1〜O4                                       select_all()
  4. 全記録と記録の再抽出での選定と物差し                        eval_block()
  5. 順位相関（記述）                                             rank_block()
  6. 閉ループで境界を確かめる場合の試算（事後）                  closed_loop_block()
  7. 境目の感度                                                   threshold_block()
LIBERO の記録は s12_analysis.py（フルロールアウト）と m1_analysis.py（ガイダンスなしの記録の再生 m1_open_*）と同じもの。
T1 は予備の模擬課題（SmolVLA、s = 10）で、その記録（outputs/thesis_rtc）と集計のコード（thesis_analysis.py）は
このリポジトリに含めていない。別の操作課題（立方体の課題）は、sel_eval_own.py がこのファイルの関数を使って同じ評価をする。
出力：outputs/libero/sel_eval.json（cases の libero_pi05・libero_sv・t1）。公開版の results/libero/sel_eval.json からは、
予備の模擬課題の cases.t1 を除いた（その記録と集計のコードを含めていないため）。

  python scripts\\conf\\sel_eval.py --selftest
  python scripts\\conf\\sel_eval.py --check     既存の集計との一致を確かめるだけ（物差しは計算しない）
  python scripts\\conf\\sel_eval.py             評価して json を書く
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # リポジトリの根
LIB = ROOT / "outputs" / "libero"
T1_DIR = ROOT / "outputs" / "thesis_rtc"     # T1 の記録と t1_analysis.json（含めていない）
OUT = LIB / "sel_eval.json"
CACHE = LIB / "sel_eval_cache"               # LIBERO の試行ごとの境界の変化の控え
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "libero"))
sys.path.insert(0, str(ROOT / "thesis"))     # T1 の集計のコード thesis_analysis.py の置き場所（含めていない）

SEED = 20261214                              # 記録の再抽出などの乱数の種
N_DRAW = 2000                                # 再抽出の回数
CUT = 1.10                                   # 境界の比の上限
CUTS = tuple(round(1.05 + 0.01 * k, 2) for k in range(16))     # 境目の感度で試す上限 1.05〜1.20
DELTAS = (0.0, 1.0, 2.0)                                       # 正しい選定の幅（ポイント）。主は 1.0
N_CLOSED = (20, 50, 100, 200, 400)                             # 閉ループで確かめる場合の、設定ごとの試行の数 n

# 共通の 8 設定の呼び名（delay＝遅延区間のみ、E10・E20＝範囲 10・20、default＝LeRobot 既定、beta1＝重複区間全体・β=1、
# full＝重複区間全体、grip＝グリッパのみ重複区間全体、arm＝並進・回転のみ重複区間全体）と、場合ごとの設定の記号。
# T1 は重複区間の長さが 40 ステップなので、44 を 40 に読み替える。
COMMON = ("delay", "E10", "E20", "default", "beta1", "full", "grip", "arm")
NAMES = {
    "libero": {"delay": "ZEROSb5", "E10": "E10b5", "E20": "E20b5", "default": "E10Lb10", "beta1": "E44b1",
               "full": "E44b5", "grip": "H44b5", "arm": "R44b5"},
    "t1": {"delay": "ZEROSb5", "E10": "E10b5", "E20": "E20b5", "default": "E10Lb10", "beta1": "E40b1",
           "full": "E40b5", "grip": "H40b5", "arm": "R40b5"},
}
# 設定値（並進・回転の範囲, グリッパの範囲, 重みの形, β）。範囲 "d" は推論遅延の区間だけ（重み 1、その先は 0）。
CFG = {
    "ZEROSb5": ("d", "d", "zeros", 5), "E10b5": (10, 10, "exp", 5), "E20b5": (20, 20, "exp", 5), "E10Lb10": (10, 10, "lin", 10),
    "E44b1": (44, 44, "exp", 1), "E44b5": (44, 44, "exp", 5), "H44b5": ("d", 44, "exp", 5), "R44b5": (44, "d", "exp", 5),
    "E40b1": (40, 40, "exp", 1), "E40b5": (40, 40, "exp", 5), "H40b5": ("d", 40, "exp", 5), "R40b5": (40, "d", "exp", 5),
}
# 実行の条件：LIBERO は d = 4・s = 6。T1 は s = 10 で、d は推論の時間の分布から決まる（2 ステップ 4.7 %・3 ステップ 95.3 %）
COND = {"libero": {"s": 6, "d": {4: 1.0}}, "t1": {"s": 10, "d": {2: 0.047, 3: 0.953}}}
T_CHUNK = 50                                 # チャンクの長さ
EULER = 10                                   # チャンクの生成のステップ数
STRENGTH_LIBERO_DRAFT = {"ZEROSb5": 0.0, "E44b1": 0.799915, "E10b5": 0.923787, "H44b5": 0.404039, "E10Lb10": 2.428968,
                         "E44b5": 2.828272, "E20b5": 2.045627, "R44b5": 2.424233}   # 確かめ用：以前に求めた LIBERO の設定値から求めた強さ


# ------------------------------------------------------------------ 設定値だけから決まる量

def prefix_weights(start: int, end, total: int, schedule: str) -> np.ndarray:
    """LeRobot 0.6.1 の get_prefix_weights と同じ重みを返す。start ＝ 推論遅延のステップ数 d、
    end ＝ ガイダンス範囲（execution_horizon。"d" なら推論遅延の区間だけ）。"""
    w = np.zeros(total)
    w[:start] = 1.0
    if schedule == "zeros" or end == "d":
        return w
    n = int(end) - start
    if n > 0:
        lin = np.linspace(1, 0, n + 2)[1:-1]
        if schedule == "exp":
            lin = lin * np.expm1(lin) / (math.e - 1)
        w[start:int(end)] = lin
    return w


def coeff_mean(beta: float) -> float:
    """生成の 10 ステップの min(β, c_τ) の平均。c_τ ＝ (τ² + (1 − τ)²) ÷ (τ(1 − τ))、τ ＝ 0 では β。"""
    cs = []
    for k in range(EULER):
        tau = k / EULER
        c = math.inf if tau == 0 else (tau ** 2 + (1 - tau) ** 2) / (tau * (1 - tau))
        cs.append(min(beta, c))
    return float(np.mean(cs))


def strength(name: str, case: str) -> float:
    """設定値から求めた強さ：min(β, c) の平均 × 実行区間の（6 × 並進・回転の重み ＋ グリッパの重み）÷ 7 の平均
    （d が推論ごとに変わる場合は d の分布で平均する）。"""
    ea, eg, sch, beta = CFG[name]
    s, dd = COND[case]["s"], COND[case]["d"]
    tot = 0.0
    for d, pd in dd.items():
        wa = prefix_weights(d, ea if ea != "d" else "d", T_CHUNK, sch)
        wg = prefix_weights(d, eg if eg != "d" else "d", T_CHUNK, sch)
        tot += pd * float(np.mean([(6 * wa[i] + wg[i]) / 7 for i in range(d, d + s)]))
    return coeff_mean(beta) * tot


def max_horizon(name: str, case: str) -> float:
    """最大ガイダンス範囲：重みが 0 でないステップの数（次元の大きい方）。推論遅延の区間だけなら d（d が変わる場合は d の期待値）。"""
    dd = COND[case]["d"]
    d_mean = sum(d * p for d, p in dd.items())
    ea, eg, _, _ = CFG[name]
    vals = [d_mean if e == "d" else float(e) for e in (ea, eg)]
    return max(vals)


# ------------------------------------------------------------------ 選び方と物差し

def pick_min(cands, score: dict) -> dict:
    """cands の中で score が最小の設定を返す（{設定: 重み}。同点は等分）。候補がなければ空（選ばない）。"""
    cands = [c for c in cands if score.get(c) is not None]
    if not cands:
        return {}
    m = min(score[c] for c in cands)
    tied = [c for c in cands if abs(score[c] - m) <= 1e-12]
    return {c: 1.0 / len(tied) for c in tied}


def select_all(names8: dict, kap: dict, rec_ratio: dict, full_ratio: dict, strength_: dict, horizon_: dict, cut: float = CUT) -> dict:
    """選び方ごとに選ぶ設定を返す（{選び方の記号: {共通名: 重み}}。空なら選ばない）。
    M1〜M5：記録による境界の比が cut 以下の設定のうち、M1 は κmax（実行区間の追従度の並進・回転とグリッパの大きい方）、
    M2 は κarm（並進・回転）、M3 は設定値から求めた強さ、M4 は最大ガイダンス範囲、M5 は記録による境界の比が最小の設定。
    M6：常に LeRobot 既定、M7：常に重複区間全体。
    O1〜O4：判定にフルロールアウトの境界の比（閉ループの判定）を使い、M1〜M4 と同じ量で選ぶ。"""
    common = list(names8)
    rec_pass = [c for c in common if rec_ratio[c] is not None and rec_ratio[c] <= cut]
    full_pass = [c for c in common if full_ratio[c] is not None and full_ratio[c] <= cut]
    kmax = {c: kap[c]["exec_max"] for c in common}
    karm = {c: kap[c]["exec_arm"] for c in common}
    out = {"M1": pick_min(rec_pass, kmax), "M2": pick_min(rec_pass, karm), "M3": pick_min(rec_pass, strength_),
           "M4": pick_min(rec_pass, horizon_), "M5": pick_min(rec_pass, rec_ratio),
           "M6": {"default": 1.0}, "M7": {"full": 1.0},
           "O1": pick_min(full_pass, kmax), "O2": pick_min(full_pass, karm), "O3": pick_min(full_pass, strength_),
           "O4": pick_min(full_pass, horizon_)}
    return out


def metrics(dist: dict, truth: dict) -> dict:
    """選定の分布（{設定: 確率}。和が 1 に足りない分は「選ばない」）から物差しを求める。
    p_none：選ばない割合、p_infeasible：基準を満たさない設定を選ぶ割合、p_best：c* を選ぶ割合、
    p_correct_d<δ>：基準を満たし、Δ が c* から δ ポイント以内の設定を選ぶ割合（正しい選定）、
    mean_loss_if_feasible_pt：基準を満たす設定を選んだときの、c* との Δ の差の平均。"""
    F, best, delta = set(truth["F"]), set(truth["best"]), truth["delta"]
    d_best = max(delta[c] for c in truth["F"]) if truth["F"] else None
    tot = sum(dist.values())
    out = {"p_none": max(0.0, 1.0 - tot), "p_infeasible": sum(p for c, p in dist.items() if c not in F),
           "p_best": sum(p for c, p in dist.items() if c in best)}
    for dl in DELTAS:
        out[f"p_correct_d{dl:g}"] = sum(p for c, p in dist.items() if c in F and d_best - delta[c] <= dl + 1e-9) if d_best is not None else 0.0
    pf = sum(p for c, p in dist.items() if c in F)
    out["mean_loss_if_feasible_pt"] = (sum(p * (d_best - delta[c]) for c, p in dist.items() if c in F) / pf) if pf > 0 else None
    return out


def spearman(x, y):
    """Spearman の順位相関（同順位は平均の順位）。3 点未満か、片方がすべて同じ値なら None。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def newcombe_pair(a11, a10, a01, a00):
    """対応のある 2 つの成功率の差 p1 − p2 の Newcombe の 95 % 区間（sel_stats.newcombe_pair）。"""
    import sel_stats as ST
    return ST.newcombe_pair(a11, a10, a01, a00)


# ------------------------------------------------------------------ 正解（フルロールアウト）

def truth_from(delta: dict, rfull: dict, succ: dict) -> dict:
    """正解を返す：F（フルロールアウトの境界の比 ≤ 1.10 の設定）、best（F の中で Δ が最大の設定 c*）、次点と、
    c* と次点の成功率の差（Newcombe の 95 % 区間）。delta・rfull は共通名がキー。
    succ ＝ {共通名: 試行ごとの成否の配列（どの設定も同じ試行の順で、対になる）}。"""
    F = [c for c in delta if rfull[c] is not None and rfull[c] <= CUT]
    if not F:
        return {"delta": delta, "rfull": rfull, "F": [], "best": [], "runner_up": None}
    d_best = max(delta[c] for c in F)
    best = [c for c in F if abs(delta[c] - d_best) <= 1e-9]
    rest = [c for c in F if c not in best]
    ru = max(rest, key=lambda c: delta[c]) if rest else None
    gap = None
    if ru is not None:
        a, b = np.asarray(succ[best[0]], bool), np.asarray(succ[ru], bool)
        ci = newcombe_pair(int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum()))
        gap = {"best": best[0], "runner_up": ru, "diff_pt": 100.0 * (a.mean() - b.mean()), "ci95_pt": [100.0 * ci[0], 100.0 * ci[1]]}
    return {"delta": delta, "rfull": rfull, "F": F, "best": best, "runner_up": ru, "best_vs_runner_up": gap}


def seam_arrays_libero(dirp: Path, stem: str):
    """LIBERO の 1 試行の、チャンク境界での並進の指令の変化と、それ以外のステップでの変化を返す
    （s8_benefit_side.jumps の並進の指令の部分と同じ。行動の第 0〜2 成分）。"""
    with np.load(dirp / f"{stem}.npz") as z:
        a = np.asarray(z["action"], float)
        ch = np.asarray(z["exec_chunk"])[:, 0]
    if len(a) < 2:
        return np.zeros(0), np.zeros(0)
    live = ch >= 0
    ok = live[1:] & live[:-1]
    seam = (ch[1:] != ch[:-1]) & ok
    rest = ok & ~seam
    jt = np.linalg.norm(a[1:, :3] - a[:-1, :3], axis=1)
    return jt[seam], jt[rest]


def seam_arrays_t1(npz: Path):
    """T1 の 1 試行の、実行した行動の並進の変化を、チャンクが切り替わったステップとそれ以外に分けて返す（thesis_analysis.full_seam と同じ）。"""
    with np.load(npz) as z:
        ex, ch = np.asarray(z["exec"], float), np.asarray(z["exec_chunk"])
    valid = (ch[1:] >= 0) & (ch[:-1] >= 0)
    j = np.linalg.norm(ex[1:, :3] - ex[:-1, :3], axis=1)
    sw = ch[1:] != ch[:-1]
    return j[valid & sw], j[valid & ~sw]


def pooled_ratio(per_trial, idx=None) -> float:
    """試行をまとめた境界の比（チャンク境界での変化の 90 パーセンタイル ÷ それ以外の 90 パーセンタイル）。idx で試行を選べる。"""
    idx = range(len(per_trial)) if idx is None else idx
    b = np.concatenate([per_trial[i][0] for i in idx])
    r = np.concatenate([per_trial[i][1] for i in idx])
    return float(np.percentile(b, 90) / np.percentile(r, 90))


def truth_libero(model: str):
    """LIBERO の正解（運搬課題の対の Δ と、全 40 課題の試行で求めたフルロールアウトの境界の比）と、試行ごとの境界の変化を返す。
    試行の組は s12_analysis.rows_of と同じ。確かめ：境界の比が m1_analysis.full_seam（s12_analysis.json）と、
    Δ が m1_cost_reliability.json と一致しなければ止める。"""
    import famL_analysis as F_
    import m1_analysis as M1
    import s8_analysis as S8
    import s12_analysis as S12
    plan = F_.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    cfg = S12.MODELS[model]
    dirs = (LIB / cfg["s8"], LIB / cfg["s10"], LIB / cfg["s11"], LIB / cfg["s12"])
    rows, excl = S12.rows_of(*dirs, plan)
    names = NAMES["libero"]
    pick = [r for r in rows if r["pick"]]
    rate = {c: float(np.mean([bool(r[c]) for r in pick])) for c in ["naive"] + list(names.values())}
    delta = {k: 100.0 * (rate[v] - rate["naive"]) for k, v in names.items()}
    succ = {k: [bool(r[v]) for r in pick] for k, v in names.items()}
    # 境界の比：試行ごとの変化（全組、40 課題）。控え（CACHE）があればそれを読む
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"seam_{model}.npz"
    stems = [r["stem"] for r in rows]
    per = {}
    if cp.exists():
        with np.load(cp, allow_pickle=False) as z:
            if list(z["stems"]) == stems:
                for k in names:
                    off_s, off_r = z[f"{k}_so"], z[f"{k}_ro"]
                    cs, cr = z[f"{k}_s"], z[f"{k}_r"]
                    per[k] = [(cs[off_s[i]:off_s[i + 1]], cr[off_r[i]:off_r[i + 1]]) for i in range(len(stems))]
    if not per:
        save = {"stems": np.array(stems)}
        for k, v in names.items():
            d = S12.dir_of(*dirs, v)
            arr = [seam_arrays_libero(d, st) for st in stems]
            per[k] = arr
            save[f"{k}_s"] = np.concatenate([a[0] for a in arr])
            save[f"{k}_r"] = np.concatenate([a[1] for a in arr])
            save[f"{k}_so"] = np.cumsum([0] + [len(a[0]) for a in arr])
            save[f"{k}_ro"] = np.cumsum([0] + [len(a[1]) for a in arr])
        np.savez_compressed(cp, **save)
    rfull = {k: pooled_ratio(per[k]) for k in names}
    pick_idx = [i for i, r in enumerate(rows) if r["pick"]]
    rfull38 = {k: pooled_ratio(per[k], pick_idx) for k in names}
    # 確かめ：既存の集計のフルロールアウトの境界の比（s12_analysis.json）と一致すること
    _, fr = M1.full_seam(model)
    for k, v in names.items():
        if fr.get(v) is None or abs(rfull[k] - fr[v]) > 1e-9 * max(1.0, fr[v]):
            raise SystemExit(f"STOP: {model} {v} の R_full {rfull[k]} が s12_analysis.json の {fr.get(v)} と違う")
    mc = json.loads((LIB / "m1_cost_reliability.json").read_text(encoding="utf-8"))["blocks"][model]["brute"]["delta_pt"]
    for k, v in names.items():
        if abs(delta[k] - mc[v]) > 1e-9:
            raise SystemExit(f"STOP: {model} {v} の Δ {delta[k]} が m1_cost_reliability.json の {mc[v]} と違う")
    tr = truth_from(delta, rfull, succ)
    tr.update({"pairs_pick": len(pick), "pairs_all": len(rows), "rfull_transport38": rfull38, "excluded": excl})
    return tr, per


def truth_t1():
    """T1 の正解（シードで対にした試行）と、試行ごとの境界の変化を返す。確かめ：Δ と境界の比が t1_analysis.json と一致しなければ止める。
    T1 の記録と t1_analysis.json はこのリポジトリに含めていない。"""
    a = json.loads((T1_DIR / "t1_analysis.json").read_text(encoding="utf-8"))
    names = NAMES["t1"]
    ev = T1_DIR / "eval"

    def load_succ(level):
        out = {}
        for js in (ev / level).glob("trial_*.json"):
            m = json.loads(js.read_text(encoding="utf-8"))
            out[int(m["seed"])] = bool(m["success"])
        return out
    base = load_succ("naive")
    seeds = sorted(base)
    succ, delta = {}, {}
    for k, v in names.items():
        lv = load_succ(v)
        common = [s for s in seeds if s in lv]
        if len(common) != len(seeds):
            raise SystemExit(f"STOP: T1 {v} の試行が naive とそろわない（{len(common)}/{len(seeds)}）")
        succ[k] = [lv[s] for s in seeds]
        delta[k] = 100.0 * (np.mean(succ[k]) - np.mean([base[s] for s in seeds]))
        if abs(delta[k] - (-a["paired"][v]["delta_pts"])) > 1e-9:
            raise SystemExit(f"STOP: T1 {v} の Δ {delta[k]} が t1_analysis.json の {-a['paired'][v]['delta_pts']} と違う")
    per = {}
    for k, v in names.items():
        per[k] = [seam_arrays_t1(p) for p in sorted((ev / v).glob("trial_*.npz"))]
    rfull = {k: pooled_ratio(per[k]) for k in names}
    for k, v in names.items():
        ref = a["full_seam"][v]["ratio"]
        if abs(rfull[k] - ref) > 1e-9 * max(1.0, ref):
            raise SystemExit(f"STOP: T1 {v} の R_full {rfull[k]} が t1_analysis.json の {ref} と違う")
    tr = truth_from(delta, rfull, succ)
    tr.update({"pairs": len(seeds)})
    return tr, per


# ------------------------------------------------------------------ 記録の表

def rec_table_libero(model: str):
    """LIBERO のガイダンスなしの記録の再生（m1_open_*、libero/adherence_sample.py の出力）から、試行ごとの推論の表
    （m1_cost_reliability.point_table）を作る。確かめ：全記録の κ と記録による境界の比が m1_analysis.json と一致しなければ止める。"""
    import m1_analysis as M1
    import m1_cost_reliability as MC
    hdr, items = M1.load_dir(LIB / M1.OPEN_DIRS[model])
    conds = hdr["conds"]
    tab = MC.point_table(items, conds)
    # 確かめ：全記録の値が m1_analysis.json と一致すること
    j = json.loads((LIB / "m1_analysis.json").read_text(encoding="utf-8"))["blocks"][model]
    med, ratio = MC.aggregate(tab, range(len(tab)), conds)
    for c in conds:
        for key in ("exec_arm", "exec_grip", "exec_max"):
            if abs(med[c]["all"][key] - j["open"][c]["all"][key]) > 1e-12:
                raise SystemExit(f"STOP: {model} {c} {key} が m1_analysis.json と違う")
    for c in list(conds) + ["none"]:
        if abs(ratio[c]["ratio"] - j["open_ratio"][c]["ratio"]) > 1e-12:
            raise SystemExit(f"STOP: {model} {c} の記録の比が m1_analysis.json と違う")
    return conds, tab


def rec_table_t1():
    """T1 の記録（outputs/thesis_rtc/eval/naive の推論ごとの標本 k_*）から、同じ形の表を作る（κ と境界の変化の定義は
    thesis_analysis の kappa・jumps。s = 10、d は推論ごと）。確かめ：t1_analysis.json と一致しなければ止める。"""
    import thesis_analysis as TA
    nd = T1_DIR / "eval" / "naive"
    conds = json.loads((nd / "header.json").read_text(encoding="utf-8"))["kappa_conds"]
    S = TA.S
    C = len(conds)
    tab = []
    for npz in sorted(nd.glob("trial_*.npz")):
        with np.load(npz) as z:
            if "k_points" not in z.files:
                continue
            A = {k: z[k] for k in z.files if k.startswith("k_")}
        P = len(A["k_points"])
        ka, kg = np.full((P, C), np.nan), np.full((P, C), np.nan)
        b, r = np.full((P, C + 1), np.nan), np.full((P, C + 1, S - 1), np.nan)
        for pi in range(P):
            d = int(A["k_delay"][pi])
            p, u = A["k_left_raw"][pi], A["k_u_raw"][pi]
            for ci in range(C):
                g = A["k_g_raw"][ci, pi]
                v = TA.kappa(g, u, p, d, d + S, TA.DIMG["arm"])
                if v is not None:
                    ka[pi, ci] = v
                v = TA.kappa(g, u, p, d, d + S, TA.DIMG["grip"])
                if v is not None:
                    kg[pi, ci] = v
                bb, rr = TA.jumps(A["k_g_post"][ci, pi], A["k_left_post"][pi], d)
                if np.isfinite(bb) and np.isfinite(rr).all():
                    b[pi, ci], r[pi, ci] = bb, rr
            bb, rr = TA.jumps(A["k_u_post"][pi], A["k_left_post"][pi], d)
            if np.isfinite(bb) and np.isfinite(rr).all():
                b[pi, C], r[pi, C] = bb, rr
        tab.append({"stem": npz.stem, "task": npz.stem, "ka": ka, "kg": kg, "b": b, "r": r})
    import m1_cost_reliability as MC
    a = json.loads((T1_DIR / "t1_analysis.json").read_text(encoding="utf-8"))["record"]
    med, ratio = MC.aggregate(tab, range(len(tab)), conds)
    for c in conds:
        for key in ("exec_arm", "exec_grip", "exec_max"):
            if abs(med[c]["all"][key] - a["kappa"][c][key]) > 1e-12:
                raise SystemExit(f"STOP: T1 {c} {key} が t1_analysis.json と違う")
    for c in list(conds) + ["none"]:
        if abs(ratio[c]["ratio"] - a["ratio"][c]["ratio"]) > 1e-12:
            raise SystemExit(f"STOP: T1 {c} の記録の比が t1_analysis.json と違う")
    return conds, tab


def summarize(med, ratio, names8: dict) -> tuple:
    """aggregate の出力（設定の記号がキー）から、共通名をキーにした κ と記録による境界の比を取り出す。"""
    kap = {k: med[v]["all"] for k, v in names8.items()}
    rr = {k: ratio[v]["ratio"] for k, v in names8.items()}
    return kap, rr


# ------------------------------------------------------------------ 評価のまとまり

def eval_block(case: str, tab, conds, truth: dict, rng) -> dict:
    """1 つの場合の評価：設定値から求めた強さ・最大ガイダンス範囲・κ・記録による境界の比、全記録での選定（point）と、
    記録の再抽出（N_DRAW 回）での選定の分布と物差し（bootstrap）。"""
    import m1_cost_reliability as MC
    names8 = NAMES[case]
    st = {k: strength(v, case) for k, v in names8.items()}
    hz = {k: max_horizon(v, case) for k, v in names8.items()}
    med, ratio = MC.aggregate(tab, range(len(tab)), conds)
    kap, rr = summarize(med, ratio, names8)
    point = select_all(names8, kap, rr, truth["rfull"], st, hz)
    rec_pass = [c for c in names8 if rr[c] <= CUT]
    out = {"strength": st, "max_horizon": hz, "kappa": kap, "rec_ratio": rr, "rec_ratio_none": ratio["none"]["ratio"],
           "rec_pass": rec_pass, "false_exclusion": [c for c in truth["F"] if c not in rec_pass],
           "false_inclusion": [c for c in rec_pass if c not in truth["F"]],
           "point": {m: {"selection": sel, **metrics(sel, truth)} for m, sel in point.items()}}
    # 記録の再抽出（LIBERO は課題を単位、それ以外〔T1・立方体の課題〕は試行を単位）
    if case == "libero":
        by_task = {}
        for i, t in enumerate(tab):
            by_task.setdefault(t["task"], []).append(i)
        tasks = sorted(by_task)
        draws = [[i for t in rng.choice(tasks, size=len(tasks), replace=True) for i in by_task[t]] for _ in range(N_DRAW)]
    else:
        draws = [list(rng.choice(len(tab), size=len(tab), replace=True)) for _ in range(N_DRAW)]
    acc = {m: {} for m in point}
    for idx in draws:
        m_, r_ = MC.aggregate(tab, idx, conds)
        k_, rr_ = summarize(m_, r_, names8)
        sel = select_all(names8, k_, rr_, truth["rfull"], st, hz)
        for m, s in sel.items():
            for c, p in s.items():
                acc[m][c] = acc[m].get(c, 0.0) + p / len(draws)
    out["bootstrap"] = {m: {"dist": dict(sorted(d.items(), key=lambda kv: -kv[1])), **metrics(d, truth)} for m, d in acc.items()}
    out["bootstrap_unit"] = "task" if case == "libero" else "trial"
    out["n_record_trials"] = len(tab)
    return out


def rank_block(case: str, truth: dict, ev: dict) -> dict:
    """成功率の低下（−Δ）と、κmax・κarm・設定値から求めた強さ・最大ガイダンス範囲との Spearman の順位相関（記述）。
    8 設定すべて（all8）、基準を満たす設定（F）、記録による判定を通った設定（rec_pass）のそれぞれで求める。"""
    names = list(NAMES[case])
    loss = {c: -truth["delta"][c] for c in names}
    scores = {"kappa_max": {c: ev["kappa"][c]["exec_max"] for c in names}, "kappa_arm": {c: ev["kappa"][c]["exec_arm"] for c in names},
              "strength": ev["strength"], "max_horizon": ev["max_horizon"]}
    subsets = {"all8": names, "F": list(truth["F"]), "rec_pass": list(ev["rec_pass"])}
    out = {}
    for sn, sub in subsets.items():
        out[sn] = {"n": len(sub), **{k: spearman([v[c] for c in sub], [loss[c] for c in sub]) for k, v in scores.items()}}
    return out


def closed_loop_block(case: str, per: dict, ev: dict, truth: dict, rng) -> dict:
    """閉ループで境界を確かめる場合の試算（事後）：記録の κmax の小さい順に、設定ごとにフルロールアウトから n 試行を重複なしで
    抜き出して境界の比を求め、1.10 以下になった最初の設定を選ぶ。n ごとに N_DRAW 回くり返し、選定の分布・物差し・確かめた試行の数の平均を返す。"""
    order = sorted(NAMES[case], key=lambda c: ev["kappa"][c]["exec_max"])
    out = {"order": order, "by_n": {}}
    for n in N_CLOSED:
        ratios = {}
        for c in order:
            N = len(per[c])
            if n > N:
                ratios = None
                break
            ratios[c] = np.array([pooled_ratio(per[c], rng.choice(N, size=n, replace=False)) for _ in range(N_DRAW)])
        if ratios is None:
            continue
        dist, checked = {}, []
        for j in range(N_DRAW):
            chosen, k = None, 0
            for c in order:
                k += 1
                if ratios[c][j] <= CUT:
                    chosen = c
                    break
            checked.append(k)
            if chosen is not None:
                dist[chosen] = dist.get(chosen, 0.0) + 1.0 / N_DRAW
        out["by_n"][str(n)] = {"p_pass": {c: float(np.mean(ratios[c] <= CUT)) for c in order},
                               "ratio_q": {c: [float(np.percentile(ratios[c], q)) for q in (2.5, 50, 97.5)] for c in order},
                               "dist": dict(sorted(dist.items(), key=lambda kv: -kv[1])), **metrics(dist, truth),
                               "mean_candidates_checked": float(np.mean(checked)), "mean_closed_trials": float(np.mean(checked)) * n}
    return out


def threshold_block(case: str, tab, conds, truth: dict) -> dict:
    """境目の感度：上限を 1.05〜1.20 で動かしたとき、M1・M3・O1 が全記録で選ぶ設定。"""
    import m1_cost_reliability as MC
    names8 = NAMES[case]
    st = {k: strength(v, case) for k, v in names8.items()}
    hz = {k: max_horizon(v, case) for k, v in names8.items()}
    med, ratio = MC.aggregate(tab, range(len(tab)), conds)
    kap, rr = summarize(med, ratio, names8)
    out = {}
    for cut in CUTS:
        sel = select_all(names8, kap, rr, truth["rfull"], st, hz, cut=cut)
        out[f"{cut:.2f}"] = {m: sorted(sel[m]) for m in ("M1", "M3", "O1")}
    return out


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(check_only: bool) -> int:
    """3 つの場合（LIBERO の π0.5・SmolVLA、T1）を順に評価して OUT に書く。check_only なら既存の集計との一致を確かめるだけ。"""
    res = {"script": "rtc_exp/scripts/conf/sel_eval.py", "plan": "docs/計画_選定の評価_20261214.md", "seed": SEED, "n_draw": N_DRAW,
           "cut": CUT, "deltas": list(DELTAS), "sha256": {f: sha(HERE / f) for f in ("sel_eval.py", "m1_analysis.py", "m1_cost_reliability.py",
                                                                                     "s12_analysis.py")},
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "cases": {}}
    cases = [("libero_pi05", "libero", "pi05"), ("libero_sv", "libero", "sv"), ("t1", "t1", None)]
    for ci, (label, case, model) in enumerate(cases):
        t0 = time.time()
        if case == "libero":
            truth, per = truth_libero(model)
            conds, tab = rec_table_libero(model)
        else:
            truth, per = truth_t1()
            conds, tab = rec_table_t1()
        print(f"{label}: checks ok ({time.time() - t0:.0f} s)  F {truth['F']}  best {truth['best']}", flush=True)
        if check_only:
            continue
        ev = eval_block(case, tab, conds, truth, np.random.default_rng([SEED, ci, 0]))
        blk = {"truth": truth, "eval": ev, "rank": rank_block(case, truth, ev),
               "closed_loop": closed_loop_block(case, per, ev, truth, np.random.default_rng([SEED, ci, 1])),
               "threshold": threshold_block(case, tab, conds, truth)}
        res["cases"][label] = blk
        print(f"{label}: done ({time.time() - t0:.0f} s)", flush=True)
    if check_only:
        return 0
    if OUT.exists():
        raise SystemExit(f"STOP: {OUT} が既にある（上書きしない）")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    report(res)
    print(f"wrote {OUT}")
    return 0


def report(res: dict) -> None:
    """結果の要約を画面に出す。"""
    for label, b in res["cases"].items():
        t, e = b["truth"], b["eval"]
        print(f"== {label}  F {t['F']}  best {t['best']}  runner-up {t['runner_up']}  gap {t.get('best_vs_runner_up')}")
        print("  delta: " + "  ".join(f"{c} {t['delta'][c]:+.1f}" for c in t["delta"]) + "   rfull: " + "  ".join(f"{c} {t['rfull'][c]:.2f}" for c in t["rfull"]))
        print(f"  record pass {e['rec_pass']}  false exclusion {e['false_exclusion']}  false inclusion {e['false_inclusion']}")
        for m in e["point"]:
            p, bs = e["point"][m], e["bootstrap"][m]
            print(f"  {m}: all-record {p['selection']}  | boot none {bs['p_none']:.2f} infeas {bs['p_infeasible']:.2f} best {bs['p_best']:.2f} "
                  f"correct(1pt) {bs['p_correct_d1']:.2f} loss {bs['mean_loss_if_feasible_pt'] if bs['mean_loss_if_feasible_pt'] is None else round(bs['mean_loss_if_feasible_pt'], 2)}")
        print("  rank: " + "  ".join(f"{k}: " + ", ".join(f"{s}={v if v is None or isinstance(v, int) else round(v, 2)}" for s, v in r.items()) for k, r in b["rank"].items()))
        for n, v in b["closed_loop"]["by_n"].items():
            print(f"  closed n={n}: best {v['p_best']:.2f} infeas {v['p_infeasible']:.2f} correct(1pt) {v['p_correct_d1']:.2f} trials {v['mean_closed_trials']:.0f}  "
                  + "  ".join(f"{c} {p:.2f}" for c, p in v["p_pass"].items()))


def selftest() -> int:
    # 設定値から求めた強さが、確かめ用の値と一致する（LIBERO、d = 4・s = 6）
    for k, v in NAMES["libero"].items():
        assert abs(strength(v, "libero") - STRENGTH_LIBERO_DRAFT[v]) < 5e-6, (v, strength(v, "libero"))
    assert max_horizon("ZEROSb5", "libero") == 4 and max_horizon("H44b5", "libero") == 44 and max_horizon("E20b5", "libero") == 20
    assert abs(max_horizon("ZEROSb5", "t1") - (2 * 0.047 + 3 * 0.953)) < 1e-12
    # 選び方：同点は等分、候補がなければ選ばない
    assert pick_min(["a", "b"], {"a": 1.0, "b": 1.0}) == {"a": 0.5, "b": 0.5} and pick_min([], {}) == {}
    # 物差し：F = {E10, E20}、最良は E10（Δ −1）、E20 は Δ −2.5
    truth = {"F": ["E10", "E20"], "best": ["E10"], "delta": {"E10": -1.0, "E20": -2.5, "delay": 0.8}}
    m = metrics({"E10": 0.5, "E20": 0.25, "delay": 0.15}, truth)
    assert abs(m["p_none"] - 0.1) < 1e-12 and abs(m["p_infeasible"] - 0.15) < 1e-12 and abs(m["p_best"] - 0.5) < 1e-12
    assert abs(m["p_correct_d1"] - 0.5) < 1e-12 and abs(m["p_correct_d2"] - 0.75) < 1e-12
    assert abs(m["mean_loss_if_feasible_pt"] - (0.25 * 1.5) / 0.75) < 1e-12
    # select_all：記録による判定で E10 が外れると M1 は E20、フルロールアウトの判定では E10
    names8 = {k: k for k in COMMON}
    kap = {c: {"exec_max": v, "exec_arm": v} for c, v in zip(COMMON, (0.06, 0.30, 0.59, 0.66, 0.26, 0.75, 0.61, 0.74))}
    rr = dict(zip(COMMON, (1.6, 1.13, 1.07, 1.02, 1.57, 1.05, 1.53, 1.07)))
    fr = dict(zip(COMMON, (1.37, 1.03, 1.01, 1.02, 1.37, 1.01, 1.38, 1.02)))
    st = dict(zip(COMMON, (0.0, 0.92, 2.05, 2.43, 0.80, 2.83, 0.40, 2.42)))
    hz = dict(zip(COMMON, (4, 10, 20, 10, 44, 44, 44, 44)))
    sel = select_all(names8, kap, rr, fr, st, hz)
    assert sel["M1"] == {"E20": 1.0} and sel["O1"] == {"E10": 1.0} and sel["O3"] == {"E10": 1.0} and sel["M4"] == {"default": 1.0}
    assert sel["O4"] == {"E10": 0.5, "default": 0.5}
    # 順位相関（同順位は平均の順位）
    assert abs(spearman([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-12 and spearman([1, 1, 1], [1, 2, 3]) is None
    # 境界の比：分子 [1,2,3,4]、分母 [1,1,1,1] → 90 パーセンタイル 3.7 ÷ 1
    per = [(np.array([1.0, 2.0]), np.array([1.0, 1.0])), (np.array([3.0, 4.0]), np.array([1.0, 1.0]))]
    assert abs(pooled_ratio(per) - 3.7) < 1e-12
    print("selftest ok")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check", action="store_true", help="既存の集計との一致を確かめるだけ（物差しは計算しない）")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    return run(check_only=a.check)


if __name__ == "__main__":
    sys.exit(main())
