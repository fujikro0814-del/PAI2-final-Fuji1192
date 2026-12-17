"""再計算 R1：立方体の課題の記録の再生で、値を測る「起点 d」の決め方を変えたときの感度（2026-12-15）。

目的
  記録の再生で測る指標（κ の窓、κfirst〔実行区間の最初のステップの追従度〕、κlater〔それ以降〕、r_rec〔記録による境界の比〕）は、
  新しいチャンクの「どの行から実行されるか」＝起点 d に依る。原稿（計画の定義）は、ガイダンスに渡した遅れ d ＝ min(d_est, s − 1)
  （直前の推論の遅れ）を起点にした。これを 3 通りに変えて、指標・選定法・原稿の 2 つの主張がどう変わるかを出す。
    (a) 計画の定義（今の原稿）：ガイダンスに渡した d（own_sample.py が npz の "d" に控えた値）
    (b) その記録で実際に引き継いだ行：k_act − k_obs（実行系の記録 _rt.json の推論の欄。offset と同じ）
    (c) ガイダンス付きの推論の遅れの分布（configs/latency_conf_v2.json の rtc_I）から引いた遅れ：
        d = min(ceil(遅れ ÷ 0.1 s), s − 1)、s = 8。点ごとに一様乱数を 1 つ引き、分位点の線形補間で遅れにする
        （robot_io.SimRobotIO.draw_latency と同じ引き方）。乱数は種 [20261215, 3] の 1 本の列を、点の並び順
        （方策 → 試行のファイル名の順 → 点の順）に使う。同じ点では 15 候補とガイダンスなしに同じ d を使う（共通の乱数）。
        引き方による揺れは、種を変えた 200 回の繰り返し（点ごとの指標と全記録での選択だけ）で示す。
    (c1) (c) と同じ引き方・同じ一様乱数で、分布だけ configs/latency_conf_v1.json の rtc_I にしたもの（追加）。
        立方体のフルロールアウトを回した実行系（branch_check.set_latency の CONF_LATENCY）が実際に使ったのは v1 であり、
        ガイダンス付きのフルロールアウトの実際の遅れ（3 ステップ 29%・4 ステップ 51%・5 ステップ 20%）に合うのも v1 の方なので、並べて示す。
  結果が届く前に試行が終わった点（k_act がない点）は、含める版（incl）と除く版（excl）の 2 通り。
    (b) の incl では、その点は (a) の d で代える（実際の行が無いため）。
  注意：ガイダンス付きのチャンク g は、記録を作ったときに (a) の d をガイダンスに渡して作ってある。(b)・(c) は同じ g を別の起点の窓で
  測り直すだけで、g を作り直してはいない（GPU を使わない）。

入力（読むだけ）
  outputs/conf/eval/SEL/<方策>/sample/*.json・*.npz               記録の再生（own_sample.py の出力）
  outputs/conf/eval/MAIN/<方策>/naive_measured/*_rt.json           記録の元の試行の実行系の記録（k_obs・k_act・実行した行動）
  outputs/conf/eval/{MAIN,S7,SEL}/<方策>/<設定>_measured/*_rt.json   ガイダンス付きのフルロールアウトの実際の遅れ（確かめ用）
  outputs/libero/sel_eval_own.json                                  正解（truth）と、(a) の再現の照合先
  configs/latency_conf_v2.json・latency_conf_v1.json                 rtc_I の推論の時間の分位点（(c) と (c1)）
出力
  outputs/libero/revise_20261215/rv1_start_sens.json

動かし方（リポジトリの根で、解析の環境の python を使う）
  python scripts\\conf\\revise\\rv1_start_sens.py

読む順（依存の順）
  1. load_points()     記録の点を読み、点ごとに (a)(b)(c) の起点と、起点の候補 1〜7 ごとの指標を先に計算しておく
  2. build_tab()       起点の決め方を 1 つ選び、sel_eval_own.rec_table と同じ形の試行ごとの表にする
  3. run_variant()     その表で sel_eval・sel_eval_own の関数（eval_block・prospective など）をそのまま呼ぶ
  4. claims()          原稿の 2 つの主張が成り立つかを判定する
  5. checks            (a) の再現、起点と実行した行動の一致、ガイダンス付きの実際の遅れと (c) の分布の比べ
既存のファイルは何も変えない。既存の台本の関数は import して使うだけ（既存の台本は実行しない）。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONF = HERE.parent                                        # scripts/conf
ROOT = CONF.parents[1]                                    # リポジトリの根
sys.path.insert(0, str(CONF))
import sel_eval as SE            # noqa: E402  選び方（select_all）・物差し（metrics）・再抽出（eval_block）
import sel_eval_own as SO        # noqa: E402  κ と境界の跳びの式、前向きの確かめ（prospective）、窓の中央値
import m1_cost_reliability as MC  # noqa: E402  設定ごとの中央値と比（aggregate）

EVAL = ROOT / "outputs" / "conf" / "eval"
OWN_JSON = ROOT / "outputs" / "libero" / "sel_eval_own.json"
LAT_JSON = ROOT / "configs" / "latency_conf_v2.json"     # ガイダンス付きの推論の遅れの分布 v2（(c)）
LAT_V1 = ROOT / "configs" / "latency_conf_v1.json"       # 実行系が実際に使った分布（(c1)）
OUT = ROOT / "outputs" / "libero" / "revise_20261215" / "rv1_start_sens.json"
S = SO.S                                                  # 実行の区切り s = 8
DT = 0.1                                                  # 制御の 1 ステップ（10 Hz）
STARTS = range(1, S)                                      # 起点の候補 1〜7（s − 1 で頭打ち）
SEED_C = [20261215, 3]                                    # (c) の遅れを引く乱数の種
N_REP_C = 200                                             # (c) の引き直しの回数（揺れを見る）
GUIDED_DIRS = {"ZEROSb5": ("MAIN", "ZEROSb5_measured"), "E10b5": ("MAIN", "E10b5_measured"), "E20b5": ("MAIN", "E20b5_measured"),
               "E44b5": ("MAIN", "E44b5_measured"), "E10Lb10": ("S7", "E10Lb10_measured"), "H44b5": ("S7", "H44b5_measured"),
               "R44b5": ("S7", "R44b5_measured"), "E44b1": ("SEL", "E44b1_measured"), "E06b5": ("SEL", "E06b5_measured"),
               "naive": ("MAIN", "naive_measured")}


# ------------------------------------------------------------------ 1. 記録の点

def draw_delay_steps(u: np.ndarray, q: list) -> np.ndarray:
    """一様乱数 u → 推論の時間（分位点の線形補間。draw_latency と同じ）→ ステップ数 min(ceil(時間 ÷ 0.1), s − 1)。"""
    lat = np.interp(u, np.linspace(0, 1, len(q)), q)
    steps = np.ceil(lat / DT - 1e-9).astype(int)          # 実行系は「時刻 ≥ 結果が届く時刻」の最初のステップで引き継ぐ
    return np.minimum(steps, S - 1)


def point_quantities(A, pi, conds, d):
    """1 つの点・1 つの起点 d での指標の値（sel_eval_own.rec_table と同じ式）。
    返り値：ka・kg・kf・kr（候補ごと、数えない点は nan）、b（候補＋ガイダンスなし）、r（同、7 つの差）。"""
    C = len(conds)
    ka, kg, kf, kr = (np.full(C, np.nan) for _ in range(4))
    b, r = np.full(C + 1, np.nan), np.full((C + 1, S - 1), np.nan)
    p, u = A["left_raw"][pi].astype(float), A["u_raw"][pi].astype(float)
    lp = A["left_post"][pi].astype(float)
    for ci in range(C):
        g = A["g_raw"][ci, pi].astype(float)
        # 窓：実行区間（行 d〜d+7、腕とグリッパ）、最初のステップ（行 d）、それ以降（行 d+1〜d+7）
        for arr, (lo, hi), dims in ((ka, (d, d + S), SO.ARM), (kg, (d, d + S), SO.GRIP), (kf, (d, d + 1), SO.ARM), (kr, (d + 1, d + S), SO.ARM)):
            v = SO.kappa(g, u, p, lo, hi, dims)
            if v is not None:
                arr[ci] = v
        # 記録による境界の跳び：前のチャンクの行 d−1 → 新しいチャンクの行 d、と実行区間の中の 7 つの差
        bb, rr = SO.jumps(A["g_post"][ci, pi].astype(float), lp, d)
        if np.isfinite(bb) and np.isfinite(rr).all():
            b[ci], r[ci] = bb, rr
    bb, rr = SO.jumps(A["u_post"][pi].astype(float), lp, d)  # ガイダンスなし（u）
    if np.isfinite(bb) and np.isfinite(rr).all():
        b[C], r[C] = bb, rr
    return ka, kg, kf, kr, b, r


def load_points(qs: dict):
    """全試行の点を読む。点ごとに (a)(b)(c)(c1) の起点と、起点 1〜7 の指標の値を持つ。あわせて起点と実行した行動の一致を数える。
    qs ＝ {"c": v2 の rtc_I の分位点, "c1": v1 の rtc_I の分位点}。(c) と (c1) は同じ一様乱数を使う。"""
    conds, trials = None, []
    align = {"n": 0, "prev_eq_left_at_actual": 0, "new_eq_u_at_actual": 0, "prev_eq_left_at_d": 0, "new_eq_u_at_d": 0, "held_or_nochunk": 0}
    for m in SO.MODELS:
        for js in sorted((EVAL / "SEL" / m / "sample").glob("3020*_*.json")):
            meta = json.loads(js.read_text(encoding="utf-8"))
            conds = conds or list(meta["cands"])
            if list(meta["cands"]) != conds:
                raise SystemExit(f"STOP: {js} の候補の並びが違う")
            if not (meta["rerun_same"] and meta["u_same_all"] and meta["u_vs_record_all"]):
                raise SystemExit(f"STOP: {js} は回し直しが元の記録と一致しない（原稿の集計でも外す試行。今回は無いはず）")
            if not meta["n_points"]:
                continue                                      # 点のない試行は数えない（rec_table と同じ）
            rt = json.loads((EVAL / "MAIN" / m / "naive_measured" / f"{js.stem}_rt.json").read_text(encoding="utf-8"))
            inf = {int(e["i"]): e for e in rt["runtime"]["inference"]}
            acts = rt["runtime"]["actions"]
            with np.load(js.with_suffix(".npz")) as z:
                A = {k: z[k] for k in z.files}
            pts = []
            for pi, i in enumerate(A["points"]):
                e = inf[int(i)]
                if int(e["k_obs"]) != int(A["k_obs"][pi]):
                    raise SystemExit(f"STOP: k_obs が違う {m} {js.stem} {i}")
                d_a = int(A["d"][pi])
                lag = None
                if e.get("k_act") is not None:
                    lag = int(e["k_act"]) - int(e["k_obs"])
                    if int(e["offset"]) != lag:
                        raise SystemExit(f"STOP: offset と k_act − k_obs が違う {m} {js.stem} {i}")
                    # 確かめ：実際に実行した行動（_rt.json の actions）が、どの行と一致するか
                    ka_ = int(e["k_act"])
                    a0, a1 = acts[ka_ - 1], acts[ka_]
                    if a0["chunk"] is None or a1["chunk"] is None or a0["held"] or a1["held"]:
                        align["held_or_nochunk"] += 1
                    else:
                        align["n"] += 1
                        lp, up = A["left_post"][pi], A["u_post"][pi]
                        align["prev_eq_left_at_actual"] += int(np.abs(np.asarray(a0["a"]) - lp[lag - 1]).max() < 1e-6)
                        align["new_eq_u_at_actual"] += int(np.abs(np.asarray(a1["a"]) - up[lag]).max() < 1e-6)
                        align["prev_eq_left_at_d"] += int(np.abs(np.asarray(a0["a"]) - lp[d_a - 1]).max() < 1e-6)
                        align["new_eq_u_at_d"] += int(np.abs(np.asarray(a1["a"]) - up[d_a]).max() < 1e-6)
                q_by_d = {d: point_quantities(A, pi, conds, d) for d in STARTS}
                pts.append({"i": int(i), "d_a": d_a, "lag": lag, "q": q_by_d})
            trials.append({"stem": f"{m}/{js.stem}", "points": pts})
    # (c)：全点に、決めた順で一様乱数を 1 つずつ
    u = np.random.default_rng(SEED_C).random(sum(len(t["points"]) for t in trials))
    for how, q in qs.items():
        dc = draw_delay_steps(u, q)
        k = 0
        for t in trials:
            for p in t["points"]:
                p[f"d_{how}"] = int(dc[k])
                k += 1
    return conds, trials, align


# ------------------------------------------------------------------ 2. 表

def start_of(p, how: str):
    """点 p の起点。how ＝ a / b / c / c1。(b) で実際の行が無い点は None。"""
    return {"a": p["d_a"], "b": p["lag"], "c": p.get("d_c"), "c1": p.get("d_c1")}[how]


def build_tab(trials, how: str, incl: bool, dc_override=None):
    """sel_eval_own.rec_table と同じ形の表（試行ごと：ka・kg・kf・kr [P, C]、b [P, C+1]、r [P, C+1, 7]、d [P]）。
    incl ＝ False なら、結果が届く前に試行が終わった点（lag なし）を除く。(b) の incl では、その点の起点を (a) の d で代える。"""
    tab, k = [], 0
    for t in trials:
        rows = []
        for p in t["points"]:
            dc = None if dc_override is None else int(dc_override[k])
            k += 1
            if not incl and p["lag"] is None:
                continue
            if how in ("c", "c1") and dc is not None:
                d = dc
            else:
                d = start_of(p, how)
                if d is None:                               # (b) の incl：実際の行が無い点
                    d = p["d_a"]
            rows.append((d, p["q"][d]))
        if not rows:
            continue
        ka, kg, kf, kr, b, r = (np.stack([q[j] for _, q in rows]) for j in range(6))
        tab.append({"stem": t["stem"], "task": t["stem"], "n_points": len(rows), "ka": ka, "kg": kg, "kf": kf, "kr": kr, "b": b, "r": r,
                    "d": np.array([d for d, _ in rows], int)})
    return tab


def d_dist(tab):
    d = np.concatenate([t["d"] for t in tab])
    v, c = np.unique(d, return_counts=True)
    return {int(a): float(b) / d.size for a, b in zip(v, c)}


# ------------------------------------------------------------------ 3. 1 つの版の計算

def per_candidate(tab, conds, truth):
    """15 候補すべての中央値と記録による比（全記録）。8 設定には正解（r_full・Δ）を並べる。"""
    med, ratio = MC.aggregate(tab, range(len(tab)), conds)
    win = SO.window_medians(tab, range(len(tab)), conds)
    inv = {v: k for k, v in SO.NAMES8.items()}
    out = {}
    for c in conds:
        row = {"arm": med[c]["all"]["exec_arm"], "grip": med[c]["all"]["exec_grip"], "max": med[c]["all"]["exec_max"],
               "first": win[c]["first"], "later": win[c]["rest"], "rec_ratio": ratio[c]["ratio"],
               "p90_boundary": ratio[c]["p90_boundary"], "p90_rest": ratio[c]["p90_rest"]}
        if c in inv:
            row.update(common=inv[c], rfull=truth["rfull"][inv[c]], delta=truth["delta"][inv[c]])
        out[c] = row
    out["none"] = {"rec_ratio": ratio["none"]["ratio"], "p90_boundary": ratio["none"]["p90_boundary"], "p90_rest": ratio["none"]["p90_rest"],
                   "rfull": truth["rfull_naive"]}
    return out


def select_15(cand, conds):
    """15 候補での 2 つの記録だけの選定法（付録の表）：記録による比 ≤ 1.10 で κmax 最小、最初のステップ ≥ 0.50 で κmax 最小。"""
    kmax = {c: cand[c]["max"] for c in conds}
    rec_pass = [c for c in conds if cand[c]["rec_ratio"] is not None and cand[c]["rec_ratio"] <= SE.CUT]
    return {"rec_pass_15": rec_pass, "replay_rule_15": SE.pick_min(rec_pass, kmax),
            "first_rule_15": SO.h2_select({c: cand[c]["first"] for c in conds}, kmax, conds)}


def claims(ev, pro, truth):
    """原稿の 2 つの主張の判定。
    主張 1（立方体の分）：記録による判定（r_rec ≤ 1.10）が、フルロールアウトの判定（r_full ≤ 1.10）を誤る（8 設定とガイダンスなしの 9 つのうち 1 つ以上）。
      原稿の具体の形：基準を満たす 5 設定をすべて外し、記録による選定法（M1）は全記録で何も選ばない。
    主張 2：最初のステップの追従度 ≥ 0.50 の判定。8 設定の当たりの数、外れた設定、二つの群が分かれるか、
      それを使った選定法（F1）が全記録と再抽出で正しく選ぶか。"""
    names = list(SO.NAMES8)
    rec = {c: ev["rec_ratio"][c] <= SE.CUT for c in names}
    full = {c: truth["rfull"][c] <= SE.CUT for c in names}
    wrong = [c for c in names if rec[c] != full[c]]
    none_wrong = (ev["rec_ratio_none"] <= SE.CUT) != (truth["rfull_naive"] <= SE.CUT)
    h1 = pro["H1"]
    f1p, f1b = pro["H2"]["point_8"], pro["H2"]["boot_8"]
    m1p, m1b = ev["point"]["M1"], ev["bootstrap"]["M1"]
    return {
        "claim1_replay_misjudges": {
            "holds": bool(wrong or none_wrong), "n_agree_of_9": 9 - len(wrong) - int(none_wrong), "misjudged": wrong + (["none"] if none_wrong else []),
            "false_exclusion": ev["false_exclusion"], "false_inclusion": ev["false_inclusion"],
            "specific_all5_excluded_and_M1_none": bool(len(ev["false_exclusion"]) == len(truth["F"]) and not m1p["selection"]),
            "M1_point": m1p["selection"], "M1_point_correct_d1": m1p["p_correct_d1"],
            "M1_boot_corr_inel_none": [m1b["p_correct_d1"], m1b["p_infeasible"], m1b["p_none"]]},
        "claim2_first_step": {
            "n_hit_of_8": h1["n_hit"], "missed": [c for c, v in h1["by_setting"].items() if not v["hit"]],
            "all8_correct": h1["n_hit"] == h1["n"], "separation": h1["separation"], "boot_p_all_hit": h1["boot_p_all_hit"],
            "F1_point": f1p["selection"], "F1_point_correct_d1": f1p["p_correct_d1"],
            "F1_boot_corr_inel_none": [f1b["p_correct_d1"], f1b["p_infeasible"], f1b["p_none"]], "F1_boot_dist": f1b["dist"]},
    }


def run_variant(trials, conds, truth, how, incl):
    tab = build_tab(trials, how, incl)
    dist = d_dist(tab)
    SE.COND[SO.CASE] = {"s": S, "d": dist}                # 設定値の強さ・最大範囲は、この版の d の分布で（sel_eval_own と同じ扱い）
    SE.NAMES[SO.CASE] = SO.NAMES8
    ev = SE.eval_block(SO.CASE, tab, conds, truth, np.random.default_rng([SE.SEED, 10, 0]))   # sel_eval_own と同じ種
    pro = SO.prospective(tab, conds, truth, np.random.default_rng([SE.SEED, 10, 2]))
    cand = per_candidate(tab, conds, truth)
    return {"how": how, "incl_unadopted": incl, "n_points": int(sum(t["n_points"] for t in tab)), "n_trials": len(tab),
            "d_distribution": dist, "candidates": cand, "eval": ev, "rank": SE.rank_block(SO.CASE, truth, ev),
            "threshold": SE.threshold_block(SO.CASE, tab, conds, truth), "prospective": pro,
            "windows": SO.windows_block(tab, conds, truth), "sel15": select_15(cand, conds),
            "closed_loop_order": sorted(SO.NAMES8, key=lambda c: ev["kappa"][c]["exec_max"]),
            "claims": claims(ev, pro, truth)}


# ------------------------------------------------------------------ 4. (c) の引き直し

def c_replicates(trials, conds, truth, q_rtc, incl, how="c"):
    """(c)・(c1) の遅れを種を変えて N_REP_C 回引き直し、全記録での指標の値と選択だけを数える（再抽出はしない）。
    (c) と (c1) は、同じ繰り返しの番号では同じ一様乱数を使う。"""
    n_pts = sum(len(t["points"]) for t in trials)
    names = list(SO.NAMES8)
    out = {"ratio": {c: [] for c in names + ["none"]}, "first": {c: [] for c in names}, "claim1_holds": 0, "specific": 0,
           "M1": {}, "rec_pass": {}, "H1_hits": {}, "F1": {}, "replay_rule_15": {}, "first_rule_15": {}}
    for rep in range(N_REP_C):
        u = np.random.default_rng([SEED_C[0], SEED_C[1], 1000 + rep]).random(n_pts)
        tab = build_tab(trials, how, incl, dc_override=draw_delay_steps(u, q_rtc))
        med, ratio = MC.aggregate(tab, range(len(tab)), conds)
        win = SO.window_medians(tab, range(len(tab)), conds)
        rr = {c: ratio[v]["ratio"] for c, v in SO.NAMES8.items()}
        kmax = {c: med[v]["all"]["exec_max"] for c, v in SO.NAMES8.items()}
        first = {c: win[v]["first"] for c, v in SO.NAMES8.items()}
        for c in names:
            out["ratio"][c].append(rr[c])
            out["first"][c].append(first[c])
        out["ratio"]["none"].append(ratio["none"]["ratio"])
        rp = [c for c in names if rr[c] <= SE.CUT]
        wrong = [c for c in names if (rr[c] <= SE.CUT) != (truth["rfull"][c] <= SE.CUT)]
        wrong_none = (ratio["none"]["ratio"] <= SE.CUT) != (truth["rfull_naive"] <= SE.CUT)
        m1 = SE.pick_min(rp, kmax)
        out["claim1_holds"] += int(bool(wrong or wrong_none))
        out["specific"] += int(len([c for c in truth["F"] if c not in rp]) == len(truth["F"]) and not m1)
        key = ",".join(m1) or "(none)"
        out["M1"][key] = out["M1"].get(key, 0) + 1
        key = ",".join(rp) or "(none)"
        out["rec_pass"][key] = out["rec_pass"].get(key, 0) + 1
        hits = sum((first[c] >= SO.FIRST_CUT) == (truth["rfull"][c] <= SE.CUT) for c in names)
        out["H1_hits"][str(hits)] = out["H1_hits"].get(str(hits), 0) + 1
        f1 = SO.h2_select(first, kmax, names)
        key = ",".join(f1) or "(none)"
        out["F1"][key] = out["F1"].get(key, 0) + 1
        k15 = {c: med[c]["all"]["exec_max"] for c in conds}
        rp15 = [c for c in conds if ratio[c]["ratio"] <= SE.CUT]
        key = ",".join(SE.pick_min(rp15, k15)) or "(none)"
        out["replay_rule_15"][key] = out["replay_rule_15"].get(key, 0) + 1
        key = ",".join(SO.h2_select({c: win[c]["first"] for c in conds}, k15, conds)) or "(none)"
        out["first_rule_15"][key] = out["first_rule_15"].get(key, 0) + 1
    summ = {"how": how, "n_rep": N_REP_C, "seed": f"[{SEED_C[0]}, {SEED_C[1]}, 1000 + 繰り返しの番号]", "incl_unadopted": incl,
            "p_claim1_holds": out["claim1_holds"] / N_REP_C, "p_specific_all5_excluded_and_M1_none": out["specific"] / N_REP_C,
            "M1_counts": out["M1"], "rec_pass_counts": out["rec_pass"], "H1_hits_counts": out["H1_hits"], "F1_counts": out["F1"],
            "replay_rule_15_counts": out["replay_rule_15"], "first_rule_15_counts": out["first_rule_15"],
            "ratio_q": {c: [float(np.percentile(v, q)) for q in (2.5, 50, 97.5)] for c, v in out["ratio"].items()},
            "first_q": {c: [float(np.percentile(v, q)) for q in (2.5, 50, 97.5)] for c, v in out["first"].items()}}
    return summ


# ------------------------------------------------------------------ 5. 確かめ

def cmp_tree(x, y, path="", tol=1e-12, out=None):
    """2 つの json の木を比べ、違う場所の一覧を返す（数は相対 tol）。"""
    out = [] if out is None else out
    if isinstance(x, dict) and isinstance(y, dict):
        for k in set(x) | set(y):
            if k not in x or k not in y:
                out.append(f"{path}/{k} 片方だけ")
            else:
                cmp_tree(x[k], y[k], f"{path}/{k}", tol, out)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            out.append(f"{path} 長さ {len(x)} vs {len(y)}")
        else:
            for i, (a, b) in enumerate(zip(x, y)):
                cmp_tree(a, b, f"{path}[{i}]", tol, out)
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        if not (abs(x - y) <= tol * max(1.0, abs(x), abs(y)) or (math.isnan(x) and math.isnan(y))):
            out.append(f"{path} {x} vs {y}")
    elif x != y:
        out.append(f"{path} {x!r} vs {y!r}")
    return out


def guided_lags():
    """ガイダンス付きのフルロールアウトで、実際に引き継いだ行（k_act − k_obs）の分布と、ガイダンスに渡した d との一致（最初の推論を除く）。"""
    out = {}
    for nm, (exp, cond) in GUIDED_DIRS.items():
        lag, same = [], []
        for m in SO.MODELS:
            for p in sorted((EVAL / exp / m / cond).glob("*_rt.json")):
                for e in json.loads(p.read_text(encoding="utf-8"))["runtime"]["inference"]:
                    if e.get("k_act") is None or int(e["offset"]) == 0:
                        continue
                    L = int(e["k_act"]) - int(e["k_obs"])
                    lag.append(L)
                    if e.get("rtc_delay") is not None:
                        same.append(int(e["rtc_delay"]) == L)
        v, c = np.unique(lag, return_counts=True)
        out[nm] = {"n": len(lag), "lag_dist": {int(a): float(b) / len(lag) for a, b in zip(v, c)},
                   "guidance_d_equals_lag": float(np.mean(same)) if same else None}
    return out


def latency_steps():
    """v1・v2 の分布（rtc_I・naive）から決まるステップ数の分布（一様乱数 10^6 個で。s − 1 の頭打ちは付けない）。
    フルロールアウトで実際に引き継いだ行の分布（guided_lags）と比べ、実行系がどちらの分布を使ったかを確かめる。"""
    u = np.random.default_rng([SEED_C[0], 99]).random(1_000_000)
    out = {}
    for tag, path in (("v1", LAT_V1), ("v2", LAT_JSON)):
        kinds = json.loads(path.read_text(encoding="utf-8"))["kinds"]
        for kind in ("rtc_I", "naive"):
            lat = np.interp(u, np.linspace(0, 1, len(kinds[kind]["quantiles_s"])), kinds[kind]["quantiles_s"])
            d = np.ceil(lat / DT - 1e-9).astype(int)
            v, c = np.unique(d, return_counts=True)
            out[f"{tag}_{kind}"] = {int(a): float(b) / d.size for a, b in zip(v, c)}
    return out


# ------------------------------------------------------------------ 本体

def main() -> int:
    t0 = time.time()
    if OUT.exists():
        raise SystemExit(f"STOP: {OUT} が既にある（上書きしない）")
    own = json.loads(OWN_JSON.read_text(encoding="utf-8"))
    truth = own["truth"]                                  # 正解（フルロールアウト）は変わらないので、そのまま使う
    qs = {"c": json.loads(LAT_JSON.read_text(encoding="utf-8"))["kinds"]["rtc_I"]["quantiles_s"],
          "c1": json.loads(LAT_V1.read_text(encoding="utf-8"))["kinds"]["rtc_I"]["quantiles_s"]}
    conds, trials, align = load_points(qs)
    if conds != own["conds"]:
        raise SystemExit("STOP: 候補の並びが sel_eval_own.json と違う")
    pts = [p for t in trials for p in t["points"]]
    print(f"points {len(pts)} trials {len(trials)}  ({time.time() - t0:.0f} s)", flush=True)

    # 起点の比べ（(a) と (b) の一致の割合、組み合わせの表）
    known = [p for p in pts if p["lag"] is not None]
    cross = {}
    for p in known:
        key = f"{p['d_a']},{p['lag']}"
        cross[key] = cross.get(key, 0) + 1
    starts = {"n_points": len(pts), "n_unadopted": len(pts) - len(known), "n_known": len(known),
              "a_equals_b": sum(p["d_a"] == p["lag"] for p in known),
              "cross_a_b": dict(sorted(cross.items())),
              "unadopted_points": [f"{t['stem']} i={p['i']}" for t in trials for p in t["points"] if p["lag"] is None],
              "dist_c_all_points": {int(v): int(c) for v, c in zip(*np.unique([p["d_c"] for p in pts], return_counts=True))},
              "dist_c1_all_points": {int(v): int(c) for v, c in zip(*np.unique([p["d_c1"] for p in pts], return_counts=True))},
              "alignment_with_executed_actions": align}
    print(f"a==b {starts['a_equals_b']}/{len(known)}  unadopted {starts['n_unadopted']}  align {align}", flush=True)

    variants = {}
    for how in ("a", "b", "c", "c1"):
        for incl in (True, False):
            key = f"{how}_{'incl' if incl else 'excl'}"
            variants[key] = run_variant(trials, conds, truth, how, incl)
            cl = variants[key]["claims"]
            print(f"{key}: points {variants[key]['n_points']}  claim1 {cl['claim1_replay_misjudges']['holds']} "
                  f"wrong {cl['claim1_replay_misjudges']['misjudged']}  M1 {cl['claim1_replay_misjudges']['M1_point']}  "
                  f"H1 {cl['claim2_first_step']['n_hit_of_8']}/8 miss {cl['claim2_first_step']['missed']}  F1 {cl['claim2_first_step']['F1_point']}  "
                  f"({time.time() - t0:.0f} s)", flush=True)

    # (a) の再現：原稿の集計（sel_eval_own.json）と全欄で一致するか
    va = json.loads(json.dumps(variants["a_incl"], default=float))      # 書き出すときと同じ形（json）にそろえてから比べる
    repro = {"eval": cmp_tree(va["eval"], own["eval"]), "rank": cmp_tree(va["rank"], own["rank"]),
             "threshold": cmp_tree(va["threshold"], own["threshold"]), "prospective": cmp_tree(va["prospective"], own["prospective"]),
             "windows": cmp_tree(va["windows"], own["windows"]), "d_distribution": cmp_tree({str(k): v for k, v in va["d_distribution"].items()},
                                                                                            own["record"]["d_distribution"]),
             "n_points": [va["n_points"], own["record"]["n_points"]]}
    repro["all_equal"] = all(not v for k, v in repro.items() if k != "n_points") and va["n_points"] == own["record"]["n_points"]
    print(f"reproduce (a) vs sel_eval_own.json: {repro['all_equal']}", flush=True)
    if not repro["all_equal"]:
        print(json.dumps({k: v[:5] if isinstance(v, list) else v for k, v in repro.items()}, ensure_ascii=False))

    reps = {f"{how}_{'incl' if incl else 'excl'}": c_replicates(trials, conds, truth, qs[how], incl, how)
            for how in ("c", "c1") for incl in (True, False)}
    print(f"(c) replicates done ({time.time() - t0:.0f} s)", flush=True)

    res = {"script": "rtc_exp/scripts/conf/revise/rv1_start_sens.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "definitions": {"a": "ガイダンスに渡した d（npz の d、min(d_est, s−1)）", "b": "実際に引き継いだ行 k_act − k_obs（_rt.json）。incl では無い点を (a) で代える",
                           "c": f"latency_conf_v2.json の rtc_I から引いた遅れ、d = min(ceil(遅れ/0.1), 7)。種 {SEED_C}、点の順に一様乱数 1 つ、全候補で共通",
                           "c1": "(c) と同じ一様乱数で、分布だけ latency_conf_v1.json の rtc_I（フルロールアウトの実行系が使った分布）",
                           "incl/excl": "結果が届く前に試行が終わった点（k_act なし）を含める／除く"},
           "seed_boot": [SE.SEED, 10, 0], "seed_prospective": [SE.SEED, 10, 2], "n_draw": SE.N_DRAW, "cut": SE.CUT, "first_cut": SO.FIRST_CUT,
           "truth_from": "rtc_exp/outputs/libero/sel_eval_own.json の truth", "truth": truth, "conds": conds, "names8": SO.NAMES8,
           "starts": starts, "reproduce_a": repro,
           "latency_step_dist": latency_steps(), "rollout_lags": guided_lags(),
           "variants": variants, "c_replicates": reps}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
