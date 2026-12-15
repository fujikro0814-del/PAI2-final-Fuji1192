"""LIBERO のガイダンスなしの記録で、最初のステップの追従度とそれ以降の追従度を求め、最初のステップの追従度による判定を当てはめる。
LIBERO の記録は判定の閾値 0.50 を決めるのに使ったデータなので、これは記述であり、確かめにはならない（確かめは別の操作課題で、
sel_eval_own.py の prospective）。式は sel_eval_own.py と同じものを使う。

読む順
  1. table：記録（m1_open_*、114 試行、d = 4・s = 6）の推論ごとの並進・回転の追従度を、最初のステップ（第 4 ステップ）・
     それ以降（第 5〜9 ステップ）・実行区間（第 4〜9 ステップ）で求める。グリッパの実行区間の値と κmax は m1_cost_reliability.aggregate と同じ。
  2. 8 設定で、フルロールアウトの境界の比 ≤ 1.10（sel_eval.json の正解）と、最初のステップの追従度 ≥ 0.50 の判定が一致するか。
  3. 最初のステップによる選定法（最初のステップの追従度 ≥ 0.50 の中で κmax が最小）を 8 設定と 15 候補に当てる。
     記録の再抽出は課題を単位に 2,000 回（sel_eval.py と同じ）。
  4. 成功率の低下との順位相関（8 設定と、境界の基準を満たす設定）。

  python scripts\\conf\\first_step_libero.py
出力：outputs/libero/first_step_libero.json（先に sel_eval.py で sel_eval.json を作っておく）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sel_eval as SE  # noqa: E402
import sel_eval_own as SO  # noqa: E402  （h2_select・window_medians・kappa と同じ式を使う）

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "first_step_libero.json"
D, S = 4, 6                                         # LIBERO の推論遅延 d と実行の区切り s（ステップ）
ARM, GRIP = [0, 1, 2, 3, 4, 5], [6]


def table(model: str):
    """m1_cost_reliability.point_table の推論の表に、kf（最初のステップ）・kr（それ以降）の並進・回転の追従度を足して返す。"""
    import m1_analysis as M1
    import m1_cost_reliability as MC
    hdr, items = M1.load_dir(LIB / M1.OPEN_DIRS[model])
    conds = hdr["conds"]
    tab = MC.point_table(items, conds)                  # ka・kg・b・r（sel_eval と同じ）
    k = 0
    for m, arr, _ in items:
        if arr is None:
            continue
        P, C = len(arr["points"]), len(conds)
        kf, kr = np.full((P, C), np.nan), np.full((P, C), np.nan)
        for pi in range(P):
            p, u = arr["left_raw"][pi], arr["u_raw"][pi]
            for ci in range(C):
                g = arr["g_raw"][ci, pi]
                for a_, (lo, hi) in ((kf, (D, D + 1)), (kr, (D + 1, D + S))):
                    v = SO.kappa(g, u, p, lo, hi, ARM)
                    if v is not None:
                        a_[pi, ci] = v
        if tab[k]["stem"] != m["stem"]:
            raise SystemExit("STOP: 試行の並びが point_table と違う")
        tab[k].update(kf=kf, kr=kr)
        k += 1
    return conds, tab


def block(label: str, model: str, rng) -> dict:
    """1 つの方策について、8 設定での判定の当たり、最初のステップによる選定法の選択（全記録と再抽出）、順位相関を求める。"""
    import m1_cost_reliability as MC
    sel = json.loads((LIB / "sel_eval.json").read_text(encoding="utf-8"))["cases"][label]
    truth = sel["truth"]
    names8 = SE.NAMES["libero"]
    conds, tab = table(model)
    win = SO.window_medians(tab, range(len(tab)), conds)
    med, _ = MC.aggregate(tab, range(len(tab)), conds)
    # 確かめ：実行区間の並進・回転の値が sel_eval.json と一致する
    for c, v in names8.items():
        if abs(win[v]["exec"] - sel["eval"]["kappa"][c]["exec_arm"]) > 1e-12:
            raise SystemExit(f"STOP: {label} {v} の実行区間の値が sel_eval.json と違う")
    h1 = {c: {"first": win[v]["first"], "rest": win[v]["rest"], "exec": win[v]["exec"], "kmax": med[v]["all"]["exec_max"],
              "rfull": truth["rfull"][c], "delta": truth["delta"][c],
              "hit": (win[v]["first"] >= SO.FIRST_CUT) == (truth["rfull"][c] <= SE.CUT)} for c, v in names8.items()}
    first8 = {c: h1[c]["first"] for c in names8}
    kmax8 = {c: h1[c]["kmax"] for c in names8}
    sel8 = SO.h2_select(first8, kmax8, list(names8))
    sel15 = SO.h2_select({c: win[c]["first"] for c in conds}, {c: med[c]["all"]["exec_max"] for c in conds}, conds)
    by_task = {}
    for i, t in enumerate(tab):
        by_task.setdefault(t["task"], []).append(i)
    tasks = sorted(by_task)
    acc8, acc15 = {}, {}
    for _ in range(SE.N_DRAW):
        idx = [i for t in rng.choice(tasks, size=len(tasks), replace=True) for i in by_task[t]]
        w = SO.window_medians(tab, idx, conds)
        m_, _ = MC.aggregate(tab, idx, conds)
        s8 = SO.h2_select({c: w[v]["first"] for c, v in names8.items()}, {c: m_[v]["all"]["exec_max"] for c, v in names8.items()}, list(names8))
        for c, p in s8.items():
            acc8[c] = acc8.get(c, 0.0) + p / SE.N_DRAW
        s15 = SO.h2_select({c: w[c]["first"] for c in conds}, {c: m_[c]["all"]["exec_max"] for c in conds}, conds)
        for c, p in s15.items():
            acc15[c] = acc15.get(c, 0.0) + p / SE.N_DRAW
    loss = {c: -truth["delta"][c] for c in names8}
    rho = {}
    for sub_name, sub in (("all8", list(names8)), ("F", list(truth["F"]))):
        rho[sub_name] = {w: SE.spearman([h1[c][w] for c in sub], [loss[c] for c in sub]) for w in ("first", "rest", "exec", "kmax")}
        rho[sub_name]["n"] = len(sub)
    fails = [h1[c]["first"] for c in h1 if h1[c]["rfull"] > SE.CUT]
    passes = [h1[c]["first"] for c in h1 if h1[c]["rfull"] <= SE.CUT]
    return {"by_setting": h1, "n_hit": sum(v["hit"] for v in h1.values()),
            "separation": {"max_first_among_fail": max(fails), "min_first_among_pass": min(passes), "separable": max(fails) < min(passes)},
            "rule_8": {"selection": sel8, **SE.metrics(sel8, truth)},
            "rule_8_boot": {"dist": dict(sorted(acc8.items(), key=lambda kv: -kv[1])), **SE.metrics(acc8, truth)},
            "rule_15": sel15, "rule_15_boot": dict(sorted(acc15.items(), key=lambda kv: -kv[1])),
            "all_candidates": win, "spearman_loss": rho, "n_record_trials": len(tab)}


def main() -> int:
    t0 = time.time()
    res = {"script": "rtc_exp/scripts/conf/first_step_libero.py", "note": "事後の探索（開発に使った LIBERO の記録）", "first_cut": SO.FIRST_CUT,
           "seed": SE.SEED, "n_draw": SE.N_DRAW, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "cases": {}}
    for ci, (label, model) in enumerate((("libero_pi05", "pi05"), ("libero_sv", "sv"))):
        res["cases"][label] = b = block(label, model, np.random.default_rng([SE.SEED, 20 + ci, 0]))
        print(f"== {label}: hits {b['n_hit']}/8  separation {b['separation']}")
        for c, v in b["by_setting"].items():
            print(f"   {c:8s} first {v['first']:.2f} rest {v['rest']:.2f} exec {v['exec']:.2f} kmax {v['kmax']:.2f}  rfull {v['rfull']:.2f}  delta {v['delta']:+.1f}  {'hit' if v['hit'] else 'MISS'}")
        print(f"   rule(8) {b['rule_8']['selection']}  boot correct(1pt) {b['rule_8_boot']['p_correct_d1']:.2f} infeas {b['rule_8_boot']['p_infeasible']:.2f} none {b['rule_8_boot']['p_none']:.2f}")
        print(f"   rule(15) {b['rule_15']}  boot {b['rule_15_boot']}")
        print(f"   spearman {b['spearman_loss']}")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
