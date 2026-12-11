"""分岐点 B1 の後の切り替えの推論で、設定のチャンクがグリッパを閉じたままにした対ほど、成功を失うかを調べる。

切り替えの推論：B1 以後で、ガイダンスなしのチャンクが最初の 1 s（20 ステップ）の半分以上でグリッパを開く計画を出した最初の推論
（libero/probe_b1_libero.py --at switch の記録。グリッパは action[:, 6] < 0 が開く）。
閉じたまま：その推論で、設定のチャンクの最初の 20 ステップのうち開くステップが 10 未満。
成功を失う：基準ロールアウトは成功し、分岐ロールアウト（<設定>_B1）は失敗。
対は空把持の試行（famL_analysis.types_table）。閉じたままの対と開いた対で成功を失った割合を比べ（Fisher の正確検定と、2 設定を層にした CMH 検定）、
outputs/libero/famM_confirm.json に書く。--exp famM は E44b5（s=6）、--exp famM_sec は E88b5（s=12）。ほかの台本は empty_rows・pairs を使う。

  python scripts\\conf\\famM_confirm.py --exp famM --write-stems   基準ロールアウトの記録だけから空把持の試行の一覧（stems_empty.txt）を書く
  python scripts\\conf\\famM_confirm.py --analyze"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import famL_analysis as F  # noqa: E402  失敗の類型の表（基準ロールアウトの記録だけから作る）

OUT = ROOT / "outputs" / "libero"
EXPS = {"famM": {"level": "E44b5", "shift": 6, "ratio_pred": 0.80},        # ratio_pred：分岐点 B1 での追従度の中央値から予測した成功数の比（分岐ロールアウト／基準ロールアウト）
        "famM_sec": {"level": "E88b5", "shift": 12, "ratio_pred": 0.67}}
INITS = "0-49"
ROWS = 20                     # 1 s（20 Hz）
NAIVE_TOL = 1e-2              # 計算し直したガイダンスなしのチャンクが基準ロールアウトの記録からこれ以上ずれた対は除く
MIN_CELL = 5                  # 閉じたまま・開いたのどちらかで、基準ロールアウトが成功した対（2 設定の合計）がこれ未満なら判定不能
ALPHA = 0.05


def empty_rows(exp):
    """空把持で分岐点 B1 があり、類型の計算し直しが一致した試行の名前の一覧と、欠けの数を返す（成否は読まない）。"""
    plan = F.make_plan(["libero_spatial", "libero_object", "libero_goal", "libero_10"], F.TASKS, INITS)
    rows, miss, _ = F.types_table(OUT / exp, plan, outcome=False)
    return [st for st, r in rows.items() if r["cat"] == F.EMPTY and r["B1"] is not None and r["recompute_ok"]], miss


def write_stems(exp):
    stems, miss = empty_rows(exp)
    (OUT / exp / "stems_empty.txt").write_text("\n".join(sorted(stems)) + "\n", encoding="utf-8", newline="\n")
    print(f"{exp}: empty-type stems with B1 {len(stems)}  missing {miss}")


def pairs(exp):
    """空把持の試行ごとの対の一覧と、除いた理由ごとの数を返す。
    各対は、切り替えの推論で設定のチャンクが閉じたままか（held）、基準ロールアウト（naive）と分岐ロールアウト（arm）の成否などを持つ。"""
    cfg = EXPS[exp]
    lv, sh = cfg["level"], cfg["shift"]
    stems, _ = empty_rows(exp)
    d = OUT / exp
    out, drop = [], {"no_switch": 0, "probe_missing": 0, "naive_mismatch": 0, "arm_missing_or_prefix": 0}
    for st in sorted(stems):
        pj = d / "switch" / f"{st}.json"
        if not pj.exists():
            drop["probe_missing"] += 1
            continue
        m = F.read_json(pj)
        if m.get("reason") == "no_switch":
            drop["no_switch"] += 1
            continue
        if m.get("naive_max_abs_diff", 1.0) > NAIVE_TOL:
            drop["naive_mismatch"] += 1
            continue
        aj = d / f"{lv}_B1" / f"{st}.json"
        a = F.read_json(aj) if aj.exists() else {}
        if not a.get("prefix_identical") or a.get("success") not in (True, False):
            drop["arm_missing_or_prefix"] += 1
            continue
        fr = F.read_json(d / "front" / f"{st}.json")
        z = np.load(d / "switch" / f"{st}.npz")
        u, p, g = (z[k].astype(float) for k in ("naive_post", "front_post_prev", f"{lv}_post"))
        out.append({"stem": st, "held": int((g[:ROWS, 6] < 0).sum()) < ROWS // 2,
                    "u_open": int((u[:ROWS, 6] < 0).sum()),
                    "conf01": float(np.linalg.norm(u[:ROWS, :3].sum(0) - p[sh:sh + ROWS, :3].sum(0))),
                    "naive": bool(fr["success"]), "arm": bool(a["success"])})
    return out, drop


def analyze():
    from scipy.stats import fisher_exact, mannwhitneyu
    from statsmodels.stats.contingency_tables import StratifiedTable
    from statsmodels.stats.proportion import proportion_confint
    res, tables = {}, []
    for exp, cfg in EXPS.items():
        pr, drop = pairs(exp)
        ok = [r for r in pr if r["naive"]]
        cell = {}
        for nm, sel in (("held", True), ("opens", False)):
            rr = [r for r in ok if r["held"] == sel]
            lost = sum(not r["arm"] for r in rr)
            lo, hi = proportion_confint(lost, len(rr), method="wilson") if rr else (None, None)
            cell[nm] = {"naive_ok": len(rr), "lost": lost, "rate": lost / len(rr) if rr else None, "wilson95": [lo, hi]}
        t = np.array([[cell["held"]["lost"], cell["held"]["naive_ok"] - cell["held"]["lost"]],
                      [cell["opens"]["lost"], cell["opens"]["naive_ok"] - cell["opens"]["lost"]]])
        if t.sum(1).min() > 0:
            tables.append(t)
        n_ok, n_arm = sum(r["naive"] for r in pr), sum(r["arm"] for r in pr)
        lost_c = [r["conf01"] for r in ok if not r["arm"]]
        kept_c = [r["conf01"] for r in ok if r["arm"]]
        res[exp] = {"level": cfg["level"], "pairs": len(pr), "excluded": drop, "u_open_ge10": sum(r["u_open"] >= ROWS // 2 for r in pr),
                    "held_share": float(np.mean([r["held"] for r in pr])) if pr else None, "cells": cell,
                    "fisher_p": float(fisher_exact(t)[1]) if t.sum(1).min() > 0 else None,
                    "S1_ratio": n_arm / n_ok if n_ok else None, "S1_pred": cfg["ratio_pred"],
                    "S1_fits": (abs(n_arm / n_ok - cfg["ratio_pred"]) <= 0.10) if n_ok else None,
                    "S2_conf01_median_lost_kept": [float(np.median(lost_c)) if lost_c else None, float(np.median(kept_c)) if kept_c else None],
                    "S2_mw_p_greater": float(mannwhitneyu(lost_c, kept_c, alternative="greater").pvalue) if lost_c and kept_c else None,
                    "naive_success": n_ok, "arm_success": n_arm}
    held_ok = sum(r["cells"]["held"]["naive_ok"] for r in res.values())
    open_ok = sum(r["cells"]["opens"]["naive_ok"] for r in res.values())
    prim = {"held_naive_ok": held_ok, "opens_naive_ok": open_ok}
    if held_ok < MIN_CELL or open_ok < MIN_CELL or not tables:
        prim["verdict"] = "判定不能（閉じたまま・開くのどちらかで naive が回復した対が 5 未満）"
    else:
        st = StratifiedTable(tables)
        p = float(st.test_null_odds(correction=True).pvalue)
        orr = float(st.oddsratio_pooled)
        prim.update({"cmh_p": p, "mh_odds_ratio": orr, "strata_used": len(tables),
                     "verdict": "支持" if (p < ALPHA and orr > 1) else "支持されない（逆向きで有意）" if p < ALPHA else "支持されない"})
    res["primary"] = prim
    (OUT / "famM_confirm.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=sorted(EXPS))
    ap.add_argument("--write-stems", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.write_stems:
        write_stems(a.exp)
    elif a.analyze:
        analyze()
    else:
        ap.error("--write-stems か --analyze")
    return 0


if __name__ == "__main__":
    sys.exit(main())
