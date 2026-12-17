"""rv6 の 1：記録の再生による境界の判定にも、S_first と同じ手順で閾値を合わせて比べる（2026-12-16）。

目的
  S_first の閾値と κfirst の閾値は LIBERO で合わせたのに、記録による境界の比 r_rec には r_full と同じ 1.10 をそのまま当てていた。
  r_rec にも LIBERO の 2 方策の 8 設定で誤りが最少になる閾値を合わせ、立方体の課題の 3 通りの遅れの割り当てに移す。
  ガイダンスなしの比で割って合わせる 2 つの版も試す。

閾値と版（どれも「値 ≤ 閾値なら基準を満たす」と判定し、replay rule はその中で κmax が最小の設定を選ぶ）
  raw110 ：r_rec ≤ 1.10（前の版と同じ。合わせない）
  rawcal ：r_rec ≤ t_rec。t_rec は LIBERO の 2 方策の 8 設定で誤りが最少の区間の中点。区間が複数あれば最も広い有限の区間を使う
  noneadj：r_rec × r_full(なし) ÷ r_rec(なし) ≤ 1.10。ガイダンスなしで記録とフルロールアウトの尺度をそろえる（LIBERO で合わせない）
  nonecal：r_rec ÷ r_rec(なし) ≤ t_q。t_q は rawcal と同じ手順で LIBERO で合わせる
  r_full(なし)：LIBERO は s12_analysis.json のガイダンスなしの境界の比、立方体の課題は sel_eval_own.json の rfull_naive。
立方体の課題の遅れの割り当て（rv1_start_sens と同じ。12 点を含める版）
  Used ＝ a_incl（ガイダンスに渡した d、主）、Actual ＝ b_incl（実際に引き継いだ行）、Guided ＝ c1_incl（ガイダンス付きの遅れの分布から引いた d）
三つ組：記録の再抽出 2,000 回での（正しい選定〔δ = 1〕・基準外・選ばない）の割合。引き直しは sel_eval.eval_block と同じ
  （LIBERO は課題、立方体の課題は試行を単位。種も同じ）。raw110 の三つ組が既存の値と一致することを確かめる。

入力（読むだけ）
  LIBERO の記録（sel_eval.rec_table_libero）、立方体の課題の記録（rv1_start_sens.load_points・build_tab）
  sel_eval.json・sel_eval_own.json・s12_analysis.json・rv1_start_sens.json（照合と正解）
出力
  outputs/libero/revise_20261215/rv6_replay.json

動かし方（リポジトリの根で、解析の環境の python を使う）
  python scripts\\conf\\revise\\rv6_replay.py

読む順：scores()・thresholds()（判定に使う値と閾値）→ judge()・none_judge()・select()（判定と選択）→ boot()（再抽出）→ case_block()
  → main()（閾値を LIBERO の 8 設定で合わせてから、LIBERO の 2 方策と立方体の課題の 3 版を順に計算）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv6_common as C  # noqa: E402

SE, SO = C.SE, C.SO
OUT = C.RV / "rv6_replay.json"
NAMES8 = dict(SE.NAMES["libero"])
COMMON8 = list(SE.COMMON)
VERSIONS = {"Used": "a_incl", "Actual": "b_incl", "Guided": "c1_incl"}
RULES = ("raw110", "rawcal", "noneadj", "nonecal")


def rd(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def scores(rr: dict, rr_none: float, rf_none: float) -> dict:
    """版ごとの判定に使う値：raw（r_rec）、noneadj（r_rec × r_full(なし) ÷ r_rec(なし)）、q（r_rec ÷ r_rec(なし)）。"""
    return {"raw": dict(rr), "noneadj": {c: v * rf_none / rr_none for c, v in rr.items()}, "q": {c: v / rr_none for c, v in rr.items()}}


def thresholds(t_rec: float, t_q: float) -> dict:
    """規則 → (使う値, 閾値)。"""
    return {"raw110": ("raw", C.CUT), "rawcal": ("raw", t_rec), "noneadj": ("noneadj", C.CUT), "nonecal": ("q", t_q)}


def select(sc: dict, kmax: dict, thr: dict) -> dict:
    out = {}
    for rule, (key, t) in thr.items():
        ok = [c for c in COMMON8 if sc[key][c] <= t]
        out[rule] = SE.pick_min(ok, kmax)
    return out


def judge(sc: dict, rfull: dict, thr: dict) -> dict:
    out = {}
    for rule, (key, t) in thr.items():
        by = {c: {"value": sc[key][c], "pred_pass": sc[key][c] <= t, "full_pass": rfull[c] <= C.CUT} for c in COMMON8}
        err = sorted(c for c, v in by.items() if v["pred_pass"] != v["full_pass"])
        out[rule] = {"threshold": t, "by_setting": by, "n_hit": 8 - len(err), "errors": err}
    return out


def boot(tab, conds, truth, thr, rf_none, rng, unit) -> dict:
    """記録の再抽出（sel_eval.eval_block と同じ引き方）で、4 つの規則の選定の分布と三つ組。"""
    import m1_cost_reliability as MC
    if unit == "task":
        by_task = {}
        for i, t in enumerate(tab):
            by_task.setdefault(t["task"], []).append(i)
        tasks = sorted(by_task)
        draws = [[i for t in rng.choice(tasks, size=len(tasks), replace=True) for i in by_task[t]] for _ in range(SE.N_DRAW)]
    else:
        draws = [list(rng.choice(len(tab), size=len(tab), replace=True)) for _ in range(SE.N_DRAW)]
    acc = {r: {} for r in thr}
    for idx in draws:
        med, ratio = MC.aggregate(tab, idx, conds)
        kap, rr = SE.summarize(med, ratio, NAMES8)
        sc = scores(rr, ratio["none"]["ratio"], rf_none)
        sel = select(sc, {c: kap[c]["exec_max"] for c in COMMON8}, thr)
        for r, s in sel.items():
            for c, p in s.items():
                acc[r][c] = acc[r].get(c, 0.0) + p / len(draws)
    return {r: {"dist": dict(sorted(d.items(), key=lambda kv: -kv[1])), **SE.metrics(d, truth),
                "triple": [SE.metrics(d, truth)["p_correct_d1"], SE.metrics(d, truth)["p_infeasible"], SE.metrics(d, truth)["p_none"]]}
            for r, d in acc.items()}


def none_judge(rr_none: float, rf_none: float, thr: dict) -> dict:
    """ガイダンスなし自身の判定（どの版でも基準を満たさないのが正しい）。noneadj は定義から r_full(なし) に、q は 1 になる。"""
    val = {"raw": rr_none, "noneadj": rf_none, "q": 1.0}
    return {r: {"value": val[k], "pred_pass": val[k] <= t} for r, (k, t) in thr.items()}


def case_block(tab, conds, truth, rf_none, thr, rng, unit, ref_triple) -> dict:
    import m1_cost_reliability as MC
    med, ratio = MC.aggregate(tab, range(len(tab)), conds)
    kap, rr = SE.summarize(med, ratio, NAMES8)
    sc = scores(rr, ratio["none"]["ratio"], rf_none)
    kmax = {c: kap[c]["exec_max"] for c in COMMON8}
    sel = select(sc, kmax, thr)
    bt = boot(tab, conds, truth, thr, rf_none, rng, unit)
    if max(abs(a - b) for a, b in zip(bt["raw110"]["triple"], ref_triple)) > 1e-12:
        raise SystemExit(f"STOP: raw110 の三つ組 {bt['raw110']['triple']} が既存の値 {ref_triple} と違う")
    return {"rec_ratio": rr, "rec_ratio_none": ratio["none"]["ratio"], "rfull_none": rf_none, "scores": sc, "kmax": kmax,
            "judge": judge(sc, truth["rfull"], thr),
            "none_judge": none_judge(ratio["none"]["ratio"], rf_none, thr),
            "selection": {r: {"selection": s, **SE.metrics(s, truth)} for r, s in sel.items()}, "boot": bt}


def main() -> int:
    t0 = time.time()
    sel, own, s12, sens = rd(C.LIB / "sel_eval.json"), rd(C.LIB / "sel_eval_own.json"), rd(C.LIB / "s12_analysis.json"), rd(C.RV / "rv1_start_sens.json")
    rf_none_lib = {}
    for case, m in (("libero_pi05", "pi05"), ("libero_sv", "sv")):
        st = s12["blocks"][m]["trial"]["seam"]["naive"]["cmd_trans"]
        rf_none_lib[case] = st["p90"] / st["rest_p90"]
    # ---- 閾値を LIBERO の 8 設定で合わせる（raw と q）
    cal = {}
    for key in ("raw", "q"):
        groups = {}
        for case in ("libero_pi05", "libero_sv"):
            e, tr = sel["cases"][case]["eval"], sel["cases"][case]["truth"]
            sc = scores(e["rec_ratio"], e["rec_ratio_none"], rf_none_lib[case])[key]
            groups[case] = (sc, {c: tr["rfull"][c] <= C.CUT for c in COMMON8})
        mi = C.min_error_intervals(groups, larger_passes=False)
        cal[key] = {"min_error_intervals": mi, "chosen": C.pick_interval(mi),
                    "midpoints_of_all_intervals": [(r["range"][0] + r["range"][1]) / 2 for r in mi["intervals"]
                                                   if all(np.isfinite(r["range"]))]}
    t_rec, t_q = cal["raw"]["chosen"]["midpoint"], cal["q"]["chosen"]["midpoint"]
    thr = thresholds(t_rec, t_q)
    print(f"t_rec {t_rec:.4f} intervals {[r['range'] for r in cal['raw']['min_error_intervals']['intervals']]}  t_q {t_q:.4f}", flush=True)
    res = {"script": "rtc_exp/scripts/conf/revise/rv6_replay.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "rules": {"raw110": "r_rec ≤ 1.10", "rawcal": f"r_rec ≤ t_rec（{t_rec:.4f}）", "noneadj": "r_rec × r_full(なし) ÷ r_rec(なし) ≤ 1.10",
                     "nonecal": f"r_rec ÷ r_rec(なし) ≤ t_q（{t_q:.4f}）"},
           "calibration": cal, "t_rec": t_rec, "t_q": t_q, "thresholds": thr, "cases": {}}

    # ---- LIBERO（記録の再抽出は課題を単位、種は sel_eval と同じ）
    for ci, (case, m) in enumerate((("libero_pi05", "pi05"), ("libero_sv", "sv"))):
        conds, tab = SE.rec_table_libero(m)
        b = sel["cases"][case]
        ref = b["eval"]["bootstrap"]["M1"]
        res["cases"][case] = case_block(tab, conds, b["truth"], rf_none_lib[case], thr, np.random.default_rng([SE.SEED, ci, 0]), "task",
                                        [ref["p_correct_d1"], ref["p_infeasible"], ref["p_none"]])
        print(f"{case} done  ({time.time() - t0:.0f} s)", flush=True)
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")

    # ---- 立方体の課題（3 通りの遅れの割り当て。試行を単位、種は sel_eval_own と同じ）
    import rv1_start_sens as RS
    qs = {"c": json.loads(RS.LAT_JSON.read_text(encoding="utf-8"))["kinds"]["rtc_I"]["quantiles_s"],
          "c1": json.loads(RS.LAT_V1.read_text(encoding="utf-8"))["kinds"]["rtc_I"]["quantiles_s"]}
    conds, trials, _ = RS.load_points(qs)
    print(f"cube points loaded  ({time.time() - t0:.0f} s)", flush=True)
    res["cases"]["cube"] = {}
    for lab, v in VERSIONS.items():
        how = v.split("_")[0]
        tab = RS.build_tab(trials, how, True)
        vb = sens["variants"][v]["eval"]["bootstrap"]["M1"]
        blk = case_block(tab, conds, own["truth"], own["truth"]["rfull_naive"], thr, np.random.default_rng([SE.SEED, 10, 0]), "trial",
                         [vb["p_correct_d1"], vb["p_infeasible"], vb["p_none"]])
        # 照合：記録の比が rv1_start_sens の値と同じ
        for c in COMMON8:
            if abs(blk["rec_ratio"][c] - sens["variants"][v]["eval"]["rec_ratio"][c]) > 1e-12:
                raise SystemExit(f"STOP: {lab} {c} の記録の比が rv1_start_sens.json と違う")
        res["cases"]["cube"][lab] = {"version": v, **blk}
        print(f"cube {lab} done  ({time.time() - t0:.0f} s)", flush=True)
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    res["checks"] = "raw110 の判定と三つ組は sel_eval.json（LIBERO）・rv1_start_sens.json（立方体の課題の 3 版）と一致。記録の比も一致"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}  ({time.time() - t0:.0f} s)")
    for case, b in res["cases"].items():
        for lab, blk in (b.items() if case == "cube" else [("", b)]):
            print(f"== {case} {lab}")
            for r in RULES:
                j, s, bt = blk["judge"][r], blk["selection"][r], blk["boot"][r]
                print(f"  {r:8s} hits {j['n_hit']}/8 err {j['errors']}  none pass {blk['none_judge'][r]['pred_pass']}  sel {s['selection']}  boot {[round(x, 2) for x in bt['triple']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
