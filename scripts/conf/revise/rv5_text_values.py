"""追加の解析 rv5：本文に書く値を、LIBERO は全 8 設定がそろう対の組にそろえて計算し直す（2026-12-16）。

目的
  RTC 論文 第 5 版で、LIBERO の表と本文の値を「8 設定がそろう対」（π0.5 1862 対・SmolVLA 1858 対。境界は 1961・1954 試行）に
  そろえる。そのための本文の値と、立方体の課題の切り替えの規則 N・P の区間、LIBERO の 15 候補の設定の値の規則を計算する。
  新しい試行・GPU・シミュレーションは使わない。既存の台本は import して関数だけを使う（main は実行しない）。

記号
  Δ（差）は y − x（ポイント）。Newcombe の方法 10（対のある割合の差）の 95% 区間と、McNemar の正確検定（両側）の p。
  Holm：同じ問いの比べ方の組（族）ごとに補正。族は方策ごとと、2 方策を合わせたものの両方を出す。
  課題のブートストラップ：対を課題（38）でまとめ、課題を重複ありで引き直す（10,000 回、s8_analysis.cluster と同じ。種 20261116）。
    課題を 1 つずつ抜いた推定がすべて同じ符号なら「符号が保たれる」。
  最初の把持：s11_posthoc_channels.decompose と同じ層（最初の把持がどちらも成功・Full だけ失敗・なしだけ失敗・どちらも失敗）。
  s_first・s_exec・t*：rv4_rules と同じ（s_first は最初に実行する行の並進の重み × min(β, c_τ) の平均）。

入力（読むだけ）
  LIBERO のフルロールアウトの記録（s12_analysis.rows_of と同じ読み方。sel_eval.truth_libero と同じ対）
  outputs/libero/s12_analysis.json（照合）、sel_eval.json（照合）
  立方体の課題のフルロールアウト：outputs/conf/eval/MAIN/<方策>/naive_measured、SW1/<方策>/SW_N_measured・SW_P_measured
  outputs/libero/revise_20261215/rv1_unreported.json（照合）、rv4_rules.json（t* と区間）
出力
  outputs/libero/revise_20261215/rv5_text_values.json

動かし方（リポジトリの根で、解析の環境の python を使う）
  python scripts\\conf\\revise\\rv5_text_values.py

読む順（依存の順）
  1. libero15()          LIBERO の 15 候補の s_first・s_exec と設定の値の規則（記録は読まない、速い）
  2. cube_switching()    立方体の課題の切り替えの規則 N・P の配置単位の区間（rv3_cube_cluster と同じ式）
  3. libero_all8()       LIBERO の 8 設定がそろう対での差・区間・Holm・課題のブートストラップ・最初の把持の内訳
  4. main()              部分ごとに JSON を書き出す
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                 # scripts/conf/revise
CONF = HERE.parent                                     # scripts/conf
ROOT = CONF.parents[1]                                 # リポジトリの根
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CONF))
sys.path.insert(0, str(ROOT / "libero"))
import rv4_rules as R4  # noqa: E402   s_first・s_exec・規則・区間の区切り（sel_eval・sel_eval_own も読み込まれる）

SE, SO = R4.SE, R4.SO
LIB = ROOT / "outputs" / "libero"
RV = LIB / "revise_20261215"
OUT = RV / "rv5_text_values.json"


def rd(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def write(res: dict) -> None:
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    tmp.replace(OUT)


# ------------------------------------------------------------------ 1. LIBERO の 15 候補（設定の値だけ）
CANDS15_LIBERO = ["ZEROSb5", "E06b5", "E08b5", "E10b5", "E12b5", "E14b5", "E20b5", "E30b5", "E10Lb5", "E10b10", "E10Lb10",
                  "E44b1", "E44b5", "H44b5", "R44b5"]


def libero15(rv4: dict) -> dict:
    d, s = {4: 1.0}, 6                                     # LIBERO は d = 4・s = 6 で固定
    inv = {v: k for k, v in R4.NAMES8.items()}
    key = {c: inv.get(c, "E06" if c == "E06b5" else c) for c in CANDS15_LIBERO}     # rv4 と同じ表の名前
    vals = {key[c]: {"name": c, "s_first": R4.s_first(c, d), "s_exec": R4.s_exec(c, s, d)} for c in CANDS15_LIBERO}
    # 照合：8 設定は rv4 の LIBERO の値と同じ
    for c in R4.COMMON8:
        r = rv4["config"]["libero"]["values"][c]
        if abs(vals[c]["s_first"] - r["s_first"]) > 1e-12 or abs(vals[c]["s_exec"] - r["s_exec"]) > 1e-12:
            raise SystemExit(f"STOP: LIBERO {c} の s_first・s_exec が rv4 と違う")
    t_star = rv4["threshold"]["t_star"]
    lo, hi = rv4["threshold"]["interval_open_closed"]
    sf = {k: v["s_first"] for k, v in vals.items()}
    se = {k: v["s_exec"] for k, v in vals.items()}
    sel = R4.rule_select(sf, se, t_star)
    over = [{"t_range_open_closed": [a, b], "selection": R4.rule_select(sf, se, b),
             "candidates": sorted(c for c in sf if sf[c] >= b)} for a, b in R4.split_interval(lo, hi, list(sf.values()))]
    return {"d": d, "s": s, "values": vals, "t_star": t_star, "candidates_at_t_star": sorted(c for c in sf if sf[c] >= t_star),
            "selection_at_t_star": sel, "same_for_both_policies": "設定の値だけで決まるので 2 方策で同じ",
            "over_interval": over}


# ------------------------------------------------------------------ 2. 立方体の課題の切り替えの規則
def cube_switching(unrep: dict) -> dict:
    import rv3_cube_cluster as RV3
    import sel_stats as TA                                # Holm 法（研究のコードの同名の関数と同じ計算）
    SO.FULL_DIRS.update({"SW_N": ("SW1", "SW_N_measured"), "SW_P": ("SW1", "SW_P_measured")})   # メモリの中だけ
    names = ("naive", "SW_N", "SW_P")
    rows = SO.full_rows(names)
    keys = [k for k in rows if all(rows[k][nm]["state"] == "ok" for nm in names)]
    if len(keys) != 300:
        raise SystemExit(f"STOP: 切り替えの規則の対が 300 でない（{len(keys)}）")
    succ = {nm: np.array([rows[k][nm]["success"] for k in keys], bool) for nm in names}
    layout = np.array([f"{k[1]}_{k[2]}" for k in keys])
    out = {}
    for nm in ("SW_N", "SW_P"):
        d = succ[nm].astype(float) - succ["naive"].astype(float)
        out[nm] = {"rate": float(succ[nm].mean()), "rate_none": float(succ["naive"].mean()),
                   "iid": RV3.iid_compare(succ[nm], succ["naive"]), "layout_cr": RV3.cr_block(RV3.cluster_means(d, layout), d),
                   "rfull": SE.pooled_ratio([(rows[k][nm]["seam"], rows[k][nm]["else"]) for k in keys])}
        ref = unrep["arms"][nm]
        if abs(out[nm]["layout_cr"]["diff_pt"] - ref["vs_none"]["diff_pt"]) > 1e-9 or abs(out[nm]["rfull"] - ref["rfull"]) > 1e-12 or \
                abs(out[nm]["iid"]["p"] - ref["vs_none"]["p_mcnemar"]) > 1e-12:
            raise SystemExit(f"STOP: {nm} が rv1_unreported.json と違う")
    h = TA.holm({nm: out[nm]["layout_cr"]["p"] for nm in ("SW_N", "SW_P")})
    for nm in ("SW_N", "SW_P"):
        out[nm]["layout_cr"]["p_holm_switching2"] = h[nm]["p_holm"]
    return {"by_rule": out, "pairs": len(keys),
            "method": "配置（種 × 標的の色、60）を単位にした頑健な分散（CR1）。差の平均 ± t(59) × SE、p は t(59) の両側（tab_cube と同じ）",
            "holm": "p_holm_switching2 ＝ 規則 N・P の 2 本の族で Holm",
            "rules": {"SW_N": "閉の予定が前チャンクの先頭 16 行にあれば Delay、それ以外は E10", "SW_P": "閉の予定が前チャンクの残りのどこかにあれば Delay、それ以外は E10"}}


# ------------------------------------------------------------------ 3. LIBERO の 8 設定がそろう対
CMP = {"beta1-full": ("E44b5", "E44b1"), "grip-full": ("E44b5", "H44b5"), "arm-full": ("E44b5", "R44b5"),
       "E10-default": ("E10Lb10", "E10b5"), "E10-E20": ("E20b5", "E10b5")}                # 名前 → (x, y)、差は y − x
FAMILIES = {"within44": ("beta1-full", "grip-full", "arm-full"), "E10": ("E10-default", "E10-E20")}
BOOT = {"full-none": ("naive", "E44b5"), "E10-none": ("naive", "E10b5"), "arm-none": ("naive", "R44b5"), "E20-none": ("naive", "E20b5"),
        "beta1-full": ("E44b5", "E44b1"), "grip-full": ("E44b5", "H44b5"), "E10-default": ("E10Lb10", "E10b5")}


def libero_all8(model: str, s12: dict) -> dict:
    import famL_analysis as F_
    import s8_analysis as S8
    import s10_analysis as S10
    import s12_analysis as S12
    import s8_benefit_side as BS
    import s11_posthoc_channels as PC
    plan = F_.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    cfg = S12.MODELS[model]
    dirs = (LIB / cfg["s8"], LIB / cfg["s10"], LIB / cfg["s11"], LIB / cfg["s12"])
    rows, _ = S12.rows_of(*dirs, plan)
    pick = [r for r in rows if r["pick"]]
    ref = s12["blocks"][model]
    if len(pick) != ref["pairs_pick"]:
        raise SystemExit(f"STOP: {model} の対の数 {len(pick)} が s12_analysis.json と違う")
    # 照合：ガイダンスなしとの差は s12 と同じ
    for c, v in ref["vs_naive_pick"].items():
        got = S10.cmp_pair(pick, "naive", c)
        if abs(got["diff_pt"] - v["diff_pt"]) > 1e-9 or abs(got["mcnemar_p"] - v["mcnemar_p"]) > 1e-12:
            raise SystemExit(f"STOP: {model} {c} の差が s12_analysis.json と違う")
    cmp = {}
    for nm, (x, y) in CMP.items():
        v = S10.cmp_pair(pick, x, y)
        cmp[nm] = {"n": v["n"], "diff_pt": v["diff_pt"], "ci95_pt": v["ci95_pt"], "p_mcnemar": v["mcnemar_p"],
                   "only_x": v["only_ref"], "only_y": v["only_new"], "x": x, "y": y}
    e = ref["E20b5_to_E10b5_pick"]
    if abs(cmp["E10-E20"]["diff_pt"] - e["diff_pt"]) > 1e-9:
        raise SystemExit("STOP: E10 − E20 が s12_analysis.json と違う")
    boot = {}
    for nm, (x, y) in BOOT.items():
        cl = S8.cluster(pick, "diff", (x, y))
        boot[nm] = {"estimate_pt": cl["estimate"], "boot_ci95_pt": cl["boot_ci95"], "tasks": cl["tasks"],
                    "leave_one_out_range_pt": cl["leave_one_out_range"], "leave_one_out_same_sign": cl["leave_one_out_same_direction"]}
    for nm, c in (("arm-none", "R44b5"), ("E20-none", "E20b5")):
        r = ref["cluster"][c]
        if abs(boot[nm]["boot_ci95_pt"][0] - r["boot_ci95"][0]) > 1e-9 or abs(boot[nm]["boot_ci95_pt"][1] - r["boot_ci95"][1]) > 1e-9:
            raise SystemExit(f"STOP: {model} {nm} の課題のブートストラップが s12_analysis.json と違う")
    # 最初の把持の結果による Full − なし の内訳（照合に Arm − なし も計算し、s12 の strata と比べる）
    tev = {c: {} for c in ("naive", "E44b5", "R44b5")}
    for r in pick:
        for c in tev:
            arrs, meta = BS.load(S12.dir_of(*dirs, c), r["stem"])
            tev[c][r["stem"]] = PC.trial_events(meta, arrs)
    dec_full = PC.decompose(pick, tev, "naive", "E44b5")
    dec_arm = PC.decompose(pick, tev, "naive", "R44b5")
    ra = ref["trial"]["strata"]["naive"]["R44b5"]
    for s in PC.STRATA:
        if dec_arm["strata"][s]["pairs"] != ra["strata"][s]["pairs"] or dec_arm["strata"][s]["net"] != ra["strata"][s]["net"]:
            raise SystemExit(f"STOP: {model} の最初の把持の層 {s} が s12_analysis.json と違う")
    st = dec_full["strata"]
    first_grasp = {"n_pairs": dec_full["n"], "net_success_full_minus_none": dec_full["total_net"], "total_pt": dec_full["total_pt"],
                   "pairs_first_grasp_differs": st["new_fcf"]["pairs"] + st["ref_fcf"]["pairs"],
                   "pairs_only_full_first_grasp_failed": st["new_fcf"]["pairs"], "pairs_only_none_first_grasp_failed": st["ref_fcf"]["pairs"],
                   "pairs_both_first_grasps_succeeded": st["none_fcf"]["pairs"], "pairs_both_first_grasps_failed": st["both_fcf"]["pairs"],
                   "net_first_grasp_differs": st["new_fcf"]["net"] + st["ref_fcf"]["net"],
                   "net_both_succeeded": st["none_fcf"]["net"], "net_both_failed": st["both_fcf"]["net"],
                   "share_of_net": {"first_grasp_differs": (st["new_fcf"]["net"] + st["ref_fcf"]["net"]) / dec_full["total_net"],
                                    "both_succeeded": st["none_fcf"]["net"] / dec_full["total_net"],
                                    "both_failed": st["both_fcf"]["net"] / dec_full["total_net"]},
                   "strata_raw": st}
    return {"pairs": len(pick), "comparisons": cmp, "task_bootstrap": boot, "first_grasp_full": first_grasp}


def main() -> int:
    t0 = time.time()
    rv4, unrep, s12, sel = rd(RV / "rv4_rules.json"), rd(RV / "rv1_unreported.json"), rd(LIB / "s12_analysis.json"), rd(LIB / "sel_eval.json")
    res = {"script": "rtc_exp/scripts/conf/revise/rv5_text_values.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    res["libero15"] = libero15(rv4)
    write(res)
    print(f"libero15: {res['libero15']['selection_at_t_star']}  ({time.time() - t0:.0f} s)", flush=True)
    res["cube_switching"] = cube_switching(unrep)
    write(res)
    print(f"cube switching ok  ({time.time() - t0:.0f} s)", flush=True)
    import sel_stats as TA                                # Holm 法（研究のコードの同名の関数と同じ計算）
    la = {}
    for model, case in (("pi05", "libero_pi05"), ("sv", "libero_sv")):
        la[case] = libero_all8(model, s12)
        if la[case]["pairs"] != sel["cases"][case]["truth"]["pairs_pick"]:
            raise SystemExit(f"STOP: {case} の対の数が sel_eval.json と違う")
        print(f"{case} done  ({time.time() - t0:.0f} s)", flush=True)
    # Holm：族ごとに、方策ごとと、2 方策を合わせたもの
    holm = {}
    for fam, names in FAMILIES.items():
        for case in la:
            h = TA.holm({n: la[case]["comparisons"][n]["p_mcnemar"] for n in names})
            for n in names:
                la[case]["comparisons"][n][f"p_holm_{fam}_per_policy"] = h[n]["p_holm"]
        h2 = TA.holm({f"{case}:{n}": la[case]["comparisons"][n]["p_mcnemar"] for case in la for n in names})
        for k, v in h2.items():
            case, n = k.split(":")
            la[case]["comparisons"][n][f"p_holm_{fam}_both_policies"] = v["p_holm"]
        holm[fam] = {"members": list(names), "per_policy": f"{len(names)} 本", "both_policies": f"{2 * len(names)} 本"}
    res["libero_all8"] = {"cases": la, "holm_families": holm,
                          "method": {"ci": "Newcombe の方法 10（対のある割合の差）の 95% 区間", "p": "McNemar の正確検定（両側）",
                                     "boot": "課題（38）を単位にしたブートストラップ 10,000 回（百分位法、種 20261116。s8_analysis.cluster）",
                                     "loo": "課題を 1 つずつ抜いた推定の範囲と、すべて同じ符号か"}}
    write(res)
    print(f"wrote {OUT}  ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
