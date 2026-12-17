"""rv6 の 5 と 2（立方体の課題の分）：立方体の課題の区間と p を、種（20）を単位にして計算し直す（2026-12-16）。

目的
  立方体の課題では、同じ種の 3 色が物の置き方・センサの誤差・推論の時間・初期雑音を共有するので、独立な単位は種（20）である。
  成功率の差の区間と p を、種を単位にした頑健な分散（CR1、自由度 19 の t）で計算し直す。
  あわせて、境界の変化（切り替わるステップの並進の速さの変化）の 90 パーセンタイルの絶対の値と、
  r_full の種のブートストラップ（95% 区間と 1.10 以下になる割合）を出す。

記号
  Δ：y − x の成功率の差（ポイント）。CR1：種ごとの差の平均のばらつきから差の平均の標準誤差を求め、t(19) で区間と p を出す。
  Holm の族は前と同じ：vs_none8（8 設定 − なし）、added3（T44・Q44・VJP − なし）、H6（E06 − なし・E10・既定）、
  within44（Full β=1・Grip・Arm − Full）、switching2（切り替えの規則 N・P − なし）。E10 − 既定・E10 − E20・E10 − Delay は補正しない。
  境界の 90 パーセンタイル：行動の並進を 0.1 s で割った速さ（m/s）の、チャンクが替わったステップでの変化の 90 パーセンタイル（全 300 試行）。

入力（読むだけ）
  フルロールアウトの記録（rv6_common.load_cube_all）、sel_eval_own.json・rv1_unreported.json・rv3_cube_cluster.json・rv4_rules.json（照合）
出力
  outputs/libero/revise_20261215/rv6_seed.json（図には `seed_cr` の欄を使う）

動かし方（リポジトリの根で、解析の環境の python を使う）
  python scripts\\conf\\revise\\rv6_seed.py

読む順：rv6_common → main()（読む → 照合 → 差と Holm → 境界の絶対の値 → r_full のブートストラップ → 書く）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv6_common as C  # noqa: E402

SE = C.SE
OUT = C.RV / "rv6_seed.json"
N_BOOT = 10000
SEED_BOOT = [20261216, 5]                                 # r_full の種のブートストラップの乱数（この解析の日付）
VS_NONE8 = ["delay", "E10", "E20", "default", "beta1", "full", "grip", "arm"]
FAMILIES = {"vs_none8": [(f"{c}-none", c, "none") for c in VS_NONE8],
            "added3": [(f"{c}-none", c, "none") for c in ("T44", "Q44", "VJP")],
            "H6": [("E06-none", "E06", "none"), ("E06-E10", "E06", "E10"), ("E06-default", "E06", "default")],
            "within44": [("beta1-full", "beta1", "full"), ("grip-full", "grip", "full"), ("arm-full", "arm", "full")],
            "switching2": [("SW_N-none", "SW_N", "none"), ("SW_P-none", "SW_P", "none")],
            "unadjusted": [("E10-default", "E10", "default"), ("E10-E20", "E10", "E20"), ("E10-delay", "E10", "delay")]}
RV3_NAME = {"E06-none": "H6-none", "E06-E10": "H6-E10", "E06-default": "H6-default"}   # rv3_cube_cluster の名前


def rd(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> int:
    t0 = time.time()
    own, unrep, rv3, rv4 = rd(C.LIB / "sel_eval_own.json"), rd(C.RV / "rv1_unreported.json"), rd(C.RV / "rv3_cube_cluster.json"), rd(C.RV / "rv4_rules.json")
    keys, succ, per, seed, layout = C.load_cube_all()
    print(f"pairs {len(keys)}  seeds {len(np.unique(seed))}  ({time.time() - t0:.0f} s)", flush=True)
    if len(keys) != 300 or len(np.unique(seed)) != 20:
        raise SystemExit(f"STOP: 対 {len(keys)}・種 {len(np.unique(seed))} が 300・20 でない")
    # 照合：成功率と r_full が既存の値と同じ
    ref_rf = {**own["truth"]["rfull"], "none": own["truth"]["rfull_naive"], "E06": rv4["settings_cube"]["E06"]["rfull"],
              "T44": rv4["settings_cube"]["T44"]["rfull"], "Q44": rv4["settings_cube"]["Q44"]["rfull"],
              "VJP": rv4["settings_cube"]["VJP"]["rfull"], "SW_N": unrep["arms"]["SW_N"]["rfull"], "SW_P": unrep["arms"]["SW_P"]["rfull"]}
    for c in C.CUBE_ARMS:
        if abs(SE.pooled_ratio(per[c]) - ref_rf[c]) > 1e-12:
            raise SystemExit(f"STOP: {c} の r_full が既存の値と違う")
    for c in VS_NONE8:
        if abs(100 * succ[c].mean() - 100 * own["truth"]["rate"][c]) > 1e-9:
            raise SystemExit(f"STOP: {c} の成功率が sel_eval_own.json と違う")

    # 差（種の単位）と Holm
    cmp = {}
    for fam, items in FAMILIES.items():
        for name, y, x in items:
            cmp[name] = {**C.seed_cr(succ, y, x, seed), "family": fam, "y": y, "x": x,
                         "layout_cr": C.seed_cr(succ, y, x, layout)}              # 参考：前の配置の単位
            cmp[name]["layout_cr"].pop("iid", None)
        if fam != "unadjusted":
            C.holm_into(cmp, [n for n, _, _ in items], "p_holm")
    # 照合：rv3 の seed_cr（同じ式）と一致
    checked = 0
    for name, v in cmp.items():
        r = rv3["comparisons"].get(RV3_NAME.get(name, name))
        if r is None:
            continue
        s = r["seed_cr"]
        if abs(v["diff_pt"] - s["diff_pt"]) > 1e-9 or abs(v["p"] - s["p"]) > 1e-12 or max(abs(a - b) for a, b in zip(v["ci95_pt"], s["ci95_pt"])) > 1e-9:
            raise SystemExit(f"STOP: {name} の種の単位の値が rv3_cube_cluster.json の seed_cr と違う")
        checked += 1
    print(f"seed CR ok (checked {checked} vs rv3)  ({time.time() - t0:.0f} s)", flush=True)

    # 設定ごとの欄（図に使う）：なしとの差の種の単位の区間と p
    seed_cr = {}
    for c in VS_NONE8 + ["T44", "Q44", "VJP", "E06", "SW_N", "SW_P"]:
        v = cmp[f"{c}-none"]
        seed_cr[c] = {"rate": float(succ[c].mean()), "diff_pt": v["diff_pt"], "ci95_pt": v["ci95_pt"], "se_pt": v["se_pt"], "p": v["p"],
                      "p_holm": v.get("p_holm"), "holm_family": v["family"], "df": v["df"], "design_effect": v["design_effect"]}

    # 境界の変化の絶対の値（m/s）
    boundary = {}
    for c in C.CUBE_ARMS:
        s_ = np.concatenate([a for a, _ in per[c]])
        e_ = np.concatenate([b for _, b in per[c]])
        boundary[c] = {"p90_boundary_m_per_s": float(np.percentile(s_, 90)), "p90_other_m_per_s": float(np.percentile(e_, 90)),
                       "n_boundaries": int(s_.size)}
    for c, nm in (("T44", "T44b5"), ("Q44", "Q44b5"), ("full", "E44b5"), ("E10", "E10b5"), ("E06", "E06b5"), ("none", "naive")):
        if abs(boundary[c]["p90_boundary_m_per_s"] - unrep["arms"][nm]["seam_p90"]) > 1e-12:
            raise SystemExit(f"STOP: {c} の境界の 90 パーセンタイルが rv1_unreported.json と違う")

    # r_full の種のブートストラップ
    rng = np.random.default_rng(SEED_BOOT)
    G = len(np.unique(seed))
    draws = rng.integers(0, G, size=(N_BOOT, G))
    rboot = {c: C.rfull_boot(per[c], seed, draws) for c in C.CUBE_ARMS}
    print(f"r_full seed bootstrap done  ({time.time() - t0:.0f} s)", flush=True)

    res = {"script": "rtc_exp/scripts/conf/revise/rv6_seed.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "pairs": len(keys), "n_seeds": G,
           "method": {"seed_cr": "種（20）を単位にした頑健な分散（CR1）。差の平均 ± t(19) × SE、p は t(19) の両側",
                      "holm_families": {k: [n for n, _, _ in v] for k, v in FAMILIES.items()},
                      "boundary": "並進の速さ（行動の並進 ÷ 0.1 s、m/s）のチャンク境界での変化の 90 パーセンタイル（300 試行をまとめる）",
                      "rfull_boot": f"種を重複ありで 20 個引き直す（{N_BOOT} 回、種 {SEED_BOOT}、百分位法）"},
           "seed_cr": seed_cr, "comparisons": cmp, "boundary_abs": boundary, "rfull_boot": rboot,
           "checks": {"rfull_and_rates": "既存の値と一致", "seed_cr_vs_rv3": f"{checked} 本が rv3_cube_cluster.json の seed_cr と一致",
                      "boundary_p90_vs_rv1_unreported": "6 設定で一致"}}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}  ({time.time() - t0:.0f} s)")
    for c, v in seed_cr.items():
        print(f"  {c:7s} {v['diff_pt']:+6.1f} [{v['ci95_pt'][0]:+.1f}, {v['ci95_pt'][1]:+.1f}] p {v['p']:.3g} holm {v['p_holm']}  "
              f"rfull {rboot[c]['rfull']:.3f} [{rboot[c]['ci95'][0]:.3f}, {rboot[c]['ci95'][1]:.3f}] P {rboot[c]['p_le_1.10']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
