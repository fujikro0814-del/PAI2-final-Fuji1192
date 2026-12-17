"""rv6 の 8 の続き：LIBERO の範囲 8（E08b5）のフルロールアウト（2,000 試行）の集計（2026-12-16）。

目的
  設定の値の規則（S_first ≥ t* の中で S_exec 最小）が 15 候補から選んだ E08 を、LIBERO でも閉ループで確かめる。
  数え方は 11/26 の範囲 10・β=10 の追加の実行と同じ（sel_analysis.py の model_block をそのまま使う）：
  S12 の 9 条件に E08 を足した 10 条件がそろう試行、主の対象は掴んで運ぶ課題、対の差は McNemar の正確検定と 95% 区間、
  課題を単位にした感度、フルロールアウトの境界の比（並進の指令の変化の 90 パーセンタイル、チャンク境界 ÷ それ以外）。
入力（読むだけ）：outputs/libero/sel_<pi05_7000 | sv_4000>/E08b5_T0、s8・s10・s11・s12 の記録、m1_analysis.json、s12_analysis.json
  SmolVLA の記録は B 機で回した（libero/run_sel.ps1 -Machine B、12/16 07:38〜16:24）。π0.5 は A 機（記録がそろっていなければ飛ばす）。
出力：outputs/libero/revise_20261215/rv6_e08_libero.json（方策ごとに上書きせず、そろった方策だけを書く）
動かし方（リポジトリの根で、解析の環境の python を使う）：python scripts\\conf\\revise\\rv6_e08_libero.py
読む順：main()（sel_analysis.model_block を方策ごとに呼ぶ）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # scripts/conf/revise
CONF = HERE.parent                                     # scripts/conf
ROOT = CONF.parents[1]                                 # リポジトリの根
sys.path.insert(0, str(CONF))
sys.path.insert(0, str(ROOT / "libero"))
import famL_analysis as F  # noqa: E402
import s8_analysis as S8  # noqa: E402
import sel_analysis as SA  # noqa: E402  11/26 の追加の実行の集計（関数だけを使う。main は動かさない）

LV = "E08b5"
OUT = SA.LIB / "revise_20261215" / "rv6_e08_libero.json"


def main() -> int:
    m1 = json.loads(SA.M1.read_text(encoding="utf-8"))
    s12 = json.loads(SA.S12J.read_text(encoding="utf-8"))
    plan = F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"blocks": {}}
    res.update({"script": "rtc_exp/scripts/conf/revise/rv6_e08_libero.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "level": LV})
    for m in SA.SEL_DIR:
        n = SA.count_dir(SA.LIB / SA.SEL_DIR[m] / f"{LV}_T0")
        if n != SA.N_TRIALS:
            print(f"{m}: 記録 {n}/{SA.N_TRIALS} → 飛ばす")
            continue
        t0 = time.time()
        res["blocks"][m] = SA.model_block(m, LV, m1, s12, plan)          # 試行のそろえ方・差・境界の比は 11/26 と同じ
        print(f"{m}: done ({time.time() - t0:.0f} s)", flush=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    SA.report({"blocks": res["blocks"], "skipped": {}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
