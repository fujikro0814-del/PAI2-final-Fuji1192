"""rv6 の 8：立方体の課題の範囲 8（E08b5）のフルロールアウト（300 試行）の集計（2026-12-16）。

目的
  設定の値の規則（S_first ≥ t* の中で S_exec 最小）が 15 候補から選んだ E08 を、閉ループで確かめる。
  e06_check_own.py と同じ数え方（60 s 以内の成功、監査、対は全部の腕で記録が揃い監査を通った試行）で、
  成功率、ガイダンスなし・E10・既定との差（種〔20〕を単位にした CR1、t(19)。試行を独立とみなした Newcombe・McNemar も参考に）、
  r_full（種のブートストラップの 95% 区間と 1.10 以下になる割合）、境界の変化の 90 パーセンタイルの絶対の値を出す。

注意
  実行の途中のフォルダは読まない。outputs/conf/eval/SEL/logs/queue_e08.out に「cube all done」が出てから動かす（出ていなければ止まる）。
入力（読むだけ）：outputs/conf/eval/{MAIN,S7,SEL}/<方策>/<条件>/（naive・E10b5・E10Lb10・E08b5）、rv6_seed.json（照合）
出力：outputs/libero/revise_20261215/rv6_e08.json
動かし方（リポジトリの根で、解析の環境の python を使う）：python scripts\\conf\\revise\\rv6_e08.py
読む順：done() → main()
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
OUT = C.RV / "rv6_e08.json"
LOG = C.ROOT / "outputs" / "conf" / "eval" / "SEL" / "logs" / "queue_e08.out"
ARMS = {"none": "naive", "E10": "E10b5", "default": "E10Lb10", "E08": "E08b5"}
SEED_BOOT = [20261216, 8]
N_BOOT = 10000


def done() -> bool:
    return LOG.is_file() and "cube all done" in LOG.read_text(encoding="utf-8", errors="replace")


def main() -> int:
    t0 = time.time()
    if not done():
        raise SystemExit(f"STOP: {LOG} に「cube all done」が無い（実行の途中のフォルダは読まない）")
    SO.FULL_DIRS["E08b5"] = ("SEL", "E08b5_measured")    # メモリの中だけ
    rows = SO.full_rows(tuple(ARMS.values()))
    cnt = SO.counts_of(rows)
    if cnt["E08b5"]["ok"] + cnt["E08b5"]["audit"] != len(rows):
        raise SystemExit(f"STOP: E08b5 の記録が揃っていない {cnt['E08b5']}")
    keys, succ, per, seed, layout = C.load_cube_all(ARMS)
    seedj = json.loads((C.RV / "rv6_seed.json").read_text(encoding="utf-8"))
    # 照合：ガイダンスなし・E10・既定の成功率と r_full が rv6_seed.json と同じ（対が 300 のとき）
    if len(keys) == 300:
        for c in ("none", "E10", "default"):
            if abs(SE.pooled_ratio(per[c]) - seedj["rfull_boot"][c]["rfull"]) > 1e-12:
                raise SystemExit(f"STOP: {c} の r_full が rv6_seed.json と違う")
    cmp = {f"E08-{x}": C.seed_cr(succ, "E08", x, seed) for x in ("none", "E10", "default")}
    G = len(np.unique(seed))
    draws = np.random.default_rng(SEED_BOOT).integers(0, G, size=(N_BOOT, G))
    s_ = np.concatenate([a for a, _ in per["E08"]])
    e_ = np.concatenate([b for _, b in per["E08"]])
    res = {"script": "rtc_exp/scripts/conf/revise/rv6_e08.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "counts": cnt, "pairs": len(keys),
           "rate": float(succ["E08"].mean()), "rate_none": float(succ["none"].mean()), "comparisons": cmp,
           "rfull_boot": C.rfull_boot(per["E08"], seed, draws),
           "boundary_abs": {"p90_boundary_m_per_s": float(np.percentile(s_, 90)), "p90_other_m_per_s": float(np.percentile(e_, 90))},
           "method": "種（20）を単位にした CR1（t(19)）。iid は試行を独立とみなした Newcombe・McNemar（参考）。r_full は種のブートストラップ"}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("pairs", "rate", "rfull_boot")}, ensure_ascii=False, default=float))
    for k, v in cmp.items():
        print(f"  {k}: {v['diff_pt']:+.1f} [{v['ci95_pt'][0]:+.1f}, {v['ci95_pt'][1]:+.1f}] p {v['p']:.3g}")
    print(f"wrote {OUT}  ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
