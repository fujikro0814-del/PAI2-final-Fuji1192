"""記述：別の操作課題（立方体の箱入れ）のガイダンスなしの記録（120 試行）での、15 候補の値を出す（表の材料）。
sel_eval_own.py の rec_table と同じ推論の表から、並進・回転とグリッパの実行区間の追従度、κmax、最初のステップとそれ以降の追従度
（推論の中央値）、記録による境界の比を求める。

  python scripts\\conf\\cands15_own.py
出力：outputs/libero/sel_eval_own_cands15.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m1_cost_reliability as MC  # noqa: E402
import sel_eval_own as SO  # noqa: E402

OUT = HERE.parents[1] / "outputs" / "libero" / "sel_eval_own_cands15.json"


def main() -> int:
    conds, tab, info = SO.rec_table()
    med, ratio = MC.aggregate(tab, range(len(tab)), conds)
    win = SO.window_medians(tab, range(len(tab)), conds)
    out = {"script": "rtc_exp/scripts/conf/cands15_own.py", "n_trials": info["n_trials_used"],
           "n_points": int(sum(t["n_points"] for t in tab)), "replay_none": ratio["none"]["ratio"],
           "cands": {c: {"karm": med[c]["all"]["exec_arm"], "kgrip": med[c]["all"]["exec_grip"], "kmax": med[c]["all"]["exec_max"],
                         "first": win[c]["first"], "later": win[c]["rest"], "replay": ratio[c]["ratio"]} for c in conds}}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
