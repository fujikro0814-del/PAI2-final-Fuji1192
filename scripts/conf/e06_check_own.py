"""確認：別の操作課題（立方体の箱入れ）で、最初のステップによる選定法が 15 候補から選んだ範囲 6（E06b5、指数減衰・β=5）の
フルロールアウト（300 試行）を集計する。この設定にはフルロールアウトがなかったので、8 設定の評価（sel_eval_own.py）の後に実行した。
sel_eval_own.py と同じ数え方で、成功（60 s 以内）、監査、フルロールアウトの境界の比、ガイダンスなし・範囲 10・LeRobot 既定との
対の差（Newcombe の 95 % 区間、McNemar の正確検定）を求める。
記録：outputs/conf/eval/SEL/<方策>/E06b5_measured（configs/conf_eval_sel_A.txt の 2)）。

  python scripts\\conf\\e06_check_own.py
出力：outputs/libero/sel_eval_own_e06.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sel_eval as SE  # noqa: E402
import sel_eval_own as SO  # noqa: E402
import sel_stats as ST  # noqa: E402  Newcombe の区間と McNemar の正確検定

OUT = ROOT / "outputs" / "libero" / "sel_eval_own_e06.json"


def main() -> int:
    SO.FULL_DIRS["E06b5"] = ("SEL", "E06b5_measured")      # E06b5 の記録の置き場所を足す
    rows = SO.full_rows(("naive", "E10b5", "E10Lb10", "E06b5"))
    cnt = SO.counts_of(rows)
    if cnt["E06b5"]["ok"] + cnt["E06b5"]["audit"] != len(rows):
        raise SystemExit(f"STOP: E06b5 の記録が揃っていない {cnt['E06b5']}")
    keys = [k for k in rows if all(rows[k][nm]["state"] == "ok" for nm in ("naive", "E10b5", "E10Lb10", "E06b5"))]

    def arr(nm):
        return np.array([rows[k][nm]["success"] for k in keys], bool)

    def cmp(x_nm, y_nm):
        """y − x の成功率の差と、その Newcombe の 95 % 区間・McNemar の正確検定の p 値。"""
        x, y = arr(x_nm), arr(y_nm)
        a11, a10, a01, a00 = int((y & x).sum()), int((y & ~x).sum()), int((~y & x).sum()), int((~y & ~x).sum())
        ci = ST.newcombe_pair(a11, a10, a01, a00)
        return {"n": len(keys), "rate_x": float(x.mean()), "rate_y": float(y.mean()), "diff_pt": 100.0 * (y.mean() - x.mean()),
                "ci95_pt": [100.0 * ci[0], 100.0 * ci[1]], "p": ST.exact_two_sided(a10, a01)}
    per = [(rows[k]["E06b5"]["seam"], rows[k]["E06b5"]["else"]) for k in keys]
    s = np.concatenate([p[0] for p in per])
    e = np.concatenate([p[1] for p in per])
    res = {"script": "rtc_exp/scripts/conf/e06_check_own.py", "counts": cnt, "pairs": len(keys),
           "rate": float(arr("E06b5").mean()), "rfull": SE.pooled_ratio(per),
           "p90_seam": float(np.percentile(s, 90)), "p90_else": float(np.percentile(e, 90)),
           "vs_none": cmp("naive", "E06b5"), "vs_E10": cmp("E10b5", "E06b5"), "vs_default": cmp("E10Lb10", "E06b5")}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("counts", "pairs", "rate", "rfull", "vs_none", "vs_E10", "vs_default")}, ensure_ascii=False, indent=1,
                     default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
