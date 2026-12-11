"""基準ロールアウトの記録から、把持後停止で分岐点 B1 のある試行の名前を書き出す（branch_libero.py の --stems-file に渡す一覧）。

<front>/*.json の failure.result（最初の掴めなかった試みの結果）と branch_points.B1 だけを読む。成否（success）は読まず、書き出さない。
把持後停止 ＝ failure.result が「握ったまま止まった」（analyze_libero_survey.py の定義）。
運搬中の落下が先にある試行や、型を計算し直したときに合わない試行の除外は解析（scripts/conf/s9_analysis.py）で行い、ここでは広めに拾う。

  python -I libero\\make_stems_held.py --front <out>/front --out <file>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HELD_RESULT = "握ったまま止まった"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--front", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    stems, n, nf = [], 0, 0
    for p in sorted(Path(a.front).glob("*.json")):
        n += 1
        m = json.loads(p.read_text(encoding="utf-8"))
        ff = m.get("failure") or {}
        nf += bool(ff)
        if ff.get("result") == HELD_RESULT and (m.get("branch_points") or {}).get("B1") is not None:
            stems.append(p.stem)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(stems) + ("\n" if stems else ""), encoding="utf-8", newline="\n")
    print(f"front trials {n}, with a failed grasp {nf}, grasp-stall with B1 {len(stems)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
