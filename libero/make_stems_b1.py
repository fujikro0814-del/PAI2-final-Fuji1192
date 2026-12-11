"""基準ロールアウトの記録から、分岐点 B1 のある試行の名前を書き出す（branch_libero.py の --stems-file に渡す一覧）。
課題の上限のステップ数を 2 倍にした分岐ロールアウト（--limit-scale 2）などで使う。

<front>/*.json の branch_points.B1 だけを読み、1 行に 1 つ（<スイート>_t<課題>_k<初期状態>）書く。成否（success）は読まず、書き出さない。

  python -I libero\\make_stems_b1.py --front <out>/front --out <file>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--front", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    stems, n = [], 0
    for p in sorted(Path(a.front).glob("*.json")):
        n += 1
        bp = (json.loads(p.read_text(encoding="utf-8")).get("branch_points") or {})
        if bp.get("B1") is not None:
            stems.append(p.stem)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(stems) + "\n", encoding="utf-8", newline="\n")
    print(f"front trials {n}, with B1 {len(stems)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
