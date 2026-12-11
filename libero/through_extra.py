"""選定法の追加の候補の設定（EXTRA）で、フルロールアウトを実行するための入口。

使い方は branch_libero.py と同じ（引数をそのまま渡す）。違いは、adherence_sample.py の EXTRA
（E06b5・E08b5・E12b5・E14b5・E10Lb5・E10b10）を、この実行の中でだけ branch_libero.LEVELS に足すことだけ。
branch_libero.py と adherence_sample.py は書き換えない。

  python -I -u libero\\through_extra.py --out <dir> --front-from-disk --levels= --through-levels E12b5 ...

選定法がガイダンスなしの記録から範囲 10（E10b5）以外の設定を選び、その設定のフルロールアウトがまだないときに、
その方策で、既存のフルロールアウトと同じ種・同じ基準ロールアウトから 2,000 試行を実行するのに使う。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import branch_libero as BL  # noqa: E402
from adherence_sample import EXTRA  # noqa: E402

clash = [k for k in EXTRA if k in BL.LEVELS]
if clash:
    raise SystemExit(f"EXTRA の名前が LEVELS と重なる: {clash}")
BL.LEVELS.update(EXTRA)

if __name__ == "__main__":
    sys.exit(BL.main())
