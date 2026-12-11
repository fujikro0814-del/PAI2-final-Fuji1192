"""分岐ロールアウトを少数の試行で試しに実行した出力（run_s9.ps1 -Pilot）を点検する。設定・分岐点・基準ロールアウトとの一致・参照チャンクだけを読み、成否は読まない。

  python -I libero\\s9_pilot_check.py <試しの出力のフォルダ> [...]
フォルダごとに、基準ロールアウト（front）の試行の数と把持後停止の試行の一覧（stems_held.txt）の数を出し、分岐ロールアウトの条件（<設定>_B1）ごとに、
分岐点（branch_at）、分岐点の推論のチャンクが使われ始めるまで基準ロールアウトと一致するか（prefix_identical）、
ガイダンスなし（naive_B1）なら最後まで基準ロールアウトと一致するか（identical_to_front_all）、ガイダンスありならガイダンスの設定（rtc）と、
分岐点以後の推論に参照チャンク（同じ観測と雑音から作ったガイダンスなしのチャンク）が記録されているかを出す。
最後の行は CHECK OK（全条件で prefix_identical が真、ガイダンスありの条件で参照チャンクがある）か CHECK FAILED。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SKIP = {"success", "front_success", "n_steps", "wall_s"}           # 成否とそれに近い欄は読まない


def main() -> int:
    ok, branched = True, 0
    for arg in sys.argv[1:]:
        d = Path(arg)
        fr = sorted((d / "front").glob("*.json"))
        sf = d / "stems_held.txt"
        print(f"{d.name}: front {len(fr)}  stems_held {len(sf.read_text(encoding='utf-8').split()) if sf.exists() else None}")
        for sub in sorted(p for p in d.iterdir() if p.is_dir() and p.name.endswith("_B1")):
            for j in sorted(sub.glob("*.json")):
                m = {k: v for k, v in json.loads(j.read_text(encoding="utf-8")).items() if k not in SKIP}
                if m.get("branch_at") is None:
                    print(f"  {sub.name:12s} {j.stem}: no branch ({m.get('reason')})")
                    continue
                branched += 1
                line = f"  {sub.name:12s} {j.stem}: branch_at={m['branch_at']} cut={m.get('t_cut_step')} prefix={m.get('prefix_identical')}"
                ok &= m.get("prefix_identical") is True
                if sub.name == "naive_B1":
                    line += f" identical_to_front_all={m.get('identical_to_front_all')}"
                else:
                    tp = sub / f"{j.stem}_tape.npz"
                    sh = None
                    if tp.exists():
                        with np.load(tp) as z:
                            if "shadow_post" in z.files:
                                s = z["shadow_post"]
                                sh = bool(np.isfinite(s[int(m["branch_at"]):]).all(axis=(1, 2)).any())
                    line += f" shadow_after_B1={sh} rtc={json.dumps(m.get('rtc'), ensure_ascii=False)}"
                    ok &= sh is True
                print(line)
    print(f"branched arms {branched}")
    print("CHECK OK" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
