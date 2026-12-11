"""記録の再生に使う試行の一覧を作る。成否は読まない（json の goal_targets・suite・task_id・init_state だけ）。

基準ロールアウト（--src の front）から運搬課題（ゴールの述語に on・in の対象がある＝goal_targets が空でない）を選び、課題ごとに初期状態の番号の順に
  open  ：初期状態 0・1・2（38 課題なら 114 試行。ガイダンスなしの記録の再生に使う）
  closed：初期状態 0・1（76 試行。各設定のフルロールアウトの記録の再生に使う）
出力 outputs/libero/m1_stems.json {"open": [...], "closed": [...], "src": ..., "n_tasks": ...}

  python scripts\\conf\\make_m1_stems.py [--src outputs/libero/s4_pi05_7000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPEN_INITS = (0, 1, 2)
CLOSED_INITS = (0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "outputs" / "libero" / "s4_pi05_7000"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "libero" / "m1_stems.json"))
    a = ap.parse_args()
    front = Path(a.src) / "front"
    pick = {}
    for f in sorted(front.glob("*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        key = (m["suite"], int(m["task_id"]))
        if m.get("goal_targets"):
            pick.setdefault(key, set()).add(int(m["init_state"]))
    tasks = sorted(pick)
    stem = lambda su, t, k: f"{su}_t{t}_k{k}"  # noqa: E731
    out = {"src": str(front), "n_tasks": len(tasks), "tasks": [f"{su}_t{t}" for su, t in tasks],
           "open": [stem(su, t, k) for su, t in tasks for k in OPEN_INITS if k in pick[(su, t)]],
           "closed": [stem(su, t, k) for su, t in tasks for k in CLOSED_INITS if k in pick[(su, t)]]}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"tasks {len(tasks)}  open {len(out['open'])}  closed {len(out['closed'])}  -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
