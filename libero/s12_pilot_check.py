"""フルロールアウトを少数の試行で試しに実行した出力（run_s12.ps1 -Pilot）を点検する。設定と基準ロールアウトとの一致だけを読み、結果（成功・失敗）は読まない。

  python -I libero\\s12_pilot_check.py <出力のフォルダ> <写し元のフォルダ> [<出力のフォルダ> <写し元のフォルダ> ...]
確かめること（出力のフォルダごと）：
  - 写した基準ロールアウト（front）が写し元の front と同じ（ファイルの数とバイト数の合計）。
  - 設定ごとのフォルダ <設定>_T0 に、front と同じ数の json がある。
  - 各 json：point が "T0"（フルロールアウト）、level がフォルダの設定、rtc が WANT の値（ガイダンス範囲 E・schedule・β・成分ごとの重み）、
    env_seed ＝ シード ＋ 初期状態の番号、front に同じ試行がある、2 回目の推論のチャンクが使われ始めるまで基準ロールアウトと一致する（prefix_identical）。
対象の設定は E20b5（範囲 20・指数減衰・β=5）・R44b5（並進・回転のみ重複区間全体。グリッパは推論遅延の区間だけ）。
最後の行は CHECK OK か CHECK FAILED。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SKIP = {"success", "front_success", "n_steps", "front_n_steps", "failure", "wall_s"}   # 結果とそれに近い欄は読まない
WANT = {"E20b5": {"horizon": 20, "schedule": "EXP", "beta": 5.0},                       # branch_libero.py の LEVELS と同じ
        "R44b5": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "comp": {"gripper": "ZEROS"},
                  # 成分ごとの重み（グリッパは ZEROS）は rtc_guided の処理に渡る（branch_libero.py は渡した先の設定を guidance に記録する）
                  "guidance": {"jacobian": "identity", "mask_padding": False, "comp_schedule": {"gripper": "ZEROS"},
                               "processor": "recovla.policy.rtc_guided"}}}


def stat(p: Path):
    f = [x for x in p.iterdir() if x.is_file()] if p.exists() else []
    return len(f), sum(x.stat().st_size for x in f)


def main() -> int:
    ok = True
    args = sys.argv[1:]
    if len(args) % 2:
        print("usage: s12_pilot_check.py <out> <source> [<out> <source> ...]")
        return 2
    for out, src in zip(args[0::2], args[1::2]):
        d, s = Path(out), Path(src)
        fo, fs = stat(d / "front"), stat(s / "front")
        nf = len(list((d / "front").glob("*.json")))
        hdr = json.loads((d / "run_header.json").read_text(encoding="utf-8"))
        seed = int(hdr["seed"])
        same = fo == fs and nf > 0
        ok &= same
        print(f"{d.name}: front {nf} trials, copy {fo[0]} files {fo[1]} B, source {fs[0]} files {fs[1]} B -> {'same' if same else 'DIFFERENT'}"
              f"  header through={hdr.get('through')} tag={hdr.get('tag')}")
        subs = sorted(p for p in d.iterdir() if p.is_dir() and p.name.endswith("_T0"))
        ok &= bool(subs)
        for sub in subs:
            lv = sub.name[:-3]
            js = sorted(sub.glob("*.json"))
            good = len(js) == nf and lv in WANT
            n_prefix = 0
            for j in js:
                m = {k: v for k, v in json.loads(j.read_text(encoding="utf-8")).items() if k not in SKIP}
                one = (m.get("point") == "T0" and m.get("level") == lv and m.get("rtc") == WANT.get(lv)
                       and m.get("env_seed") == seed + int(m.get("init_state", -10 ** 6)) and (d / "front" / j.name).exists())
                n_prefix += m.get("prefix_identical") is True
                good &= bool(one)
            good &= n_prefix == len(js)
            ok &= good
            print(f"  {sub.name:12s} json {len(js)}/{nf}  prefix_identical {n_prefix}/{len(js)}  rtc {json.dumps(WANT.get(lv))}  -> {'ok' if good else 'NG'}")
    print("CHECK OK" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
