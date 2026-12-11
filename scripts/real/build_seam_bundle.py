"""実機で再生する指令（export_seam_replay.py の書き出し）を、実機を動かす Linux の計算機へ渡す一式にまとめる。
以前の再生試験の実機の側の道具（robot_test.sh・a8_precheck.py）がそのまま読める manifest にする。

  python scripts\\real\\build_seam_bundle.py [<書き出しのフォルダ>]    既定は outputs/real/seam_v1 → outputs/real/seam_v1_bundle/ と seam_v1_bundle.zip

- manifest.json の trials（以前の再生試験と同じ欄：name・exported・csv・csv_sha256・start_q_real・stream_s・check.ratio_max_all）を流す順に並べる。
  流す順：初期状態は書き出しの順、設定の順は初期状態ごとに 1 つずつずらす（0 番目 naive→ZEROSb5→E10b5、1 番目 ZEROSb5→E10b5→naive …）。
  時間とともに実機の状態が変わっても、設定の差に偏りが出ないようにするため。
- 一式：各記録の <名前>.csv・_gripper.csv・_seams.csv、manifest.json、SHA256SUMS、README.txt（実機での流し方）、replay_format.md（列の決まり）、
  seam_real_analysis.py・seam_envelope.py（解析のスクリプト）。"""
import hashlib
import json
import pathlib
import shutil
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs" / "real" / "seam_v1"
DST = ROOT / "outputs" / "real" / "seam_v1_bundle"
FORMAT_DOC = pathlib.Path(r"C:\PAI\wt_real\docs\real\replay_format.md")
CONDS = ["naive", "ZEROSb5", "E10b5"]

README = """実機の指令列の再生：チャンク境界の不連続の実機での影響（2026-11-24、Windows 側から）

中身は A8（台本の再生）と同じ形です。replay_a8.cpp・robot_test.sh・a8_precheck.py・a8_summary.py をそのまま使えます。
違うのは置き場所と本の数だけです。

1. この一式を ~/Desktop/pandatest/replay/seam_v1/ に置き（zip の中のフォルダ名も seam_v1）、sha256sum -c SHA256SUMS で確かめる。
2. robot_test.sh の a8・a8all の RDIR の case に seam) RDIR=$DIR/replay/seam_v1 ;; を足す。
   a8_precheck.py の DIRS に 'seam': '/home/<ユーザー名>/Desktop/pandatest/replay/seam_v1' を足す。ほかは変えない。
3. 流す前の確かめ：python3 -I bin/a8_precheck.py seam --all（指先の最低の高さ・q1 の範囲・可動域）。
4. 最初の 1 本は停止ボタンに指をかけて：robot_test.sh a8 seam <manifest の trials の 1 本目の名前>
   エラーがなければ残りを：robot_test.sh a8all seam（manifest の順、終わった本は飛ばす、失敗したら止まる）。
5. 記録は logs/a8_seam_<名前>_<日時>/（arm.csv・gripper.csv・gripper_events.csv・meta.json・summary.json）。
   全部を zip にして Windows 側へ返す。止まった本を流し直したときは、両方の記録を残す。

条件（名前の最後）：naive＝ガイダンスなし、ZEROSb5＝推論遅延区間のみ、E10b5＝範囲 10 行（1.0 s）。
本は 10 の初期状態 × 3 条件 ＝ 30 本、1 本 約 13〜20 秒（開始姿勢への移動は別）。立方体は置かない（グリッパーは空振り）。
加減速の強さは A8 の通常の版と同じ（制限層は関節の加速度・躍度の上限の 0.99 倍まで使う）。
指先は台座の面から約 2 cm まで下りるので、扇形の範囲の台座の面の高さに物がないことを確かめてから流す。
"""


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    global SRC, DST
    if len(sys.argv) > 1:                                 # 引数があれば、その書き出しのフォルダ（例 outputs/real/seam_v1_r135）をまとめる
        SRC = pathlib.Path(sys.argv[1]).resolve()
        DST = SRC.with_name(SRC.name + "_bundle")
    mf = json.loads((SRC / "manifest.json").read_text(encoding="utf-8"))
    ents = mf["entries"]
    states = []
    for e in ents:
        st = (e["policy"], e["seed"], e["target"])
        if st not in states:
            states.append(st)
    by = {(e["policy"], e["seed"], e["target"], e["cond"]): e for e in ents}
    order = []
    for j, st in enumerate(states):
        conds = CONDS[j % 3:] + CONDS[:j % 3]
        for c in conds:
            if (*st, c) not in by:
                raise SystemExit(f"{st} {c} がない")
            order.append(by[(*st, c)])
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    trials = []
    for e in order:
        for suf in (".csv", "_gripper.csv", "_seams.csv"):
            shutil.copy2(SRC / f"{e['name']}{suf}", DST / f"{e['name']}{suf}")
        if sha(DST / f"{e['name']}.csv") != e["csv_sha256"]:
            raise SystemExit(f"{e['name']}.csv の sha256 が manifest と違う")
        chk = dict(e["check"])
        chk["ratio_max_all"] = {k: max(v) for k, v in chk["ratio_max"].items()}
        trials.append({"name": e["name"], "exported": True, "csv": f"{e['name']}.csv", "csv_sha256": e["csv_sha256"],
                       "gripper_csv": f"{e['name']}_gripper.csv", "seams_csv": f"{e['name']}_seams.csv",
                       "start_q_real": e["start_q_real"], "stream_s": e["duration_s"], "check": chk,
                       "ee_z_cmd_range_m": e["ee_z_cmd_range_m"], "policy": e["policy"], "seed": e["seed"],
                       "target": e["target"], "cond": e["cond"]})
    out = {"kind": SRC.name, "q1_shift_deg": mf.get("q1_shift_deg"), "q1_range": mf.get("q1_range"), "created_export": mf["created"], "export_script_sha256": mf["script_sha256"],
           "run_order": "初期状態は書き出しの順、条件の順は初期状態ごとに回す", "trials": trials, "export_manifest": mf}
    (DST / "manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    (DST / "README.txt").write_text(README, encoding="utf-8", newline="\n")
    shutil.copy2(FORMAT_DOC, DST / "replay_format.md")
    shutil.copy2(ROOT / "scripts" / "real" / "seam_real_analysis.py", DST / "seam_real_analysis.py")
    shutil.copy2(ROOT / "scripts" / "real" / "seam_envelope.py", DST / "seam_envelope.py")
    files = sorted(p for p in DST.iterdir() if p.is_file())
    (DST / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files), encoding="utf-8", newline="\n")
    zp = DST.with_suffix(".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(DST.iterdir()):
            z.write(p, f"seam_v1/{p.name}")
    print(f"trials {len(trials)}  files {len(files) + 1}  zip {zp.stat().st_size / 1e6:.1f} MB  sha256 {sha(zp)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
