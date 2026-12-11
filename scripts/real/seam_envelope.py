"""実機で再生する指令（outputs/real/seam_v1）でロボットが通る範囲を求める：肘・手首・フランジ・手先の方角、台座からの水平の距離の最大、高さの最小
（周りの壁や物と当たらないかの確かめ用）。numpy だけで動く。

- 点：関節 4 の原点（肘）、関節 6 の原点（手首）、フランジ、手先（O_T_EE、フランジから 0.1034 m）。順運動学は Panda の DH パラメータ
  （Craig の決まり。以前の再生試験の確かめの道具 a8_precheck.py と同じ）。指令の列は 10 行ごとに読む。
- 方角は台座の座標の x 軸から反時計回りの角度 [deg]（q1 と同じ向き）。--extra-shift-deg を渡すと、まとめの q1 と方角を
  その角度だけずらして出す（作業座標をさらに回したときの値）。
まとめを表示し、--out を渡すと記録ごとの値も json に書く。

  python scripts\\real\\seam_envelope.py --replay outputs\\real\\seam_v1 [--extra-shift-deg -7] [--out <json>]"""
import argparse
import csv
import json
import math
import pathlib

import numpy as np

A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
D = [0.333, 0, 0.316, 0, 0.384, 0, 0]
AL = [0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2]


def dh(a, d, al, th):
    ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def points(q) -> dict:
    T = np.eye(4)
    out = {}
    for i in range(7):
        T = T @ dh(A[i], D[i], AL[i], q[i])
        if i == 3:
            out["elbow"] = T[:3, 3].copy()
        if i == 5:
            out["wrist"] = T[:3, 3].copy()
    T = T @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.107], [0, 0, 0, 1]])
    out["flange"] = T[:3, 3].copy()
    out["ee"] = (T @ np.array([0, 0, 0.1034, 1]))[:3]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--extra-shift-deg", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rd = pathlib.Path(a.replay)
    mf = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    ents = mf.get("entries") or mf.get("trials")
    agg = {}
    per = []
    for e in ents:
        with open(rd / f"{e['name']}.csv", newline="", encoding="utf-8") as f:
            r = csv.reader(f)
            head = next(r)
            ix = [head.index(f"q_cmd{i}") for i in range(7)]
            qs = [[float(x[j]) for j in ix] for k, x in enumerate(r) if k % 10 == 0]
        rec = {"name": e["name"]}
        q1 = np.array([q[0] for q in qs])
        rec["q1_deg"] = [round(math.degrees(q1.min()), 1), round(math.degrees(q1.max()), 1)]
        for nm in ("elbow", "wrist", "flange", "ee"):
            P = np.array([points(q)[nm] for q in qs])
            az = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
            rad = np.hypot(P[:, 0], P[:, 1])
            rec[nm] = {"az_deg": [round(float(az.min()), 1), round(float(az.max()), 1)], "r_max_m": round(float(rad.max()), 3),
                       "z_min_m": round(float(P[:, 2].min()), 3)}
            g = agg.setdefault(nm, {"az": [999, -999], "r": 0, "z": 9})
            g["az"] = [min(g["az"][0], az.min()), max(g["az"][1], az.max())]
            g["r"], g["z"] = max(g["r"], rad.max()), min(g["z"], P[:, 2].min())
        g = agg.setdefault("q1", {"deg": [999, -999]})
        g["deg"] = [min(g["deg"][0], rec["q1_deg"][0]), max(g["deg"][1], rec["q1_deg"][1])]
        per.append(rec)
    s = a.extra_shift_deg
    summary = {"q1_deg": [round(v + s, 1) for v in agg["q1"]["deg"]], "extra_shift_deg": s}
    for nm in ("elbow", "wrist", "flange", "ee"):
        g = agg[nm]
        summary[nm] = {"az_deg": [round(g["az"][0] + s, 1), round(g["az"][1] + s, 1)], "r_max_m": round(float(g["r"]), 3),
                       "z_min_m": round(float(g["z"]), 3)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps({"summary": summary, "per_run": per}, ensure_ascii=False, indent=1),
                                       encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
