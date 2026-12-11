"""フルロールアウトの成功率と失敗の回数を、ガイダンスの設定ごとに同じ初期状態の組で比べる。

読む記録：conf_eval.py full --latency measured（誘発なし、s = 8、制限 90 s）。方策 confR1000hv2〜confR1004hv2 × 種 302000〜302019 × 3 色 ＝ 各設定 300 試行。
  --exp（既定 S7）：H＝H44b5（グリッパのみ重複区間全体）、R＝R44b5（並進・回転のみ重複区間全体）、D＝E10Lb10（LeRobot 既定）、
  T＝T44b5・Q＝Q44b5（並進だけ・回転だけを重複区間全体でガイドする）。
  --ref-exp（既定 MAIN）：base＝ガイダンスなし、Z＝ZEROSb5（遅延区間のみ）、E10・E20＝E10b5・E20b5（範囲 10・20）、main＝E44b5（重複区間全体）。
量（試行ごと。開始から min(成功の時刻, 60 s) まで、failure_detect.detect_trial）：成功、把持の失敗 1 回以上・5 回以上、落下 1 回以上、
  最初の閉鎖での把持の失敗、持ち上げ（目標が 2 cm 以上上がった）、チャンク境界での並進の速度の跳び（_rt.json の行動から）。
組の差は Newcombe の 95 % 区間と McNemar の正確検定（両側）。family_S7 の 4 つの比べ（把持の失敗：main と H・Z と R・base と D、
落下：Z と H）は Holm 法で調整する。記録の欠け・監査の違反の試行は、その設定を含む比べからだけ除く。
control は、--exp で実行し直した ZEROSb5・E44b5（種 302000・302001）の記録が --ref-exp の記録と全欄で一致するかを数える。
成功率は describe.rate、組の差は describe.paired（例 H_minus_main）にある。

  python scripts\\conf\\s7_analysis.py --counts-only   件数・除外・再現の確かめだけ出す
  python scripts\\conf\\s7_analysis.py                 解析して outputs/conf/eval/S7/s7_analysis.json に書く"""
from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import main_analysis as MA  # noqa: E402
from recovla.common import config as _config  # noqa: E402

_CFG = _config.load()
CUBE_REST_Z = float(_CFG["sim"]["table_top_z"]) + float(_CFG["scene"]["cube_size"]) / 2.0     # frames.py と同じ式
try:                                                 # 解析の環境には mujoco がないので、failure_detect が使う定数だけを入れる
    from recovla.sim import frames as _frames  # noqa: F401
except Exception:                                    # noqa: BLE001
    _fr = types.ModuleType("recovla.sim.frames")
    _fr.CUBE_REST_Z = CUBE_REST_Z
    sys.modules["recovla.sim.frames"] = _fr
from recovla.eval.failure_detect import detect_trial  # noqa: E402

R_MODELS = tuple(f"confR{s}hv2" for s in range(1000, 1005))
SEEDS = tuple(str(s) for s in range(302000, 302020))
NEW = {"H": "H44b5_measured", "R": "R44b5_measured", "D": "E10Lb10_measured", "T": "T44b5_measured", "Q": "Q44b5_measured"}
REF = {"base": "naive_measured", "Z": "ZEROSb5_measured", "E10": "E10b5_measured", "E20": "E20b5_measured", "main": "E44b5_measured"}
CTRL = ("ZEROSb5_measured", "E44b5_measured")
CTRL_SEEDS = ("302000", "302001")
ORDER = ("base", "Z", "E10", "E20", "main", "D", "H", "R", "T", "Q")
EVENTS = ("success", "gm", "gm5", "drop", "first_close", "lifted")
WINDOW_S = 60.0
LIFT_M = 0.02                                        # conf_score.py の LIFT_M
SEAM_BIG = 0.10                                      # m/s。大きな跳びのしきい値（記述用）
ALPHA = 0.05
FAMILY = {"S7a": ("gm", "main", "H", "less"), "S7b": ("gm", "Z", "R", "more"),
          "S7c": ("drop", "Z", "H", "less"), "S7d": ("gm", "base", "D", "more")}     # (量, 相手の条件 x, 条件 y, x と比べた y の向き)


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def audit_ok(meta) -> bool:
    try:
        return int(meta["audit"]["g1"]["violations"]) == 0 and int(meta["audit"]["g2"]["world_stops"]) == 0
    except (KeyError, TypeError, ValueError):
        return False


def wilson(k, n, z=1.959963984540054):
    if not n:
        return None
    p, den = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def seams(rt) -> dict:
    """チャンク境界での並進の速度の跳び |v_k − v_{k−1}|（v = a[:3] / 0.1 s）。返り値は境界とそれ以外の跳びの列（保持の行動とチャンクのない行動は除く）。"""
    acts = rt["runtime"]["actions"]
    a = np.array([x["a"] for x in acts], float)
    ch = [x["chunk"] for x in acts]
    live = np.array([c is not None and not x["held"] for c, x in zip(ch, acts)])
    if len(a) < 2:
        return {"seam": np.zeros(0), "else": np.zeros(0)}
    v = a[:, :3] / 0.1
    jump = np.linalg.norm(v[1:] - v[:-1], axis=1)
    ok = live[1:] & live[:-1]
    sm = np.array([ch[k] != ch[k - 1] for k in range(1, len(ch))]) & ok
    return {"seam": jump[sm], "else": jump[ok & ~sm]}


def measure(d: Path, seed: str, target: str, with_outcomes: bool) -> dict:
    """1 試行の量を返す。記録の有無と監査は常に、成否にかかわる量は with_outcomes のときだけ読む。"""
    meta = read_json(d / f"{seed}_{target}.json")
    npz = d / f"{seed}_{target}.npz"
    rt = d / f"{seed}_{target}_rt.json"
    if meta is None or "success" not in meta or not npz.is_file() or not rt.is_file():
        return {"state": "missing"}
    if not audit_ok(meta):
        return {"state": "audit"}
    if not with_outcomes:
        return {"state": "ok"}
    with np.load(npz) as z:
        x = {k: z[k] for k in z.files}
    ts = meta.get("t_success")
    t_end = WINDOW_S if ts is None else min(ts, WINDOW_S)
    ev = detect_trial(x, t_end=t_end)
    gm = [e for e in ev if e.kind == "grasp_miss"]
    n_drop = sum(e.kind in ("drop_table", "drop_other") for e in ev)
    t = np.asarray(x["sim_time"], float)
    cl = np.asarray(x["gripper_closed"], bool)
    first_close = False
    if gm:
        t_c = float(gm[0].info["t_close"])
        onsets = [k for k in range(1, len(t)) if cl[k] and not cl[k - 1]]
        first_close = sum(1 for k in onsets if t[k] <= t_c + 1e-9) == 1
    ti = int(x["target"][0])
    rise = np.asarray(x["cube_pos"], float)[:, ti, 2] - CUBE_REST_Z
    success = ts is not None and ts <= WINDOW_S + 1e-9
    sj = seams(read_json(rt))
    return {"state": "ok", "success": bool(success), "gm": len(gm) >= 1, "gm5": len(gm) >= 5, "drop": n_drop >= 1,
            "first_close": bool(first_close), "lifted": bool((rise[t <= t_end + 1e-9] >= LIFT_M).any()),
            "n_gm": len(gm), "n_drop": int(n_drop), "t_success": ts if success else None,
            "seam": sj["seam"], "seam_else": sj["else"]}


def compare(rows, ev: str, x: str, y: str, keys=None) -> dict:
    """同じ試行の条件 x と条件 y の「起きた」を組で比べる（差は y − x）。どちらかが欠けた試行は除く。"""
    ks = [k for k in (keys if keys is not None else rows) if rows[k].get(x, {}).get("state") == "ok" and rows[k].get(y, {}).get("state") == "ok"]
    a = sum(rows[k][x][ev] and rows[k][y][ev] for k in ks)
    b = sum(rows[k][x][ev] and not rows[k][y][ev] for k in ks)
    c = sum(rows[k][y][ev] and not rows[k][x][ev] for k in ks)
    d = len(ks) - a - b - c
    ci = MA.newcombe_paired(a, b, c, d) if ks else None
    return {"n": len(ks), f"only_{x}": b, f"only_{y}": c, "diff_pt": 100.0 * (c - b) / len(ks) if ks else None,
            "ci95_pt": [100.0 * ci[1], 100.0 * ci[2]] if ci else None, "mcnemar_p": MA.mcnemar(b, c) if ks else None}


def rate(rows, arm: str, ev: str, keys=None, denom: str = None) -> dict:
    ks = [k for k in (keys if keys is not None else rows) if rows[k].get(arm, {}).get("state") == "ok"]
    if denom:
        ks = [k for k in ks if rows[k][arm][denom]]
    n = len(ks)
    k_ = sum(bool(rows[k][arm][ev]) for k in ks)
    return {"k": k_, "n": n, "p": k_ / n if n else None, "wilson95": wilson(k_, n)}


def verdict(cmp, x, y, direction, rej) -> str:
    if cmp["mcnemar_p"] is None:
        return "判定不能"
    if not rej:
        return "支持されない"
    more = cmp[f"only_{y}"] > cmp[f"only_{x}"]
    return "支持" if more == (direction == "more") else "支持されない（逆向き）"


def seam_stats(rows, arm: str) -> dict:
    ks = [k for k in rows if rows[k].get(arm, {}).get("state") == "ok"]
    if not ks:
        return {}
    s = np.concatenate([rows[k][arm]["seam"] for k in ks])
    e = np.concatenate([rows[k][arm]["seam_else"] for k in ks])
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else None      # noqa: E731
    big = sum(bool((rows[k][arm]["seam"] > SEAM_BIG).any()) for k in ks)
    return {"n_seams": int(s.size), "p50": q(s, 50), "p90": q(s, 90), "p99": q(s, 99), "else_p50": q(e, 50), "else_p90": q(e, 90),
            "else_p99": q(e, 99), "trials_with_big": {"k": big, "n": len(ks), "p": big / len(ks), "wilson95": wilson(big, len(ks))}}


def control_check(exp: str, ref_exp: str) -> dict:
    """再現の確かめ：--exp で実行し直した既存の設定（CTRL）の npz が、--ref-exp の記録と全欄で一致するか（方策ごとの件数）。"""
    out = {}
    for m in R_MODELS:
        same = diff = missing = 0
        for cond in CTRL:
            for seed in CTRL_SEEDS:
                for tgt in ("red", "green", "blue"):
                    for suf in (".npz", "_chunks.npz"):
                        a, b = MA.EVAL / exp / m / cond / f"{seed}_{tgt}{suf}", MA.EVAL / ref_exp / m / cond / f"{seed}_{tgt}{suf}"
                        if not a.is_file() or not b.is_file():
                            missing += 1
                            continue
                        with np.load(a) as za, np.load(b) as zb:
                            ok = set(za.files) == set(zb.files) and all(
                                za[k].shape == zb[k].shape and np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f")
                                for k in za.files)
                        same += ok
                        diff += not ok
        out[m] = {"identical": int(same), "different": int(diff), "missing": int(missing)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts-only", action="store_true")
    ap.add_argument("--exp", default="S7", help="新しい条件の記録の置き場所（outputs/conf/eval の下。試しは S7SMOKE）")
    ap.add_argument("--ref-exp", default="MAIN", help="既存の条件の記録の置き場所（outputs/conf/eval の下）")
    ap.add_argument("--out", default="", help="出力の json（既定は outputs/conf/eval/<exp>/s7_analysis.json）")
    a = ap.parse_args()
    full = not a.counts_only
    keys = [(m, s, t) for m in R_MODELS for s in SEEDS for t in ("red", "green", "blue")]
    rows = {k: {} for k in keys}
    for arm, cond in NEW.items():
        for k in keys:
            rows[k][arm] = measure(MA.EVAL / a.exp / k[0] / cond, k[1], k[2], full)
    for arm, cond in REF.items():                    # 既存の設定も、数え方をそろえるため記録から同じ関数で数える
        for k in keys:
            rows[k][arm] = measure(MA.EVAL / a.ref_exp / k[0] / cond, k[1], k[2], True)
    S = MA.load_scores(a.ref_exp)
    mism = 0
    for arm, cond in REF.items():                    # 既存の設定：score.csv の値と一致するか
        for k in keys:
            r, v = S.get(k, {}).get(cond), rows[k][arm]
            if r is None or v["state"] != "ok":
                continue
            if (int(float(r["n_grasp_miss_all"])) != v["n_gm"] or int(float(r["n_drop_all"])) != v["n_drop"]
                    or MA.boolv(r["success60"]) != v["success"]):
                mism += 1
    counts = {arm: {m: {st: sum(rows[k][arm]["state"] == st for k in keys if k[0] == m) for st in ("ok", "missing", "audit")}
                    for m in R_MODELS} for arm in ORDER}
    arms_run = [arm for arm in NEW if any(rows[k][arm]["state"] != "missing" for k in keys)]
    res = {"script": "s7_analysis.py", "exp": a.exp, "ref_exp": a.ref_exp, "trials_per_arm": len(keys), "counts": counts,
           "new_arms_with_records": arms_run, "ref_mismatch_vs_score_csv": mism, "control": control_check(a.exp, a.ref_exp)}
    if a.counts_only:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0
    fam = {h: compare(rows, ev, x, y) for h, (ev, x, y, _) in FAMILY.items()}
    if any(v["mcnemar_p"] is None for v in fam.values()):
        raise SystemExit(f"検定の p が欠けた: {fam}")
    ps = {h: v["mcnemar_p"] for h, v in fam.items()}
    rej = MA.holm(ps, ALPHA)
    for h, (ev, x, y, direction) in FAMILY.items():
        fam[h].update(event=ev, verdict=verdict(fam[h], x, y, direction, rej[h]), holm_threshold=MA.holm_threshold(ps, ALPHA, h))
    res["family_S7"] = {**fam, "holm_0.05": rej}
    arms = [arm for arm in ORDER if arm in REF or arm in arms_run]
    des = {"rate": {arm: {ev: rate(rows, arm, ev) for ev in EVENTS} for arm in arms},
           "drop_among_lifted": {arm: rate(rows, arm, "drop", denom="lifted") for arm in arms},
           "t_success_clean_median_s": {}, "seam": {arm: seam_stats(rows, arm) for arm in arms},
           "by_model": {m: {arm: {ev: rate(rows, arm, ev, keys=[k for k in keys if k[0] == m]) for ev in ("success", "gm", "drop")}
                            for arm in arms} for m in R_MODELS}}
    for arm in arms:
        ts = [rows[k][arm]["t_success"] for k in keys if rows[k][arm]["state"] == "ok" and rows[k][arm]["success"]
              and not rows[k][arm]["gm"] and not rows[k][arm]["drop"]]
        des["t_success_clean_median_s"][arm] = float(np.median(ts)) if ts else None
    pairs = [("Z", "H"), ("main", "H"), ("main", "R"), ("Z", "R"), ("base", "D"), ("E10", "D"), ("base", "H"), ("base", "R")]
    pairs += [(x, y) for y in ("T", "Q") if y in arms_run for x in ("Z", "R", "main")]
    des["paired"] = {f"{y}_minus_{x}": {ev: compare(rows, ev, x, y) for ev in ("success", "gm", "gm5", "drop", "first_close")}
                     for x, y in pairs if y in arms}
    hz = des["paired"].get("H_minus_Z")
    if hz:
        des["H_vs_Z_within_5pt"] = {ev: bool(hz[ev]["ci95_pt"] and -5.0 <= hz[ev]["ci95_pt"][0] and hz[ev]["ci95_pt"][1] <= 5.0)
                                    for ev in ("success", "gm")}
    des["two_by_two"] = {ev: {"arm_short_grip_short": des["rate"]["Z"][ev], "arm_short_grip_long": des["rate"].get("H", {}).get(ev),
                              "arm_long_grip_short": des["rate"].get("R", {}).get(ev), "arm_long_grip_long": des["rate"]["main"][ev]}
                         for ev in ("gm", "first_close", "drop", "success")}
    res["describe"] = des
    out = Path(a.out) if a.out else MA.EVAL / a.exp / "s7_analysis.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("counts", "control", "ref_mismatch_vs_score_csv", "family_S7")}, ensure_ascii=False,
                     indent=1, default=float)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
