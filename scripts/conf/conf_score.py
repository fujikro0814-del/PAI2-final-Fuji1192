"""conf_eval.py の記録を採点し、試行ごとの表 score.csv とまとめ summary.json を書く。CPU だけ。

  python scripts\\conf\\conf_score.py --exp MAIN     → outputs/conf/eval/MAIN/score.csv・summary.json

試行ごとの欄（窓は 60 s が主、30 s が副。1 試行の制限 time_limit_s は記録のもの）：
- success<w>：t_success ≤ w s（w = 30・60）。success_end は制限の中での成功
- established<w>・recovered<w>：失敗（誘発 P1・自然な失敗）が w s より前に確定した／確定し、かつ success<w>
- reopen_s：失敗で閉じた時刻（induce.info.t_closed）からグリッパの指令が開になるまで。closed_at_event はその時刻に閉じていたか
  （閉じていなければ開き直しの欄は空）
- reopen_est_s・reopen_censor_s：確定（t_established）から開き直すまで。開かなければ reopen_censor_s に打ち切りまでの時間（生存解析用）
- regrasp_s：開き直しから、次に閉じて目標が 2 cm 以上上がるまで
- n_grasp_miss・n_drop：掴み損ね・落下の回数（eval/failure_detect.py。成功の時刻と 60 s より後は見ない）。誘発や分岐点を決めた失敗は除く。
  末尾が _all の欄は全部の回数
- branch_at・prefix_identical：分岐点と、分岐点までの記録が基準ロールアウトと同じだったか
- plan_gap_*・yaw_gap_*・yaw_reverse・grip_disagree：誘発なしのフルロールアウトで、続くチャンクの重なりの計画の食い違い（plan_gaps）
- yaw_rel_deg：始めの手と物の向きの差を、物の対称の周期で折った値
summary.json は、モデル × 条件ごとの件数・割合・中央値と、開発用の確かめ（gates）。"""
import argparse
import collections
import contextlib
import csv
import json
import math
import pathlib
import statistics
import sys

import numpy as np

from recovla.common import config, provenance
from recovla.eval.failure_detect import detect_trial
from recovla.sim import frames

ROOT = provenance.ROOT
OUT = ROOT / "outputs" / "conf" / "eval"
WINDOWS = (30, 60)                                            # 採点の窓 [s]
PRIMARY = 60                                                  # 主の窓 [s]（確かめと検定に使う）
LIFT_M = 0.02
FIELDS = ("model", "cond", "seed", "target", "induce", "role", "branch_at", "prefix_identical", "time_limit_s",
          "success30", "success60", "success_end", "t_success", "fired", "established30", "established60", "t_fire",
          "t_closed", "t_established", "induce_reason", "recovered30", "recovered60", "closed_at_event", "reopen_s", "reopen_est_s", "reopen_censor_s", "reopen_inferences", "regrasp_s", "n_grasp_miss", "n_drop", "n_grasp_miss_all", "n_drop_all", "incomplete", "plan_gap_1.0s", "plan_gap_2.0s",
          "plan_gap_4.4s", "yaw_gap_1.0s", "yaw_gap_2.0s", "yaw_gap_4.4s", "yaw_reverse", "grip_disagree", "n_pairs",
          "yaw_rel_deg", "g1_violations", "world_stops", "wall_s")
PLAN_KEYS = ("plan_gap_1.0s", "plan_gap_2.0s", "plan_gap_4.4s", "yaw_gap_1.0s", "yaw_gap_2.0s", "yaw_gap_4.4s",
             "yaw_reverse", "grip_disagree")


def first_after(t, mask, t0):
    idx = np.flatnonzero((t > t0 + 1e-9) & mask)
    return float(t[idx[0]]) if idx.size else None


def trial_row(model: str, cond: str, meta: dict, arrays, rt: dict) -> dict:
    ind = meta.get("induce") or {}
    br = meta.get("branch") or {}
    row = {"model": model, "cond": cond, "seed": meta["seed"], "target": meta["target"], "induce": ind.get("kind"),
           "role": br.get("role", "full"), "branch_at": br.get("branch_at"), "prefix_identical": br.get("prefix_identical")}
    if "success" not in meta:                                     # 分岐しなかった種（失敗がない・誘発が発動しなかった）
        row.update(fired=ind.get("fired"), induce_reason=br.get("reason") or ind.get("reason"))
        return row
    ts = meta.get("t_success")
    row.update(time_limit_s=meta.get("time_limit_s", 60.0), success_end=ts is not None, t_success=ts,
               fired=ind.get("fired"), t_fire=ind.get("t_fire"), t_established=ind.get("t_established"),
               induce_reason=ind.get("reason"), g1_violations=meta["audit"]["g1"]["violations"],
               world_stops=meta["audit"]["g2"]["world_stops"], wall_s=meta.get("wall_s"))
    info = ind.get("info") or {}
    t_closed = info.get("t_closed")
    row["t_closed"] = t_closed
    t_event = t_closed
    for w in WINDOWS:
        row[f"success{w}"] = ts is not None and ts <= w + 1e-9
        est = bool(ind.get("established")) and ind.get("t_established") is not None and ind["t_established"] < w
        row[f"established{w}"] = est if ind.get("kind") else None
        row[f"recovered{w}"] = (est and row[f"success{w}"]) if ind.get("kind") else None
    t = np.asarray(arrays["sim_time"], float)
    closed = np.asarray(arrays["gripper_closed"], bool)
    ti = int(np.asarray(arrays["target"])[0])
    rise = np.asarray(arrays["cube_pos"], float)[:, ti, 2] - frames.CUBE_REST_Z
    if t_event is not None and ind.get("established"):
        k_ev = min(int(np.searchsorted(t, float(t_event) - 1e-9)), len(t) - 1)
        row["closed_at_event"] = bool(closed[k_ev])
    if t_event is not None and ind.get("established") and row["closed_at_event"]:
        t_open = first_after(t, ~closed, t_event)
        row["reopen_s"] = None if t_open is None else round(t_open - t_event, 3)
        t_est = ind.get("t_established")
        if t_est is not None:                                     # 確定から測る（生存解析用。開かなければ打ち切りまでの時間）
            t_stop = min(PRIMARY, float(t[-1]) if ts is None else min(ts, PRIMARY))
            opened = t_open is not None and t_open <= t_stop + 1e-9   # 打ち切りの後に開いたものは「起きた」にしない
            row["reopen_est_s"] = round(max(0.0, t_open - t_est), 3) if opened else None
            row["reopen_censor_s"] = None if opened else round(max(0.0, t_stop - t_est), 3)
        if t_open is not None:
            inf = rt.get("runtime", {}).get("inference") or []
            row["reopen_inferences"] = sum(1 for e in inf if t_event - 1e-9 <= (e.get("t_obs") or -1) < t_open)
            t_re = first_after(t, closed & (rise >= LIFT_M), t_open)
            row["regrasp_s"] = None if t_re is None else round(t_re - t_open, 3)
    ev = detect_trial(arrays, t_end=PRIMARY if ts is None else min(ts, PRIMARY))    # 制限が 90 s でも 60 s の窓で数える
    gm = [e for e in ev if e.kind == "grasp_miss"]
    drops = [e for e in ev if e.kind in ("drop_table", "drop_other")]
    row["n_grasp_miss_all"] = len(gm)                             # 誘発・分岐点の失敗も含めた全部の回数
    row["n_drop_all"] = len(drops)
    if t_closed is not None and ind.get("kind") == "P1":           # 誘発で閉じた掴み損ねは自然発生に数えない（P1 だけ）
        gm = [e for e in gm if abs(float(e.info.get("t_close", -1)) - float(t_closed)) > 0.3]
    elif t_closed is not None and ind.get("kind") == "NAT_GM":      # 分岐点を決めた自然な掴み損ねを除いた回数
        gm = [e for e in gm if abs(float(e.info.get("t_close", -1)) - float(t_closed)) > 0.3]
    row["n_grasp_miss"] = len(gm)
    if ind.get("kind") == "NAT_DROP" and info.get("t_detect") is not None:      # 分岐点を決めた自然な落下を除いた回数
        drops = [e for e in drops if abs(e.t - float(info["t_detect"])) > 0.3]
    row["n_drop"] = len(drops)
    return row


PLAN_ROWS = (10, 20, 44)                                      # 計画の揃いを比べる先の長さ（行 = 0.1 s。1.0・2.0・4.4 s）
YAW = config._load_file("conf_v1")["expert"]["yaw"]           # スクリプトのヨーの設定（物の対称の周期・閉じる前の向きの許容）
DRZ = 5                                                       # 行動の手先のヨーの成分（0.1 s あたりの回転 [rad]）


def plan_gaps(chunks: dict, k_end: int = None, yaw_tol_deg: float = None) -> dict:
    """続く 2 つのチャンクの重なりで、計画の食い違いを測る。
    チャンク i の行 r はステップ k_obs_i + r の行動なので、前のチャンクの同じステップの行は r + (k_obs_i − k_obs_{i−1})。
    - plan_gap_<m>：観測の時点から m 行先までの手先の変位（行動の xyz の和）の差の大きさ [m]。試行の中の対の中央値
    - yaw_gap_<m>：同じく m 行先までの手先のヨーの回転量（drz の和）の差 [deg]。対の中央値
    - yaw_reverse：重なり全体で、両方のチャンクがまだ yaw_tol_deg を超えて回す計画なのに、回す向き（符号）が逆の対の割合。
      物の対称で掴む向きが 2 通りある（立方体なら 90° ごと）とき、チャンクごとに右回り・左回りが入れ替わる乗り換えを数える。
      yaw_tol_deg の既定はスクリプトの「閉じる前の向きの許容」（expert.yaw.close_tol_deg）
    - grip_disagree：重なりの行のうち、グリッパの開閉（符号）が食い違う行の割合。対の平均
    k_end を渡すと、観測がそれより前の対だけ（成功・失敗の後は見ない）。"""
    tol = np.radians(float(YAW["close_tol_deg"] if yaw_tol_deg is None else yaw_tol_deg))
    post, k = np.asarray(chunks["post"], float), np.asarray(chunks["k_obs"], int)
    h = post.shape[1]
    gaps = {m: [] for m in PLAN_ROWS}
    ygaps = {m: [] for m in PLAN_ROWS}
    grip, rev = [], []
    for j in range(1, len(k)):
        sh = int(k[j] - k[j - 1])
        if sh <= 0 or sh >= h or (k_end is not None and k[j] >= k_end):
            continue
        cur, prev = post[j], post[j - 1]
        n = h - sh                                            # 重なりの行の数
        for m in PLAN_ROWS:
            if m <= n:
                gaps[m].append(float(np.linalg.norm(cur[:m, :3].sum(0) - prev[sh:sh + m, :3].sum(0))))
                ygaps[m].append(float(np.degrees(abs(cur[:m, DRZ].sum() - prev[sh:sh + m, DRZ].sum()))))
        grip.append(float(np.mean(np.sign(cur[:n, 6]) != np.sign(prev[sh:sh + n, 6]))))
        yc, yp = float(cur[:n, DRZ].sum()), float(prev[sh:sh + n, DRZ].sum())
        rev.append(abs(yc) > tol and abs(yp) > tol and yc * yp < 0)
    out = {f"plan_gap_{m / 10:.1f}s": (round(float(np.median(v)), 5) if v else None) for m, v in gaps.items()}
    out.update({f"yaw_gap_{m / 10:.1f}s": (round(float(np.median(v)), 3) if v else None) for m, v in ygaps.items()})
    out["yaw_reverse"] = round(float(np.mean(rev)), 4) if rev else None
    out["grip_disagree"] = round(float(np.mean(grip)), 4) if grip else None
    out["n_pairs"] = len(grip)
    return out


def yaw_rel_deg(arrays) -> float:
    """試行の始めの、手と目標の物の向きの差を物の対称の周期で折った値 [deg]（0 以上 周期未満）。
    周期の半分（立方体なら 45°）に近いほど、掴む向きが 2 通り同じくらいにもっともらしい（2 峰）。解析の部分集合に使う。"""
    from recovla.runtime.motion import quat_yaw
    ti = int(np.asarray(arrays["target"])[0])
    period = float(YAW["period_deg"])
    d = np.degrees(quat_yaw(np.asarray(arrays["cube_quat"])[0, ti]) - quat_yaw(np.asarray(arrays["ee_quat"])[0]))
    return round(float(d % period), 3)


def load_rows(exp_dir: pathlib.Path) -> list:
    rows = []
    for d in sorted(p for p in exp_dir.glob("*/*") if p.is_dir()):
        model, cond = d.parent.name, d.name
        for f in sorted(d.glob("*.json")):
            if f.name.endswith("_rt.json") or f.name.startswith("run_"):
                continue
            meta = json.loads(f.read_text(encoding="utf-8"))
            npz = f.with_suffix(".npz")
            arrays = dict(np.load(npz)) if npz.is_file() and npz.stat().st_size > 100 and "success" in meta else None
            rtp = f.with_name(f.stem + "_rt.json")
            rt = json.loads(rtp.read_text(encoding="utf-8")) if arrays is not None and rtp.is_file() else {}
            if arrays is None and "success" in meta:              # 成否の記録はあるのに状態の記録が欠けた試行は、落とさず不完全として残す
                rows.append({"model": model, "cond": cond, "seed": meta.get("seed"), "target": meta.get("target"),
                             "induce": (meta.get("induce") or {}).get("kind"), "role": (meta.get("branch") or {}).get("role", "full"),
                             "incomplete": True})
                continue
            row = trial_row(model, cond, meta, arrays, rt) if arrays is not None else trial_row(model, cond, meta, None, {})
            chp = f.with_name(f.stem + "_chunks.npz")
            if arrays is not None:
                row["yaw_rel_deg"] = yaw_rel_deg(arrays)
            if arrays is not None and chp.is_file() and not (meta.get("induce") or {}).get("kind"):
                ts = meta.get("t_success")                    # 誘発なしの試行だけ（誘発の後の計画は別の指標）。成功の後は見ない
                row.update(plan_gaps(dict(np.load(chp)), None if ts is None else int(ts / 0.1)))
            rows.append(row)
    return rows


def _med(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(statistics.median(x), 3) if x else None


def km_median(pairs):
    """Kaplan–Meier の中央値。pairs は (起きた時間 or None, 打ち切りの時間 or None)。生存が 0.5 を割らなければ None。"""
    obs = [(float(e), 1) for e, c in pairs if e is not None] + [(float(c), 0) for e, c in pairs if e is None and c is not None]
    s = 1.0
    for t in sorted({t for t, d in obs if d}):
        at_risk = sum(1 for u, _ in obs if u >= t)
        s *= 1 - sum(1 for u, d in obs if d and u == t) / at_risk if at_risk else 1
        if s <= 0.5:
            return round(t, 3)
    return None


def _rate(num, den):
    return {"k": num, "n": den, "p": round(num / den, 4) if den else None}


def summarize(rows: list) -> dict:
    """モデル/条件ごとにまとめる。失敗の種類（induce）のある試行は モデル/条件/<種類> に分ける（P1 の分岐ロールアウトの naive と誘発なしの naive は同じ置き場所に入るため）。"""
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["model"], r["cond"] + (f"/{r['induce']}" if r.get("induce") else ""))].append(r)
    out = {}
    for (model, cond), rs in sorted(cells.items()):
        ran = [r for r in rs if r.get("success30") is not None]
        s = {"trials": len(rs), "ran": len(ran), "time_limit_s": sorted({r.get("time_limit_s") for r in ran}),
             **{f"success{w}": _rate(sum(r[f"success{w}"] for r in ran), len(ran)) for w in WINDOWS},
             "success_end": _rate(sum(r["success_end"] for r in ran), len(ran)),
             "g1_violations": sum(r.get("g1_violations") or 0 for r in ran),
             "world_stops": sum(r.get("world_stops") or 0 for r in ran),
             "grasp_miss_per_trial": round(sum(r["n_grasp_miss"] for r in ran) / len(ran), 3) if ran else None,
             "drop_per_trial": round(sum(r["n_drop"] for r in ran) / len(ran), 3) if ran else None,
             "wall_s_median": _med([r.get("wall_s") for r in ran])}
        if any(r.get("n_pairs") for r in ran):
            s.update({k: _med([r.get(k) for r in ran]) for k in PLAN_KEYS})
        ind = [r for r in rs if r.get("induce")]
        if ind:
            s["fired"] = _rate(sum(bool(r.get("fired")) for r in ind), len(ind))
            for w in WINDOWS:
                ew = [r for r in ran if r.get(f"established{w}")]
                s[f"established{w}"] = _rate(len(ew), len(ind))
                s[f"recovered{w}"] = _rate(sum(r[f"recovered{w}"] for r in ew), len(ew))
            not_closed = sum(1 for r in ran if r.get(f"established{PRIMARY}") and r.get("closed_at_event") is False)
            est = [r for r in ran if r.get(f"established{PRIMARY}") and r.get("closed_at_event") is not False]
            s.update(not_closed_at_event=not_closed,
                     reopen_s_median=_med([r.get("reopen_s") for r in est]),
                     reopen_never=sum(1 for r in est if r.get("reopen_s") is None),
                     reopen_est_km_median=km_median([(r.get("reopen_est_s"), r.get("reopen_censor_s")) for r in est]),
                     regrasp_s_median=_med([r.get("regrasp_s") for r in est]),
                     prefix_identical=_rate(sum(r.get("prefix_identical") is True for r in rs if r["role"] == "branch"),
                                            sum(1 for r in rs if r["role"] == "branch" and r.get("prefix_identical") is not None)))
        out[f"{model}/{cond}"] = s
    return out


def gates(summary: dict) -> dict:
    """開発用の確かめ（主の窓で見る）：confR の誘発なしの成功率が Rreal 以上か（gate2）、naive の失敗の確定率が 60 % 以上か（gate3）、
    naive の回復率が 95 % 以下か（ceiling）。数が揃っていない項目は None。"""
    g = {}
    sk, ek, rk = f"success{PRIMARY}", f"established{PRIMARY}", f"recovered{PRIMARY}"
    nat = {k: v for k, v in summary.items() if k.endswith("/naive") and "fired" not in v}
    ref = nat.get("Rreal/naive")
    for k, v in nat.items():
        if k.startswith("confR") and ref:
            g[f"gate2 {k} >= Rreal"] = {"conf": v[sk], "Rreal": ref[sk],
                                        "pass": v[sk]["p"] is not None and v[sk]["p"] >= ref[sk]["p"]}
    for k, v in summary.items():
        if ek in v and k.split("/")[1].startswith("naive"):
            g[f"gate3 {k} established >= 60%"] = {ek: v[ek], "pass": (v[ek]["p"] or 0) >= 0.60}
            g[f"ceiling {k} recovery <= 95%"] = {rk: v[rk], "pass": v[rk]["p"] is not None and v[rk]["p"] <= 0.95}
    return g


def main(argv=None) -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", required=True)
    ap.add_argument("--quiet", action="store_true", help="結果を画面に出さない（ファイルには書く）")
    a = ap.parse_args(argv)
    d = OUT / a.exp
    rows = load_rows(d)
    with open(d / "score.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})
    summary = summarize([r for r in rows if not r.get("incomplete")])
    out = {"exp": a.exp, "n_rows": len(rows), "n_incomplete": sum(1 for r in rows if r.get("incomplete")),
           "summary": summary, "gates": gates(summary), "provenance": provenance.record()}
    (d / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8", newline="\n")
    if not a.quiet:                                               # --quiet：結果は画面に出さず、件数だけ出す
        print(json.dumps({"summary": summary, "gates": out["gates"]}, ensure_ascii=False, indent=1, default=str))
    else:
        print(f"rows {len(rows)} incomplete {out['n_incomplete']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
