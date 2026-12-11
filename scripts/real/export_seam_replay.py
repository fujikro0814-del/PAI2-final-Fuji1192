"""別の操作課題（MuJoCo の立方体の箱入れ）のフルロールアウトの指令を、実機の Franka Panda で開ループに再生する 1 kHz の関節位置の指令に書き出す。

outputs/conf/eval/MAIN の記録（5 方策 R1000〜R1004、実測の推論時間で実行した試行）を、記録した行動チャンク（_chunks.npz の post）の
再生だけで回し直し（方策は呼ばない）、制限の処理（src/recovla/runtime/limiter.py。libfranka の limitRate と同じ式）が物理の 1 ステップごとに
出す 2 つの指令（シミュレーションのロボットの模型の遅れが入る前の値）を、以前の再生試験と同じ形式で書き出す。試行の後は止まるまで減速し、
さらに 0.2 s 止める（tail）。推論時間の乱数は試行の種から引くので再生は元と同じになり、状態の記録（.npz）の全欄が元と一致することを確かめる（reproduced）。
選び方：設定はガイダンスなし（naive）・遅延区間のみ（ZEROSb5）・範囲 10（E10b5）。試行の並びで 3 設定とも成功した初期状態を、前から方策ごとに
PER_POLICY 個選ぶ（成否だけを見て、チャンク境界の不連続の大きさは見ない。成功に限るのは、失敗の後の掴み直しなどの低く速い動きを実機で流さないため）。
再生が元と一致しないか、実機に流せる指令かの確かめ（check_stream）に外れた初期状態は、3 設定とも除いて次へ進む（理由は manifest に書く）。

書くもの：outputs/real/seam_v1/<名前>.csv（1 kHz の指令とシミュレーションの状態）・<名前>_gripper.csv・<名前>_seams.csv（チャンク境界の時刻）・
manifest.json。<名前> は <方策>_<種>_<色>_<設定>（例 R1000_302000_blue_ZEROSb5）。

  python scripts\\real\\export_seam_replay.py --select                    選ぶ初期状態の候補の一覧だけ（シミュレーションは回さない）
  python scripts\\real\\export_seam_replay.py --only R1000:302000:blue    指定した初期状態だけ（manifest は manifest_only.json）
  python scripts\\real\\export_seam_replay.py                             選んだ全部を書き出す"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import pathlib
import sys
import time
import types

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "conf"))

DT = 1e-3
Q1_SHIFT = -math.radians(130.0)
F_T_EE_Z = 0.1034
MAX_VEL = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
MAX_ACC = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])
MAX_JERK = np.array([7500.0, 3750.0, 5000.0, 6250.0, 7500.0, 10000.0, 10000.0])
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
Q1_RANGE = (-2.80, -1.66)
DECIMALS = 10
MAIN = ROOT / "outputs" / "conf" / "eval" / "MAIN"
OUT = ROOT / "outputs" / "real" / "seam_v1"
POLICIES = ["R1000", "R1001", "R1002", "R1003", "R1004"]
CONDS = ["naive", "ZEROSb5", "E10b5"]
PER_POLICY = 2
COLS = (["t", "tail", "recorded"] + [f"q_cmd{i}" for i in range(7)] + [f"q_sim{i}" for i in range(7)]
        + [f"dq_sim{i}" for i in range(7)] + ["ee_cmd_x", "ee_cmd_y", "ee_cmd_z", "ee_sim_x", "ee_sim_y", "ee_sim_z",
                                               "ee_sim_qw", "ee_sim_qx", "ee_sim_qy", "ee_sim_qz", "width_sim"])
GRIP_COLS = ["t", "kind", "width", "speed", "force", "eps_inner", "eps_outer"]
SEAM_COLS = ["i", "t_obs", "t_ready", "t_act", "k_act"]


def cond_dir(pol: str, cond: str) -> pathlib.Path:
    return MAIN / f"conf{pol}hv2" / f"{cond}_measured"


def run_header(pol: str, cond: str) -> dict:
    hs = sorted(cond_dir(pol, cond).glob("run_*.json"))
    if not hs:
        raise SystemExit(f"{cond_dir(pol, cond)} に run_*.json がない")
    h = [json.loads(p.read_text(encoding="utf-8")) for p in hs]
    keys = ("model", "latency", "s", "jacobian", "mask_padding", "time_limit_s", "trials", "level")
    for x in h[1:]:
        if any(x.get(k) != h[0].get(k) for k in keys):
            raise SystemExit(f"{cond_dir(pol, cond)} の run の設定がそろっていない")
    return h[0]


# ------------------------------------------------------------------ 変換と確かめ（純粋な関数）

def to_real(q) -> np.ndarray:
    q = np.array(q, dtype=float, copy=True)
    q[..., 0] += Q1_SHIFT
    return q


def derivatives(q, q_start) -> tuple:
    full = np.vstack([np.repeat(np.asarray(q_start, float)[None], 3, axis=0), np.asarray(q, float)])
    dq = np.diff(full, axis=0) / DT
    ddq = np.diff(dq, axis=0) / DT
    dddq = np.diff(ddq, axis=0) / DT
    return dq[2:], ddq[1:], dddq


def check_stream(q_real, q_start_real, widths=()) -> dict:
    """実機に流せる指令かを、以前の再生試験と同じ基準で確かめる：関節の可動域、q1 の範囲（Q1_RANGE）、libfranka 0.9.2 の速度・加速度・躍度の上限、
    指の幅（0〜0.08 m）、最後に止まっていること。ok・理由・上限に対する比の最大などを返す。"""
    q = np.asarray(q_real, float)
    dq, ddq, dddq = derivatives(q, q_start_real)
    reasons = []
    allq = np.vstack([np.asarray(q_start_real, float)[None], q])
    bad = (allq < Q_MIN) | (allq > Q_MAX)
    if bad.any():
        reasons.append(f"関節の可動域の外: 関節 {sorted(set((np.where(bad)[1] + 1).tolist()))}")
    if allq[:, 0].min() < Q1_RANGE[0] - 1e-12 or allq[:, 0].max() > Q1_RANGE[1] + 1e-12:
        reasons.append(f"q1 が範囲 {Q1_RANGE} の外: {allq[:, 0].min():.4f}〜{allq[:, 0].max():.4f}")
    ratios = {"dq": (np.abs(dq) / MAX_VEL).max(axis=0), "ddq": (np.abs(ddq) / MAX_ACC).max(axis=0),
              "dddq": (np.abs(dddq) / MAX_JERK).max(axis=0)}
    for k, r in ratios.items():
        if (r > 1.0).any():
            reasons.append(f"{k} が上限を超える（最大 {r.max():.3f} 倍）")
    w = np.asarray(list(widths), float)
    if w.size and ((w < 0).any() or (w > 0.08 + 1e-12).any()):
        reasons.append("指の幅が 0〜0.08 m の外")
    end_v = float(np.abs(dq[-1]).max())
    end_a = float(np.abs(ddq[-1]).max())
    if end_v > 1e-6 or end_a > 1e-3:
        reasons.append(f"最後に止まっていない（{end_v:.2e} rad/s、{end_a:.2e} rad/s²）")
    full = {"dq": np.abs(dq) / MAX_VEL, "ddq": np.abs(ddq) / MAX_ACC, "dddq": np.abs(dddq) / MAX_JERK}
    return {"ok": not reasons, "reasons": reasons,
            "ratio_max": {k: [round(float(x), 4) for x in v] for k, v in ratios.items()},
            "frac_over_90pct": {k: round(float((v > 0.9).any(axis=1).mean()), 4) for k, v in full.items()},
            "q1_range_used": [round(float(allq[:, 0].min()), 4), round(float(allq[:, 0].max()), 4)]}


def fmt(x) -> str:
    return f"{float(x):.{DECIMALS}f}"


def write_csv(path, rows, cols) -> str:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def sha_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ 選び方

def select(trials_by_pol: dict) -> list:
    """方策ごとに、3 設定とも成功した初期状態（種, 色）を試行の並びのまま全部返す（使うのは先頭から PER_POLICY 個）。"""
    out = {}
    for pol, trials in trials_by_pol.items():
        cand = []
        for seed, _lay, tgt in trials:
            ok = True
            for c in CONDS:
                p = cond_dir(pol, c) / f"{seed}_{tgt}.json"
                if not p.is_file() or not json.loads(p.read_text(encoding="utf-8")).get("success"):
                    ok = False
                    break
            if ok:
                cand.append((seed, tgt))
        out[pol] = cand
    return out


# ------------------------------------------------------------------ 再生して 1 kHz の指令を取る

def replay_capture(ev, lv, tape, lay, tgt, seed, margin: float) -> dict:
    from recovla.harness import loop as LP
    from recovla.harness import v3_real as V
    from recovla.runtime.limiter import JointLimiter
    cap = {"cmds": [], "meas": [], "n_per_step": []}
    world, suite = V.make_eval_world(ev.cfg)
    orig_io = LP.SimRobotIO

    def measure():
        d = world.data
        cap["meas"].append((float(d.time), d.qpos[world.arm_qadr].copy(), d.qvel[world.arm_vadr].copy(),
                            float(world.hand.width())))

    class CapIO(orig_io):
        def take_commands(self):
            out = super().take_commands()
            measure()                                   # この 1 ステップの指令を入れる前の状態（＝前のステップの後の状態）
            cap["n_per_step"].append(len(out))
            cap["cmds"].append([np.array(c, float) for c in out])
            return out

    LP.SimRobotIO = CapIO
    try:
        rec = []
        meta, arrays, rlog = LP.run_policy_trial(world, suite, ev.factory(lv, tape=tape, n_replay=len(tape), record=rec),
                                                 lay, tgt, seed, time_limit_s=ev.time_limit, inducer=None, cfg=ev.cfg)
        n_main_steps = len(cap["cmds"])
        # 1 kHz の列に並べる。指令のないステップは前の指令を 2 回（物理は前の指令を保つ）、指令が 1 つだけのステップはそれを 2 回入れる
        q_start = cap["meas"][0][1].copy()
        stream, last = [], q_start
        for cs in cap["cmds"]:
            if len(cs) == 0:
                cs = [last, last]
            elif len(cs) == 1:
                cs = [cs[0], cs[0]]
            if len(cs) != 2:
                raise RuntimeError(f"1 手に指令が {len(cs)} 個")
            stream += cs
            last = cs[-1]
        n_main = len(stream)
        # 試行の後：制限の処理で目標の速さ 0 まで減速し、止まってから 0.2 s 保つ。シミュレーションのロボットにも同じ指令を流す
        lim = JointLimiter(margin=margin)
        lim.reset(stream[-1])
        lim.v = (stream[-1] - stream[-2]) / DT
        lim.a = ((stream[-1] - stream[-2]) - (stream[-2] - stream[-3])) / DT / DT
        tail, still = [], 0
        for _ in range(10000):
            q = lim.commit(lim.propose(np.zeros(7)))
            tail.append(q)
            if np.abs(lim.v).max() < 1e-9 and np.abs(lim.a).max() < 1e-6:
                still += 1
            if still >= 200 and len(tail) % 2 == 0:
                break
        else:
            raise RuntimeError("試行の後に止まらない")
        hold = np.array(tail[-1])
        tail = [hold.copy() if np.abs(q - hold).max() < 1e-12 else q for q in tail]
        for j in range(0, len(tail), 2):
            world.apply_joint_commands(tail[j:j + 2])
            world.physics_step(None)
            measure()
        hand_log = list(world.hand.log)
    finally:
        LP.SimRobotIO = orig_io
        suite.close()
    return {"meta": meta, "arrays": arrays, "rlog": rlog, "extra_inferences": len(rec), "q_start": q_start,
            "stream": np.array(stream + tail), "n_main": n_main, "meas": cap["meas"], "hand_log": hand_log,
            "n_per_step": np.bincount(cap["n_per_step"], minlength=3).tolist(), "n_main_steps": n_main_steps}


def make_fk():
    """ロボットの順運動学（libfranka の O_T_EE の決まり。手先は hand の原点から z に 0.1034 m）の関数を返す。シミュレーションの模型は 1 回だけ作って使い回す。"""
    import mujoco
    from recovla.harness import v3_real as V
    holder = {}

    def fk(world_cfg, q_real):
        """実機の関節角（q1 はずらした後）から、台座の座標での手先の位置（O_T_EE）と向き（四元数、w が先）を返す。"""
        if "m" not in holder:
            w, s = V.make_eval_world(world_cfg)
            m = w.model
            j0 = int(np.where(m.jnt_qposadr == int(w.arm_qadr[0]))[0][0])
            holder.update(m=m, d=mujoco.MjData(m), qadr=np.array(w.arm_qadr), hid=w.hand_id,
                          base=int(m.body_parentid[m.jnt_bodyid[j0]]))
            s.close()
        d = holder["d"]
        d.qpos[holder["qadr"]] = q_real
        mujoco.mj_kinematics(holder["m"], d)
        Rb, pb = d.xmat[holder["base"]].reshape(3, 3), d.xpos[holder["base"]]
        R = d.xmat[holder["hid"]].reshape(3, 3)
        pos = Rb.T @ (d.xpos[holder["hid"]] + R[:, 2] * F_T_EE_Z - pb)
        qb = np.empty(4)
        mujoco.mju_mat2Quat(qb, (Rb.T @ R).flatten())
        return pos, qb
    return fk


def export_one(ev, fk, pol, cond, seed, lay, tgt, margin) -> dict:
    import branch_check as B
    import conf_eval as CE
    src = cond_dir(pol, cond)
    p = CE.trial_paths(src, seed, tgt)
    with np.load(p["chunks"]) as z:
        post = z["post"]
    with np.load(p["npz"]) as z:
        x0 = {k: z[k] for k in z.files}
    m0 = json.loads(p["meta"].read_text(encoding="utf-8"))
    tape = [{"raw": np.zeros_like(post[j], dtype=np.float32), "post": np.asarray(post[j], np.float64), "rtc": True}
            for j in range(len(post))]
    lv = CE.level_of(cond, "identity", False)
    t_w = time.perf_counter()
    res = replay_capture(ev, lv, tape, lay, tgt, seed, margin)
    same = B.same_arrays(x0, res["arrays"])
    reproduced = bool(same["all"]) and res["extra_inferences"] == 0 and \
        bool(res["meta"].get("success")) == bool(m0.get("success")) and res["meta"].get("t_success") == m0.get("t_success")
    name = f"{pol}_{seed}_{tgt}_{cond}"
    stream_r = np.round(to_real(res["stream"]), DECIMALS)
    q_start_r = np.round(to_real(res["q_start"]), DECIMALS)
    meas_t = np.array([m[0] for m in res["meas"]])
    t0 = meas_t[0]
    meas_t = meas_t - t0
    q_sim = to_real(np.array([m[1] for m in res["meas"]]))
    dq_sim = np.array([m[2] for m in res["meas"]])
    w_sim = np.array([m[3] for m in res["meas"]])
    n = len(stream_r)
    t = (np.arange(n) + 1) * DT
    interp = lambda arr: np.stack([np.interp(t, meas_t, arr[:, j]) for j in range(arr.shape[1])], axis=1)
    q_si, dq_si, w_si = interp(q_sim), interp(dq_sim), np.interp(t, meas_t, w_sim)
    rows, ee_cmd = [], []
    for i in range(n):
        e_c, _ = fk(ev.cfg, stream_r[i])
        e_s, quat = fk(ev.cfg, q_si[i])
        ee_cmd.append(e_c)
        rows.append([f"{t[i]:.3f}", int(i >= res["n_main"]), 1] + [fmt(v) for v in stream_r[i]] + [fmt(v) for v in q_si[i]]
                    + [fmt(v) for v in dq_si[i]] + [fmt(v) for v in e_c] + [fmt(v) for v in e_s] + [fmt(v) for v in quat]
                    + [fmt(w_si[i])])
    ee_cmd = np.array(ee_cmd)
    grip = []
    for (tt, kind, args) in res["hand_log"]:
        a = list(args) + [None] * (5 - len(args))
        tr = float(tt) - t0
        grip.append([f"{tr:.3f}", "move", fmt(a[0]), fmt(a[1]), "", "", ""] if kind == "move"
                    else [f"{tr:.3f}", "grasp"] + [fmt(v) for v in a[:5]])
    chk = check_stream(stream_r, q_start_r, [float(g[2]) for g in grip])   # 以前の再生試験と同じく、グリッパの指令の幅も確かめる
    inf = (res["rlog"].get("runtime") or {}).get("inference") or []
    seams = [[e["i"], f"{e['t_obs'] - t0:.4f}", f"{e['t_ready'] - t0:.4f}",
              "" if e.get("t_act") is None else f"{e['t_act'] - t0:.4f}", e.get("k_act", "")] for e in inf]
    entry = {"name": name, "policy": pol, "cond": cond, "seed": seed, "target": tgt, "reproduced": reproduced,
             "reproduce_fields_differ": [k for k, v in same["fields"].items() if not v], "extra_inferences": res["extra_inferences"],
             "n_inferences": len(tape), "success": m0.get("success"), "t_success": m0.get("t_success"),
             "cmds_per_step_hist": res["n_per_step"], "rows": n, "rows_main": res["n_main"], "duration_s": round(n * DT, 3),
             "start_q_real": [float(v) for v in q_start_r], "check": chk,
             "ee_z_cmd_range_m": [round(float(ee_cmd[:, 2].min()), 4), round(float(ee_cmd[:, 2].max()), 4)],
             "source_sha256": {"chunks": sha_file(p["chunks"]), "npz": sha_file(p["npz"]), "meta": sha_file(p["meta"])},
             "wall_s": round(time.perf_counter() - t_w, 1)}
    if reproduced and chk["ok"]:
        OUT.mkdir(parents=True, exist_ok=True)
        entry["csv_sha256"] = write_csv(OUT / f"{name}.csv", rows, COLS)
        entry["gripper_sha256"] = write_csv(OUT / f"{name}_gripper.csv", grip, GRIP_COLS)
        entry["seams_sha256"] = write_csv(OUT / f"{name}_seams.csv", seams, SEAM_COLS)
        entry["exported"] = True
    else:
        entry["exported"] = False
    return entry


def main(argv=None) -> int:
    global Q1_SHIFT, Q1_RANGE, OUT
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--select", action="store_true", help="選ぶ初期状態の候補の一覧だけ")
    ap.add_argument("--only", default="", help="<方策>:<種>:<色> を , で（試し。manifest は manifest_only.json）")
    ap.add_argument("--q1-shift-deg", type=float, default=-130.0, help="作業座標の回し（q1 に足す角度、既定は以前のスクリプトの再生試験と同じ −130°）")
    ap.add_argument("--q1-min", type=float, default=Q1_RANGE[0], help="実機で使ってよい q1 の下限 [rad]")
    ap.add_argument("--q1-max", type=float, default=Q1_RANGE[1], help="実機で使ってよい q1 の上限 [rad]（壁の側）")
    ap.add_argument("--out", default=str(OUT), help="書き出し先")
    a = ap.parse_args(argv)
    Q1_SHIFT, Q1_RANGE, OUT = math.radians(a.q1_shift_deg), (a.q1_min, a.q1_max), pathlib.Path(a.out)
    import conf_eval as CE
    hdr = {(p, c): run_header(p, c) for p in POLICIES for c in CONDS}
    trials_by_pol = {}
    for p in POLICIES:
        specs = {hdr[(p, c)]["trials"] for c in CONDS}
        if len(specs) != 1:
            raise SystemExit(f"{p}: 条件で試行の並びが違う {specs}")
        trials_by_pol[p] = CE.trial_list(specs.pop())
    cand = select(trials_by_pol)
    if a.select:
        for p in POLICIES:
            print(p, f"候補 {len(cand[p])}", [f"{s}_{t}" for s, t in cand[p][:6]])
        return 0
    lays = {p: {(s, t): lay for s, lay, t in trials_by_pol[p]} for p in POLICIES}
    only = [tuple(x.split(":")) for x in a.only.split(",") if x]
    fk = make_fk()
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "script_sha256": sha_file(pathlib.Path(__file__)),
                "conds": CONDS, "per_policy": PER_POLICY, "q1_shift_rad": Q1_SHIFT, "q1_shift_deg": a.q1_shift_deg, "q1_range": list(Q1_RANGE), "f_t_ee_z": F_T_EE_Z, "entries": [],
                "skipped": []}
    for p in POLICIES:
        h = hdr[(p, CONDS[0])]
        ev = None
        done = 0
        todo = [(int(s), t) for (pp, s, t) in only if pp == p] if only else cand[p]
        for seed, tgt in todo:
            if not only and done >= PER_POLICY:
                break
            if ev is None:
                ns = types.SimpleNamespace(model=h["model"], s=h.get("s"), latency=h["latency"], jacobian="identity",
                                           mask_padding=False, time_limit=h["time_limit_s"], p1_offset=None)
                ev = CE.Evaluator(ns)
                margin = float(ev.cfg["actuation"]["limiter_margin"])
            ents = [export_one(ev, fk, p, c, seed, lays[p][(seed, tgt)], tgt, margin) for c in CONDS]
            for e in ents:
                print(f"[seam] {e['name']} reproduced={e['reproduced']} check={e['check']['ok']} rows={e['rows']} "
                      f"q1={e['check']['q1_range_used']} z={e['ee_z_cmd_range_m']} wall={e['wall_s']}s", flush=True)
            if all(e["exported"] for e in ents):
                manifest["entries"] += ents
                done += 1
            else:
                for e in ents:                                   # 3 設定がそろわない初期状態は、書いたファイルを全部消す
                    for suf in (".csv", "_gripper.csv", "_seams.csv"):
                        (OUT / f"{e['name']}{suf}").unlink(missing_ok=True)
                manifest["skipped"].append({"policy": p, "seed": seed, "target": tgt,
                                            "why": [{"cond": e["cond"], "reproduced": e["reproduced"],
                                                     "differ": e["reproduce_fields_differ"], "check": e["check"]["reasons"]}
                                                    for e in ents]})
        if not only and done < PER_POLICY:
            print(f"[seam] {p}: {done}/{PER_POLICY} しかそろわない", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    mf = OUT / ("manifest_only.json" if only else "manifest.json")
    mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print("wrote", mf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
