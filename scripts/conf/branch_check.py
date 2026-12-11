"""分岐ロールアウトの部品（方策の包み BranchPolicy・推論遅延の設定 set_latency・状態の記録の比べ same_arrays。conf_eval.py が使う）と、その再現の確かめ。GPU を使う。

  python scripts\\conf\\branch_check.py [--seeds 171400,171401] [--n-branch 10] [--ckpt <pretrained_model>]

分岐ロールアウトでは、ガイダンスなし（naive）で実行した試行の推論ごとの行動チャンクを記録し、同じ種で実行し直すときに分岐点より前の推論を
記録したチャンクに差し替える。実行系（ロボット・グリッパ・センサの模型・知覚・遅れの乱数）は同じ順に動くので、分岐点まで同じ状態になる。
分岐点の推論からは本物の方策に戻し、実行方式だけを替える（合図は推論の通し番号）。推論遅延は既定で全条件 0.35 s（d = 4）。
遅れの間も世界は止めず、前のチャンクを実行し続ける。
確かめること（種ごと。n は --n-branch）：
  A 本物の方策でガイダンスなしの試行を最初から実行して記録する
  B 全部の推論を記録で差し替える → A と完全一致（状態の記録の全欄・実行系の行動の記録・終わりの MuJoCo の状態）
  C 最初の n 回を差し替え、その後は本物の方策でガイダンスなし → A と完全一致
  D1・D2 最初の n 回を差し替え、その後は RTC（既定は E44b5・J = I）→ 分岐点のチャンクが使われるまで A と一致し、D1 と D2 は完全一致
一致しないときの切り分けに、推論ごとの入力・出力の指紋、同じ入力で方策を 3 回呼んだ出力、描画の指紋も比べる。
結果は outputs/conf/branch_check/<日時>.json。"""
import argparse
import copy
import datetime
import hashlib
import json
import pathlib

import mujoco
import numpy as np

from recovla.common import provenance

ROOT = provenance.ROOT
CKPT = pathlib.Path(r"C:\PAI\wt_r1\outputs\r1\train\train_Rdags1000_20261021-155742_20261021-155742"
                    r"\checkpoints\040000\pretrained_model")
LATENCY_S = 0.35                                              # d = 4 ステップ（(4 − 0.5) × 0.1 s。ステップの境目に当たらない値）
RTC = {"horizon": 44, "schedule": "EXP", "beta": 5.0}         # 確かめの D1・D2 で分岐点の後に使う RTC の設定（E44b5：重複区間全体・指数減衰・β=5）


def rtc_guidance() -> dict:
    """RTC の J の扱いとマスクを返す（既定は J = I・マスクなし＝LeRobot のまま）。--rtc-mode や latency_check.py が RTC に jacobian・mask_padding を足して替える。"""
    return {"jacobian": RTC.get("jacobian", "identity"), "mask_padding": bool(RTC.get("mask_padding", False))}


class BranchPolicy:
    """方策の包み。最初の n_replay 回の推論は記録した行動チャンクを返し、その後は本物の方策に任せる。本物の推論は record に入れる。
    観測（observe）は毎回本物を通す（手がかりの内部の状態も同じ順に進めるため）。
    shadow：RTC の本物の推論のたびに、同じ観測・同じ雑音でガイダンスなしのチャンク（参照チャンク）も計算して record に入れる（実行はしない）。
    本物の推論を先に済ませ、方策の last_raw を本物に戻すので、実行される行動は変わらない。"""

    def __init__(self, pol, tape=None, n_replay=0, record=None, shadow=False):
        self._pol, self.tape, self.n_replay, self.record = pol, tape, int(n_replay), record
        self.shadow = bool(shadow)
        self.n_infer = 0
        self.last_raw = None
        self.digests = []                                     # 推論ごとの入力・出力の指紋（原因の切り分け用）
        self.inputs = []                                      # 推論ごとの入力の写し（観測・雑音の乱数の状態・RTC の引数）

    def __getattr__(self, name):
        return getattr(self._pol, name)

    def start_trial(self, seed):
        self.n_infer = 0
        return self._pol.start_trial(seed)

    def infer(self, obs, noise_generator, rtc_kwargs=None, noise=None):
        i = self.n_infer
        self.n_infer += 1
        g_state = noise_generator.get_state().clone()        # 乱数を引く前の状態（引かずに控える）
        if i == 0 and self._pol.cue is not None:              # 目標の手がかりが使う俯瞰の較正（切り分け用）
            c = self._pol.cue.calib
            self.cue_calib = {"pos": np.asarray(c.pos).tolist(), "rot": np.asarray(c.rot).tolist(), "f": float(c.f)}
        self.inputs.append({"obs": copy.deepcopy(obs), "g_state": g_state, "rtc": copy.deepcopy(rtc_kwargs)})
        replay = self.tape is not None and i < self.n_replay
        if replay:
            rec = self.tape[i]
            self.last_raw = rec["raw"].copy()
            out = rec["post"].copy()
        else:
            out = self._pol.infer(obs, noise_generator, rtc_kwargs, noise)
            self.last_raw = self._pol.last_raw
            entry = {"raw": self.last_raw.copy(), "post": out.copy(), "rtc": rtc_kwargs is not None}
            if self.shadow and rtc_kwargs is not None:
                import torch
                g = torch.Generator()                         # 雑音の乱数は CPU（policy/schedule.py の noise_generator）
                g.set_state(g_state)                          # 本物の推論と同じ雑音（引く前の状態から引き直す）
                entry["shadow_post"] = self._pol.infer(obs, g, None, noise).copy()
                entry["shadow_raw"] = self._pol.last_raw.copy()
                self._pol.last_raw = self.last_raw            # 実行系が読む生の出力は本物のまま
            if self.record is not None:
                self.record.append(entry)
        self.digests.append({"i": i, "replay": replay, "obs": digest_obs(obs), "noise": sha(g_state.numpy()),
                             "rtc": None if rtc_kwargs is None else {k: sha(np.asarray(v)) for k, v in rtc_kwargs.items()},
                             "out": sha(out)})
        return out


def sha(x) -> str:
    """配列の指紋（型・形・中身）。"""
    x = np.ascontiguousarray(x)
    h = hashlib.sha256(f"{x.dtype}{x.shape}".encode())
    h.update(x.tobytes())
    return h.hexdigest()[:16]


def digest_obs(obs) -> dict:
    return {k: (sha(v) if isinstance(v, np.ndarray) else str(v)) for k, v in obs.items()}


SELF_LOG = []                                                 # 知覚の自己除去の描画の指紋（入力の関節角・姿勢、出力の深度）


def log_self_renderer():
    """知覚の自己除去の描画（プロセスで 1 つを使い回す）を包み、呼ばれるたびに入力と出力の指紋を控える。"""
    from recovla.runtime import perception as P
    orig = P.SelfRenderer.depth

    def depth(self, pose_R, pose_t, intr):
        z = orig(self, pose_R, pose_t, intr)
        SELF_LOG.append({"q": sha(self.d.qpos), "pose": sha(np.concatenate([np.ravel(pose_R), np.ravel(pose_t)])),
                         "fovy": float(self.m.cam_fovy[self.cam]), "z": sha(z), "n_robot": int(np.isfinite(z).sum())})
        return z
    P.SelfRenderer.depth = depth


def self_diff(la, lb) -> dict:
    """前から比べ、最初に違った呼び出しと、入力が同じなのに出力（深度）だけ違った呼び出しの番号。"""
    first = None
    z_only = []
    for j, (x, y) in enumerate(zip(la, lb)):
        if x != y and first is None:
            first = {"j": j, "fields": [k for k in x if x[k] != y[k]]}
        if x["q"] == y["q"] and x["pose"] == y["pose"] and x["z"] != y["z"]:
            z_only.append(j)
    return {"first": first, "n": [len(la), len(lb)], "z_only_diff": z_only[:30], "n_z_only_diff": len(z_only)}


def frames_of(render_log) -> dict:
    """{(カメラ, こまの番号): (色の指紋, 深度の指紋)}。"""
    return {(e[0], e[1]): (e[2], e[3]) for e in render_log}


def render_diff(la, lb) -> dict:
    """2 つの試行で、同じカメラ・同じこまの番号の描画を比べる（物理が同じ区間なら同じ画像のはず）。"""
    fa, fb = frames_of(la), frames_of(lb)
    common = sorted(set(fa) & set(fb), key=lambda k: (k[1], k[0]))
    rgb = [k for k in common if fa[k][0] != fb[k][0]]
    dep = [k for k in common if fa[k][1] != fb[k][1]]
    return {"n_common": len(common), "n_rgb_diff": len(rgb), "n_depth_diff": len(dep),
            "rgb_diff_first": [list(k) for k in rgb[:8]], "depth_diff_first": [list(k) for k in dep[:8]]}


def first_digest_diff(da, db) -> dict:
    """2 つの試行の推論ごとの指紋を前から比べ、最初に違った推論の番号と欄を返す。"""
    for x, y in zip(da, db):
        keys = [k for k in x["obs"] if x["obs"][k] != y["obs"].get(k)]
        parts = {"obs": keys, "noise": x["noise"] != y["noise"], "rtc": x["rtc"] != y["rtc"], "out": x["out"] != y["out"]}
        if keys or parts["noise"] or parts["rtc"] or parts["out"]:
            return {"i": x["i"], "replay": [x["replay"], y["replay"]], **parts}
    return {"i": None, "n_compared": min(len(da), len(db))}


def obs_detail(ia, ib) -> dict:
    """同じ番号の推論の観測を欄ごとに比べる（違う要素の数・最大の差・状態なら違う番号）。"""
    out = {}
    for k, x in ia["obs"].items():
        y = ib["obs"].get(k)
        if not isinstance(x, np.ndarray) or np.array_equal(x, y):
            continue
        d = np.abs(x.astype(np.float64) - y.astype(np.float64))
        row = {"n_diff": int((d > 0).sum()), "size": int(d.size), "max_abs": float(d.max())}
        if k == "observation.state":
            idx = np.flatnonzero(d.reshape(-1) > 0)
            row["idx"] = idx.tolist()
            row["a"] = x.reshape(-1)[idx].tolist()
            row["b"] = y.reshape(-1)[idx].tolist()
        out[k] = row
    return out


def repeat_infer(pol, inp, n=3) -> list:
    """同じ入力（観測・雑音の乱数の状態・RTC の引数）で方策を n 回呼び、出力の指紋を返す。"""
    import torch
    outs = []
    for _ in range(n):
        g = torch.Generator(device="cpu")
        g.set_state(inp["g_state"].clone())
        outs.append(sha(pol.infer(copy.deepcopy(inp["obs"]), g, copy.deepcopy(inp["rtc"]))))
    return outs


MEASURED_S = 8                                                # 実測遅延の条件の推論の間隔 s（J ありの推論時間の最大 0.71 s が 0.8 s に収まる）
CONF_LATENCY = ROOT / "configs" / "latency_conf_v1.json"      # 方式ごとの実測の推論時間（latency_check.py --save-latency）
MODES = {"naive": None,
         "rtc_I": {"jacobian": "identity", "mask_padding": False},
         "rtc_vjp": {"jacobian": "vjp", "mask_padding": False},
         "rtc_I_mask": {"jacobian": "identity", "mask_padding": True},
         "rtc_vjp_mask": {"jacobian": "vjp", "mask_padding": True}}


def set_latency(cfg, latency: str, rtc_mode: str) -> None:
    """推論遅延の決め方を cfg に入れる。fixed: 全条件 0.35 s（d = 4）。measured: naive の推論は naive の実測分布、
    RTC の推論は rtc_mode の実測分布から、同じ乱数の列で引く（条件どうしで同じ一様乱数）。"""
    rtv = cfg["runtime_v2"]
    if latency == "fixed":
        rtv["diag_fixed_latency"] = {"policy": LATENCY_S, "policy_rtc": LATENCY_S}
        rtv.pop("latency_kinds", None)
    elif latency == "measured":
        kinds = json.loads(CONF_LATENCY.read_text(encoding="utf-8"))["kinds"]
        rtv.pop("diag_fixed_latency", None)
        rtv["latency_kinds"] = {"policy": kinds["naive"], "policy_rtc": kinds[rtc_mode]}
    else:
        raise ValueError(latency)


def build(cfg, ckpt, s: int = 6):
    from recovla.runtime.motion import Motion
    from recovla.runtime.policy import SensorPolicy
    cache = {}

    def make_runtime_factory(tape, n_replay, record, branch_mode, branch_at):
        from recovla.common import config
        from recovla.runtime import cue as C
        from recovla.runtime.perception import Params, Perception
        from recovla.runtime.runner import PolicyRuntime, disable_rtc_for, enable_rtc_for
        rt_cfg, act, rtv = cfg["runtime"], cfg["actuation"], cfg["runtime_v2"]

        def make_runtime(io, setup):                          # scripts/96_s4_resume.py の Engine.init_run の make_runtime と同じ組み立て（安全フィルタなし）
            if "pol" not in cache:
                cache["pol"] = SensorPolicy(str(ckpt), setup, Motion(setup).hand_pose)
            pol = cache["pol"]
            disable_rtc_for(pol)                              # 分岐点まではガイダンスなし
            pol.setup = setup
            if pol.cue is not None:
                pol.cue = C.TargetCue(C.calibration_from_setup(setup.cameras["overhead"]), pol.cue.thr,
                                      setup.table_z + 0.5 * setup.cube_size, setup.cue_fallback_xy)
            wrap = BranchPolicy(pol, tape, n_replay, record)
            cache["wrap"] = wrap                              # 試行の後に指紋と入力の写しを読むため
            per = Perception(setup, Params.from_config(rtv["perception"]), C.Thresholds.from_dict(config.color_detect(cfg)))
            rt = PolicyRuntime(io, setup, wrap, perception=per, safety=None, checks=rtv["checks"],
                               gripper_gate=dict(rtv.get("gripper_gate") or {}),
                               tip_offset=float(cfg["sim"]["fingertip_offset"]), mode="naive", s=s,
                               yaw_action=bool(rtv.get("yaw_action", False)),
                               d_init=int(rt_cfg["delay_steps"]), rtc_horizon=RTC["horizon"],
                               motion=Motion(setup, margin=float(act["limiter_margin"]),
                                             xcmd_leash_m=rtv.get("xcmd_leash_m"), cart_margin=rtv.get("cart_margin")))
            if branch_mode is not None:
                orig = rt._start_inference

                def start_inference(k, t):
                    if rt.i == branch_at and rt.mode != branch_mode:      # 分岐点の推論の直前に実行方式だけ替える（合図は推論の番号）
                        rt.mode = branch_mode
                        if branch_mode == "rtc":
                            enable_rtc_for(pol, RTC["horizon"], RTC["schedule"], RTC["beta"], **rtc_guidance())
                    return orig(k, t)
                rt._start_inference = start_inference
            return rt
        return make_runtime
    return cache, make_runtime_factory


def run(cfg, make_runtime, lay, tgt, seed, time_limit):
    from recovla.harness import v3_real as V
    from recovla.harness.loop import run_policy_trial
    world, suite = V.make_eval_world(cfg)                     # 試行ごとに世界を作り直す（前の試行の状態を持ち越さない）
    SELF_LOG.clear()
    suite.render_log = []                                     # こまごとの描画の指紋と描き直しの回数
    try:
        meta, arrays, rlog = run_policy_trial(world, suite, make_runtime, lay, tgt, seed, time_limit_s=time_limit, cfg=cfg)
        m, d = world.model, world.data
        st = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(m, d, st, mujoco.mjtState.mjSTATE_INTEGRATION)
        rlog["render_log"] = suite.render_log
        rlog["self_log"] = list(SELF_LOG)
        return meta, arrays, rlog, st
    finally:
        suite.close()


def same_arrays(a, b, upto_time=None) -> dict:
    """真値の記録の全欄を比べる。upto_time を渡すとその時刻より前のこまだけ。返り値は欄ごとの一致と、最初に違ったこまの時刻。"""
    ta, tb = a["sim_time"], b["sim_time"]
    out, first = {}, None
    for k in a:
        x, y = a[k], b[k]
        if upto_time is not None:
            x, y = x[ta < upto_time], y[tb < upto_time]
        if x.shape != y.shape:
            out[k] = False
            continue
        eq = np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
        out[k] = bool(eq)
        if not eq:
            diff = np.any((x != y) & ~(np.isnan(x) & np.isnan(y)) if x.dtype.kind == "f" else x != y,
                          axis=tuple(range(1, x.ndim)))
            idx = int(np.argmax(diff))
            t = float((ta[ta < upto_time] if upto_time is not None else ta)[idx])
            first = t if first is None else min(first, t)
    return {"all": all(out.values()), "fields": out, "first_diff_t": first}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="171400,171401")
    ap.add_argument("--n-branch", type=int, default=10)
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--deterministic", action="store_true",
                    help="GPU の計算を決定的にする（決定的なアルゴリズムだけ・TF32 を切る・cuDNN の自動選択を切る）。"
                         "既定の評価と数値が少し変わるので、使ったことを記録に書く")
    ap.add_argument("--offsamples", type=int, default=None,
                    help="描画の多重サンプルの数（0 で切る。sensors.py の offsamples。省くと模型のまま）")
    ap.add_argument("--latency", choices=("fixed", "measured"), default="fixed",
                    help="fixed: 全条件 0.35 s（d = 4、主実験）。measured: 方式ごとの実測分布（configs/latency_conf_v1.json）")
    ap.add_argument("--rtc-mode", choices=[m for m in MODES if m != "naive"], default="rtc_I",
                    help="分岐の後の RTC の方式（ヤコビアンの扱い・マスク）")
    ap.add_argument("--s", type=int, default=None, help=f"実行ホライズン（省くと fixed は 6、measured は {MEASURED_S}）")
    a = ap.parse_args()
    provenance.check()
    from recovla.harness import v3_real as V
    from recovla.sim import scene
    cfg = V.load_config("v3_real", generation=False)
    cfg = copy.deepcopy(cfg)
    RTC.update(MODES[a.rtc_mode])
    s = a.s if a.s is not None else (6 if a.latency == "fixed" else MEASURED_S)
    if a.deterministic:
        import os
        import torch
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        cfg["runtime"]["matmul_tf32"] = False                 # SensorPolicy がこの値で TF32 を決める
        cfg["runtime"]["cudnn_tf32"] = False
    set_latency(cfg, a.latency, a.rtc_mode)
    if a.offsamples is not None:
        cfg["sensor"]["offsamples"] = a.offsamples
    log_self_renderer()
    cache, factory = build(cfg, pathlib.Path(a.ckpt), s=s)
    rep = {"ckpt": a.ckpt, "n_branch": a.n_branch, "latency": a.latency, "latency_s": LATENCY_S if a.latency == "fixed" else None,
           "s": s, "rtc_mode": a.rtc_mode, "rtc": RTC, "time_limit_s": a.time_limit,
           "deterministic": bool(a.deterministic), "offsamples": a.offsamples,
           "provenance": provenance.record(), "seeds": []}
    for seed in [int(s) for s in a.seeds.split(",")]:
        lay = scene.sample_layout(seed, "empty", start="home")
        tgt = lay.table_colors[0]
        tape = []
        wraps = {}
        mA, xA, rA, sA = run(cfg, factory(None, 0, tape, None, None), lay, tgt, seed, a.time_limit)
        wraps["A"] = cache["wrap"]
        n = min(a.n_branch, len(tape) - 1)
        mB, xB, rB, sB = run(cfg, factory(tape, len(tape), None, None, None), lay, tgt, seed, a.time_limit)
        wraps["B"] = cache["wrap"]
        mC, xC, rC, sC = run(cfg, factory(tape, n, None, "naive", n), lay, tgt, seed, a.time_limit)
        wraps["C"] = cache["wrap"]
        mD1, xD1, rD1, sD1 = run(cfg, factory(tape, n, None, "rtc", n), lay, tgt, seed, a.time_limit)
        wraps["D1"] = cache["wrap"]
        mD2, xD2, rD2, sD2 = run(cfg, factory(tape, n, None, "rtc", n), lay, tgt, seed, a.time_limit)
        wraps["D2"] = cache["wrap"]
        # 原因の切り分け: (1) 推論の入力（観測・雑音・RTC の引数）が回どうしで同じか、(2) 同じ入力で方策を何回呼んでも同じ出力か
        from recovla.runtime.runner import disable_rtc_for, enable_rtc_for
        pol = cache["pol"]
        dA = wraps["A"].digests
        disable_rtc_for(pol)
        rep_naive = {f"A_i{j}": {"recorded": dA[j]["out"], "repeats": repeat_infer(pol, wraps["A"].inputs[j])}
                     for j in (0, n) if j < len(dA)}
        if n < len(wraps["C"].inputs):
            rep_naive[f"C_i{n}"] = {"recorded": wraps["C"].digests[n]["out"], "repeats": repeat_infer(pol, wraps["C"].inputs[n])}
        enable_rtc_for(pol, RTC["horizon"], RTC["schedule"], RTC["beta"], **rtc_guidance())
        rep_rtc = {}
        for nm in ("D1", "D2"):
            dd = wraps[nm].digests
            j = next((e["i"] for e in dd if e["rtc"] is not None), None)        # 最初に RTC の引数が付いた推論
            if j is not None:
                rep_rtc[f"{nm}_i{j}"] = {"recorded": dd[j]["out"], "repeats": repeat_infer(pol, wraps[nm].inputs[j])}
        disable_rtc_for(pol)
        diag = {"inputs_first_diff": {f"{p}_vs_{q}": first_digest_diff(wraps[p].digests, wraps[q].digests)
                                      for p, q in (("A", "B"), ("A", "C"), ("A", "D1"), ("D1", "D2"), ("B", "C"))},
                "repeat_naive": rep_naive, "repeat_rtc": rep_rtc}
        logs = {"A": rA, "B": rB, "C": rC, "D1": rD1, "D2": rD2}
        diag["render_diff"] = {f"{p}_vs_{q}": render_diff(logs[p]["render_log"], logs[q]["render_log"])
                               for p, q in (("A", "B"), ("B", "C"), ("A", "C"), ("D1", "D2"))}
        diag["self_diff"] = {f"{p}_vs_{q}": self_diff(logs[p]["self_log"], logs[q]["self_log"])
                             for p, q in (("A", "B"), ("B", "C"))}
        diag["self_head"] = {nm: logs[nm]["self_log"][:4] for nm in ("A", "B")}
        diag["cue_calib"] = {nm: getattr(w, "cue_calib", None) for nm, w in wraps.items()}
        diag["startup"] = {nm: (r.get("runtime") or {}).get("startup") for nm, r in (("A", rA), ("B", rB), ("C", rC))}
        diag["obs_detail"] = {}
        for p, q in (("A", "B"), ("B", "C"), ("D1", "D2")):
            ia, ib = wraps[p].inputs, wraps[q].inputs
            diag["obs_detail"][f"{p}_vs_{q}"] = {j: obs_detail(ia[j], ib[j]) for j in range(min(len(ia), len(ib), n + 1))}
        inf_d = rD1["runtime"].get("inference") or []
        inf_a = rA["runtime"].get("inference") or []
        t_branch_act = next((e.get("t_act") for e in inf_d if e.get("i") == n), None)
        t_a_act = next((e.get("t_act") for e in inf_a if e.get("i") == n), None)
        # A と D が同じでいられるのは、どちらかが分岐点のチャンクを使い始めるまで（実測の遅延では、分岐点の推論の遅れが方式で違う）
        t_cut = min(t for t in (t_branch_act, t_a_act) if t is not None) if (t_branch_act or t_a_act) else None
        row = {"seed": seed, "target": tgt, "n_inferences_A": len(tape), "n_branch": n, "t_branch_act": t_branch_act,
               "t_branch_obs": next((e.get("t_obs") for e in inf_d if e.get("i") == n), None), "t_A_act": t_a_act, "t_cut": t_cut,
               "success": {"A": mA["success"], "B": mB["success"], "C": mC["success"], "D1": mD1["success"], "D2": mD2["success"]},
               "B_eq_A": same_arrays(xA, xB), "B_state_eq": bool(np.array_equal(sA, sB)),
               "C_eq_A": same_arrays(xA, xC), "C_state_eq": bool(np.array_equal(sA, sC)),
               "D_prefix_eq_A": same_arrays(xA, xD1, upto_time=t_cut) if t_cut else None,
               "D_eq_A_full": same_arrays(xA, xD1)["all"],
               "D1_eq_D2": same_arrays(xD1, xD2), "D_state_eq": bool(np.array_equal(sD1, sD2)),
               "fixed_latency": mA["audit"]["g2"], "g1_violations": [m["audit"]["g1"]["violations"] for m in (mA, mB, mC, mD1, mD2)],
               "diagnosis": diag}
        rep["seeds"].append(row)
        print(json.dumps({k: (v["all"] if isinstance(v, dict) and "all" in v else v) for k, v in row.items()
                          if k not in ("fixed_latency",)}, ensure_ascii=False, default=str), flush=True)
    out = ROOT / "outputs" / "conf" / "branch_check"
    out.mkdir(parents=True, exist_ok=True)
    f = out / (datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
    f.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8", newline="\n")
    print(f)


if __name__ == "__main__":
    main()
