"""ガイダンスなしの記録を再生し、試行の途中の推論で、ガイダンス付き・なしのチャンクを作り直して保存する（成否は出さない）。
保存したチャンクから、実行区間の追従度と記録による境界の比を求める（解析は scripts/conf/m1_analysis.py）。

  open  ：<src>/front（基準ロールアウト）の記録を branch_libero.py と同じ決まりで再生し、選んだ推論 i ごとに、そのときの観測・
          前チャンクの未実行部分・推論 i の初期雑音から、ガイダンスなしのチャンク u と設定ごとのガイダンス付きのチャンク g を生成する。
          生成したチャンクは環境に入力せず、再生は記録のチャンクで続ける。
  closed：<src>/<設定>_T0（その設定のフルロールアウト）の記録で同じことをする。前チャンクもガイダンス付きになり、g はその設定だけ
          （g が記録のチャンクと一致するかも確かめる）。open と比べて、追従度の順が保たれるかを見るために使う。
選ぶ推論は i = 1, 1 + every, 1 + 2·every, …（前チャンクのある推論）。物理を記録とそろえるため、記録と同じ計算機で実行する。
設定は branch_libero.LEVELS と、候補を広げる EXTRA（範囲 6・8・12・14 の指数減衰・β=5、範囲 10 の線形減衰・β=5、
範囲 10 の指数減衰・β=10）。
出力（--out、試行ごとの .npz と .json。json があれば飛ばす）：npz に points（推論の番号）、k_obs（観測のステップ）、
left_*・u_*（[推論, 50, 7]。left_* は前チャンクの未実行部分で、足りない行は nan）、g_*（[設定, 推論, 50, 7]、設定は --conds の順）。
*_raw は方策の正規化空間の最初の 7 次元、*_post は後処理の後。json に再生が記録と一致したか（手先の位置の列）など。

  python libero/adherence_sample.py --mode open --src outputs/libero/s4_pi05_7000 --out outputs/libero/m1_open_pi05_7000
      --stems-json outputs/libero/m1_stems.json --conds ZEROSb5,E10b5,... [--every 3] [--limit N]
      [--policy <π0.5 の重みの置き場所> --rename-map none --no-compile --pi05-lowmem]
  python libero/adherence_sample.py --mode closed --src outputs/libero/s11_pi05_7000 --level E44b1 --out ... --stems-json ...
python は LIBERO の環境のものを使う。--stems-json の試行の一覧は scripts/conf/make_m1_stems.py が作る。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import branch_libero as BL  # noqa: E402  再生の決まり・ガイダンスの設定（LEVELS）・方策の読み込み（Ctx）を使う
from survey_libero_failures import Recorder, disable_throttling  # noqa: E402

DIMS = 7
CHUNK = 50
EXTRA = {"E06b5": {"horizon": 6, "schedule": "EXP", "beta": 5.0},
         "E08b5": {"horizon": 8, "schedule": "EXP", "beta": 5.0},
         "E12b5": {"horizon": 12, "schedule": "EXP", "beta": 5.0},
         "E14b5": {"horizon": 14, "schedule": "EXP", "beta": 5.0},
         "E10Lb5": {"horizon": 10, "schedule": "LINEAR", "beta": 5.0},
         "E10b10": {"horizon": 10, "schedule": "EXP", "beta": 10.0}}


def level_of(name: str) -> dict:
    if name in EXTRA:
        return EXTRA[name]
    if name in BL.LEVELS and BL.LEVELS[name] is not None:
        return BL.LEVELS[name]
    raise SystemExit(f"unknown condition {name}")


def pad(a, rows: int = CHUNK) -> np.ndarray:
    a = np.asarray(a, np.float32)[:, :DIMS]
    out = np.full((rows, DIMS), np.nan, np.float32)
    out[:min(rows, len(a))] = a[:rows]
    return out


def gen(ctx, ob, seed: int, i: int, level: dict | None, left_raw, d: int, s: int):
    """推論 i の初期雑音でチャンクを 1 つ生成し、正規化空間の値と後処理の後の値を返す。
    level が None ならガイダンスなし（E44b5 の RTC を入れたまま、前チャンクを渡さない）。"""
    import torch
    BL.set_rtc(ctx.policy, level if level is not None else BL.LEVELS["E44b5"])
    kw = {}
    if level is not None:
        E = min(int(level["horizon"]), int(ctx.cfg.chunk_size))
        kw = {"inference_delay": int(min(d, s - 1)),
              "prev_chunk_left_over": torch.as_tensor(BL.normalize_left_over(left_raw, E), dtype=torch.float32)[None].to(ctx.device)}
    noise = torch.randn((1, ctx.cfg.chunk_size, ctx.cfg.max_action_dim), generator=BL.noise_generator(seed, i)).to(ctx.device)
    with torch.no_grad():
        ch = ctx.policy.predict_action_chunk(ob, noise=noise, **kw)
    return ch[0].detach().cpu().numpy(), ctx.post(ch).detach().cpu().numpy()[0]


def replay_and_measure(ctx, venv, env_pre, env_post, seed, init_state, d, s, tape, points, conds, mode):
    """branch_libero.run_trial と同じ決まりで記録のチャンクを再生し、points の各推論を始める時点で u と設定ごとの g を生成する。
    返り値は生成したチャンクなどの表と、状態の記録（Recorder）。"""
    import torch
    from lerobot.envs import preprocess_observation
    from lerobot.envs.utils import NEW_ROLLOUT_OPTION
    from lerobot.utils.constants import ACTION
    lenv = venv.envs[0].unwrapped
    lenv.init_state_id = init_state
    ctx.policy.reset()
    rec = Recorder()
    obs, _ = venv.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    rec(venv)
    max_steps = int(venv.call("_max_episode_steps")[0])
    task = list(venv.call("task_description"))
    want = sorted(p for p in points if 1 <= p < len(tape))
    res = {"points": [], "k_obs": [], "left_raw": [], "left_post": [], "u_raw": [], "u_post": [],
           "g_raw": [[] for _ in conds], "g_post": [[] for _ in conds], "repro": []}
    if not want:
        return res, rec
    last = want[-1]
    wset = set(want)
    active = pending = None
    next_k = None
    closed = False
    i_next = 0
    for k in range(max_steps):
        if pending is not None and k >= pending["k_obs"] + d:
            o0 = (k - pending["k_obs"]) if pending["was_moving"] else 0
            active = {"i": pending["i"], "raw": pending["raw"], "post": pending["post"], "k0": k, "o0": o0}
            pending = None
        if pending is None and (active is None or (next_k is not None and k >= next_k)):
            i = i_next
            t_ = tape[i]
            if t_["k_obs"] != k:
                raise RuntimeError(f"replay schedule mismatch at inference {i}: tape k_obs {t_['k_obs']} != {k}")
            if i in wset and active is not None:
                j = active["o0"] + (k - active["k0"])
                left_raw = np.asarray(active["raw"])[min(j, len(active["raw"])):]
                left_post = np.asarray(active["post"])[min(j, len(active["post"])):]
                ob = preprocess_observation(obs)
                ob["task"] = task
                ob = ctx.pre(env_pre(ob))
                u_r, u_p = gen(ctx, ob, seed, i, None, left_raw, d, s)
                res["points"].append(i)
                res["k_obs"].append(k)
                res["left_raw"].append(pad(left_raw))
                res["left_post"].append(pad(left_post))
                res["u_raw"].append(pad(u_r))
                res["u_post"].append(pad(u_p))
                for ci, c in enumerate(conds):
                    g_r, g_p = gen(ctx, ob, seed, i, level_of(c), left_raw, d, s)
                    res["g_raw"][ci].append(pad(g_r))
                    res["g_post"][ci].append(pad(g_p))
                    if mode == "closed":
                        res["repro"].append(float(np.abs(np.asarray(g_r)[:, :DIMS] - np.asarray(t_["raw"])[:, :DIMS]).max()))
                if i == last:
                    return res, rec
            i_next += 1
            pending = {"i": i, "k_obs": k, "raw": t_["raw"], "post": t_["post"], "was_moving": active is not None}
            next_k = k + s
        a = None
        if active is not None:
            row = active["o0"] + (k - active["k0"])
            if row < len(active["post"]):
                a = np.asarray(active["post"][row], np.float32)
        if a is None:
            a = np.zeros(7, np.float32)
            a[-1] = 1.0 if closed else -1.0
        at = env_post({ACTION: torch.as_tensor(a[None, :7])})[ACTION]
        an = at.cpu().numpy() if hasattr(at, "cpu") else np.asarray(at)
        closed = bool(an[0, -1] > 0)
        obs, _, terminated, truncated, info = venv.step(an)
        rec(venv)
        if bool(np.asarray(info.get("is_success", [False])).reshape(-1)[0]) or bool(terminated[0]):
            return res, rec                                   # 記録の試行が、最後に選んだ推論より前に終わった
    return res, rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("open", "closed"), required=True)
    ap.add_argument("--src", required=True, help="記録の置き場所（open は front、closed は <level>_T0 を使う）")
    ap.add_argument("--level", default="", help="closed：再生するフルロールアウトの条件（<level>_T0）。g もこの条件だけ")
    ap.add_argument("--conds", default="", help="open：ガイダンス付きを生成する条件（コンマ区切り）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stems-json", required=True, help='{"open": [試行…], "closed": [試行…]}')
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="予備実行：最初の N 試行だけ")
    ap.add_argument("--env-root", default=r"C:\PAI\libero_env")
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--s", type=int, default=6)
    ap.add_argument("--policy", default="")
    ap.add_argument("--rename-map", choices=("smolvla", "none"), default="smolvla")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--pi05-lowmem", action="store_true")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if a.mode == "open":
        conds = [c for c in a.conds.split(",") if c]
        rec_dir = src / "front"
    else:
        if not a.level:
            raise SystemExit("--level is required for --mode closed")
        conds = [a.level]
        rec_dir = src / f"{a.level}_T0"
    for c in conds:
        level_of(c)
    if not conds:
        raise SystemExit("no conditions")
    stems = json.loads(Path(a.stems_json).read_text(encoding="utf-8"))[a.mode]
    if a.limit:
        stems = stems[:a.limit]
    out.mkdir(parents=True, exist_ok=True)
    throttle = disable_throttling()
    import torch
    from lerobot.envs import make_env, make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    import importlib.metadata as md
    ctx = BL.Ctx(a.env_root, policy=a.policy, rename_map=a.rename_map, no_compile=a.no_compile, pi05_lowmem=a.pi05_lowmem)
    hdr = {"script": "libero/adherence_sample.py", "argv": sys.argv, "mode": a.mode, "src": str(src), "rec_dir": str(rec_dir),
           "conds": conds, "levels": {c: level_of(c) for c in conds}, "every": a.every, "d": a.d, "s": a.s,
           "policy_path": ctx.policy_path, "torch": torch.__version__, "lerobot": md.version("lerobot"), "mujoco": md.version("mujoco"),
           "power_throttling_off": throttle, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "m1_header.json").write_text(json.dumps(hdr, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    venv = None
    n_done = 0
    try:
        for stem in stems:
            if (out / f"{stem}.json").exists():
                n_done += 1
                continue
            if (out / "STOP").exists():
                print("STOPPED", flush=True)
                return 3
            t0 = time.time()
            meta = json.loads((rec_dir / f"{stem}.json").read_text(encoding="utf-8"))
            tape = BL.load_tape(rec_dir / f"{stem}_tape.npz")
            with np.load(rec_dir / f"{stem}.npz") as z:
                ref_eef = np.asarray(z["eef"])
            su, tid, k_init, seed = meta["suite"], int(meta["task_id"]), int(meta["init_state"]), int(meta["env_seed"])
            points = list(range(1, len(tape), a.every))
            if venv is not None:
                venv.close()
            env_cfg = LiberoEnvConfig(task=su, task_ids=[tid])
            env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=ctx.cfg)
            venv = make_env(env_cfg, n_envs=1, use_async_envs=False)[su][tid]
            res, rec = replay_and_measure(ctx, venv, env_pre, env_post, seed, k_init, a.d, a.s, tape, points, conds, a.mode)
            eef_now = np.asarray(rec.arrays()["eef"])
            n_cmp = min(len(eef_now), len(ref_eef))
            replay_identical = bool(np.array_equal(eef_now[:n_cmp], ref_eef[:n_cmp]))
            P = len(res["points"])
            empty = np.zeros((0, CHUNK, DIMS), np.float32)
            arr = {"points": np.asarray(res["points"], np.int32), "k_obs": np.asarray(res["k_obs"], np.int32),
                   "left_raw": np.asarray(res["left_raw"], np.float32) if P else empty,
                   "left_post": np.asarray(res["left_post"], np.float32) if P else empty,
                   "u_raw": np.asarray(res["u_raw"], np.float32) if P else empty,
                   "u_post": np.asarray(res["u_post"], np.float32) if P else empty,
                   "g_raw": np.asarray(res["g_raw"], np.float32) if P else np.zeros((len(conds), 0, CHUNK, DIMS), np.float32),
                   "g_post": np.asarray(res["g_post"], np.float32) if P else np.zeros((len(conds), 0, CHUNK, DIMS), np.float32)}
            np.savez_compressed(out / f"{stem}.npz", **arr)
            m = {"stem": stem, "mode": a.mode, "src": str(rec_dir), "conds": conds, "env_seed": seed, "n_points": P,
                 "n_inferences": len(tape), "replay_identical_eef": replay_identical, "replay_steps": int(n_cmp),
                 "repro_maxabs": max(res["repro"]) if res["repro"] else None,
                 "repro_n_over_1e-3": int(sum(x > 1e-3 for x in res["repro"])) if res["repro"] else None,
                 "wall_s": round(time.time() - t0, 2)}
            (out / f"{stem}.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8", newline="\n")
            n_done += 1
            print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {stem} points {P} replay {replay_identical} repro {m['repro_maxabs']} "
                  f"{m['wall_s']} s [{n_done}/{len(stems)}]", flush=True)
    finally:
        if venv is not None:
            venv.close()
    print("ALL TRIALS DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
