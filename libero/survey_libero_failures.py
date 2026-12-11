"""LIBERO で smolvla_libero を同期実行し、試行ごとにシミュレーションの状態（手先・指・物体の位置と接触）を記録する。

実行は run_libero_baseline.py と同じ（lerobot の rollout、1 回の推論で --n-action-steps 個の行動を実行、RTC なし、
試行 k は LIBERO の初期状態 k と環境の種 --seed + k）。状態は各ステップの後に呼ばれる render_callback（Recorder）で読むだけで、
sim.forward も step も呼ばないので、行動と状態は記録しない実行と同じになる。止め方（<out>/STOP）と再開も run_libero_baseline.py と同じ。
記録（<out>/trials/<スイート>_t<課題>_k<試行>.npz。20 Hz の各ステップ、0 番目は reset の直後）：
  eef (T, 3) 手先の位置、grip_q (T, 2) 指の関節、obj_pos (T, n_obj, 3) 物体の位置（物体の一覧は trials.jsonl の objects）、
  pad_l・pad_r (T, n_obj) 左右の指先の当て板がその物体に触れているか、grasp (T, n_obj) robosuite の _check_grasp、
  action (T-1, 7) 実行した行動（最後の次元がグリッパ：-1 開、+1 閉）
trials.jsonl には 1 試行 1 行で、成否・物体の一覧・目標の物体（goal_targets）・npz の名前を書く。
把持の試みと失敗の類型は analyze_libero_survey.py で数える。Recorder・disable_throttling・goal_targets はほかのスクリプトも使う。

  python libero/survey_libero_failures.py --out <dir> --n-action-steps 6
  python libero/survey_libero_failures.py --out <dir> --n-action-steps 6 --suites libero_spatial --tasks 0 --trials 2    動作の確かめ
python は LIBERO の環境（libero/setup_libero_env.ps1）のものを使う。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_libero_baseline as B  # noqa: E402  スイート・方策の置き場所・試行の記録の読み書きを共通にする


class Recorder:
    """rollout の render_callback として、reset の直後と各ステップの後にシミュレーションの状態を読んで溜める（状態は書き換えない）。"""

    def __init__(self):
        self.rows = None
        self.names = None

    def __call__(self, venv):
        e = venv.envs[0].unwrapped._env.env
        r = e.robots[0]
        g = r.gripper
        d = e.sim.data
        if self.names is None:
            self.names = list(e.objects_dict)
            self.rows = {k: [] for k in ("eef", "grip_q", "obj_pos", "pad_l", "pad_r", "grasp")}
        objs = [e.objects_dict[n] for n in self.names]
        self.rows["eef"].append(np.array(d.site_xpos[r.eef_site_id], float))
        self.rows["grip_q"].append(np.array(d.qpos[r._ref_gripper_joint_pos_indexes], float))
        self.rows["obj_pos"].append(np.stack([np.array(d.body_xpos[e.sim.model.body_name2id(o.root_body)], float)
                                              for o in objs]))
        self.rows["pad_l"].append([bool(e.check_contact(g.important_geoms["left_fingerpad"], o)) for o in objs])
        self.rows["pad_r"].append([bool(e.check_contact(g.important_geoms["right_fingerpad"], o)) for o in objs])
        self.rows["grasp"].append([bool(e._check_grasp(gripper=g, object_geoms=o)) for o in objs])

    def arrays(self):
        return {k: np.asarray(v) for k, v in self.rows.items()}


def disable_throttling() -> bool:
    """Windows の省電力の抑制（EcoQoS）をこのプロセスだけ切り、切れたら True を返す。
    ウィンドウを隠したり切り離したりして実行すると推論が約 2 倍遅くなるのを防ぐ。行動・状態は変わらない。"""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    st = State(1, 0x1 | 0x4, 0)
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st)))


def goal_targets(e) -> list[str]:
    """ゴールの述語 on・in の第 1 引数（運ぶ物体）の名前を、重複なしで返す。"""
    out = []
    for pred in e.parsed_problem["goal_state"]:
        if str(pred[0]).lower() in ("on", "in") and len(pred) >= 2 and pred[1] not in out:
            out.append(pred[1])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env-root", default=r"C:\PAI\libero_env")
    ap.add_argument("--suites", default=",".join(B.ALL_SUITES))
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-action-steps", type=int, required=True)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "trials").mkdir(parents=True, exist_ok=True)
    if (out / "STOP").exists():
        print(f"STOP file present: {out / 'STOP'}")
        return 3
    suites = [s.strip() for s in a.suites.split(",") if s.strip()]
    plan = [(s, t, k) for s in suites for t in B.parse_ids(a.tasks) for k in range(a.trials)]
    jsonl = out / "trials.jsonl"
    done = B.load_done(jsonl)
    nas_file = out / "n_action_steps.txt"
    if nas_file.exists() and nas_file.read_text(encoding="utf-8").strip() != str(a.n_action_steps):
        raise SystemExit(f"STOP: {out} was made with another --n-action-steps")
    nas_file.write_text(f"{a.n_action_steps}\n", encoding="utf-8", newline="\n")
    todo = [p for p in plan if B.key(*p) not in done]
    print(f"plan {len(plan)} trials, done {len(plan) - len(todo)}, to run {len(todo)}", flush=True)
    if not todo:
        print("ALL TRIALS DONE", flush=True)
        return 0
    if not B.take_lock(out):
        return 4

    throttling_off = disable_throttling()
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import make_env, make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.scripts import lerobot_eval
    from lerobot.utils.device_utils import get_safe_torch_device
    from lerobot.utils.random_utils import set_seed
    from lerobot.utils.utils import init_logging

    init_logging()
    lerobot_eval.inside_slurm = lambda: True
    policy_path = Path(a.env_root) / B.POLICY_REL
    policy_cfg = PreTrainedConfig.from_pretrained(str(policy_path))
    policy_cfg.pretrained_path = policy_path
    if not 1 <= a.n_action_steps <= policy_cfg.chunk_size:
        raise SystemExit(f"--n-action-steps must be 1..{policy_cfg.chunk_size}")
    policy_cfg.n_action_steps = a.n_action_steps
    device = get_safe_torch_device(policy_cfg.device, log=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    policy = make_policy(cfg=policy_cfg, env_cfg=LiberoEnvConfig(task=todo[0][0], task_ids=[todo[0][1]]),
                         rename_map=B.RENAME_MAP)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg, pretrained_path=policy_cfg.pretrained_path,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                "rename_observations_processor": {"rename_map": B.RENAME_MAP}})
    import importlib.metadata as md
    B.write_json(out / f"run_meta_{time.strftime('%Y%m%d_%H%M%S')}.json", {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": a.tag, "argv": sys.argv, "policy": str(policy_path),
        "seed": a.seed, "n_action_steps": a.n_action_steps, "torch": torch.__version__, "lerobot": md.version("lerobot"),
        "mujoco": md.version("mujoco"), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": str(device), "power_throttling_off": throttling_off})

    groups: "OrderedDict[tuple[str, int], list[int]]" = OrderedDict()
    for s, t, k in todo:
        groups.setdefault((s, t), []).append(k)
    n_run = 0
    try:
        for (suite, tid), trials in groups.items():
            env_cfg = LiberoEnvConfig(task=suite, task_ids=[tid])
            env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
            venv = make_env(env_cfg, n_envs=1, use_async_envs=False)[suite][tid]
            lenv = venv.envs[0].unwrapped
            try:
                for k in trials:
                    if (out / "STOP").exists():
                        print(f"STOPPED after {n_run} trials", flush=True)
                        return 3
                    seed = a.seed + k
                    lenv.init_state_id = k
                    set_seed(seed)
                    rec = Recorder()
                    t0 = time.time()
                    with torch.no_grad():
                        data = lerobot_eval.rollout(env=venv, policy=policy, env_preprocessor=env_pre,
                                                    env_postprocessor=env_post, preprocessor=preprocessor,
                                                    postprocessor=postprocessor, seeds=[seed], render_callback=rec)
                    wall = time.time() - t0
                    n = data["done"].shape[1]
                    done_idx = int(torch.argmax(data["done"][0].to(int)))
                    success = bool((data["success"][0] & (torch.arange(n) <= done_idx + 1)).any())
                    e = lenv._env.env
                    arrs = rec.arrays()
                    arrs["action"] = data["action"][0].cpu().numpy()
                    stem = f"{suite}_t{tid}_k{k}"
                    np.savez_compressed(out / "trials" / f"{stem}.npz", **arrs)
                    r = {"suite": suite, "task_id": tid, "trial": k, "init_state": k, "env_seed": seed,
                         "success": success, "n_steps": done_idx + 1, "max_steps": int(lenv._max_episode_steps),
                         "wall_s": round(wall, 2), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": a.tag,
                         "task": lenv.task_description, "objects": rec.names, "goal_targets": goal_targets(e),
                         "goal_state": e.parsed_problem["goal_state"], "record": f"trials/{stem}.npz"}
                    with open(jsonl, "a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(r) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    done[B.key(suite, tid, k)] = r
                    n_run += 1
                    print(f"{r['finished_at']} {suite} task {tid} trial {k} steps={r['n_steps']} wall={wall:.1f}s "
                          f"[{len(plan) - len(todo) + n_run}/{len(plan)}]", flush=True)
            finally:
                venv.close()
    finally:
        try:
            if (out / "RUNNING.pid").read_text().strip() == str(os.getpid()):
                (out / "RUNNING.pid").unlink()
        except OSError:
            pass
    print("ALL TRIALS DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
