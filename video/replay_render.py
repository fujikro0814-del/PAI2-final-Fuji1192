"""記録した行動を LIBERO で再生して映像を書き出す（方策は動かさない）。

フルロールアウトの記録（<試行>.json と <試行>.npz）の行動を、同じ課題・同じ初期状態・同じ環境の種で 1 ステップずつ
環境に入れ、各ステップの後に見下ろしのカメラ（agentview）を描画する。再生した手先の位置を記録と比べ、
同じ経過になったかを json に書く（描画は物理に影響しない）。

  <LIBERO の環境の python> video/replay_render.py --rec <記録>/<試行>.json --out video/clips/<名前>.npz [--size 640] [--camera agentview]

出力: <出力>.npz（frames: [T+1, H, W, 3] uint8、20 Hz）と <出力>.json（成否・記録との一致）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "libero"))
from survey_libero_failures import Recorder  # noqa: E402  記録と同じ形で手先などを読む


def render(e, cam: str, size: int) -> np.ndarray:
    img = e.sim.render(camera_name=cam, width=size, height=size)
    return np.ascontiguousarray(img[::-1])            # MuJoCo の画像は上下が逆


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--camera", default="agentview")
    a = ap.parse_args()
    rec_json = Path(a.rec)
    meta = json.loads(rec_json.read_text(encoding="utf-8"))
    arr = np.load(rec_json.with_suffix(".npz"))
    acts = arr["action"]

    from lerobot.envs import make_env
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.utils import NEW_ROLLOUT_OPTION

    su, tid, k, seed = meta["suite"], int(meta["task_id"]), int(meta["init_state"]), int(meta["env_seed"])
    venv = make_env(LiberoEnvConfig(task=su, task_ids=[tid]), n_envs=1, use_async_envs=False)[su][tid]
    lenv = venv.envs[0].unwrapped
    lenv.init_state_id = k
    rec = Recorder()
    venv.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    rec(venv)
    e = lenv._env.env
    frames = [render(e, a.camera, a.size)]
    success, n_steps = False, len(acts)
    for t, act in enumerate(acts):
        _, _, term, _, info = venv.step(np.asarray(act, np.float32)[None])
        rec(venv)
        frames.append(render(e, a.camera, a.size))
        ok = bool(np.asarray(info.get("is_success", [False])).reshape(-1)[0])
        if ok or bool(np.asarray(term).reshape(-1)[0]):
            success, n_steps = ok, t + 1
            break
    got = rec.arrays()
    L = min(len(got["eef"]), len(arr["eef"]))
    diff = float(np.max(np.abs(got["eef"][:L] - arr["eef"][:L]))) if L else None
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), frames=np.asarray(frames, np.uint8))
    res = {"rec": str(rec_json), "suite": su, "task_id": tid, "init_state": k, "env_seed": seed, "task": meta["task"],
           "level": meta.get("level"), "rec_success": meta.get("success"), "replay_success": success,
           "rec_n_steps": meta.get("n_steps"), "replay_n_steps": n_steps, "len_compared": L,
           "eef_max_abs_diff_m": diff, "identical": bool(diff == 0.0 and L == len(arr["eef"])),
           "camera": a.camera, "size": a.size, "fps": 20}
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res, ensure_ascii=False))
    venv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
