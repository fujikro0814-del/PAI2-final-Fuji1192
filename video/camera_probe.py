"""LIBERO の場面にあるカメラの名前を並べ、各カメラの最初のコマを 1 枚の画像にする（確認用）。

  C:/PAI/libero_env/venv/Scripts/python.exe camera_probe.py <suite> <task_id> <init_state> <seed> <出力>.png
"""
import sys

import numpy as np
from PIL import Image, ImageDraw


def main() -> int:
    su, tid, k, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    from lerobot.envs import make_env
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.utils import NEW_ROLLOUT_OPTION
    venv = make_env(LiberoEnvConfig(task=su, task_ids=[tid]), n_envs=1, use_async_envs=False)[su][tid]
    lenv = venv.envs[0].unwrapped
    lenv.init_state_id = k
    venv.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    e = lenv._env.env
    m = e.sim.model
    names = [m.camera_id2name(i) for i in range(m.ncam)]
    print(names)
    W = 320
    sheet = Image.new("RGB", (W * len(names), W + 18), "white")
    d = ImageDraw.Draw(sheet)
    for n, c in enumerate(names):
        img = np.ascontiguousarray(e.sim.render(camera_name=c, width=W, height=W)[::-1])
        sheet.paste(Image.fromarray(img), (n * W, 18))
        d.text((n * W + 4, 2), c, fill="black")
    sheet.save(out)
    venv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
