"""LIBERO の環境（venv）を静的に確かめる（シミュレーションの実行・描画・方策の推論はしない）。

確かめるもの：Python の版、入っているパッケージの版が requirements_lock.txt と完全に一致すること、apply_patches.py の回避策、
import（torch・lerobot・robosuite・mujoco・LIBERO）、4 つのスイート（各 10 課題、BDDL と初期状態のファイル）、
方策（SmolVLA）のスナップショットとその元の VLM（設定とプロセッサ、オフライン）。
結果を <root>/check_env.json に書く（<root> は LIBERO の環境のフォルダ）。終了コード 0 は全部 OK、1 はどれかが失敗。
この環境の python で実行する（--lock の既定はこのファイルと同じフォルダの requirements_lock.txt）。

  <root>\\venv\\Scripts\\python.exe -I libero\\check_env.py --env-root <root>"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import re
import sys
import time
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
POLICY_REL = r"hf_home\hub\models--lerobot--smolvla_libero\snapshots\31d453f7edd78c839a8bbc39744a292686daf0de"
VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-root", default=r"C:\PAI\libero_env")
    ap.add_argument("--lock", default=str(Path(__file__).with_name("requirements_lock.txt")))
    a = ap.parse_args()
    root = Path(a.env_root).resolve()
    res: dict = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": {}}
    fails: list[str] = []

    def ok(name, cond, info=None):
        res["checks"][name] = {"ok": bool(cond), "info": info}
        print(f"{'OK  ' if cond else 'FAIL'} {name}: {info}")
        if not cond:
            fails.append(name)

    # Python の版と venv の場所
    ok("python_version", sys.version_info[:3] == (3, 12, 14), sys.version.split()[0])
    ok("python_prefix", Path(sys.prefix).resolve() == (root / "venv").resolve(), sys.prefix)

    # 入っているパッケージの版が requirements_lock.txt と一致するか
    pins = {}
    for line in Path(a.lock).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            n, v = line.split("==")
            pins[norm(n)] = v
    have = {norm(d.metadata["Name"]): d.version for d in md.distributions()}
    allowed_extra = {"pip"}  # venv 自身の pip（同梱の CPython の ensurepip で入るもの）
    missing = sorted(n for n in pins if n not in have)
    wrong = sorted(f"{n} {have[n]}!={pins[n]}" for n in pins if n in have and have[n] != pins[n])
    extra = sorted(n for n in have if n not in pins and n not in allowed_extra)
    ok("packages_match_lock", not (missing or wrong or extra),
       {"n_installed": len(have), "n_pins": len(pins), "missing": missing, "wrong": wrong, "extra": extra,
        "pip": have.get("pip")})
    ok("no_hf_egl_probe", "hf-egl-probe" not in have, "workaround 1")

    # .pth ファイルで設定した環境変数の既定値
    ok("env_LIBERO_CONFIG_PATH", os.environ.get("LIBERO_CONFIG_PATH") == str(root / "libero_cfg"),
       os.environ.get("LIBERO_CONFIG_PATH"))
    ok("env_HF_HOME", os.environ.get("HF_HOME") == str(root / "hf_home"), os.environ.get("HF_HOME"))
    ok("env_HF_HUB_OFFLINE", os.environ.get("HF_HUB_OFFLINE") == "1", os.environ.get("HF_HUB_OFFLINE"))
    ok("config_yaml", (root / "libero_cfg" / "config.yaml").is_file(), str(root / "libero_cfg" / "config.yaml"))

    # import できるかと版
    import torch

    ok("torch", torch.__version__ == pins["torch"] and torch.version.cuda == "12.6",
       {"version": torch.__version__, "cuda_build": torch.version.cuda})
    ok("torch_cuda_available", torch.cuda.is_available(),
       torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

    import mujoco
    import robosuite
    from robosuite import macros

    ok("mujoco", mujoco.__version__ == pins["mujoco"], mujoco.__version__)
    ok("robosuite_no_gpu_rendering", macros.MUJOCO_GPU_RENDERING is False, "workaround 3")
    ok("MUJOCO_GL_not_egl", os.environ.get("MUJOCO_GL") != "egl", os.environ.get("MUJOCO_GL"))
    rs_dll = Path(robosuite.__file__).parent / "utils" / "mujoco.dll"
    ok("robosuite_mujoco_dll", rs_dll.is_file(), "workaround 4")

    import libero.libero as LL
    from libero.libero import benchmark

    ok("libero_assets", Path(LL.get_assets_path()).resolve() == (root / "assets").resolve()
       and (root / "assets" / "scenes").is_dir(), LL.get_assets_path())

    from lerobot.envs.libero import TASK_SUITE_MAX_STEPS, get_task_init_states
    from lerobot.scripts import lerobot_eval  # noqa: F401

    ok("lerobot", have.get("lerobot") == "0.6.1", have.get("lerobot"))

    bench = benchmark.get_benchmark_dict()
    suites = {}
    for s in SUITES:
        suite = bench[s]()
        n = len(suite.tasks)
        bddl_ok = all(Path(LL.get_libero_path("bddl_files"), t.problem_folder, t.bddl_file).is_file()
                      for t in suite.tasks)
        n_init = [len(get_task_init_states(suite, i)) for i in range(n)]
        suites[s] = {"n_tasks": n, "bddl_ok": bddl_ok, "init_states": n_init,
                     "max_steps": TASK_SUITE_MAX_STEPS.get(s)}
        ok(f"suite_{s}", n == 10 and bddl_ok and min(n_init) >= 10, suites[s])

    # 方策のスナップショットと元の VLM（ファイルだけを読む。オフライン）
    pol = root / POLICY_REL
    cfgj = json.loads((pol / "config.json").read_text(encoding="utf-8")) if (pol / "config.json").is_file() else {}
    ok("policy_snapshot", cfgj.get("type") == "smolvla" and (pol / "model.safetensors").is_file(),
       {"path": str(pol), "type": cfgj.get("type"), "vlm": cfgj.get("vlm_model_name")})
    from transformers import AutoConfig, AutoProcessor

    vcfg = AutoConfig.from_pretrained(VLM)
    AutoProcessor.from_pretrained(VLM)
    ok("vlm_offline", vcfg.model_type is not None, {"name": VLM, "model_type": vcfg.model_type})

    res["ok"] = not fails
    res["fails"] = fails
    (root / "check_env.json").write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8",
                                         newline="\n")
    print("CHECK_ENV", "OK" if not fails else f"FAIL {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
