"""LIBERO の環境（venv）に、Windows で動かすための回避策を当てる（何度実行しても結果は同じ）。

回避策（番号：問題 → 対処）：
  1 hf-egl-probe が組み立てられない → 入れるときに --no-deps で避ける（check_env.py で確かめる）
  2 260 文字を超えるパス → 環境を短いパスのフォルダ <root> に置く（ここで確かめる）
  3 robosuite が EGL を使う → robosuite/macros.py の MUJOCO_GPU_RENDERING を False にする（GLFW/WGL で描画する）
  4 robosuite が utils/mujoco.dll を探す → mujoco/mujoco.dll をそこへ写す
  5 LIBERO が最初の import で input() を求める → LIBERO_CONFIG_PATH と config.yaml を先に書く。libero/libero/assets は
    <root>/assets へのジャンクションにする（ないと hf-libero が 400 MB を ~/.cache に落とす）
  6 Windows で方策のパスが壊れる → 実行スクリプト（run_libero_baseline.py など）が手元のスナップショットのフォルダと rename_map を渡す
ほかに、robosuite のログの書き先 "/tmp/robosuite.log"（今のドライブの直下）を <root>/tmp/robosuite.log に変える。
環境変数の既定値（LIBERO_CONFIG_PATH・HF_HOME・HF_HUB_OFFLINE）は site-packages の .pth ファイル 1 つで設定するので、
この venv の lerobot-eval もそのまま動く。結果を <root>/patches_applied.json に書く。終了コード 0 は全部当てた、1 は当て先が合わなかった。

  python -I libero\\apply_patches.py --env-root <root>"""
from __future__ import annotations

import _winapi
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

MAX_ROOT_LEN = 24  # 環境のフォルダのパスの文字数の上限（site-packages より下の部分は最長で約 153 文字）


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replace_once(path: Path, old: str, new: str) -> str:
    text = path.read_text(encoding="utf-8")
    if new in text and old not in text:
        return "already"
    n = text.count(old)
    if n != 1:
        raise RuntimeError(f"{path}: expected the text once, found {n}: {old!r}")
    # ファイルの改行コードを保つため、バイト列のまま置き換える
    path.write_bytes(path.read_bytes().replace(old.encode("utf-8"), new.encode("utf-8"), 1))
    return "applied"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-root", default=r"C:\PAI\libero_env")
    a = ap.parse_args()
    root = Path(a.env_root).resolve()
    sp = root / "venv" / "Lib" / "site-packages"
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "env_root": str(root), "patches": []}

    def note(name, status, **kw):
        rec["patches"].append({"name": name, "status": status, **kw})
        print(f"{name}: {status}")

    try:
        # 2 環境のフォルダのパスが短いこと
        if len(str(root)) > MAX_ROOT_LEN:
            raise RuntimeError(f"env root {root} is longer than {MAX_ROOT_LEN} chars (path-length workaround)")
        longest = max(len(str(p)) for p in sp.rglob("*"))
        if longest >= 250:
            raise RuntimeError(f"a path below site-packages is {longest} chars")
        note("2_short_root", "ok", root_len=len(str(root)), longest_path=longest)

        # 3 robosuite：Windows では EGL を使わない
        macros = sp / "robosuite" / "macros.py"
        st = replace_once(macros, "MUJOCO_GPU_RENDERING = True",
                          "MUJOCO_GPU_RENDERING = False  # libero_env patch: no EGL on Windows")
        note("3_robosuite_macros", st, file=str(macros), sha256=sha(macros))

        # robosuite のログファイルの書き先を <root>/tmp にする
        (root / "tmp").mkdir(exist_ok=True)
        logu = sp / "robosuite" / "utils" / "log_utils.py"
        target = (root / "tmp" / "robosuite.log").as_posix()
        st = replace_once(logu, 'logging.FileHandler("/tmp/robosuite.log")',
                          f'logging.FileHandler("{target}")')
        note("robosuite_log_path", st, file=str(logu), sha256=sha(logu), log=target)

        # 4 mujoco.dll を robosuite/utils に写す
        src_dll = sp / "mujoco" / "mujoco.dll"
        dst_dll = sp / "robosuite" / "utils" / "mujoco.dll"
        if dst_dll.exists() and sha(dst_dll) == sha(src_dll):
            st = "already"
        else:
            shutil.copy2(src_dll, dst_dll)
            st = "applied"
        note("4_mujoco_dll", st, sha256=sha(dst_dll))

        # 5a libero を最初に import する前に config.yaml を書く
        cfg_dir = root / "libero_cfg"
        cfg_dir.mkdir(exist_ok=True)
        lib = sp / "libero" / "libero"
        cfg = {
            "benchmark_root": str(lib),
            "bddl_files": str(lib / "bddl_files"),
            "init_states": str(lib / "init_files"),
            "datasets": str(root / "datasets"),
            "assets": str(root / "assets"),
        }
        body = "".join(f"{k}: {v}\n" for k, v in cfg.items())
        cfg_file = cfg_dir / "config.yaml"
        st = "already" if cfg_file.exists() and cfg_file.read_text(encoding="utf-8") == body else "applied"
        cfg_file.write_text(body, encoding="utf-8", newline="\n")
        note("5_libero_config", st, file=str(cfg_file))

        # 5b libero/libero/assets を <root>/assets へのジャンクションにする（管理者の権限は要らない）
        link = lib / "assets"
        assets = root / "assets"
        if not (assets / "scenes").is_dir():
            raise RuntimeError(f"assets missing at {assets}")
        if link.exists():
            if link.resolve() != assets.resolve():
                raise RuntimeError(f"{link} exists and is not a junction to {assets}")
            st = "already"
        else:
            _winapi.CreateJunction(str(assets), str(link))
            st = "applied"
        note("5_assets_junction", st, link=str(link), target=str(assets))

        # この venv のどの python でも効く環境変数の既定値（.pth ファイル）
        pth = sp / "zz_libero_env_defaults.pth"
        line = (
            "import os; "
            f"os.environ.setdefault('LIBERO_CONFIG_PATH', r'{cfg_dir}'); "
            f"os.environ.setdefault('HF_HOME', r'{root / 'hf_home'}'); "
            "os.environ.setdefault('HF_HUB_OFFLINE', '1')\n"
        )
        st = "already" if pth.exists() and pth.read_text(encoding="utf-8") == line else "applied"
        pth.write_text(line, encoding="utf-8", newline="\n")
        note("env_defaults_pth", st, file=str(pth))
    except Exception as e:  # noqa: BLE001
        note("ERROR", str(e))
        (root / "patches_applied.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8",
                                                   newline="\n")
        print(f"STOP: {e}")
        return 1

    (root / "patches_applied.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("patches done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
