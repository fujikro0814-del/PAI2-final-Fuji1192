"""試行の出どころの記録。code_version.py（コミット・未コミットの変更・主なファイルの SHA）に、
「どの場所のコードを読み込んだか」と「環境の版」を足す。

check() は、recovla がこのリポジトリの src から読み込まれていることを確かめる（別の場所に入った recovla を読み込んでいれば止める）。

    from recovla.common import provenance
    provenance.check()                # recovla が ROOT の下から読まれていなければ例外
    rec = provenance.record()         # 試行の記録の頭に書く辞書

    python -m recovla.common.provenance        # 今の出どころを表示"""
import hashlib
import importlib.metadata as md
import json
import pathlib
import platform
import subprocess
import sys

from recovla.common import code_version as cv
from recovla.common import power

ROOT = cv.ROOT
LOCK = ROOT / "env" / "requirements-lock.txt"
MODULES = ("recovla", "lerobot", "torch", "mujoco", "numpy", "transformers")


class ProvenanceError(RuntimeError):
    """読み込んだ recovla が ROOT の外にある（別の場所に入ったコードが動く）とき。"""


def module_paths() -> dict:
    """主なモジュールを読み込んだ場所と版。読み込めないものは None。"""
    out = {}
    for name in MODULES:
        try:
            mod = __import__(name)
        except Exception:                                     # noqa: BLE001  読めないものは記録だけ
            out[name] = None
            continue
        try:
            ver = md.version(name)
        except md.PackageNotFoundError:
            ver = getattr(mod, "__version__", None)
        out[name] = {"path": str(pathlib.Path(mod.__file__).resolve().parent), "version": ver}
    return out


def installed_sha256() -> str:
    """入っているパッケージ（名前==版）の一覧の SHA-256。lock と同じ環境かの目印。"""
    pkgs = sorted(f"{d.metadata['Name'].lower()}=={d.version}" for d in md.distributions() if d.metadata["Name"])
    return hashlib.sha256("\n".join(pkgs).encode()).hexdigest()


def gpu() -> dict:
    """GPU の名前と、ドライバ・CUDA の版。GPU がなければ空に近い辞書。"""
    info = {"cuda_available": False}
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["torch_cuda"] = torch.version.cuda
        if info["cuda_available"]:
            info["name"] = torch.cuda.get_device_name(0)
    except Exception:                                         # noqa: BLE001
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        if out.returncode == 0:
            info["driver"] = out.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def check(root=ROOT) -> None:
    """recovla が root の下の src から読まれていることを確かめる。違えば ProvenanceError。
    入口のスクリプトは最初にこれを呼ぶので、ここで Windows の省電力の抑制も切る（切り離して起動すると推論が約 2 倍遅くなるため。common/power.py）。"""
    if not power.state()["requested"]:
        power.disable_throttling()
    import recovla
    here = pathlib.Path(recovla.__file__).resolve()
    want = (pathlib.Path(root) / "src" / "recovla").resolve()
    if want not in (here, *here.parents):
        raise ProvenanceError(f"recovla を {here.parent} から読み込んだ。{want} のはず（別の場所の venv で動かしていないか）")


def record(root=ROOT) -> dict:
    """試行の記録の頭に書く出どころ。check() も通す。"""
    check(root)
    return {
        "code": cv.code_version(root),
        "root": str(pathlib.Path(root).resolve()),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "modules": module_paths(),
        "lock_sha256": cv.file_sha256(LOCK) if LOCK.is_file() else None,
        "installed_sha256": installed_sha256(),
        "gpu": gpu(),
        "power_throttling_off": power.state(),
    }


if __name__ == "__main__":
    print(json.dumps(record(), ensure_ascii=False, indent=1))
