"""LIBERO の環境をオフラインで組むための入力（wheel・assets・モデル・元の Python）の一覧（manifest）を作り、照合する。

make ：置き場のフォルダ <stage> の区分ごとに全ファイルのハッシュを取り、manifest.json を書く（wheel が lock と合うことも確かめる）
check：フォルダ（例：LIBERO の環境のフォルダ <root> の assets）を manifest の 1 つの区分と比べる（大きさと SHA256、余分なファイルがないこと）

  python -I libero\\libero_manifest.py make  --src <stage> --lock libero\\requirements_lock.txt --out <stage>\\manifest.json
  python -I libero\\libero_manifest.py check --manifest <m.json> --section assets --root <root>\\assets

区分：wheelhouse（*.whl だけ）、assets、hf_home、python（元の CPython。__pycache__ は数えない）。
終了コード 0 は全部一致、1 は違いあり（一覧を出す）、2 は使い方の誤り。"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

SECTIONS = ("wheelhouse", "assets", "hf_home", "python")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def long_path(root: Path) -> Path:
    """260 文字より深いファイルを黙って読み飛ばさないよう、\\\\?\\ を前に付けたパスにする。"""
    s = os.path.abspath(str(root))  # resolve() は割り当てたドライブを UNC パスに変えるので使わない
    if os.name != "nt" or s.startswith("\\\\?\\"):
        return Path(s)
    if s.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + s[2:])
    return Path("\\\\?\\" + s)


def list_files(section: str, root: Path) -> list[Path]:
    """区分に属するファイルを、長いパスの形の root の下で列挙する。"""
    root = long_path(root)
    if section == "wheelhouse":
        return sorted(p for p in root.glob("*.whl") if p.is_file())
    out = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise):
        rel_dir = Path(dirpath).relative_to(root).parts
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]  # Python が自分で書くので数えない
        if section == "assets" and rel_dir[:1] == (".cache",):
            continue  # HF のダウンロードの管理用で、assets ではない
        for f in filenames:
            p = Path(dirpath) / f
            p.stat()  # 読めないファイルなら例外を出す
            out.append(p)
    return sorted(out)


def _raise(err: OSError) -> None:
    raise err


def hash_tree(section: str, root: Path) -> dict:
    root = long_path(root)
    files = list_files(section, root)
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        digests = list(ex.map(sha256, files))
    entries = {}
    for p, d in zip(files, digests):
        entries[p.relative_to(root).as_posix()] = {"size": p.stat().st_size, "sha256": d}
    return {"n_files": len(entries), "bytes": sum(e["size"] for e in entries.values()), "files": entries}


def read_lock(lock: Path) -> dict[str, str]:
    pins = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, ver = line.split("==")
        pins[norm(name)] = ver
    return pins


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def wheel_name_version(fname: str) -> tuple[str, str]:
    # wheel のファイル名の形：<name>-<version>(-<build>)?-<py>-<abi>-<plat>.whl
    parts = fname[:-4].split("-")
    return norm(parts[0]), parts[1]


def cmd_make(a) -> int:
    src = Path(a.src)
    lock = Path(a.lock)
    pins = read_lock(lock)
    man = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "lock_file": lock.name,
        "lock_sha256": sha256(lock),
        "packages": pins,
        "sections": {},
    }
    for s in SECTIONS:
        t0 = time.time()
        man["sections"][s] = hash_tree(s, src / s)
        if man["sections"][s]["n_files"] == 0:
            print(f"STOP: no files in section {s} under {src / s}")
            return 1
        print(f"{s}: {man['sections'][s]['n_files']} files, {man['sections'][s]['bytes']} bytes "
              f"({time.time() - t0:.0f} s)")
    # lock の各パッケージに同じ版の wheel がちょうど 1 つあり、余分な wheel がないこと
    wheels = {}
    for fname in man["sections"]["wheelhouse"]["files"]:
        n, v = wheel_name_version(fname)
        wheels.setdefault(n, []).append(v)
    bad = []
    for n, v in pins.items():
        if wheels.get(n) != [v]:
            bad.append(f"pin {n}=={v} -> wheels {wheels.get(n)}")
    for n in wheels:
        if n not in pins:
            bad.append(f"extra wheel {n} {wheels[n]}")
    if bad:
        print("STOP: wheelhouse does not match the lock:\n  " + "\n  ".join(bad))
        return 1
    Path(a.out).write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"manifest written: {a.out} ({len(pins)} pins)")
    return 0


def cmd_check(a) -> int:
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    want = man["sections"][a.section]
    root = Path(a.root)
    if not root.is_dir():
        print(f"CHECK {a.section}: FAIL, missing folder {root}")
        return 1
    have = {p.relative_to(long_path(root)).as_posix(): p for p in list_files(a.section, root)}
    missing = sorted(set(want["files"]) - set(have))
    extra = sorted(set(have) - set(want["files"]))
    common = sorted(set(want["files"]) & set(have))
    wrong_size = [k for k in common if have[k].stat().st_size != want["files"][k]["size"]]
    to_hash = [k for k in common if k not in wrong_size]
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        digests = dict(zip(to_hash, ex.map(lambda k: sha256(have[k]), to_hash)))
    wrong_hash = [k for k in to_hash if digests[k] != want["files"][k]["sha256"]]
    nbytes = sum(have[k].stat().st_size for k in have)
    ok = not (missing or extra or wrong_size or wrong_hash)
    print(f"CHECK {a.section}: {'OK' if ok else 'FAIL'} files {len(have)}/{want['n_files']} "
          f"bytes {nbytes}/{want['bytes']} missing {len(missing)} extra {len(extra)} "
          f"size {len(wrong_size)} sha256 {len(wrong_hash)}")
    for label, xs in (("missing", missing), ("extra", extra), ("size", wrong_size), ("sha256", wrong_hash)):
        for k in xs[:20]:
            print(f"  {label}: {k}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--src", required=True)
    m.add_argument("--lock", required=True)
    m.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--manifest", required=True)
    c.add_argument("--section", required=True, choices=SECTIONS)
    c.add_argument("--root", required=True)
    a = ap.parse_args()
    return cmd_make(a) if a.cmd == "make" else cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
