"""SmolVLA の学習を起動する（conf_data.py で作ったデータ × 学習の種）。

  python scripts\\conf\\conf_train.py dry-run R 1000 --data hover2          渡す設定と、前回の課題の Rreal の設定との違いを出す（学習しない）
  python scripts\\conf\\conf_train.py start R 1000 --data hover2 [--smoke]  学習する（GPU を使う。前景で 1 本ずつ）
  python scripts\\conf\\conf_train.py status                                 N・R × 種の学習の進み（既定のデータ base の学習だけ見る）

設定は前回の課題の Rreal・Nreal の起動の設定の写し（configs/conf_train_base/）をそのまま使い、データセット・種・note だけを替える（ほかが違えば止める）。
元の設定があれば、写しが元とバイト単位で同じことも確かめる。smolvla_libero から行動エキスパートだけを 20000 ステップ学習する（Rreal と同じ）。
データは outputs/conf/data/ の --data のファイル（確かめが通っていなければ止める）。confR1000hv2〜confR1004hv2 は R × 種 1000〜1004 × --data hover2。
書くもの：outputs/conf/train_cfg/・outputs/conf/train/<実行名>/・outputs/conf/train_logs/・outputs/conf/train_wrap/。"""
import argparse
import contextlib
import json
import pathlib
import sys
import time

from recovla.common import config, provenance

ROOT = config.ROOT
OUT = ROOT / "outputs" / "conf"
DATA = OUT / "data" / "data.json"
DATA_VARIANTS = {"base": ("data.json", ""), "x2": ("data_x2.json", "x2"), "noyaw": ("data_noyaw.json", "ny"),
                 "hover": ("data_hover.json", "hv"), "hovercue": ("data_hover_cue.json", "hvc"),
                 "hover2": ("data_hover2.json", "hv2"), "hovercue2": ("data_hover_cue2.json", "hvc2")}   # hover2・hovercue2：A の横ずらしの注入が hover でも働くスクリプトで作り直したデータ
# --data → (outputs/conf/data の中のファイル, 実行名の末尾の印)。x2：ヨーあり 2 倍の量、noyaw：ヨーなし、
# hover：スクリプトが物の真上で手首を回す、hovercue：それに手首画像からの向きの手がかりを足す（conf_data.py の VARIANTS）
LAYER_NOTES = {"noyaw": "no yaw, configs/conf_v1.yaml + conf_noyaw.yaml",
               "hover": "wrist yaw rotated above the object, configs/conf_v1.yaml + conf_hover.yaml",
               "hovercue": "wrist yaw rotated above the object + wrist yaw cue, configs/conf_v1.yaml + conf_hover.yaml",
               "hover2": "wrist yaw rotated above the object, configs/conf_v1.yaml + conf_hover.yaml, A lateral fixed",
               "hovercue2": "wrist yaw rotated above the object + wrist yaw cue, configs/conf_v1.yaml + conf_hover.yaml, A lateral fixed"}
CFG_DIR, TRAIN_OUT, LOGS, WRAP = OUT / "train_cfg", OUT / "train", OUT / "train_logs", OUT / "train_wrap"
SRC_CFG = ROOT / "configs" / "conf_train_base"                            # 前回の課題の設定の写し
ORIG_CFG = pathlib.Path(r"C:\PAI\recovery_vla\outputs\real\regen\train_cfg")  # 元の設定（前回の課題のリポジトリ。無ければ照合しない）
BASE = {"R": "train_Rreals1000_20261014-082146.json", "N": "train_Nreals1000_20261014-104429.json"}
SEEDS = (1000, 1001, 1002, 1003, 1004)                       # 学習の種（1000 は前回の課題の Rreal・Nreal と同じ）
ALLOWED = {"dataset", "seed", "note"}


def dataset_of(kind: str, data: str = "base") -> dict:
    p = OUT / "data" / DATA_VARIANTS[data][0]
    d = json.loads(p.read_text(encoding="utf-8"))
    if not d["gate"]["pass"]:
        raise SystemExit(f"{p} のデータの確かめが通っていない（学習しない）")
    ds = d["datasets"][kind]
    if not (ds["convert_exit"] == 0 and ds["verify_exit"] == 0 and ds["verify_pass"]):
        raise SystemExit(f"{kind} の変換・照合が通っていない")
    return ds


def build(kind: str, seed: int, smoke: bool, dataset: str = None, data: str = "base") -> tuple:
    src = SRC_CFG / BASE[kind]
    orig = ORIG_CFG / BASE[kind]
    if orig.is_file() and orig.read_bytes() != src.read_bytes():
        raise SystemExit(f"{src} が課題の元の設定 {orig} と違う")
    base = json.loads(src.read_text(encoding="utf-8"))
    if dataset and not smoke:
        raise SystemExit("--dataset は --smoke のときだけ（ほかは data.json のデータを使う）")
    ds = {"dataset": dataset} if dataset else dataset_of(kind, data)
    layer = LAYER_NOTES.get(data, "wrist yaw, configs/conf_v1.yaml")
    cfg = dict(base, dataset=str(config.path(ds["dataset"])), seed=int(seed),
               note=f"Conference {kind} ({layer}) seed {seed}: {base['steps']} steps on {ds['dataset']} "
                    f"(= submission {kind}real settings)")
    if smoke:
        cfg.update(steps=200, save_freq=100, log_freq=10)
    diffs = sorted(k for k in set(base) | set(cfg) if base.get(k) != cfg.get(k))
    bad = [k for k in diffs if k not in ALLOWED and not (smoke and k in ("steps", "save_freq", "log_freq"))]
    if bad:
        raise SystemExit(f"課題の {kind}real の設定と、データ・種・note のほかでも違う: {bad}")
    return cfg, base, diffs, ds


def tag(kind: str, seed: int, smoke: bool, data: str = "base") -> str:
    return f"conf{kind}s{seed}{DATA_VARIANTS[data][1]}{'_smoke' if smoke else ''}"     # 例 confRs1000・confRs1000hv2


def cmd_dry(a) -> int:
    cfg, base, diffs, ds = build(a.kind, a.seed, a.smoke, a.dataset, a.data)
    print(json.dumps({"launcher_config": cfg, "diffs_from_submission": {k: [base.get(k), cfg.get(k)] for k in diffs}},
                     ensure_ascii=False, indent=1))
    return 0


def cmd_start(a) -> int:
    from recovla.policy import train_launcher as tl
    cfg, base, diffs, ds = build(a.kind, a.seed, a.smoke, a.dataset, a.data)
    for d in (CFG_DIR, TRAIN_OUT, LOGS, WRAP):
        d.mkdir(parents=True, exist_ok=True)
    t = tag(a.kind, a.seed, a.smoke, a.data)
    p = CFG_DIR / f"train_{t}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    t0 = time.time()
    code = tl.run(p, output_root=TRAIN_OUT, log_root=LOGS)
    runs = sorted(TRAIN_OUT.glob(f"{p.stem}_*"))
    (WRAP / f"train_{t}.json").write_text(json.dumps(
        {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": a.kind, "seed": a.seed, "smoke": a.smoke, "data": a.data,
         "config": str(p.relative_to(ROOT)), "exit": code, "wall_s": round(time.time() - t0, 1),
         "dataset": ds["dataset"], "manifest_sha256": ds.get("manifest_sha256"),
         "diffs_from_submission": {k: [base.get(k), cfg.get(k)] for k in diffs},
         "run_dir": str(runs[-1].relative_to(ROOT)) if runs else None, "provenance": provenance.record()},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8", newline="\n")
    return 0 if code == 0 else 2


def cmd_status(a) -> int:
    for kind in ("N", "R"):
        for s in SEEDS:
            w = WRAP / f"train_{tag(kind, s, False)}.json"
            info = json.loads(w.read_text(encoding="utf-8")) if w.is_file() else None
            print(f"{kind} s{s}: " + ("未" if info is None else f"exit {info['exit']}、{info['wall_s'] / 3600:.2f} h、{info['run_dir']}"))
    return 0


def main(argv=None) -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("dry-run", "start"):
        s = sub.add_parser(nm)
        s.add_argument("kind", choices=("N", "R"))
        s.add_argument("seed", type=int, choices=SEEDS)
        s.add_argument("--smoke", action="store_true", help="200 手だけ（起動の確かめ）")
        s.add_argument("--dataset", default=None, help="--smoke のときだけ: 使うデータセット（例 outputs/datasets/CONF_pilot_<日時>）")
        s.add_argument("--data", choices=tuple(DATA_VARIANTS), default="base",
                       help="使う生成のデータ。x2: data_x2.json（ヨーあり 2 倍）、noyaw: data_noyaw.json（ヨーなし）、hover 系は conf_data.py の VARIANTS")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    if a.cmd == "start":
        provenance.check()
    return {"dry-run": cmd_dry, "start": cmd_start, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
