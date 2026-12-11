"""学習データを作る：MuJoCo の立方体の箱入れ課題（手先のヨーあり、configs/conf_v1.yaml）で、前回の課題と同じ指定の教示をスクリプトで生成し、データセットに変換して照合する。CPU だけ。

  python scripts\\conf\\conf_data.py plan                    前回の課題の計画を写す（outputs/conf/data/plan.json）
  python scripts\\conf\\conf_data.py pilot [--workers 6]     試しの 30 本（通常 10・A 10・C 10）：生成、変換と照合、ヨーの点検
  python scripts\\conf\\conf_data.py gen-data --layer hover2 [--workers 6] [--resume outputs\\gen\\CONF_hv2_data_<日時>]
                                                            生成、R・N への変換と照合、確かめ → outputs/conf/data/data_hover2.json

- R ＝ 通常の教示 240 本 ＋ 回復の教示 90 本（A：掴み損ねからの回復 60、C：置き外しからの回復 30）、
  N ＝ 同じ通常 240 本 ＋ 回復と同じ配置・目標の通常 90 本。学習に使ったのは --layer hover2 の R（conf_train.py --data hover2）。
- 確かめ（gate）：捨てた割合 ≤ 10 %、変換と照合が通る、回復 90 本がそろう、フレーム数が前回の課題の R・N の ±20 % 以内、
  drz の標準偏差が 0 でない（noyaw は 0）。
- --layer（VARIANTS）：yaw は手のヨーを物に合わせてから掴むスクリプト、noyaw はヨーを切る、hover・hover2 は物の真上に来てから手首を回す、
  hovercue・hovercue2 はそれに手首画像からの向きの手がかりを足す。gen-x2 は通常の教示を 240 本足して量を 2 倍にする。
- 生成・変換・照合・1 本の性質は scripts/real/regen_data.py の関数をそのまま使う（場所の定数だけ替える）。"""
import argparse
import collections
import contextlib
import dataclasses
import importlib.util
import json
import pathlib
import shutil
import sys
import time

import numpy as np

from recovla.common import config, provenance

ROOT = config.ROOT
OUTS = config.path(config.load()["paths"]["outputs"])
CONF = OUTS / "conf" / "data"
GEN = OUTS / "gen"
MAIN = pathlib.Path(r"C:\PAI\recovery_vla")                    # 前回の課題のリポジトリ（読むだけ）
def _src(p: pathlib.Path, copy_name: str) -> pathlib.Path:
    """前回の課題の出力のパスを返す。無ければ outputs/conf/data/src/ の写しを使う。"""
    alt = CONF / "src" / copy_name
    return p if p.is_file() or not alt.is_file() else alt


SRC_PLAN = MAIN / "outputs" / "real" / "regen" / "plan.json"
SRC_DATA = _src(MAIN / "outputs" / "real" / "regen" / "data.json", "regen_data.json")
SRC_CUE = _src(MAIN / "outputs" / "f" / "data_cue.json", "data_cue.json")
LAYERS = {"yaw": True, "noyaw": "noyaw", "hover": "hover"}    # 世界の層 → generate に渡す conf の値（harness/v3_real.CONF_LAYERS）
YAW_CUE_PERIOD_DEG = 90.0                                      # 向きの手がかりの周期（立方体の対称。configs/conf_v1.yaml の period_deg と同じ）
PILOT_N = {"n": 10, "A": 10, "C": 10}
X2_NORMAL_SEEDS = {"empty": (21000, 60), "prefilled_1": (21100, 15), "prefilled_2": (21200, 30)}   # gen-x2 で足す通常の教示の種（元のデータは 20000・20100・20200 から）


def load_regen():
    """scripts/real/regen_data.py を読み込み、場所の定数を outputs/conf 用に替える（ファイルは書き換えない）。"""
    spec = importlib.util.spec_from_file_location("regen_for_conf", ROOT / "scripts" / "real" / "regen_data.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.GEN, m.REGEN, m.DATA_CUE = GEN, CONF, SRC_CUE
    return m


@contextlib.contextmanager
def conf_world(layer: str = "yaw"):
    """生成の間だけ、generate_real.generate に世界の層（switches の conf に LAYERS[layer]）を渡す。"""
    from recovla.expert import generate_real as GR
    orig = GR.generate

    def generate(specs, run_dir, world="v3_real", **kw):
        sw = dict(kw.pop("switches", None) or {}, conf=LAYERS[layer])
        return orig(specs, run_dir, world=world, switches=sw, **kw)
    GR.generate = generate
    try:
        yield
    finally:
        GR.generate = orig


def sha(p) -> str:
    import hashlib
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def world_record(R) -> dict:
    w = R.check_world()                                       # v3_real.yaml が前回の課題の値と同じか（違えば止まる）
    w["conf_layer"] = {"config": "configs/conf_v1.yaml", "sha256": sha(config.CONFIG_DIR / "conf_v1.yaml")}
    return w


def cmd_plan(a) -> int:
    CONF.mkdir(parents=True, exist_ok=True)
    src = json.loads(SRC_PLAN.read_text(encoding="utf-8"))
    if not src["regen_check"]["ok"]:
        raise SystemExit(f"{SRC_PLAN} の確かめが通っていない")
    p = CONF / "plan.json"
    body = {**src, "conf_source": {"path": str(SRC_PLAN), "sha256": sha(SRC_PLAN)}}
    if p.is_file():
        old = json.loads(p.read_text(encoding="utf-8"))
        if old["normal"] != body["normal"] or old["recovery"] != body["recovery"]:
            raise SystemExit(f"{p} がすでにあり、課題の計画と違う（消さずに止める）")
        print(f"[conf] {p} はすでにあり、中身は同じ", flush=True)
        return 0
    p.write_text(json.dumps(body, ensure_ascii=False, indent=2, default=str), encoding="utf-8", newline="\n")
    print(f"[conf] wrote {p}", flush=True)
    return 0


def yaw_props(ep: pathlib.Path) -> dict:
    """1 本のヨーの性質: 指令のヨーの範囲（始めから）、変換前の 0.1 s あたりの最大の差、7 軸目の範囲。"""
    z = np.load(ep / "data.npz")
    y = np.asarray(z["yaw_des"], float)
    d = y[2::2] - y[:-2:2] if len(y) > 2 else np.zeros(1)
    q7 = np.asarray(z["joints"][:, 6], float)
    return {"yaw_range_deg": [round(float(np.degrees(y.min() - y[0])), 2), round(float(np.degrees(y.max() - y[0])), 2)],
            "drz_abs_max_deg": round(float(np.degrees(np.abs(d).max())), 3),
            "yaw_end_minus_start_deg": round(float(np.degrees(y[-1] - y[0])), 3),
            "q7_range": [round(float(q7.min()), 3), round(float(q7.max()), 3)]}


def action_stats(ds_rel: str) -> dict:
    st = json.loads((config.path(ds_rel) / "meta" / "stats.json").read_text(encoding="utf-8"))["action"]
    return {"mean": [round(float(v), 6) for v in st["mean"]], "std": [round(float(v), 6) for v in st["std"]]}


def cmd_pilot(a) -> int:
    R = load_regen()
    world = world_record(R)
    plan = json.loads((CONF / "plan.json").read_text(encoding="utf-8"))
    R.PILOT_N = PILOT_N
    specs = R.pilot_specs(plan)
    stamp = config.path(a.resume).name.rsplit("_", 1)[-1] if a.resume else time.strftime("%Y%m%d-%H%M%S")
    run = config.path(a.resume) if a.resume else GEN / f"CONF_pilot_{stamp}"
    t0 = time.perf_counter()
    with conf_world():
        results, chunks = R.generate_resumable(specs, run, a.workers, a.chunk_groups)
    gen_wall = time.perf_counter() - t0
    name = f"CONF_pilot_{stamp}"
    entries = [{"run": r["_run"], "key": R.saved_name(r)} for r in results if r["success"]]
    conv = R.convert_verify(name, entries, "conference pilot: normal 10 + A 10 + C 10, world v3_real + conf_v1 (wrist yaw)")
    frames = R.conversion_frames(conv["dataset"])
    rows = []
    for s, r in zip(specs, results):
        row = {"kind": s.kind, "seed": s.layout_seed, "color": s.color, "success": r["success"], "retries": r["retries"],
               "attempts": R.attempt_rows(r)}
        if r["success"]:
            ep = config.path(r["_run"]) / R.saved_name(r)
            row["props"] = R.episode_props(ep, frames)
            row["yaw"] = yaw_props(ep)
        rows.append(row)
    summary = {}
    for kind in ("n", "A", "C"):
        rs = [x for x in rows if x["kind"] == kind]
        ok = [x for x in rs if x["success"]]
        ih = [x["props"]["in_hand"] for x in ok if x["props"].get("in_hand")]
        summary[kind] = {"specs": len(rs), "success": len(ok), "retried": sum(x["retries"] > 0 for x in rs),
                         "attempt_failures": dict(collections.Counter(y["failure"] for x in rs for y in x["attempts"] if y["failure"])),
                         "abs_yaw_off_lifted_deg": R._stats([abs(h["yaw_off_lifted_deg"]) for h in ih]),
                         "yaw_off_lifted_over_5deg": sum(abs(h["yaw_off_lifted_deg"]) > 5 for h in ih),
                         "yaw_end_minus_start_deg": R._stats([abs(x["yaw"]["yaw_end_minus_start_deg"]) for x in ok]),
                         "drz_abs_max_deg": R._stats([x["yaw"]["drz_abs_max_deg"] for x in ok]),
                         "q7_min": min((x["yaw"]["q7_range"][0] for x in ok), default=None),
                         "q7_max": max((x["yaw"]["q7_range"][1] for x in ok), default=None)}
    stats = action_stats(conv["dataset"]) if conv["verify_pass"] else None
    out = {"check": "conf_pilot", "written": time.strftime("%Y-%m-%d %H:%M:%S"), "world": world, "run": R.rel(run),
           "chunks": chunks, "generation_wall_s": round(gen_wall, 1), "workers": a.workers, "convert": conv,
           "action_stats": stats, "summary": summary, "rows": rows, "provenance": provenance.record()}
    CONF.mkdir(parents=True, exist_ok=True)
    (CONF / "pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8", newline="\n")
    for k, sm in summary.items():
        print(f"{k}: 成功 {sm['success']}/{sm['specs']}、作り直し {sm['retried']}、持ち上げ時の指と面のずれ {sm['abs_yaw_off_lifted_deg']}", flush=True)
    print(f"変換 {conv['convert_exit']}・照合 {'PASS' if conv['verify_pass'] else 'FAIL'}、行動の標準偏差 {stats and stats['std']}", flush=True)
    return 0 if conv["verify_pass"] and all(x["success"] for x in rows) else 1


VARIANTS = {   # gen-data（--layer）と gen-x2 の違い：世界の層・生成の置き場所・データセットの名前・書く先・drz の確かめ・量の倍数・向きの手がかり
    "yaw": {"layer": "yaw", "run": "CONF_data", "ds": "conf", "out": "data.json", "drz": "nonzero", "scale": 1,
            "rule": "wrist yaw, configs/conf_v1.yaml"},
    "noyaw": {"layer": "noyaw", "run": "CONF_ny_data", "ds": "confny", "out": "data_noyaw.json", "drz": "zero", "scale": 1,
              "rule": "no yaw, configs/conf_v1.yaml + conf_noyaw.yaml"},
    "x2": {"layer": "yaw", "run": "CONF_x2_data", "ds": "confx2", "out": "data_x2.json", "drz": "nonzero", "scale": 2,
           "rule": "wrist yaw, configs/conf_v1.yaml, twice the episodes"},
    # hover：スクリプトが物の真上に来てから手首を回す。hovercue：同じ生成に手首画像からの向きの手がかりを足す
    "hover": {"layer": "hover", "run": "CONF_hv_data", "ds": "confhv", "out": "data_hover.json", "drz": "nonzero", "scale": 1,
              "rule": "wrist yaw rotated above the object, configs/conf_v1.yaml + conf_hover.yaml"},
    "hovercue": {"layer": "hover", "run": "CONF_hvc_data", "ds": "confhvc", "out": "data_hover_cue.json", "drz": "nonzero",
                 "scale": 1, "yaw_cue": True,
                 "rule": "wrist yaw rotated above the object, configs/conf_v1.yaml + conf_hover.yaml, with the wrist yaw cue"},
    # hover2・hovercue2：A の横ずらしの注入が hover でも働くスクリプトで、hover・hovercue と同じ指定を作り直したもの
    "hover2": {"layer": "hover", "run": "CONF_hv2_data", "ds": "confhv2", "out": "data_hover2.json", "drz": "nonzero", "scale": 1,
               "rule": "wrist yaw rotated above the object, configs/conf_v1.yaml + conf_hover.yaml (A lateral fixed, 5c94d31)"},
    "hovercue2": {"layer": "hover", "run": "CONF_hvc2_data", "ds": "confhvc2", "out": "data_hover_cue2.json", "drz": "nonzero",
                  "scale": 1, "yaw_cue": True,
                  "rule": "wrist yaw rotated above the object, configs/conf_v1.yaml + conf_hover.yaml, with the wrist yaw cue"
                          " (A lateral fixed, 5c94d31)"},
}


def x2_normal_specs() -> list:
    """gen-x2 で足す通常の教示 240 本の指定：30_f.py の cmd_plan と同じ作り（配置の種類ごとの種の数も同じ）で、種の帯だけ X2_NORMAL_SEEDS。"""
    from recovla.sim import scene
    out = []
    for lk, (base, n) in X2_NORMAL_SEEDS.items():
        for seed in range(base, base + n):
            lay = scene.sample_layout(seed, lk)
            out += [{"seed": seed, "color": c, "layout_kind": lk, "start": lay.start} for c in lay.table_colors]
    return out


def read_done_run(R, run: pathlib.Path) -> dict:
    """終わった生成の結果を、生成し直さずに読む（generate_resumable の「終わっている」と同じ読み方）。"""
    by = {}
    for d in sorted(run.glob("chunk_*")):
        if not (d / "timing.json").is_file():
            raise SystemExit(f"{d} が終わっていない")
        for ln in (d / "generation.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["_run"] = R.rel(d)
                by[(r["kind"], r["layout_seed"], r["color"])] = r
    return by


def cmd_gen_data(a) -> int:
    import concurrent.futures
    from recovla.common import code_version
    from recovla.expert import generate as G
    R = load_regen()
    world = world_record(R)
    var = "x2" if a.cmd == "gen-x2" else a.layer
    V = VARIANTS[var]
    world["conf_layer"]["variant"] = var
    if var == "noyaw":
        world["conf_layer"]["noyaw"] = {"config": "configs/conf_noyaw.yaml", "sha256": sha(config.CONFIG_DIR / "conf_noyaw.yaml")}
    if V["layer"] == "hover":
        world["conf_layer"]["hover"] = {"config": "configs/conf_hover.yaml", "sha256": sha(config.CONFIG_DIR / "conf_hover.yaml")}
    if V.get("yaw_cue"):                                       # 変換の引数に向きの手がかりを足す（regen_data.convert_verify が読む）
        base_args = R.cue_args
        R.cue_args = lambda: base_args() + ["--yaw-cue", str(YAW_CUE_PERIOD_DEG)]
    plan = json.loads((CONF / "plan.json").read_text(encoding="utf-8"))
    normal, rec_specs, twin_specs, cells = R.production_specs(plan)
    base_by = {}
    if var == "x2":
        base = json.loads((CONF / "data.json").read_text(encoding="utf-8"))
        base_by = read_done_run(R, config.path(base["run"]))
        miss = [R.spec_key(s) for s in normal + rec_specs + twin_specs if R.spec_key(s) not in base_by]
        if miss:
            raise SystemExit(f"元の生成 {base['run']} に無い指定: {miss[:5]}")
        extra = [G.EpisodeSpec(s["seed"], s["color"], s["layout_kind"], "n") for s in x2_normal_specs()]
        clash = {R.spec_key(s) for s in extra} & set(base_by)
        if clash:
            raise SystemExit(f"足す通常の種が元の生成と重なる: {sorted(clash)[:5]}")
        specs = extra                                          # 生成するのは足す通常だけ
        normal = normal + extra
        cells = [(k, lk, need * V["scale"], cands) for k, lk, need, cands in cells]
    else:
        specs = normal + rec_specs + twin_specs
    stamp = config.path(a.resume).name.rsplit("_", 1)[-1] if a.resume else time.strftime("%Y%m%d-%H%M%S")
    run = config.path(a.resume) if a.resume else GEN / f"{V['run']}_{stamp}"
    if not a.resume and run.exists():
        raise SystemExit(f"{run} がすでにある")
    print(f"[conf] {var} の生成: {len(specs)} 本（通常 {len(normal)}・復帰の候補 {len(rec_specs)}・相手の通常 {len(twin_specs)}）→ {R.rel(run)}", flush=True)
    if a.dry:
        need = {f"{k}/{lk}": n for k, lk, n, _ in cells}
        print(json.dumps({"variant": var, "generate": len(specs), "normal": len(normal), "need": need,
                          "base_results": len(base_by), "base_ok": sum(r["success"] for r in base_by.values())}, ensure_ascii=False))
        return 0
    t0 = time.perf_counter()
    with conf_world(V["layer"]):
        results, chunks = R.generate_resumable(specs, run, a.workers, a.chunk_groups)
    gen_wall = time.perf_counter() - t0
    by = {**base_by, **{(r["kind"], r["layout_seed"], r["color"]): r for r in results}}
    normal_ok, normal_keys, chosen, cell_rows = R.choose(normal, cells, by)
    dropped = {}
    for k in sorted({c[0] for c in cells}):
        rk = [r for r in cell_rows if r["kind"] == k]
        ex, dr = sum(r["examined"] for r in rk), sum(r["dropped"] for r in rk)
        dropped[k] = {"dropped": dr, "examined": ex, "ratio": round(dr / ex, 4) if ex else None}
    nd = len(normal) - len(normal_keys)
    dropped["normal"] = {"dropped": nd, "examined": len(normal), "ratio": round(nd / len(normal), 4)}
    stop = any(v["ratio"] is not None and v["ratio"] > R.DROPPED_STOP for v in dropped.values())
    entries = {"R": [{"run": r, "key": k} for r, k in normal_keys] + [{"run": c["recovery"][0], "key": c["recovery"][1]} for c in chosen],
               "N": [{"run": r, "key": k} for r, k in normal_keys] + [{"run": c["twin"][0], "key": c["twin"][1]} for c in chosen]}
    n_norm, n_rec = len(normal_keys), len(chosen)
    if var == "yaw":                                           # yaw の説明文は変えない（作り直してもマニフェストが同じになるように）
        rules = {"R": "conference R (wrist yaw, configs/conf_v1.yaml): normal 240 + recovery A 60 / C 30, same specs as the submission regen plan",
                 "N": "conference N (wrist yaw): the same normal 240 + one-shot normal demos on the same 90 recovery layouts and targets"}
    else:
        rules = {"R": f"conference R ({V['rule']}): normal {n_norm} + recovery {n_rec} (A / C), specs of the submission regen plan"
                      + (" + normal seeds 21000-" if var == "x2" else ""),
                 "N": f"conference N ({V['rule']}): the same normal {n_norm} + one-shot normal demos on the same {n_rec} recovery layouts and targets"}
    names = {"R": f"R_{V['ds']}_{stamp}", "N": f"N_{V['ds']}_{stamp}"}
    datasets = {}
    if not stop:
        with concurrent.futures.ThreadPoolExecutor(2) as ex:
            futs = {k: ex.submit(R.convert_verify, names[k], entries[k], rules[k]) for k in ("R", "N")}
            datasets = {k: f.result() for k, f in futs.items()}
    src = json.loads(SRC_DATA.read_text(encoding="utf-8"))["datasets"]
    gate = {"discard_rate_le_10pct": not stop, "dropped_by_kind": dropped,
            "recovery_90_present": sum(r["got"] for r in cell_rows) == sum(c[2] for c in cells) and all(r["short"] == 0 for r in cell_rows)}
    drz_key = "drz_std_nonzero" if V["drz"] == "nonzero" else "drz_std_zero"
    for k, ds in datasets.items():
        ratio = ds["frames"] / (src[k]["frames"] * V["scale"]) if ds.get("frames") else None    # x2 は前回の課題のフレーム数の 2 倍と比べる
        gate[f"{k}_verify_pass"] = ds["convert_exit"] == 0 and ds["verify_exit"] == 0 and ds["verify_pass"]
        gate[f"{k}_frames"] = {"new": ds.get("frames"), "submission": src[k]["frames"], "scale": V["scale"],
                               "ratio": round(ratio, 4) if ratio else None}
        gate[f"{k}_frames_within_20pct"] = ratio is not None and abs(ratio - 1.0) <= R.FRAME_TOL
        st = action_stats(ds["dataset"]) if gate[f"{k}_verify_pass"] else None
        gate[f"{k}_action_stats"] = st
        gate[f"{k}_{drz_key}"] = bool(st and (st["std"][5] > 1e-4 if V["drz"] == "nonzero" else st["std"][5] <= 1e-6))
    gate["normal_part_identical"] = entries["R"][:len(normal_keys)] == entries["N"][:len(normal_keys)]
    gate["episodes_each"] = {"R": len(entries["R"]), "N": len(entries["N"]), "want": 330 * V["scale"]}
    gate["episodes_match"] = len(entries["R"]) == len(entries["N"]) == 330 * V["scale"]
    keys = ["discard_rate_le_10pct", "recovery_90_present", "R_verify_pass", "N_verify_pass", "R_frames_within_20pct",
            "N_frames_within_20pct", f"R_{drz_key}", f"N_{drz_key}", "normal_part_identical"]
    if var != "yaw":
        keys.append("episodes_match")
    gate["pass"] = all(gate.get(k) for k in keys)
    gate["checked"] = keys
    out = {"check": "conf_data", "variant": var, "written": time.strftime("%Y-%m-%d %H:%M:%S"), "world": world, "run": R.rel(run),
           "base_run": base["run"] if var == "x2" else None,
           "chunks": chunks, "generation_wall_s": round(gen_wall, 1), "workers": a.workers,
           "n_specs": {"normal": len(normal), "recovery_candidates": len(rec_specs), "twins": len(twin_specs), "total": len(specs),
                       "generated_here": len(specs)},
           "attempt_failures": dict(collections.Counter(x["failure"] for r in results for x in r["attempts"] if x["failure"])),
           "recovery": {"cells": cell_rows}, "chosen": chosen, "names": names, "datasets": datasets, "gate": gate,
           "code_version": code_version.code_version(), "provenance": provenance.record()}
    CONF.mkdir(parents=True, exist_ok=True)
    dst = CONF / V["out"]
    if var == "yaw" and dst.is_file() and not a.resume:
        raise SystemExit(f"{dst} がすでにある（消さずに止める）")
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8", newline="\n")
    print(f"[conf] データの確かめ（{V['out']}）: {'通過' if gate['pass'] else '外れ'}", flush=True)
    for k in keys:
        print(f"  {k}: {gate.get(k)}", flush=True)
    return 0 if gate["pass"] else 1


def main(argv=None) -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    provenance.check()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    for nm, groups in (("pilot", 12), ("gen-data", 40), ("gen-x2", 40)):
        s = sub.add_parser(nm)
        s.add_argument("--workers", type=int, default=6)
        s.add_argument("--chunk-groups", type=int, default=groups)
        s.add_argument("--resume", default=None)
        if nm == "gen-data":
            s.add_argument("--layer", choices=("yaw", "noyaw", "hover", "hovercue", "hover2", "hovercue2"), default="yaw",
                           help="noyaw: ヨーを切る（configs/conf_noyaw.yaml）、hover: スクリプトが物の真上で回す（conf_hover.yaml）、"
                                "hovercue: hover に手首画像の向きの手がかりを足す、hover2・hovercue2: 横ずらしの直しの後の作り直し")
        if nm != "pilot":
            s.add_argument("--dry", action="store_true", help="生成しない: 数と必要数だけ出す")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "pilot": cmd_pilot, "gen-data": cmd_gen_data, "gen-x2": cmd_gen_data}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
