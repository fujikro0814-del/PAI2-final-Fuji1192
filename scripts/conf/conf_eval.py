"""MuJoCo の立方体の箱入れ課題で、学習した SmolVLA 方策の分岐ロールアウトとフルロールアウトを実行する（GPU を使う）。

  python scripts\\conf\\conf_eval.py branch --exp MAIN --model confR1000hv2 --levels naive,E44b5,ZEROSb5 --induce NAT --trials natural:300000:100 --time-limit 90 [--shard 0/3]
  python scripts\\conf\\conf_eval.py full --exp S7 --model confR1000hv2 --level H44b5 --latency measured --trials natural:302000:20 --time-limit 90 [--shard 0/2]
  python scripts\\conf\\conf_eval.py count --exp MAIN     揃った試行の件数だけ出す

--model は confR1000hv2〜confR1004hv2（conf_train.py で学習した重み）か、Rreal・Nreal（前回の課題の重み）。世界は試行ごとに作り直す。
- branch：種ごとに、まずガイダンスなし（naive）で実行して推論ごとの行動チャンクを記録し（基準ロールアウト）、ほかの設定では分岐点の前まで
  その記録を再生して、分岐点の推論から各設定に替える（分岐ロールアウト）。分岐点までの状態の記録の一致を branch.prefix_identical に書く。
  分岐点は、--induce NAT では最初の自然な失敗（掴み損ね NAT_GM・落下 NAT_DROP）の始まりの後の最初の推論、--induce P1 では把持失敗の誘発の後の最初の推論。
  --b2-levels は失敗の確定の後の最初の推論（B2）、--bd-levels は失敗を起こした指令を出した推論（BD）でも分岐する。
  --shadow は RTC の推論ごとに、同じ観測と雑音から作ったガイダンスなしのチャンク（参照チャンク）も記録する。--s3 は分岐点から参照チャンクつきで
  実行し（A）、参照チャンクのグリッパが開く最初の推論で、グリッパ成分（B）かチャンク全体（C）を参照チャンクに置き換えて続ける（<設定>_NAT_S3A・_S3B・_S3C）。
- s6：記録を再生し、分岐点の後の推論から設定を替えて続ける（--part first は E44b5_NAT_S3A の記録から、--part bd は落下の BD から）。
- full：試行の最初から 1 つの設定で実行する（フルロールアウト）。
- 推論遅延は --latency fixed で全条件 0.35 s（d = 4）・s = 6、measured で方式ごとの実測分布・s = 8（branch_check.set_latency）。
- 記録は outputs/conf/eval/<exp>/<model>/<条件>/<種>_<色>.json（meta）・.npz（状態の記録）・_rt.json（実行系の記録）・
  _chunks.npz（推論ごとの行動チャンク）。meta を最後に書くので、meta がある試行は揃っている（中断しても続きから実行できる）。"""
import argparse
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import sys
import time

import numpy as np

import branch_check as B
from recovla.common import config, provenance

os.environ.setdefault("HF_HOME", str(config.path(config.load()["paths"]["models_home"])))   # ネットワークなしで SmolVLM2 を読む
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = provenance.ROOT
OUT = ROOT / "outputs" / "conf" / "eval"
TIME_LIMIT_S = 60.0                                           # --time-limit の既定 [s]
LEVELS = {                                                    # ガイダンスの設定。horizon はガイダンス範囲 E（ステップ数。10 Hz なので 10 ＝ 1.0 s）、schedule は重みの形、beta は β
    "naive": None,
    "ZEROSb5": {"horizon": 44, "schedule": "ZEROS", "beta": 5.0},    # 遅延区間のみ：推論遅延の区間（d = 4 ステップ）だけ重み 1、β=5
    "E10Lb10": {"horizon": 10, "schedule": "LINEAR", "beta": 10.0},  # LeRobot 既定：範囲 10・線形減衰・β=10
    "E10b5": {"horizon": 10, "schedule": "EXP", "beta": 5.0},        # 範囲 10（1.0 s）・指数減衰・β=5
    "E20b5": {"horizon": 20, "schedule": "EXP", "beta": 5.0},        # 範囲 20（2.0 s）・指数減衰・β=5
    "E44b5": {"horizon": 44, "schedule": "EXP", "beta": 5.0},        # 重複区間全体（44 ステップ＝4.4 s）・指数減衰・β=5（RTC の原論文と同じ決め方）
    "E44b1": {"horizon": 44, "schedule": "EXP", "beta": 1.0},        # 重複区間全体・指数減衰・β=1
    # 重みを掛ける次元を変えた設定（範囲 44・指数減衰・β=5）：前チャンクへ寄せる次元を並進・回転（dx…drz）だけ（arm）／グリッパだけ（gripper）にする
    "E44b5arm": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "dims": "arm"},
    "E44b5grip": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "dims": "gripper"},
    # ガイダンスなし＋グリッパの開閉の絞り（「開」の指令が 5 ステップ続いたときだけ開く。閾値 0・最短の保持 0・open_steps 5）。
    # 分岐ロールアウトでは、分岐点のチャンクが使われ始めたステップから効かせる
    "naiveK5": {"rtc": False, "gripper_gate": {"enabled": True, "close": 0.0, "open": 0.0, "min_hold_s": 0.0, "open_steps": 5}},
    # ヤコビアンとマスクを設定の側で決める（--jacobian・--mask-padding とは一緒に使わない）。--levels に並べれば同じ基準ロールアウトから分岐できる。
    # マスクは行動の本物の次元（7）より後ろの詰め物の次元のずれを 0 にする（rtc_guided の real_dim）
    "E44b5m": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "jacobian": "identity", "mask_padding": True},    # 範囲 44・指数減衰・β=5、J = I、詰め物の次元のマスクあり（マスクだけの効果を見る）
    "E44b5vjpm": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "jacobian": "vjp", "mask_padding": True},     # 範囲 44・指数減衰・β=5、J をベクトル・ヤコビアン積で計算、マスクあり（RTC の原論文に近い形）
    # 成分ごとに重みの形を変えた設定（rtc_guided の comp_schedule）。指定のない成分と詰め物の次元は E44b5 と同じ（範囲 44・指数減衰）
    "H44b5": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "comp": {"arm": "ZEROS"}},       # グリッパのみ重複区間全体（範囲 44・指数減衰・β=5。並進・回転は推論遅延の区間だけ）
    "R44b5": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "comp": {"gripper": "ZEROS"}},   # 並進・回転のみ重複区間全体（範囲 44・指数減衰・β=5。グリッパは推論遅延の区間だけ）
    "E44b5c": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "comp": {"arm": "EXP", "gripper": "EXP"}},  # 確かめ用：成分ごとの指定を通した E44b5（範囲 44・指数減衰・β=5。E44b5 と同じ出力になるはず）
    # 記録からの選定の確認に足した設定：最初のステップによる選定法が 15 候補から選んだ範囲 6（configs/conf_eval_sel_A.txt。ほかの設定は変えていない）
    "E06b5": {"horizon": 6, "schedule": "EXP", "beta": 5.0},         # 範囲 6（0.6 s）・指数減衰・β=5
    # 2026-12-16 に足した設定：設定の値の規則（S_first ≥ t* の中で S_exec が最小）が 15 候補から選んだ範囲 8。
    # 規則と閾値を決めた後に、E06b5 と同じ扱い（SEL の 300 試行）で実行した（configs/conf_eval_sel_A.txt の 3)。ほかの設定は変えていない）
    "E08b5": {"horizon": 8, "schedule": "EXP", "beta": 5.0},         # 範囲 8（0.8 s）・指数減衰・β=5
}
SUBMISSION = pathlib.Path(r"C:\PAI\recovery_vla\outputs\real\regen\train")       # 前回の課題の重み Rreal・Nreal の置き場所（読むだけ）
SUBMISSION_RUNS = {"Rreal": "train_Rreals1000_20261014-082146_20261014-082146",
                   "Nreal": "train_Nreals1000_20261014-104429_20261014-104429"}


MODEL_RE = re.compile(r"conf([RN])(\d+)(x2|ny|hvc2|hvc|hv2|hv)?")
MODEL_LAYER = {None: True, "x2": True, "ny": "noyaw", "hv": "hover", "hvc": "hover", "hv2": "hover", "hvc2": "hover"}
# 名前の末尾 → V.load_config に渡す conf の層（True：configs/conf_v1.yaml、noyaw：ヨーを切る conf_noyaw.yaml も重ねる、hover：スクリプトが
# 物の真上で手首を回したデータの重みで、評価の世界は conf_v1 と同じ）。hvc の向きの手がかりは、重みの conversion.json から実行系が足す


def resolve_model(name: str) -> tuple:
    """モデル名から (pretrained_model のパス, conf の層) を返す。confR1000hv2 なら outputs/conf/train/train_confRs1000hv2_<日時> の
    20000 ステップの重み、Rreal・Nreal なら前回の課題の重み（層なし）。"""
    m = MODEL_RE.fullmatch(name)
    if name in SUBMISSION_RUNS:
        p = SUBMISSION / SUBMISSION_RUNS[name] / "checkpoints" / "020000" / "pretrained_model"
        conf = False
    elif m:
        runs = sorted((ROOT / "outputs" / "conf" / "train").glob(f"train_conf{m[1]}s{m[2]}{m[3] or ''}_2*"))
        if len(runs) != 1:
            raise SystemExit(f"{name}: 学習の出力が {len(runs)} 個（1 個のはず）: {[r.name for r in runs]}")
        p = runs[0] / "checkpoints" / "020000" / "pretrained_model"
        conf = MODEL_LAYER[m[3]]
    else:
        raise SystemExit(f"--model {name!r}: confR1000（後ろに x2・ny・hv・hvc も可）のような名前か Rreal・Nreal")
    if not (p / "model.safetensors").is_file():
        raise SystemExit(f"{p} に model.safetensors がない")
    return p, conf


def sha_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def trial_list(spec: str) -> list:
    """[(種, 配置, 目標)] を返す。前回の課題の評価と同じ並び（scripts/41_results.py の trial_list。induced は P1 用、natural は配置ごとに 3 色）。"""
    s = importlib.util.spec_from_file_location("r41", ROOT / "scripts" / "41_results.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m.trial_list(spec)


def level_of(name: str, jacobian: str, mask_padding: bool) -> dict:
    if name not in LEVELS:
        raise SystemExit(f"設定 {name!r} は {list(LEVELS)} のどれか")
    lv = LEVELS[name]
    if lv is None:
        return None
    if ("jacobian" in lv or "mask_padding" in lv) and (jacobian != "identity" or mask_padding):
        raise SystemExit(f"設定 {name} はヤコビアン・マスクを自分で決めるので、--jacobian・--mask-padding と一緒に使わない")
    return {**lv, "jacobian": lv.get("jacobian", jacobian), "mask_padding": bool(lv.get("mask_padding", mask_padding))}


def cond_name(level: str, jacobian: str, mask_padding: bool, latency: str) -> str:
    """記録の置き場所の名前（例 E44b5、E44b5_vjp、naive_measured）。"""
    n = level
    if LEVELS[level] is not None and jacobian != "identity":
        n += "_vjp"
    if LEVELS[level] is not None and mask_padding:
        n += "_mask"
    if latency != "fixed":
        n += f"_{latency}"
    return n


def latency_mode(jacobian: str, mask_padding: bool) -> str:
    """configs/latency_conf_v1.json の方式の名前（実測遅延の条件で RTC の推論の遅れを引く分布）。"""
    # マスクは要素ごとに 0 を掛けるだけで計算の手間はほぼ同じなので、マスクありでもマスクなしの分布を使う
    return "rtc_vjp" if jacobian == "vjp" else "rtc_I"


class Evaluator:
    """世界の設定・方策（プロセスで 1 つ）・実行系を組み立てる。branch_check.build と同じ組み立てに、設定の切り替えと失敗の誘発を足したもの。"""

    def __init__(self, a):
        from recovla.harness import v3_real as V
        self.ckpt, self.conf = resolve_model(a.model)
        cfg = copy.deepcopy(V.load_config("v3_real", generation=False, conf=self.conf))
        self.s = a.s if a.s is not None else (6 if a.latency == "fixed" else B.MEASURED_S)
        B.set_latency(cfg, a.latency, latency_mode(a.jacobian, a.mask_padding))
        off = getattr(a, "p1_offset", None)
        if off is not None:                                       # P1 のずれの大きさを --p1-offset の値にする（向きは乱数のまま）
            cfg["eval"]["P1"]["lateral_offset_m"] = [float(off), float(off)]
        self.cfg = cfg
        self.cache = {}
        self.time_limit = float(a.time_limit)

    def factory(self, level: dict, tape=None, n_replay=0, record=None, branch_at=None, shadow=False):
        """make_runtime を返す。branch_at が None なら最初から level の方式、数なら推論 branch_at から level の方式（それまではガイダンスなし）。
        shadow：RTC の推論ごとにガイダンスなしのチャンク（参照チャンク）も記録する（branch_check.BranchPolicy）。"""
        from recovla.common import config
        from recovla.runtime import cue as C
        from recovla.runtime.motion import Motion
        from recovla.runtime.perception import Params, Perception
        from recovla.runtime.policy import SensorPolicy
        from recovla.runtime.runner import PolicyRuntime, disable_rtc_for, enable_rtc_for
        cfg, cache = self.cfg, self.cache
        rt_cfg, act, rtv = cfg["runtime"], cfg["actuation"], cfg["runtime_v2"]

        def rtc_on(pol):
            enable_rtc_for(pol, level["horizon"], level["schedule"], level["beta"],
                           jacobian=level["jacobian"], mask_padding=level["mask_padding"], guide_dims=level.get("dims", "all"),
                           comp_schedule=level.get("comp"))

        is_rtc = level is not None and level.get("rtc", True)              # naiveK5 は RTC なし
        gate = dict(level["gripper_gate"]) if level is not None and level.get("gripper_gate") else None

        def make_runtime(io, setup):
            if "pol" not in cache:
                cache["pol"] = SensorPolicy(str(self.ckpt), setup, Motion(setup).hand_pose)
            pol = cache["pol"]
            start_rtc = is_rtc and branch_at is None
            if start_rtc:
                rtc_on(pol)
            else:
                disable_rtc_for(pol)
            pol.setup = setup
            if pol.cue is not None:
                pol.cue = C.TargetCue(C.calibration_from_setup(setup.cameras["overhead"]), pol.cue.thr,
                                      setup.table_z + 0.5 * setup.cube_size, setup.cue_fallback_xy)
            wrap = B.BranchPolicy(pol, tape, n_replay, record, shadow=shadow)
            cache["wrap"] = wrap
            per = Perception(setup, Params.from_config(rtv["perception"]), C.Thresholds.from_dict(config.color_detect(cfg)))
            rt = PolicyRuntime(io, setup, wrap, perception=per, safety=None, checks=rtv["checks"],
                               gripper_gate=gate if gate is not None and branch_at is None else dict(rtv.get("gripper_gate") or {}),
                               tip_offset=float(cfg["sim"]["fingertip_offset"]), mode="rtc" if start_rtc else "naive", s=self.s,
                               yaw_action=bool(rtv.get("yaw_action", False)),
                               d_init=int(rt_cfg["delay_steps"]), rtc_horizon=int(level["horizon"]) if is_rtc else 44,
                               motion=Motion(setup, margin=float(act["limiter_margin"]),
                                             xcmd_leash_m=rtv.get("xcmd_leash_m"), cart_margin=rtv.get("cart_margin")))
            if is_rtc and branch_at is not None:
                orig = rt._start_inference

                def start_inference(k, t):
                    if rt.i == branch_at and rt.mode != "rtc":            # 分岐点の推論の直前に実行方式だけ替える（合図は推論の番号）
                        rt.mode = "rtc"
                        rtc_on(pol)
                    return orig(k, t)
                rt._start_inference = start_inference
            if gate is not None and branch_at is not None:
                orig_apply = rt._apply

                def apply(a):                                             # 分岐点のチャンクが使われ始めたステップから開閉の絞りを効かせる
                    if rt.gripper_gate is None and rt.active is not None and rt.active["i"] >= branch_at:
                        rt.gripper_gate = gate
                    return orig_apply(a)
                rt._apply = apply
            return rt
        return make_runtime

    def run(self, make_runtime, lay, tgt, seed, induce: str):
        from recovla.eval import induce as I
        from recovla.harness import v3_real as V
        from recovla.harness.loop import run_policy_trial
        world, suite = V.make_eval_world(self.cfg)                # 試行ごとに世界を作り直す
        try:
            ind = I.Inducer(induce, seed, lay, tgt, world, cfg=self.cfg) if induce != "none" else None
            w0 = time.perf_counter()
            meta, arrays, rlog = run_policy_trial(world, suite, make_runtime, lay, tgt, seed, time_limit_s=self.time_limit,
                                                  inducer=ind, cfg=self.cfg)
            meta["wall_s"] = round(time.perf_counter() - w0, 2)
            meta["time_limit_s"] = self.time_limit
            return meta, arrays, rlog
        finally:
            suite.close()


def trial_paths(d: pathlib.Path, seed: int, tgt: str) -> dict:
    b = d / f"{seed}_{tgt}"
    return {"meta": b.with_suffix(".json"), "npz": b.with_suffix(".npz"), "rt": d / f"{seed}_{tgt}_rt.json",
            "chunks": d / f"{seed}_{tgt}_chunks.npz"}


def done(d, seed, tgt) -> bool:
    return trial_paths(d, seed, tgt)["meta"].is_file()


def chunks_of(records: list, rlog, with_raw: bool = False) -> dict:
    """推論ごとの行動チャンク（後処理の後、H × 7）と観測のステップ番号を返す。チャンク i の行 r はステップ k_obs_i + r の行動
    （runner.py の row = o0 + (k − k0)）。計画の揃い（conf_score.py の plan_gaps）に使う。
    with_raw：正規化空間の出力 raw も入れる（記録を再生して試行を作り直すため）。"""
    inf = (rlog.get("runtime") or {}).get("inference") or []
    n = min(len(records), len(inf))
    if n == 0:
        return {}
    out = {"post": np.stack([np.asarray(r["post"], np.float32) for r in records[:n]]),
           "k_obs": np.array([int(e["k_obs"]) for e in inf[:n]], np.int64), "i": np.array([int(e["i"]) for e in inf[:n]], np.int64)}
    if with_raw:
        out["raw"] = np.stack([np.asarray(r["raw"]) for r in records[:n]])
    if any("shadow_post" in r for r in records[:n]):             # 参照チャンク（--shadow）：記録のない推論（ガイダンスなし・記録の再生）は nan
        out["shadow_post"] = np.stack([np.asarray(r["shadow_post"], np.float32) if "shadow_post" in r
                                       else np.full_like(out["post"][0], np.nan) for r in records[:n]])
        out["shadow_raw"] = np.stack([np.asarray(r["shadow_raw"], np.float32) if "shadow_raw" in r
                                      else np.full(np.shape(records[0]["raw"]), np.nan, np.float32) for r in records[:n]])
    return out


def save(d: pathlib.Path, seed, tgt, meta, arrays, rlog, chunks=None) -> None:
    """npz と実行系の記録を先に、meta を最後に書く（meta があれば揃っている）。"""
    d.mkdir(parents=True, exist_ok=True)
    p = trial_paths(d, seed, tgt)
    tmp = p["npz"].with_name(p["npz"].stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p["npz"])
    if chunks:
        tmpc = p["chunks"].with_name(p["chunks"].stem + ".tmp.npz")
        np.savez_compressed(tmpc, **chunks)
        tmpc.replace(p["chunks"])
    p["rt"].write_text(json.dumps(rlog, ensure_ascii=False, default=_default), encoding="utf-8", newline="\n")
    tmpm = p["meta"].with_suffix(".tmp")
    tmpm.write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=_default), encoding="utf-8", newline="\n")
    tmpm.replace(p["meta"])


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def run_header(a, ev: Evaluator, kind: str) -> dict:
    return {"kind": kind, "argv": sys.argv[1:], "model": a.model, "ckpt": str(ev.ckpt),
            "ckpt_sha256": sha_file(ev.ckpt / "model.safetensors"), "conf_layer": ev.conf,
            "conf_layer_sha256": sha_file(ROOT / "configs" / "conf_v1.yaml") if ev.conf else None,
            "latency": a.latency, "latency_s": B.LATENCY_S if a.latency == "fixed" else None, "s": ev.s,
            "jacobian": a.jacobian, "mask_padding": bool(a.mask_padding), "time_limit_s": ev.time_limit,
            "trials": a.trials, "shard": a.shard, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "provenance": provenance.record()}


def shard_of(items: list, shard: str) -> list:
    i, n = (int(x) for x in shard.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"--shard {shard}: 0 ≤ i < n")
    return [x for j, x in enumerate(items) if j % n == i]


def check_time_limit(d: pathlib.Path, limit: float) -> None:
    """前の run_*.json の制限と今の制限が違えば止める（制限の欄が無い記録は既定の 60 s とみなす）。"""
    for f in sorted(d.glob("run_*.json")) if d.is_dir() else ():
        prev = float(json.loads(f.read_text(encoding="utf-8")).get("time_limit_s") or TIME_LIMIT_S)
        if abs(prev - limit) > 1e-9:
            raise SystemExit(f"{d} の記録は制限 {prev:g} s（{f.name}）。--time-limit {limit:g} の記録は別の --exp に置く")


def write_run(d: pathlib.Path, header: dict, a) -> None:
    check_time_limit(d, float(header["time_limit_s"]))
    d.mkdir(parents=True, exist_ok=True)
    tag = a.shard.replace("/", "of")
    (d / f"run_{tag}_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(
        json.dumps(header, ensure_ascii=False, indent=1, default=_default), encoding="utf-8", newline="\n")


def branch_point(rlog, t_fire) -> int:
    """時刻 t_fire（誘発の発動・自然な失敗の始まり）の後の最初の推論の番号（観測の時刻 ≥ t_fire）。無ければ None。"""
    for e in rlog["runtime"].get("inference") or []:
        if e.get("t_obs") is not None and e["t_obs"] >= t_fire - 1e-9:
            return int(e["i"])
    return None


def parse_levels(spec: str) -> list:
    """「naive,E44b5,E44b5arm@60」→ [(設定, 種の上限)]。@N は試行の並び（分担の前）の最初の N 個だけで実行する。"""
    out = []
    for item in [x for x in spec.split(",") if x]:
        name, _, lim = item.partition("@")
        if lim and not lim.isdigit():
            raise SystemExit(f"--levels {item!r}: @ の後は数")
        out.append((name, int(lim) if lim else None))
    return out


def b2_point(rlog, ind: dict):
    """失敗が確定した時刻（ind の t_established）の後の最初の推論の番号（B2）。確定しなかった試行は None。"""
    if not (ind.get("fired") and ind.get("established")) or ind.get("t_established") is None:
        return None
    return branch_point(rlog, float(ind["t_established"]))


def decision_point(rlog, t):
    """時刻 t に実行されていた行動チャンクを出した推論の番号（適用の始まり t_act ≤ t の最後）。無ければ None。
    自然な失敗の始まりの時刻を渡すと、失敗を起こした指令（閉じる・開く）を出した推論（BD）になる。"""
    n = None
    for e in rlog["runtime"].get("inference") or []:
        if e.get("t_act") is not None and e["t_act"] <= t + 1e-9:
            n = int(e["i"])
    return n


NAT_KINDS = ("grasp_miss", "drop_table", "drop_other")       # 自然な失敗で分岐する種類（eval/failure_detect.py）


def natural_event(arrays, meta: dict) -> dict:
    """基準ロールアウト（ガイダンスなし・誘発なし）の記録から最初の自然な失敗を探し、誘発の記録（meta["induce"]）と同じ形にする。
    - 掴み損ね（NAT_GM）：始まり t_fire は閉じた時刻（info.t_closed）、確定 t_established は閉じてから grasp_window_s の間持ち上がらない時刻
    - 落下（NAT_DROP）：始まりは最後に把持していたフレーム（指先から held_dist_m 以内で閉じていた最後のフレーム）の次、確定は静止の時刻。
      離したときのグリッパの指令（開いた／閉じたまま）と、最後に把持していたフレームの高さを info に入れる
    成功の時刻（なければ記録の終わり）より後は見ない。失敗がなければ fired = False（reason no_failure）。"""
    from recovla.eval.failure_detect import _CFG as FCFG, detect_trial
    from recovla.sim import frames
    ts = meta.get("t_success")
    ev = [e for e in detect_trial(arrays, t_end=ts) if e.kind in NAT_KINDS]
    base = {"kind": "NAT", "params": {}, "fired": False, "t_fire": None, "established": False, "t_established": None,
            "t_failure": None, "reason": "no_failure", "info": {}, "variant": "natural", "version": "NAT-v3"}
    if not ev:
        return base
    e = ev[0]
    if e.kind == "grasp_miss":
        t0 = float(e.info["t_close"])
        return dict(base, kind="NAT_GM", fired=True, t_fire=t0, established=True, t_established=e.t, reason=None,
                    info={"t_closed": t0, "event": e.kind, "t_detect": e.t})
    c = FCFG["eval"]["failure_detect"]
    t = np.asarray(arrays["sim_time"], float)
    ti = int(np.asarray(arrays["target"])[0])
    tp = np.asarray(arrays["cube_pos"], float)[:, ti]
    closed = np.asarray(arrays["gripper_closed"], bool)
    held = closed & (np.linalg.norm(np.asarray(arrays["fingertip"], float) - tp, axis=1) < float(c["held_dist_m"]))
    ks = np.flatnonzero(held & (t <= e.t + 1e-9))
    k = min(int(ks[-1]) + 1, len(t) - 1) if ks.size else None
    info = {"event": e.kind, "t_detect": e.t, "t_release": None if k is None else float(t[k]),
            "release_cmd": None if k is None else ("open" if not closed[k] else "closed"),
            "release_height_m": None if k is None else round(float(tp[int(ks[-1]), 2] - frames.CUBE_REST_Z), 4)}
    return dict(base, kind="NAT_DROP", fired=k is not None, t_fire=info["t_release"], established=k is not None,
                t_established=e.t if k is not None else None, reason=None if k is not None else "release_not_found", info=info)


def rotate(items: list, seed: int) -> list:
    """設定の順を種ごとにずらす（実行の順の偏りをなくす）。"""
    k = seed % len(items) if items else 0
    return items[k:] + items[:k]


S3_ROWS = 10                                                  # 1 s（10 Hz で 10 ステップ）
S3_GRIP = 6                                                   # グリッパ（第 7 成分）。post[:, 6] < 0 が開く


def s3_n_r(rec: list, at: int):
    """分岐点の後の RTC の推論（rec[j] は推論 at + j）のうち、参照チャンクのグリッパが最初の 1 s の半分以上で開く最初の推論の番号（n_R）。無ければ None。"""
    for j, r in enumerate(rec):
        if "shadow_post" in r and int((np.asarray(r["shadow_post"])[:S3_ROWS, S3_GRIP] < 0).sum()) >= S3_ROWS / 2:
            return at + j
    return None


def s3_replaced(r: dict, cond: str) -> dict:
    """推論 n_R の記録を参照チャンクで置き換えた記録を返す（B：グリッパ成分の全行、C：チャンク全体。raw・post の両方）。"""
    raw, post = np.array(r["raw"], copy=True), np.array(r["post"], copy=True)
    if cond == "B":
        raw[:, S3_GRIP] = np.asarray(r["shadow_raw"])[:, S3_GRIP]
        post[:, S3_GRIP] = np.asarray(r["shadow_post"])[:, S3_GRIP]
    elif cond == "C":
        raw, post = np.array(r["shadow_raw"], copy=True), np.array(r["shadow_post"], copy=True)
    else:
        raise ValueError(cond)
    return {"raw": raw, "post": post, "rtc": True}


def s3_arms(a, ev, lv, dirs, orig_a, tape, at, xA, seed, lay, tgt, ind) -> None:
    """--s3 の 1 試行：分岐点から A（RTC＋参照チャンクの記録）・B・C を同じプロセスで実行する。
    B・C は A の記録を n_R の直前まで再生し、n_R で置き換えた記録を使い、n_R + 1 から本物の推論で RTC を続ける。
    途中で止まった試行は A を作り直して（保存はしない）B・C を作る（決定的なので同じ記録になる）。"""
    level = level_of(lv, a.jacobian, a.mask_padding)
    recA = []
    mA_, x, r = ev.run(ev.factory(level, tape=tape, n_replay=at, record=recA, branch_at=at, shadow=True), lay, tgt, seed, "none")
    inf_b = r["runtime"].get("inference") or []
    n_r = s3_n_r(recA, at)
    if not done(dirs["A"], seed, tgt):
        mA_["induce"] = copy.deepcopy(ind)
        mA_["natural_after_branch"] = natural_event(x, mA_)
        t_cut = next((e.get("t_act") for e in inf_b if e.get("i") == at), None)
        same = B.same_arrays(xA, x, upto_time=t_cut) if t_cut is not None else None
        po = trial_paths(orig_a, seed, tgt)["npz"]
        same_o = None
        if po.is_file():
            with np.load(po) as z:
                same_o = bool(B.same_arrays({k: z[k] for k in z.files}, x)["all"]) if z.files else None
        mA_["branch"] = {"role": "branch", "branch_at": at, "s3": "A", "n_R": n_r, "t_cut": t_cut,
                         "prefix_identical": None if same is None else bool(same["all"]), "orig_identical": same_o}
        save(dirs["A"], seed, tgt, mA_, x, r, chunks_of(tape[:at] + recA, r, with_raw=True))
    xa, inf_a = x, inf_b
    for c in "BC":
        if done(dirs[c], seed, tgt):
            continue
        if n_r is None:
            save(dirs[c], seed, tgt, {"seed": seed, "target": tgt, "induce": ind,
                                      "branch": {"role": "branch", "branch_at": at, "s3": c, "n_R": None, "reason": "no_n_R"}}, {}, {})
            continue
        rep = s3_replaced(recA[n_r - at], c)
        tp = tape[:at] + recA[:n_r - at] + [rep]
        rec = []
        m, x, r = ev.run(ev.factory(level, tape=tp, n_replay=n_r + 1, record=rec, branch_at=at), lay, tgt, seed, "none")
        m["induce"] = copy.deepcopy(ind)
        m["natural_after_branch"] = natural_event(x, m)
        inf_c = r["runtime"].get("inference") or []
        ts = [next((e.get("t_act") for e in inf if e.get("i") == n_r), None) for inf in (inf_c, inf_a)]
        ts = [t for t in ts if t is not None]
        t_cut = min(ts) if ts else None
        same = B.same_arrays(xa, x, upto_time=t_cut) if t_cut is not None else None
        m["branch"] = {"role": "branch", "branch_at": at, "s3": c, "n_R": n_r, "t_cut": t_cut,
                       "prefix_identical": None if same is None else bool(same["all"]),    # n_R のチャンクが効くまで A と同じか
                       "prefix_identical_to_A": None if same is None else bool(same["all"]),
                       "prefix_first_diff_t": None if same is None else same["first_diff_t"]}
        save(dirs[c], seed, tgt, m, x, r, chunks_of(tp + rec, r))


S6_A = "E44b5"                                                # s6 の切り替えの前の設定（E44b5_NAT_S3A と同じ）
S6_FIRST = {"Ze": ("ZEROSb5", 2), "He": ("H44b5", 2), "Zl": ("ZEROSb5", 5), "H0": ("H44b5", 0)}   # 条件 → (設定, 分岐点から何回後の推論で替えるか)
S6_CHECK = {"Ce": ("E44b5c", 2)}                              # 確かめ用：成分の指定を通した E44b5（A とビット単位で一致するはず）
S6_BD = ("ZEROSb5", "H44b5", "R44b5")


def s6_tape(ch: dict, at: int) -> list:
    """E44b5_NAT_S3A の _chunks.npz（基準ロールアウトの再生＋A の推論、raw つき）を再生用の記録に戻す。post は実行系と同じ float64 に戻す
    （方策の後処理の出力は float32 なので、記録の float32 から厳密に戻る）。"""
    return [{"raw": np.array(ch["raw"][j]), "post": np.asarray(ch["post"][j], np.float64), "rtc": j >= at}
            for j in range(len(ch["post"]))]


def t_act_of(inf: list, i: int):
    return next((e.get("t_act") for e in inf if e.get("i") == i), None)


def rtc_proc_desc(ev) -> dict:
    """試行の終わりに方策が持っている RTC の処理（切り替えの後に使ったもの）の設定を返す。確かめ用に meta に入れる。"""
    from recovla.policy.runner import _base_policy
    base = _base_policy(ev.cache["pol"].policy)
    p = getattr(base, "rtc_processor", None)
    if p is None or getattr(p, "rtc_config", None) is None:
        return None
    c = p.rtc_config
    out = {"class": type(p).__name__, "schedule": c.prefix_attention_schedule.name, "execution_horizon": int(c.execution_horizon),
           "beta": float(c.max_guidance_weight), "model_proc_same": getattr(getattr(base, "model", None), "rtc_processor", None) is p}
    if hasattr(p, "describe"):
        out.update(p.describe())
    return out


def s6_first_trial(a, ev, src: pathlib.Path, dirs: dict, arms: dict, seed, lay, tgt) -> None:
    """s6 --part first の 1 試行：E44b5_NAT_S3A の記録を切り替えの推論 k の直前まで再生し、k から設定を替えて終わりまで続ける。
    再生した区間（k のチャンクが効くまで）の状態の記録が A と全欄で一致するかを branch.prefix_identical_to_A に書く。"""
    p = trial_paths(src, seed, tgt)
    mA0 = json.loads(p["meta"].read_text(encoding="utf-8"))
    at = (mA0.get("branch") or {}).get("branch_at")
    if at is None:
        for arm in arms:
            if not done(dirs[arm], seed, tgt):
                save(dirs[arm], seed, tgt, {"seed": seed, "target": tgt, "induce": mA0.get("induce"),
                                            "branch": {"role": "branch", "branch_at": None, "s6": arm, "reason": "no_A_branch"}}, {}, {})
        return
    with np.load(p["chunks"]) as z:
        ch = {k: z[k] for k in z.files}
    with np.load(p["npz"]) as z:
        xa = {k: z[k] for k in z.files}
    inf_a = (json.loads(p["rt"].read_text(encoding="utf-8")).get("runtime") or {}).get("inference") or []
    tape = s6_tape(ch, at)
    n_inf = len(tape)
    for arm in rotate(list(arms), seed):
        if done(dirs[arm], seed, tgt):
            continue
        lv, off = arms[arm]
        k = at + off
        br = {"role": "branch", "branch_at": at, "s6": arm, "level": lv, "switch_at": k, "A_n_inferences": n_inf}
        if k >= n_inf:                                            # A は推論 k を始める前に終わった：この条件は A と同じ（成否は A を使う）
            save(dirs[arm], seed, tgt, {"seed": seed, "target": tgt, "induce": mA0.get("induce"),
                                        "branch": {**br, "reason": "ended_before_switch"}}, {}, {})
            continue
        rec = []
        m, x, r = ev.run(ev.factory(level_of(lv, a.jacobian, a.mask_padding), tape=tape[:k], n_replay=k, record=rec, branch_at=at),
                         lay, tgt, seed, "none")
        m["induce"] = copy.deepcopy(mA0.get("induce"))
        m["natural_after_branch"] = natural_event(x, m)
        inf_b = r["runtime"].get("inference") or []
        ts = [t for t in (t_act_of(inf_b, k), t_act_of(inf_a, k)) if t is not None]
        t_cut = min(ts) if ts else None                           # k のチャンクがどちらでも効かなければ全時刻で比べる
        same = B.same_arrays(xa, x, upto_time=t_cut)
        sw = bool(np.array_equal(np.asarray(rec[0]["post"], np.float64), tape[k]["post"])) if rec else None   # k のチャンクが A と同じか
        br.update(t_switch_obs=next((e.get("t_obs") for e in inf_b if e.get("i") == k), None), t_cut=t_cut,
                  prefix_identical_to_A=bool(same["all"]), prefix_identical=bool(same["all"]),
                  prefix_first_diff_t=same["first_diff_t"], switch_chunk_same_as_A=sw,
                  A_orig_identical=(mA0.get("branch") or {}).get("orig_identical"), rtc_processor=rtc_proc_desc(ev))
        m["branch"] = br
        save(dirs[arm], seed, tgt, m, x, r, chunks_of(tape[:k] + rec, r))


def s6_bd_trial(a, ev, src_front: pathlib.Path, base: pathlib.Path, levels: list, seed, lay, tgt) -> None:
    """s6 --part bd の 1 試行：基準ロールアウトを同じプロセスで実行し直し（元の記録と全欄で一致するかを書く）、失敗を起こした指令を出した推論
    （BD、decision_point）から設定を替える。置き場所は <設定>_NAT_BD。"""
    m0 = json.loads(trial_paths(src_front, seed, tgt)["meta"].read_text(encoding="utf-8"))
    tape = []
    mA, xA, rA = ev.run(ev.factory(None, record=tape), lay, tgt, seed, "none")
    ind = natural_event(xA, mA)
    with np.load(trial_paths(src_front, seed, tgt)["npz"]) as z:
        rerun_same = bool(B.same_arrays({k: z[k] for k in z.files}, xA)["all"])
    nd = decision_point(rA, ind["t_fire"]) if ind["fired"] else None
    inf_a = rA["runtime"].get("inference") or []
    for lv in rotate(list(levels), seed):
        d = base / (lv + "_NAT_BD")
        if done(d, seed, tgt):
            continue
        if nd is None:
            save(d, seed, tgt, {"seed": seed, "target": tgt, "induce": ind,
                                "branch": {"role": "branch", "branch_at": None, "point": "BD", "reason": ind.get("reason") or "not_fired",
                                           "naive_rerun_identical": rerun_same}}, {}, {})
            continue
        rec = []
        m, x, r = ev.run(ev.factory(level_of(lv, a.jacobian, a.mask_padding), tape=tape, n_replay=nd, record=rec, branch_at=nd),
                         lay, tgt, seed, "none")
        m["induce"] = copy.deepcopy(ind)
        m["natural_after_branch"] = nb = natural_event(x, m)
        inf_b = r["runtime"].get("inference") or []
        ts = [t for t in (t_act_of(inf_b, nd), t_act_of(inf_a, nd)) if t is not None]
        t_cut = min(ts) if ts else None
        same = B.same_arrays(xA, x, upto_time=t_cut) if t_cut is not None else None
        m["branch"] = {"role": "branch", "branch_at": nd, "point": "BD", "level": lv, "s6": "BD", "t_cut": t_cut,
                       "t_branch_obs": next((e.get("t_obs") for e in inf_b if e.get("i") == nd), None),
                       "prefix_identical": None if same is None else bool(same["all"]),
                       "prefix_first_diff_t": None if same is None else same["first_diff_t"],
                       "induce_same": nb["kind"] == ind["kind"] and nb["t_fire"] == ind["t_fire"],
                       "naive_rerun_identical": rerun_same,
                       "decision_at_same_as_front": nd == (m0.get("branch") or {}).get("decision_at"),
                       "rtc_processor": rtc_proc_desc(ev)}
        save(d, seed, tgt, m, x, r, chunks_of(tape[:nd] + rec, r))


def cmd_s6(a) -> int:
    """s6：記録を再生し、分岐点の後の推論から設定を替えて続ける。--part first は --src-exp の <方策>/E44b5_NAT_S3A から S6_FIRST の条件、
    --part bd は --src-exp の naive_NAT が自然な落下（NAT_DROP）の種で、BD から S6_BD の設定。書き出しは --exp。済んだ試行は飛ばす。"""
    if a.latency != "fixed" or a.jacobian != "identity" or a.mask_padding:
        raise SystemExit("s6 は一定の遅延（--latency fixed）・J = I・マスクなしで使う（分岐ロールアウトと同じ）")
    ev = Evaluator(a)
    src = OUT / a.src_exp / a.model
    base = OUT / a.exp / a.model
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    trials = [t for t in trial_list(a.trials) if not only or f"{t[0]}_{t[2]}" in only]
    header = run_header(a, ev, f"s6_{a.part}")
    header.update(src=str(src), part=a.part)
    if a.part == "first":
        names = [x for x in a.arms.split(",") if x] or list(S6_FIRST)
        table = {**S6_FIRST, **S6_CHECK}
        if any(n not in table for n in names):
            raise SystemExit(f"--arms は {list(table)} から")
        arms = {n: table[n] for n in names}
        srcA = src / f"{S6_A}_NAT_S3A"
        dirs = {n: base / f"{S6_A}_NAT_S6{n}" for n in arms}
        trials = [t for t in trials if done(srcA, t[0], t[2])]
        header.update(arms={n: {"level": lv, "level_params": level_of(lv, a.jacobian, a.mask_padding), "offset_from_B1": off}
                            for n, (lv, off) in arms.items()}, src_A=str(srcA))
    else:
        levels = [x for x in a.bd_levels.split(",") if x] or list(S6_BD)
        for lv in levels:
            if LEVELS.get(lv) is None:
                raise SystemExit(f"--bd-levels {lv!r}: RTC の設定を {list(LEVELS)} から")
        front = src / "naive_NAT"
        trials = [t for t in trials if done(front, t[0], t[2]) and
                  (json.loads(trial_paths(front, t[0], t[2])["meta"].read_text(encoding="utf-8")).get("induce") or {}).get("kind") == "NAT_DROP"]
        header.update(bd_levels={lv: level_of(lv, a.jacobian, a.mask_padding) for lv in levels}, src_front=str(front))
    trials = shard_of(trials, a.shard)
    if a.limit:
        trials = trials[:a.limit]
    header["n_trials_this_shard"] = len(trials)
    check_time_limit(base, float(header["time_limit_s"]))         # write_run と同じ確かめ。名前に部分を入れ、同じ秒に始めた別の部分と重ならないようにする
    base.mkdir(parents=True, exist_ok=True)
    (base / f"run_s6{a.part}_{a.shard.replace('/', 'of')}_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(
        json.dumps(header, ensure_ascii=False, indent=1, default=_default), encoding="utf-8", newline="\n")
    n_done = 0
    for seed, lay, tgt in trials:
        if (OUT / a.exp / "STOP_S6").exists():
            print("[conf_eval] STOP_S6", flush=True)
            return 3
        if a.part == "first":
            if not all(done(dirs[n], seed, tgt) for n in arms):
                s6_first_trial(a, ev, srcA, dirs, arms, seed, lay, tgt)
        elif not all(done(base / (lv + "_NAT_BD"), seed, tgt) for lv in levels):
            s6_bd_trial(a, ev, front, base, levels, seed, lay, tgt)
        n_done += 1
        print(f"[conf_eval] s6 {a.part} {a.exp}/{a.model} {n_done}/{len(trials)} 種", flush=True)
    return 0


def cmd_branch(a) -> int:
    specs = parse_levels(a.levels)
    b2 = parse_levels(a.b2_levels) if a.b2_levels else []
    bd = parse_levels(a.bd_levels) if a.bd_levels else []
    if bd and a.induce != "NAT":
        raise SystemExit("--bd-levels（決定点の分岐）は --induce NAT だけ")
    if not specs or specs[0] != ("naive", None):
        raise SystemExit("--levels の先頭は naive（共通の基準ロールアウトを作る条件。@ の上限はつけない）")
    if any(lv == "naive" for lv, _ in specs[1:] + b2 + bd):
        raise SystemExit("naive は --levels の先頭だけ（B2・BD の naive は基準ロールアウトそのもの）")
    for lv, _ in specs + b2 + bd:
        level_of(lv, a.jacobian, a.mask_padding)
    if a.latency != "fixed":
        raise SystemExit("分岐ロールアウト法は一定の遅延（--latency fixed）で使う（実測遅延では分岐点の後の遅れが方式で違う）")
    ev = Evaluator(a)
    base = OUT / a.exp / a.model
    tail = "" if a.induce == "P1" else f"_{a.induce}"             # P1 は <設定>、NAT は <設定>_NAT
    if a.induce == "P1" and getattr(a, "p1_offset", None) is not None:
        tail = f"_P1off{round(float(a.p1_offset) * 1000)}mm"           # ずれの大きさを指定した P1（例 E44b5_P1off15mm）
    nat = a.induce == "NAT"
    if a.only_kind and not nat:
        raise SystemExit("--only-kind は --induce NAT だけ")
    dirs = {("B1", lv): base / (cond_name(lv, a.jacobian, a.mask_padding, a.latency) + tail) for lv, _ in specs}
    dirs.update({("B2", lv): base / (cond_name(lv, a.jacobian, a.mask_padding, a.latency) + tail + "_B2") for lv, _ in b2})
    dirs.update({("BD", lv): base / (cond_name(lv, a.jacobian, a.mask_padding, a.latency) + tail + "_BD") for lv, _ in bd})
    orig = {}                                                     # --shadow：元の記録の置き場所（一致の確かめに使う）
    s3 = None
    if a.s3:                                                      # --s3：分岐点からの条件を A・B・C の 3 つにする
        if not nat or len(specs) != 2 or b2 or bd or a.shadow:
            raise SystemExit("--s3 は --induce NAT、--levels naive,<設定 1 つ>、B2・BD・--shadow なし（A に参照チャンクの推論が入る）")
        lv3 = specs[1][0]
        d0 = dirs[("B1", lv3)]
        s3 = {"lv": lv3, "orig_a": d0, "dirs": {c: d0.with_name(d0.name + f"_S3{c}") for c in "ABC"}}
        dirs[("B1", lv3)] = s3["dirs"]["C"]                       # 試行が済んだかは C の記録で見る（C を最後に書く）
    if a.shadow:
        for key, d in list(dirs.items()):
            if key[1] != "naive":
                orig[key], dirs[key] = d, d.with_name(d.name + "_SH")
    header = run_header(a, ev, "branch")
    header.update(shadow=bool(a.shadow), only_kind=a.only_kind or None, s3=bool(a.s3))
    header["levels"] = {lv: level_of(lv, a.jacobian, a.mask_padding) for lv, _ in specs}
    header["level_limits"] = {lv: lim for lv, lim in specs if lim is not None}
    if b2:
        header["b2_levels"] = {lv: level_of(lv, a.jacobian, a.mask_padding) for lv, _ in b2}
        header["b2_limits"] = {lv: lim for lv, lim in b2 if lim is not None}
    if bd:
        header["bd_levels"] = {lv: level_of(lv, a.jacobian, a.mask_padding) for lv, _ in bd}
        header["bd_limits"] = {lv: lim for lv, lim in bd if lim is not None}
    write_run(base, header, a)
    trials = shard_of(list(enumerate(trial_list(a.trials))), a.shard)   # 添字は分担の前の並びの順（@N の上限に使う）
    n_done = 0
    for idx, (seed, lay, tgt) in trials:
        act = [(p, lv) for p, sp in (("B1", specs), ("B2", b2), ("BD", bd)) for lv, lim in sp if lim is None or idx < lim]
        if all(done(dirs[key], seed, tgt) for key in act):
            n_done += 1
            continue
        pA = trial_paths(dirs[("B1", "naive")], seed, tgt)
        if a.only_kind and pA["meta"].is_file():                  # 元の基準ロールアウトの失敗の種類が違う種は実行しない（記録だけ残す）
            ind0 = json.loads(pA["meta"].read_text(encoding="utf-8"))["induce"]
            if ind0.get("kind") != a.only_kind:
                for key in act:
                    if key[1] != "naive" and not done(dirs[key], seed, tgt):
                        save(dirs[key], seed, tgt, {"seed": seed, "target": tgt, "induce": ind0,
                                                    "branch": {"role": "branch", "branch_at": None, "reason": "not_target_kind"}},
                             {}, {})
                n_done += 1
                continue
        tape = []
        mA, xA, rA = ev.run(ev.factory(None, record=tape), lay, tgt, seed, "none" if nat else a.induce)
        if nat:                                                   # 基準ロールアウトから最初の自然な失敗を探す
            mA["induce"] = natural_event(xA, mA)
        rerun_same = None
        if a.shadow and pA["npz"].is_file():                      # 実行し直した基準ロールアウトが元の記録と同じか（全欄・全時刻）
            with np.load(pA["npz"]) as z:
                rerun_same = bool(B.same_arrays({k: z[k] for k in z.files}, xA)["all"])
        ind = mA["induce"]
        n = branch_point(rA, ind["t_fire"]) if ind["fired"] else None     # 分岐点（B1）：誘発の発動・自然な失敗の始まりの後の最初の推論
        n2 = b2_point(rA, ind)
        nd = decision_point(rA, ind["t_fire"]) if nat and ind["fired"] else None   # BD: 失敗を起こした指令を出した推論
        mA["branch"] = {"role": "prefix", "branch_at": n, "n_inferences": len(tape)}
        if nat:
            mA["branch"].update(b1_rule="onset", decision_at=nd)
        if b2:
            mA["branch"]["b2_at"] = n2
        if not done(dirs[("B1", "naive")], seed, tgt):
            save(dirs[("B1", "naive")], seed, tgt, mA, xA, rA, chunks_of(tape, rA))
        inf_a = rA["runtime"].get("inference") or []
        nf = ind.get("reason") or "not_fired"
        for point, at, why in (("B1", n, nf), ("B2", n2, nf if not ind["fired"] else "not_established"), ("BD", nd, nf)):
            if s3 is not None and point == "B1":
                if at is None:
                    for c in "ABC":
                        if not done(s3["dirs"][c], seed, tgt):
                            save(s3["dirs"][c], seed, tgt, {"seed": seed, "target": tgt, "induce": ind,
                                                            "branch": {"role": "branch", "branch_at": None, "reason": why, "s3": c}}, {}, {})
                else:
                    s3_arms(a, ev, s3["lv"], s3["dirs"], s3["orig_a"], tape, at, xA, seed, lay, tgt, ind)
                continue
            for lv in rotate([lv for p, lv in act if p == point and lv != "naive"], seed):
                d = dirs[(point, lv)]
                if done(d, seed, tgt):
                    continue
                if at is None:                                    # 分岐点がない（失敗がない・確定しない）：分岐しない（記録だけ残す）
                    br = {"role": "branch", "branch_at": None, "reason": why}
                    if point != "B1":
                        br["point"] = point
                    save(d, seed, tgt, {"seed": seed, "target": tgt, "branch": br, "induce": ind}, {}, {})
                    continue
                rec = []
                m, x, r = ev.run(ev.factory(level_of(lv, a.jacobian, a.mask_padding), tape=tape, n_replay=at, record=rec,
                                            branch_at=at, shadow=a.shadow), lay, tgt, seed, "none" if nat else a.induce)
                if nat:                                           # 組の母集団は基準ロールアウトの失敗で決める（分岐の後の失敗は採点で別に数える）
                    m["induce"] = copy.deepcopy(ind)
                    m["natural_after_branch"] = natural_event(x, m)
                inf_b = r["runtime"].get("inference") or []
                ts = [next((e.get("t_act") for e in inf if e.get("i") == at), None) for inf in (inf_b, inf_a)]
                ts = [t for t in ts if t is not None]
                t_cut = min(ts) if ts else None                   # どちらかが分岐点のチャンクを使い始めるまでは同じはず
                same = B.same_arrays(xA, x, upto_time=t_cut) if t_cut is not None else None
                m["branch"] = {"role": "branch", "branch_at": at, "t_cut": t_cut,
                               "t_branch_obs": next((e.get("t_obs") for e in inf_b if e.get("i") == at), None),
                               "prefix_identical": None if same is None else bool(same["all"]),
                               "prefix_first_diff_t": None if same is None else same["first_diff_t"],
                               "induce_same": m["induce"]["t_fire"] == ind["t_fire"] and m["induce"]["params"] == ind["params"]}
                if nat:                                           # 分岐ロールアウトでも、同じ失敗が同じ時刻に始まったか
                    nb = m["natural_after_branch"]
                    m["branch"]["induce_same"] = nb["kind"] == ind["kind"] and nb["t_fire"] == ind["t_fire"]
                if point == "B2":
                    est = (m["natural_after_branch"] if nat else m["induce"])["t_established"]
                    m["branch"].update(point="B2", induce_established_same=est == ind["t_established"])
                elif point == "BD":
                    m["branch"]["point"] = "BD"
                if a.shadow:                                      # 参照チャンクを足しても、元の記録（同じ設定・同じ種）と全く同じ試行か
                    po = trial_paths(orig[(point, lv)], seed, tgt)["npz"]
                    same_o = None
                    if po.is_file():
                        with np.load(po) as z:
                            same_o = bool(B.same_arrays({k: z[k] for k in z.files}, x)["all"]) if z.files else None
                    m["shadow_check"] = {"naive_rerun_identical": rerun_same, "orig_dir": orig[(point, lv)].name,
                                         "arm_identical_to_orig": same_o}
                save(d, seed, tgt, m, x, r, chunks_of(tape[:at] + rec, r))      # 分岐点の前は記録の再生、後は本物の推論
        n_done += 1
        print(f"[conf_eval] branch {a.exp}/{a.model} {n_done}/{len(trials)} 種", flush=True)
    return 0


def cmd_full(a) -> int:
    lv = level_of(a.level, a.jacobian, a.mask_padding)
    ev = Evaluator(a)
    d = OUT / a.exp / a.model / cond_name(a.level, a.jacobian, a.mask_padding, a.latency)
    if a.induce != "none":
        d = d.with_name(d.name + f"_{a.induce}")
    header = run_header(a, ev, "full")
    header.update(level=a.level, level_params=lv, induce=a.induce)
    write_run(d, header, a)
    trials = shard_of(trial_list(a.trials), a.shard)
    n_done = 0
    for seed, lay, tgt in trials:
        if not done(d, seed, tgt):
            rec = []
            m, x, r = ev.run(ev.factory(lv, record=rec), lay, tgt, seed, a.induce)
            m["branch"] = None
            save(d, seed, tgt, m, x, r, chunks_of(rec, r))
        n_done += 1
        print(f"[conf_eval] full {a.exp}/{a.model}/{d.name} {n_done}/{len(trials)}", flush=True)
    return 0


def cmd_count(a) -> int:
    """揃った試行（meta の json）の件数だけを、モデル・条件ごとに出す。中身は読まない。"""
    root = OUT / a.exp
    for d in sorted(p for p in root.glob("*/*") if p.is_dir()):
        n = sum(1 for f in d.glob("*.json") if not f.name.endswith("_rt.json") and not f.name.startswith("run_"))
        print(f"{d.relative_to(root)}: {n}", flush=True)
    return 0


def main(argv=None) -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("branch", "full", "s6"):
        s = sub.add_parser(nm)
        s.add_argument("--exp", required=True, help="実験の名前（記録の置き場所。例 MAIN）")
        s.add_argument("--model", required=True)
        s.add_argument("--trials", required=True, help="induced:<始めの種>:<数> か natural:<始めの種>:<配置の数>")
        s.add_argument("--shard", default="0/1", help="i/n: 試行の並びの i 番目から n 個おきに回す（並列の分担）")
        s.add_argument("--jacobian", choices=("identity", "vjp"), default="identity")
        s.add_argument("--mask-padding", action="store_true")
        s.add_argument("--latency", choices=("fixed", "measured"), default="fixed")
        s.add_argument("--s", type=int, default=None, help=f"実行ホライズン（省くと fixed は 6、measured は {B.MEASURED_S}）")
        s.add_argument("--time-limit", type=float, default=TIME_LIMIT_S, help="1 試行の時間の上限 [s]（既定 60。記録した実験では 90）")
        if nm == "branch":
            s.add_argument("--levels", required=True,
                           help=f"設定を , で（先頭は naive）。@N で最初の N 種だけ（例 E44b5arm@60）。{','.join(LEVELS)}")
            s.add_argument("--b2-levels", default="",
                           help="失敗の確定の後の分岐点 B2 から実行する設定（, と @N。置き場所は <設定>_B2。同じ基準ロールアウトを使う）")
            s.add_argument("--p1-offset", type=float, default=None,
                           help="P1 のずれの大きさ [m] を指定する（既定は configs の 0.025〜0.035 から乱数）。置き場所は <設定>_P1off<mm>mm")
            s.add_argument("--bd-levels", default="",
                           help="--induce NAT のとき: 失敗を起こした指令を出した推論（BD）から実行する設定（置き場所は <設定>_NAT_BD）")
            s.add_argument("--shadow", action="store_true",
                           help="RTC の推論のたびにガイダンスなしのチャンク（参照チャンク）も記録する（_chunks.npz の shadow_post）。"
                                "置き場所は <設定>…_SH、前の記録との一致を meta の shadow_check に書く")
            s.add_argument("--s3", action="store_true",
                           help="B1 からの条件を A（RTC＋参照チャンク）・B（n_R のグリッパ成分を参照チャンクに）・"
                                "C（n_R のチャンクを参照チャンクに）の 3 つにする。置き場所は <設定>_NAT_S3A・_S3B・_S3C")
            s.add_argument("--only-kind", default="",
                           help="--induce NAT で、前の基準ロールアウトの記録の失敗の種類がこれ（例 NAT_GM）の種だけ実行する")
            s.add_argument("--induce", choices=("P1", "NAT"), default="P1",
                           help="P1: 把持失敗の誘発。"
                                "NAT: 誘発なしの naive の最初の自然な失敗で分岐（置き場所は <設定>_NAT）")
        elif nm == "s6":
            s.add_argument("--part", choices=("first", "bd"), required=True,
                           help="first: 最初の失敗での切り替えの条件（--s3 の条件 A の記録から）、bd: 運搬中の誤った開放の決定点（BD）からの条件")
            s.add_argument("--src-exp", default="MAIN", help="読む記録の実験（--s3 の条件 A・基準ロールアウトの記録）")
            s.add_argument("--arms", default="", help=f"first の条件（, 区切り、既定は全部）: {','.join(S6_FIRST)}（確かめ用 {','.join(S6_CHECK)}）")
            s.add_argument("--bd-levels", default="", help=f"bd の設定（既定 {','.join(S6_BD)}）")
            s.add_argument("--only", default="", help="この種だけ（<種>_<色> を , 区切り。試し用）")
            s.add_argument("--limit", type=int, default=0, help="分担の中の最初の N 件だけ（試し用）")
        else:
            s.add_argument("--level", required=True, choices=list(LEVELS))
            s.add_argument("--induce", choices=("none", "P1"), default="none")
    c = sub.add_parser("count")
    c.add_argument("--exp", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "count":
        return cmd_count(a)
    provenance.check()
    return {"branch": cmd_branch, "full": cmd_full, "s6": cmd_s6}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
