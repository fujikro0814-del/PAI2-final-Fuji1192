"""別の操作課題（立方体の箱入れ）で、ガイダンスなしの試行を実行し直しながら、推論ごとに 15 候補のガイダンス付きのチャンクを作る。
ガイダンスなしの記録の再生にあたる（作るだけで実行はしない。LIBERO の libero/adherence_sample.py にあたる）。

記録には推論ごとの正規化の前のチャンク（raw）がないので、記録をなぞる代わりに同じ試行をそのまま実行し直し、
元の記録（outputs/conf/eval/MAIN/<方策>/naive_measured）と全欄で一致するかを試行ごとに確かめる。
読む順
  1. SamplePolicy：方策の包み。実行する出力は本物の方策のまま（ガイダンスなし）。印のついた推論でだけ、同じ観測・同じ雑音から
     ガイダンスなしのチャンク u（確かめ用に作り直す）と 15 候補のチャンク g を作って控える。終わったら方策の状態を元に戻す。
  2. Sampler.sample_factory：conf_eval.Evaluator.factory（ガイダンスなしの場合）と同じ組み立て。推論の開始（_start_inference）だけ包み、
     RTC の実行系と同じ式で RTC の引数（inference_delay ＝ min(d_est, s − 1)、prev_chunk_left_over ＝ 動いているチャンクの、
     観測の時刻のステップから先の raw）を控える。
  3. run_trial：1 試行を実行し直し、元の記録と全欄で一致するかを確かめ、控えを npz に書く。
推論 1, 4, 7, …, 28（前チャンクのある推論だけ、最大 10 点）で測る。15 候補は共通の 8 設定と、範囲 6・8・12・14・30（指数減衰・β=5）、
範囲 10 の線形減衰・β=5、範囲 10 の指数減衰・β=10（LIBERO の 15 候補と同じ）。

  python scripts\\conf\\own_sample.py --model confR1000hv2 --trials natural:302000:8 [--shard 0/2] [--limit 2]
出力：outputs/conf/eval/SEL/<方策>/sample/<種>_<色>.npz・.json（json を最後に書く。json がある試行は揃っている）。
5 方策の実行の入口は scripts/conf/run_own_sample.ps1、集計は sel_eval_own.py・cands15_own.py。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import sys
import time
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import branch_check as B  # noqa: E402
import conf_eval as CE  # noqa: E402

H_ROWS = 50                                     # チャンクの長さ（ステップ）
POINTS = tuple(range(1, 29, 3))                 # 推論 1, 4, 7, …, 28（最大 10 点。前チャンクがある推論だけ）
# 15 候補（範囲, 重みの形, β, 成分ごとの重みの形）。共通の 8 設定は conf_eval.LEVELS と同じ値、残りの 7 つは LIBERO と同じ
CANDS = {
    "ZEROSb5": (44, "ZEROS", 5.0, None), "E10b5": (10, "EXP", 5.0, None), "E20b5": (20, "EXP", 5.0, None),
    "E10Lb10": (10, "LINEAR", 10.0, None), "E44b1": (44, "EXP", 1.0, None), "E44b5": (44, "EXP", 5.0, None),
    "H44b5": (44, "EXP", 5.0, {"arm": "ZEROS"}), "R44b5": (44, "EXP", 5.0, {"gripper": "ZEROS"}),
    "E06b5": (6, "EXP", 5.0, None), "E08b5": (8, "EXP", 5.0, None), "E12b5": (12, "EXP", 5.0, None),
    "E14b5": (14, "EXP", 5.0, None), "E30b5": (30, "EXP", 5.0, None), "E10Lb5": (10, "LINEAR", 5.0, None),
    "E10b10": (10, "EXP", 10.0, None),
}
for _n in ("ZEROSb5", "E10b5", "E20b5", "E10Lb10", "E44b1", "E44b5", "H44b5", "R44b5"):   # 共通の 8 設定が conf_eval と同じか確かめる
    _lv = CE.LEVELS[_n]
    assert (_lv["horizon"], _lv["schedule"], _lv["beta"], _lv.get("comp")) == CANDS[_n], _n


def rows50(a) -> np.ndarray:
    """(ステップ, 次元) の配列を 50 ステップにそろえる（足りないステップは nan）。"""
    a = np.asarray(a, np.float32).reshape(len(a), -1) if len(a) else np.zeros((0, 7), np.float32)
    out = np.full((H_ROWS, a.shape[1] if a.size else 7), np.nan, np.float32)
    out[:min(len(a), H_ROWS)] = a[:H_ROWS]
    return out


class SamplePolicy:
    """方策の包み（branch_check.BranchPolicy の代わり。記録の差し替えはしない）。"""

    def __init__(self, pol, sink: list):
        self._pol, self.sink = pol, sink
        self.n_infer = 0
        self.last_raw = None
        self.pending = {}

    def __getattr__(self, name):
        return getattr(self._pol, name)

    def start_trial(self, seed):
        self.n_infer = 0
        self.pending = {}
        return self._pol.start_trial(seed)

    def infer(self, obs, noise_generator, rtc_kwargs=None, noise=None):
        import torch
        from recovla.policy.schedule import normalize_left_over
        from recovla.runtime.runner import disable_rtc_for, enable_rtc_for
        i = self.n_infer
        self.n_infer += 1
        g_state = noise_generator.get_state().clone()           # 乱数を引く前の状態（作り直しで同じ雑音にする）
        out = self._pol.infer(obs, noise_generator, rtc_kwargs, noise)
        raw = np.array(self._pol.last_raw, copy=True)
        cue = getattr(self._pol, "last_cue", None)
        ps = self.pending.pop(i, None)
        if ps is not None and rtc_kwargs is None:

            def gen():
                g = torch.Generator()
                g.set_state(g_state.clone())
                return g
            u2 = self._pol.infer(obs, gen(), None, noise)       # 確かめ：同じ観測・同じ雑音で同じ u になるか
            rec = {**ps, "i": i, "u_raw": raw, "u_post": np.asarray(out, np.float32),
                   "u_same": bool(np.array_equal(np.asarray(u2), np.asarray(out))), "g_raw": [], "g_post": []}
            for name, (E, sch, beta, comp) in CANDS.items():
                enable_rtc_for(self._pol, E, sch, beta, comp_schedule=comp)
                kw = {"inference_delay": int(ps["d"]), "prev_chunk_left_over": normalize_left_over(ps["left_raw"], E)}
                gp = self._pol.infer(obs, gen(), kw, noise)
                rec["g_raw"].append(np.array(self._pol.last_raw, copy=True))
                rec["g_post"].append(np.asarray(gp, np.float32).copy())
            disable_rtc_for(self._pol)
            self._pol.last_raw = raw                              # 実行系が読む出力は本物のまま
            if cue is not None:
                self._pol.last_cue = cue
            self.sink.append(rec)
        self.last_raw = raw
        return out


class Sampler(CE.Evaluator):
    def sample_factory(self, sink: list):
        """conf_eval.Evaluator.factory(None) と同じ組み立てで、方策の包みと推論の開始だけを差し替える。"""
        from recovla.common import config
        from recovla.runtime import cue as C
        from recovla.runtime.motion import Motion
        from recovla.runtime.perception import Params, Perception
        from recovla.runtime.policy import SensorPolicy
        from recovla.runtime.runner import PolicyRuntime, disable_rtc_for
        cfg, cache = self.cfg, self.cache
        rt_cfg, act, rtv = cfg["runtime"], cfg["actuation"], cfg["runtime_v2"]

        def make_runtime(io, setup):
            if "pol" not in cache:
                cache["pol"] = SensorPolicy(str(self.ckpt), setup, Motion(setup).hand_pose)
            pol = cache["pol"]
            disable_rtc_for(pol)
            pol.setup = setup
            if pol.cue is not None:
                pol.cue = C.TargetCue(C.calibration_from_setup(setup.cameras["overhead"]), pol.cue.thr,
                                      setup.table_z + 0.5 * setup.cube_size, setup.cue_fallback_xy)
            wrap = SamplePolicy(pol, sink)
            per = Perception(setup, Params.from_config(rtv["perception"]), C.Thresholds.from_dict(config.color_detect(cfg)))
            rt = PolicyRuntime(io, setup, wrap, perception=per, safety=None, checks=rtv["checks"],
                               gripper_gate=dict(rtv.get("gripper_gate") or {}),
                               tip_offset=float(cfg["sim"]["fingertip_offset"]), mode="naive", s=self.s,
                               yaw_action=bool(rtv.get("yaw_action", False)),
                               d_init=int(rt_cfg["delay_steps"]), rtc_horizon=44,
                               motion=Motion(setup, margin=float(act["limiter_margin"]),
                                             xcmd_leash_m=rtv.get("xcmd_leash_m"), cart_margin=rtv.get("cart_margin")))
            orig = rt._start_inference

            def start_inference(k, t):
                i = rt.i
                if i in POINTS and rt.active is not None:        # RTC の実行系（runner.py の _start_inference）と同じ式
                    j = rt.active["o0"] + (k - rt.active["k0"])
                    raw = np.asarray(rt.active["raw"])
                    post = np.asarray(rt.active["post"])
                    jj = min(j, len(raw))
                    wrap.pending[i] = {"k_obs": int(k), "j": int(j), "d": int(min(rt.d_est, rt.s - 1)),
                                       "left_raw": raw[jj:].copy(), "left_post": post[min(j, len(post)):].copy()}
                else:
                    wrap.pending.pop(i, None)
                return orig(k, t)
            rt._start_inference = start_inference
            return rt
        return make_runtime


def run_trial(sp: Sampler, src: pathlib.Path, dst: pathlib.Path, seed: int, lay, tgt: str) -> dict:
    """1 試行を実行し直し、元の記録との一致（rerun_same）・作り直した u の一致を確かめ、推論ごとの控えを npz、要約を json に書く。"""
    sink = []
    w0 = time.perf_counter()
    meta, arrays, rlog = sp.run(sp.sample_factory(sink), lay, tgt, seed, "none")
    p_src = CE.trial_paths(src, seed, tgt)
    with np.load(p_src["npz"]) as z:
        cmp = B.same_arrays({k: z[k] for k in z.files}, arrays)
    src_meta = json.loads(p_src["meta"].read_text(encoding="utf-8"))
    out = {"points": np.array([r["i"] for r in sink], np.int32), "k_obs": np.array([r["k_obs"] for r in sink], np.int32),
           "j": np.array([r["j"] for r in sink], np.int32), "d": np.array([r["d"] for r in sink], np.int32),
           "u_same": np.array([r["u_same"] for r in sink], bool)}
    if sink:
        out["left_raw"] = np.stack([rows50(r["left_raw"]) for r in sink])
        out["left_post"] = np.stack([rows50(r["left_post"]) for r in sink])
        out["u_raw"] = np.stack([rows50(r["u_raw"]) for r in sink])
        out["u_post"] = np.stack([rows50(r["u_post"]) for r in sink])
        out["g_raw"] = np.stack([np.stack([rows50(g) for g in r["g_raw"]]) for r in sink], axis=1)     # (候補, 点, 50, D)
        out["g_post"] = np.stack([np.stack([rows50(g) for g in r["g_post"]]) for r in sink], axis=1)
    # 記録の chunks（post）と、作り直した u（post）の一致（推論の番号で引く）
    with np.load(p_src["chunks"]) as zc:
        rec_post = {int(i): zc["post"][n] for n, i in enumerate(zc["i"])}
    u_vs_record = [bool(np.array_equal(rec_post[int(r["i"])].astype(np.float32), np.asarray(r["u_post"], np.float32)))
                   for r in sink if int(r["i"]) in rec_post]
    dst.mkdir(parents=True, exist_ok=True)
    b = dst / f"{seed}_{tgt}"
    tmp = b.with_name(b.name + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(b.with_suffix(".npz"))
    m = {"seed": seed, "target": tgt, "model": sp.model_name, "src": str(src), "cands": list(CANDS), "points_planned": list(POINTS),
         "n_points": len(sink), "rerun_same": bool(cmp["all"]), "rerun_compare": cmp,
         "success_src": src_meta.get("steps", [{}])[0].get("success") if src_meta.get("steps") else None,
         "u_same_all": bool(all(r["u_same"] for r in sink)), "u_vs_record_all": bool(all(u_vs_record)),
         "n_u_vs_record": len(u_vs_record), "wall_s": round(time.perf_counter() - w0, 2)}
    tmpm = b.with_name(b.name + ".tmp.json")
    tmpm.write_text(json.dumps(m, ensure_ascii=False, indent=1, default=CE._default), encoding="utf-8", newline="\n")
    tmpm.replace(b.with_suffix(".json"))
    return m


def main(argv=None) -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--trials", required=True, help="natural:<始めの種>:<種の数>（3 色ずつ）")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0, help="分担の中の最初の N 件だけ（予備の実行用）")
    ap.add_argument("--src-exp", default="MAIN")
    ap.add_argument("--exp", default="SEL")
    a = ap.parse_args(argv)
    args = types.SimpleNamespace(model=a.model, s=None, latency="measured", jacobian="identity", mask_padding=False,
                                 time_limit=90.0, p1_offset=None)
    sp = Sampler(args)
    sp.model_name = a.model
    src = CE.OUT / a.src_exp / a.model / "naive_measured"
    dst = CE.OUT / a.exp / a.model / "sample"
    header = {"script": "scripts/conf/own_sample.py", "argv": sys.argv[1:], "model": a.model, "ckpt": str(sp.ckpt),
              "ckpt_sha256": CE.sha_file(sp.ckpt / "model.safetensors"), "s": sp.s, "latency": "measured", "time_limit_s": 90.0,
              "points": list(POINTS), "cands": {k: list(v[:3]) + [v[3]] for k, v in CANDS.items()},
              "started": time.strftime("%Y-%m-%d %H:%M:%S"), "provenance": CE.provenance.record()}
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"run_{a.shard.replace('/', 'of')}_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(
        json.dumps(header, ensure_ascii=False, indent=1, default=CE._default), encoding="utf-8", newline="\n")
    trials = CE.shard_of(CE.trial_list(a.trials), a.shard)
    if a.limit:
        trials = trials[:a.limit]
    for n, (seed, lay, tgt) in enumerate(trials, 1):
        if (dst / f"{seed}_{tgt}.json").is_file():
            print(f"[own_sample] {a.model} {seed}_{tgt} done already ({n}/{len(trials)})", flush=True)
            continue
        m = run_trial(sp, src, dst, seed, lay, tgt)
        print(f"[own_sample] {a.model} {seed}_{tgt} points {m['n_points']} rerun_same {m['rerun_same']} "
              f"u_same {m['u_same_all']} u_vs_record {m['u_vs_record_all']} ({m['wall_s']} s) {n}/{len(trials)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
