"""LIBERO で、決定的な非同期実行と推論時の RTC を用いて、基準ロールアウト・分岐ロールアウト・フルロールアウトを実行する。
方策は smolvla_libero（既定）か、--policy で渡す π0.5。

非同期実行（チャンクの 1 行＝環境の 1 ステップ、20 Hz）:
  - 推論は s ステップごとに始め、結果は観測の d ステップ後から使う（前チャンクを実行中なら新しいチャンクの第 d ステップから、
    なければ第 0 ステップから）。それまでは前チャンクの続きを実行し、チャンクがない試行の始めは並進・回転を止める（グリッパはそのまま）。
  - RTC には、前チャンクの未実行部分（正規化の空間、後処理の前）を E ステップ（ガイダンス範囲）にそろえた prev_chunk_left_over と、
    inference_delay = min(d, s − 1) を渡す（LeRobot 0.6.1 の RTC）。
  - 推論 i の初期雑音は SeedSequence(環境の種, spawn_key=(2, i)) から CPU で引く（設定の間で同じ）。
基準ロールアウト：ガイダンスなしで実行し、推論ごとのチャンクを記録する。運搬課題（ゴールの述語 on・in）では、最初の掴めなかった試み
（analyze_libero_survey.py の定義）から分岐点を決める。B1 ＝ グリッパが閉じ始めた後の最初の推論、BD ＝ 閉じる指令を出したチャンクの推論、
BO ＝ 運搬中の落下を起こした開放の指令を出したチャンクの推論。
分岐ロールアウト：分岐点より前は方策を呼ばずに記録のチャンクを同じ決まりで実行し（物理は基準ロールアウトとビット単位で一致する）、
分岐点から各設定で試行の終わりまで実行する。
フルロールアウト（--through-levels）：試行の最初からその設定で実行する。2 回目の推論のチャンクを使い始めるまでは基準ロールアウトと一致する。

  python -u libero\\branch_libero.py --out <dir> --levels E44b5 [--bd-levels ...] [--bo-levels ...] [--through-levels ...]
      [--check-naive] [--suites ...] [--tasks 0-9] [--init 0-29] [--d 4] [--s 6]
  --check-naive: 分岐点からガイダンスなしのまま推論し直す条件も実行する（再生と推論の決定性の確かめ）
  --shadow: RTC の推論ごとに、同じ観測と雑音からガイダンスなしのチャンク（参照チャンク）も作って保存する（実行はしない）
  --compare-out <前の out>: 前の記録と状態の記録が全部一致するかを json の orig_identical に書く
  --s3: B1 から 3 つの条件を実行する（<設定>_S3A・_S3B・_S3C）。A は RTC のまま（参照チャンクつき）。B・C は、参照チャンクが
      最初の 1 s の半分以上でグリッパを開く最初の推論 n_R で、グリッパ成分（B）またはチャンク全体（C）を参照チャンクに置き換える
  --s6-src <dir>: --s3 の条件 A の記録を切り替えの推論の直前まで再生し、そこから設定を替えて実行する（<設定>_S6Z0 など）
記録：<out>/front/（基準ロールアウト）、<out>/<設定>_B1|BD|BO/（分岐ロールアウト）、<out>/<設定>_T0/（フルロールアウト）に
<試行>.json・.npz と推論ごとのチャンクの <試行>_tape.npz（分岐ロールアウトは --shadow のときだけ）。json を最後に書く。
<out>/run_header.json に実行の条件を書く。<out>/STOP があれば次の試行の前に止まる。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_libero_survey as AN  # noqa: E402
import run_libero_baseline as B  # noqa: E402
from survey_libero_failures import Recorder, disable_throttling, goal_targets  # noqa: E402

NOISE_STREAM_ID = 2
LEVELS = {"naive": None,
          "E44b5": {"horizon": 44, "schedule": "EXP", "beta": 5.0},
          "E20b5": {"horizon": 20, "schedule": "EXP", "beta": 5.0},
          "E10b5": {"horizon": 10, "schedule": "EXP", "beta": 5.0},
          # 範囲 30（1.5 s）と、β = 1 の弱いガイダンス
          "E30b5": {"horizon": 30, "schedule": "EXP", "beta": 5.0},
          "E44b1": {"horizon": 44, "schedule": "EXP", "beta": 1.0},
          # LeRobot の既定の設定（RTCConfig の既定：線形減衰、範囲 10、β=10）
          "E10Lb10": {"horizon": 10, "schedule": "LINEAR", "beta": 10.0},
          "E88b5": {"horizon": 88, "schedule": "EXP", "beta": 5.0},   # 20 Hz で 4.4 s（別の操作課題の範囲 44 と同じ秒数）。チャンクの長さ 50 で切られる
          # 遅延区間のみ。ZEROS の重みは推論遅延の区間だけなので、範囲（horizon）は結果に効かない
          "ZEROSb5": {"horizon": 44, "schedule": "ZEROS", "beta": 5.0},
          # 成分で分けた重み（src/recovla/policy/rtc_guided.py の comp_schedule）。指定のない成分と詰め物の次元は EXP。
          # H44b5・H88b5 はグリッパのみ範囲 44・88（並進・回転は推論遅延の区間だけ）
          "H44b5": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "comp": {"arm": "ZEROS"}},
          "H88b5": {"horizon": 88, "schedule": "EXP", "beta": 5.0, "comp": {"arm": "ZEROS"}},
          # 並進・回転のみ重複区間全体（H44b5 の逆。グリッパは推論遅延の区間だけ）
          "R44b5": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "comp": {"gripper": "ZEROS"}},
          "E44b5c": {"horizon": 44, "schedule": "EXP", "beta": 5.0, "comp": {"arm": "EXP", "gripper": "EXP"}},   # 確かめ用：成分の指定を通した E44b5（同じ出力になるはず）
          "E88b5c": {"horizon": 88, "schedule": "EXP", "beta": 5.0, "comp": {"arm": "EXP", "gripper": "EXP"}}}
RTC_GUIDED = Path(__file__).resolve().parents[1] / "src" / "recovla" / "policy" / "rtc_guided.py"
# --s6-src の条件：名前 → (元の設定 → 切り替え後の設定, 切り替えの推論)。
# "B1" は B1 から、"e" は観測が閉じ始め c から 1.0 s 以後の最初の推論から
S6_ARMS = {"Z0": ({"E44b5": "ZEROSb5", "E88b5": "ZEROSb5"}, "B1"),
           "Ze": ({"E44b5": "ZEROSb5", "E88b5": "ZEROSb5"}, "e"),
           "He": ({"E44b5": "H44b5", "E88b5": "H88b5"}, "e")}
S6_CHECK = {"Ce": ({"E44b5": "E44b5c", "E88b5": "E88b5c"}, "e")}   # 確かめ用：成分の指定を通した同じ設定（条件 A と一致するはず）
S6_EARLY_S = 1.0
ROBOSUITE_HORIZON = 1000      # libero の env_wrapper の既定（ignore_done=False なので 1000 ステップで done になる）


def noise_generator(seed: int, i: int):
    import torch
    ss = np.random.SeedSequence(seed, spawn_key=(NOISE_STREAM_ID, i))
    g = torch.Generator(device="cpu")
    g.manual_seed(int(ss.generate_state(1, dtype=np.uint64)[0]))
    return g


def normalize_left_over(prev: np.ndarray, target_steps: int) -> np.ndarray:
    prev = np.asarray(prev)
    steps, dim = prev.shape
    if steps >= target_steps:
        return prev[:target_steps].copy()
    out = np.zeros((target_steps, dim), dtype=prev.dtype)
    out[:steps] = prev
    return out


def set_rtc(policy, level):
    """設定の RTC を方策に入れる（None なら外す）。返り値は記録に書く設定。"""
    from lerobot.configs import RTCAttentionSchedule
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    if level is None:
        policy.config.rtc_config = None
        policy.init_rtc_processor()
        if getattr(policy, "model", None) is not None:
            policy.model.rtc_processor = None
        return None
    policy.config.rtc_config = RTCConfig(enabled=True, prefix_attention_schedule=RTCAttentionSchedule[level["schedule"]],
                                         max_guidance_weight=float(level["beta"]), execution_horizon=int(level["horizon"]))
    policy.init_rtc_processor()
    if level.get("comp"):                                  # 成分ごとの重み。LIBERO の環境に recovla はないので、rtc_guided.py だけを読む
        import importlib.util
        spec = importlib.util.spec_from_file_location("rtc_guided_s6", RTC_GUIDED)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return {**level, "guidance": mod.install(policy, comp_schedule=level["comp"])}
    return dict(level)


class Ctx:
    """方策と前処理・後処理をまとめて持つ（1 プロセスで 1 つ）。"""

    def __init__(self, env_root: str, policy: str = "", rename_map: str = "smolvla", no_compile: bool = False,
                 pi05_lowmem: bool = False):
        """policy が空なら smolvla_libero を読む。π0.5 では policy に置き場所を渡し、rename_map="none" にする。
        no_compile・pi05_lowmem は run_libero_baseline.py と同じ意味。"""
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
        from lerobot.policies import make_policy, make_pre_post_processors
        from lerobot.utils.device_utils import get_safe_torch_device
        self.torch = torch
        path = Path(policy) if policy else Path(env_root) / B.POLICY_REL
        cfg = PreTrainedConfig.from_pretrained(str(path))
        cfg.pretrained_path = path
        if no_compile and hasattr(cfg, "compile_model"):
            cfg.compile_model = False
        self.cfg = cfg
        self.policy_path = str(path)
        self.device = get_safe_torch_device(cfg.device, log=True)
        torch.backends.cudnn.benchmark = False            # 決定性のため（同期実行の run_libero_baseline.py は True）
        torch.backends.cuda.matmul.allow_tf32 = True
        rmap = B.RENAME_MAP if rename_map == "smolvla" else {}
        if pi05_lowmem:
            import pi05_lowmem as LM
            LM.patch()
        self.policy = make_policy(cfg=cfg, env_cfg=LiberoEnvConfig(task="libero_spatial", task_ids=[0]), rename_map=rmap)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=cfg.pretrained_path,
            preprocessor_overrides={"device_processor": {"device": str(self.policy.config.device)},
                                    "rename_observations_processor": {"rename_map": rmap}})


def run_trial(ctx, venv, env_pre, env_post, seed: int, init_state: int, d: int, s: int, level: dict | None,
              tape: list | None = None, n_replay: int = 0, limit_scale: float = 1.0, shadow: bool = False):
    """1 試行を実行する。tape と n_replay を渡すと、推論 i < n_replay は記録のチャンクを使う（分岐ロールアウト）。
    limit_scale は課題の上限のステップ数の倍率（robosuite の horizon 1000 で終わるので 1000 で頭打ち）。
    shadow なら RTC の推論のたびに、同じ観測・同じ雑音でガイダンスなしのチャンク（参照チャンク）も作って控える（実行しない。
    ガイダンス付きの推論を先に済ませるので、実行される行動は変わらない）。返り値は状態と行動の記録・推論の記録・チャンク・成否など。"""
    import torch
    from lerobot.envs import preprocess_observation
    from lerobot.envs.utils import NEW_ROLLOUT_OPTION
    from lerobot.utils.constants import ACTION
    lenv = venv.envs[0].unwrapped
    lenv.init_state_id = init_state
    pol = ctx.policy
    pol.reset()
    rtc = set_rtc(pol, level)
    E = min(int(level["horizon"]), int(ctx.cfg.chunk_size)) if level else 0   # 範囲はチャンクの長さ（50）で切る（LeRobot の RTC も残りの長さで切る）
    rec = Recorder()
    obs, _ = venv.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    rec(venv)
    max_steps = int(venv.call("_max_episode_steps")[0])
    if limit_scale != 1.0:                       # リセットの後の待ちのステップ（num_steps_wait）も robosuite の horizon に数えられる
        max_steps = min(int(round(max_steps * limit_scale)), ROBOSUITE_HORIZON - int(getattr(lenv, "num_steps_wait", 0)))
    task = list(venv.call("task_description"))
    active = pending = None
    next_k = None
    closed = False
    i_next = 0
    log_inf, chunks, acts, exec_ci = [], [], [], []
    success, n_steps = False, max_steps
    for k in range(max_steps):
        if pending is not None and k >= pending["k_obs"] + d:            # 1) 観測から d ステップ後に、新しいチャンクに切り替える
            o0 = (k - pending["k_obs"]) if pending["was_moving"] else 0
            active = {"i": pending["i"], "raw": pending["raw"], "post": pending["post"], "k0": k, "o0": o0}
            log_inf[pending["i"]].update(k_act=k, offset=o0)
            pending = None
        if pending is None and (active is None or (next_k is not None and k >= next_k)):   # 2) 推論を始める
            i = i_next
            i_next += 1
            sh = None
            if tape is not None and i < n_replay:
                t_ = tape[i]
                if t_["k_obs"] != k:
                    raise RuntimeError(f"replay schedule mismatch at inference {i}: tape k_obs {t_['k_obs']} != {k}")
                raw, post_c, delay = t_["raw"], t_["post"], t_["rtc_delay"]
            else:
                kw, delay = {}, None
                if rtc is not None and active is not None:
                    j = active["o0"] + (k - active["k0"])
                    left = active["raw"][min(j, len(active["raw"])):]
                    delay = int(min(d, s - 1))
                    kw = {"inference_delay": delay,
                          "prev_chunk_left_over": torch.as_tensor(normalize_left_over(left, E), dtype=torch.float32)[None].to(ctx.device)}
                ob = preprocess_observation(obs)
                ob["task"] = task
                ob = env_pre(ob)
                ob = ctx.pre(ob)
                noise = torch.randn((1, ctx.cfg.chunk_size, ctx.cfg.max_action_dim), generator=noise_generator(seed, i)).to(ctx.device)
                with torch.no_grad():                            # RTC は中で勾配を使うので inference_mode にしない
                    ch = pol.predict_action_chunk(ob, noise=noise, **kw)
                raw = ch[0].detach().cpu().numpy()
                post_c = ctx.post(ch).detach().cpu().numpy()[0]
                if shadow and kw:                                # 同じ雑音を引き直し、RTC の引数なし（ガイダンスなし）で呼ぶ
                    noise_s = torch.randn((1, ctx.cfg.chunk_size, ctx.cfg.max_action_dim), generator=noise_generator(seed, i)).to(ctx.device)
                    with torch.no_grad():
                        ch_s = pol.predict_action_chunk(ob, noise=noise_s)
                    sh = (ch_s[0].detach().cpu().numpy(), ctx.post(ch_s).detach().cpu().numpy()[0])
            chunks.append({"i": i, "k_obs": k, "raw": raw, "post": post_c, "rtc_delay": delay})
            if sh is not None:
                chunks[-1].update(shadow_raw=sh[0], shadow_post=sh[1])
            log_inf.append({"i": i, "k_obs": k, "replayed": bool(tape is not None and i < n_replay), "rtc_delay": delay})
            pending = {"i": i, "k_obs": k, "raw": raw, "post": post_c, "was_moving": active is not None}
            next_k = k + s
        a = None                                                         # 3) このステップで実行する行動
        if active is not None:
            row = active["o0"] + (k - active["k0"])
            if row < len(active["post"]):
                a = np.asarray(active["post"][row], np.float32)
                exec_ci.append((active["i"], row))
        if a is None:
            a = np.zeros(7, np.float32)
            a[-1] = 1.0 if closed else -1.0
            exec_ci.append((-1, -1))
        at = env_post({ACTION: torch.as_tensor(a[None, :7])})[ACTION]
        an = at.cpu().numpy() if hasattr(at, "cpu") else np.asarray(at)
        closed = bool(an[0, -1] > 0)
        acts.append(an[0].copy())
        obs, _, terminated, truncated, info = venv.step(an)
        rec(venv)
        if bool(np.asarray(info.get("is_success", [False])).reshape(-1)[0]) or bool(terminated[0]):
            success = bool(np.asarray(info.get("is_success", [False])).reshape(-1)[0])
            n_steps = k + 1
            break
    arrs = rec.arrays()
    arrs["action"] = np.asarray(acts)
    arrs["exec_chunk"] = np.asarray(exec_ci, np.int32)
    return {"arrays": arrs, "names": rec.names, "log_inf": log_inf, "chunks": chunks, "success": success,
            "n_steps": n_steps, "max_steps": max_steps, "rtc": rtc}


def first_failure(meta: dict, arrs: dict):
    at = AN.attempts_of(meta, arrs)
    return next((x for x in at if x["result"] in ("掴み損ね", "握ったまま止まった")), None)


def branch_points(res: dict, c: int):
    """分岐点を返す。B1 は閉じ始めのステップ c の後に始めた最初の推論、BD は行動 c を出したチャンクの推論（なければ None）。"""
    b1 = next((e["i"] for e in res["log_inf"] if e["k_obs"] > c), None)
    bd = int(res["arrays"]["exec_chunk"][c][0])
    return b1, (bd if bd >= 0 else None)


def first_carry_drop(meta: dict, arrs: dict, ff):
    """運搬中に開いて物が落ちた最初の開放を返す（analyze_libero_survey.carry_opens の dropped）。
    別の操作課題の分岐の決まり（最初の失敗が落下なら開放の指令の推論で分岐）に合わせ、最初の掴めなかった試み（ff）より前のものだけ。"""
    ops = [x for x in AN.carry_opens(meta, arrs) if x["dropped"]]
    if not ops:
        return None
    op = min(ops, key=lambda x: x["step"])
    if ff is not None and int(ff["c"]) <= op["step"]:
        return None
    return op


def same_prefix(a: dict, b: dict, upto: int) -> bool:
    """状態の記録が 0..upto（行動 upto − 1 の後まで）で一致するかを返す。"""
    keys = ("eef", "grip_q", "obj_pos", "pad_l", "pad_r", "grasp")
    return all(np.array_equal(a[k][:upto + 1], b[k][:upto + 1]) for k in keys)


def same_all(path: Path, arrs: dict):
    """前の記録（npz）と状態・行動の記録が全時刻で一致するかを返す（実行し直しの確かめ）。前の記録がなければ None。"""
    if not path.is_file():
        return None
    keys = ("eef", "grip_q", "obj_pos", "pad_l", "pad_r", "grasp", "action")
    with np.load(path) as z:
        return bool(all(k in z.files and z[k].shape == np.shape(arrs[k]) and np.array_equal(z[k], arrs[k]) for k in keys))


S3_ROWS = 20                  # 1 s（20 Hz）
S3_GRIP = 6                   # グリッパ（第 7 成分）。action[:, 6] < 0 が開く


def s3_n_r(chunks: list, b1: int):
    """--s3 の n_R を返す：B1 以後で、参照チャンクが最初の 1 s の半分以上でグリッパを開く最初の推論。なければ None。"""
    for c in chunks:
        if c["i"] >= b1 and "shadow_post" in c and int((np.asarray(c["shadow_post"])[:S3_ROWS, S3_GRIP] < 0).sum()) >= S3_ROWS / 2:
            return int(c["i"])
    return None


def s3_replaced(c: dict, cond: str) -> dict:
    """推論 n_R の記録を参照チャンクで置き換えた記録を返す。B はグリッパ成分（全ステップ）だけ、C はチャンク全体。raw と post の両方。"""
    raw, post = np.array(c["raw"], copy=True), np.array(c["post"], copy=True)
    sr, sp = np.asarray(c["shadow_raw"]), np.asarray(c["shadow_post"])
    if cond == "B":
        raw[:, S3_GRIP], post[:, S3_GRIP] = sr[:, S3_GRIP], sp[:, S3_GRIP]
    elif cond == "C":
        raw, post = sr.copy(), sp.copy()
    else:
        raise ValueError(cond)
    return {"i": c["i"], "k_obs": c["k_obs"], "raw": raw, "post": post, "rtc_delay": c["rtc_delay"]}


def load_tape(path: Path) -> list:
    """save() の _tape.npz から推論ごとの記録（チャンクと参照チャンク）を読み戻す。"""
    with np.load(path) as z:
        out = []
        for i in range(len(z["k_obs"])):
            c = {"i": i, "k_obs": int(z["k_obs"][i]), "raw": z["raw"][i], "post": z["post"][i],
                 "rtc_delay": None if int(z["rtc_delay"][i]) < 0 else int(z["rtc_delay"][i])}
            if "shadow_post" in z.files and np.isfinite(z["shadow_post"][i]).all():
                c.update(shadow_raw=z["shadow_raw"][i], shadow_post=z["shadow_post"][i])
            out.append(c)
    return out


def load_front(d: Path, stem: str):
    """基準ロールアウトを実行し直さずに記録から読む。π0.5 では手首カメラの描画の揺らぎで、実行し直すと分かれることがある。
    返り値は run_trial と同じ形の fr と、基準ロールアウトの meta（failure・branch_points を含む）。"""
    meta = json.loads((d / f"{stem}.json").read_text(encoding="utf-8"))
    with np.load(d / f"{stem}.npz") as z:
        arrs = {kk: z[kk] for kk in z.files}
    fr = {"arrays": arrs, "names": meta["objects"], "log_inf": meta["log_inf"], "chunks": load_tape(d / f"{stem}_tape.npz"),
          "success": meta["success"], "n_steps": meta["n_steps"], "max_steps": meta["max_steps"], "rtc": None}
    return fr, meta


def save(dirp: Path, stem: str, meta: dict, arrs: dict | None, chunks: list | None = None):
    dirp.mkdir(parents=True, exist_ok=True)
    if arrs is not None:
        np.savez_compressed(dirp / f"{stem}.npz", **arrs)
    if chunks is not None:
        extra = {}
        if any("shadow_post" in c for c in chunks):              # 参照チャンク：作っていない推論（記録の再生・最初の推論）は nan
            for key, ref in (("shadow_raw", "raw"), ("shadow_post", "post")):
                extra[key] = np.stack([np.asarray(c[key], np.float32) if key in c else np.full(np.shape(c[ref]), np.nan, np.float32)
                                       for c in chunks])
        np.savez_compressed(dirp / f"{stem}_tape.npz", raw=np.stack([c["raw"] for c in chunks]),
                            post=np.stack([c["post"] for c in chunks]), k_obs=np.array([c["k_obs"] for c in chunks]),
                            rtc_delay=np.array([-1 if c["rtc_delay"] is None else c["rtc_delay"] for c in chunks]), **extra)
    tmp = dirp / f"{stem}.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, default=float), encoding="utf-8", newline="\n")
    tmp.replace(dirp / f"{stem}.json")


def run_s3(a, out: Path, stem: str, ctx, fresh_env, seed: int, k: int, lv: str, fr: dict, ff, meta: dict) -> None:
    """--s3：B1 から条件 A・B・C を実行する。済んだ条件は飛ばす（A の記録は _tape.npz から読み戻す）。"""
    dirs = {c: out / f"{lv}_S3{c}" for c in "ABC"}
    b1 = None if ff is None else meta["branch_points"]["B1"]
    if b1 is None:
        for c in "ABC":
            if not (dirs[c] / f"{stem}.json").exists():
                save(dirs[c], stem, {"branch_at": None, "reason": "no_failure" if ff is None else "no_point", "s3": c}, None)
        return
    if (dirs["A"] / f"{stem}.json").exists():
        ma = json.loads((dirs["A"] / f"{stem}.json").read_text(encoding="utf-8"))
        with np.load(dirs["A"] / f"{stem}.npz") as z:
            arrs_a = {kk: z[kk] for kk in z.files}
        chunks_a, log_a = load_tape(dirs["A"] / f"{stem}_tape.npz"), ma["log_inf"]
    else:
        t1 = time.time()
        venv, env_pre, env_post = fresh_env()
        br = run_trial(ctx, venv, env_pre, env_post, seed, k, a.d, a.s, LEVELS[lv], tape=fr["chunks"], n_replay=b1,
                       limit_scale=a.limit_scale, shadow=True)
        k_act = next((x.get("k_act") for x in br["log_inf"] if x["i"] == b1), None)
        k_act_f = next((x.get("k_act") for x in fr["log_inf"] if x["i"] == b1), None)
        cut = min(v for v in (k_act, k_act_f, len(br["arrays"]["eef"]) - 1, len(fr["arrays"]["eef"]) - 1) if v is not None)
        n_r = s3_n_r(br["chunks"], b1)
        ma = {"branch_at": b1, "point": "B1", "level": lv, "s3": "A", "n_R": n_r, "rtc": br["rtc"], "success": br["success"],
              "n_steps": br["n_steps"], "max_steps": br["max_steps"], "t_cut_step": int(cut),
              "prefix_identical": same_prefix(fr["arrays"], br["arrays"], cut), "front_success": fr["success"], "failure": ff,
              "log_inf": br["log_inf"], "wall_s": round(time.time() - t1, 2)}
        if a.compare_out:                                         # 前の記録の同じ分岐ロールアウト（<設定>_B1）と全部一致するか（記録するだけ）
            ma["orig_identical"] = same_all(Path(a.compare_out) / f"{lv}_B1" / f"{stem}.npz", br["arrays"])
        save(dirs["A"], stem, ma, br["arrays"], br["chunks"])
        arrs_a, chunks_a, log_a = br["arrays"], br["chunks"], br["log_inf"]
    n_r = ma["n_R"]
    for c in "BC":
        if (dirs[c] / f"{stem}.json").exists():
            continue
        if n_r is None:
            save(dirs[c], stem, {"branch_at": b1, "n_R": None, "reason": "no_n_R", "s3": c}, None)
            continue
        rep = s3_replaced(chunks_a[n_r], c)
        tape = list(chunks_a[:n_r]) + [rep]
        t1 = time.time()
        venv, env_pre, env_post = fresh_env()
        br = run_trial(ctx, venv, env_pre, env_post, seed, k, a.d, a.s, LEVELS[lv], tape=tape, n_replay=n_r + 1,
                       limit_scale=a.limit_scale, shadow=False)
        k_act = next((x.get("k_act") for x in br["log_inf"] if x["i"] == n_r), None)
        k_act_a = next((x.get("k_act") for x in log_a if x["i"] == n_r), None)
        cut = min(v for v in (k_act, k_act_a, len(br["arrays"]["eef"]) - 1, len(arrs_a["eef"]) - 1) if v is not None)
        used = br["chunks"][n_r]
        bm = {"branch_at": b1, "point": "B1", "level": lv, "s3": c, "n_R": n_r, "rtc": br["rtc"], "success": br["success"],
              "n_steps": br["n_steps"], "max_steps": br["max_steps"], "t_cut_step": int(cut),
              "prefix_identical_to_A": same_prefix(arrs_a, br["arrays"], cut),
              "replaced_ok": bool(np.array_equal(used["post"], rep["post"]) and np.array_equal(used["raw"], rep["raw"])),
              "front_success": fr["success"], "failure": ff, "log_inf": br["log_inf"], "wall_s": round(time.time() - t1, 2)}
        save(dirs[c], stem, bm, br["arrays"], br["chunks"])


def run_s6(a, out: Path, src: Path, stem: str, ctx, fresh_env, seed: int, k: int, lv: str, arms: dict) -> None:
    """--s6-src：--s3 の条件 A の記録（<src>/<設定>_S3A/<試行>_tape.npz）を切り替えの推論の直前まで再生し、
    そこから設定を替えて試行の終わりまで実行する（基準ロールアウトは実行し直さない）。
    切り替えの推論は B1、または観測が閉じ始め c から 1.0 s 以後（k_obs ≥ c + 20）の最初の推論。"""
    dirs = {n: out / f"{lv}_S6{n}" for n in arms}
    pa = src / (a.s6_a_dir or f"{lv}_S3A")             # 置き場所は --s6-a-dir で替えられる（例 <設定>_B1。--shadow で実行したもの）
    ma = json.loads((pa / f"{stem}.json").read_text(encoding="utf-8"))
    b1 = ma.get("branch_at")
    if b1 is None:
        for n in arms:
            if not (dirs[n] / f"{stem}.json").exists():
                save(dirs[n], stem, {"branch_at": None, "reason": "no_A_branch", "s6": n}, None)
        return
    with np.load(pa / f"{stem}.npz") as z:
        arrs_a = {kk: z[kk] for kk in z.files}
    chunks_a, log_a = load_tape(pa / f"{stem}_tape.npz"), ma["log_inf"]
    c = int(ma["failure"]["c"])
    k_e = next((x["i"] for x in log_a if x["i"] >= b1 and x["k_obs"] >= c + int(round(S6_EARLY_S * 20))), None)
    for n, (to, when) in arms.items():
        if (dirs[n] / f"{stem}.json").exists():
            continue
        target = to[lv]
        ks = b1 if when == "B1" else k_e
        base_m = {"branch_at": b1, "point": "B1", "level_A": lv, "level": target, "s6": n, "switch_rule": when, "switch_at": ks,
                  "A_n_inferences": len(chunks_a), "failure": ma["failure"], "front_success": ma.get("front_success"),
                  "A_prefix_identical": ma.get("prefix_identical"), "A_orig_identical": ma.get("orig_identical")}
        if ks is None or ks >= len(chunks_a):                     # 条件 A が切り替えの推論の前に終わった：成否は A と同じ
            save(dirs[n], stem, {**base_m, "reason": "ended_before_switch"}, None)
            continue
        t1 = time.time()
        venv, env_pre, env_post = fresh_env()
        br = run_trial(ctx, venv, env_pre, env_post, seed, k, a.d, a.s, LEVELS[target], tape=chunks_a[:ks], n_replay=ks,
                       limit_scale=a.limit_scale, shadow=False)
        k_act = next((x.get("k_act") for x in br["log_inf"] if x["i"] == ks), None)
        k_act_a = next((x.get("k_act") for x in log_a if x["i"] == ks), None)
        cut = min(v for v in (k_act, k_act_a, len(br["arrays"]["eef"]) - 1, len(arrs_a["eef"]) - 1) if v is not None)
        same_sw = (bool(np.array_equal(br["chunks"][ks]["post"], chunks_a[ks]["post"]))
                   if ks < len(br["chunks"]) else None)
        bm = {**base_m, "rtc": br["rtc"], "success": br["success"], "n_steps": br["n_steps"], "max_steps": br["max_steps"],
              "t_cut_step": int(cut), "prefix_identical_to_A": same_prefix(arrs_a, br["arrays"], cut),
              "replayed_chunks_same_as_A": bool(all(np.array_equal(br["chunks"][j]["post"], chunks_a[j]["post"])
                                                    and np.array_equal(br["chunks"][j]["raw"], chunks_a[j]["raw"]) for j in range(ks))),
              "switch_chunk_same_as_A": same_sw, "log_inf": br["log_inf"], "wall_s": round(time.time() - t1, 2)}
        if n in S6_CHECK:                                         # 確かめ用：全時刻で条件 A と一致するか
            L = min(len(arrs_a["eef"]), len(br["arrays"]["eef"]))
            bm["identical_to_A_all"] = bool(len(arrs_a["eef"]) == len(br["arrays"]["eef"]) and same_prefix(arrs_a, br["arrays"], L - 1))
        save(dirs[n], stem, bm, br["arrays"], br["chunks"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env-root", default=r"C:\PAI\libero_env")
    ap.add_argument("--suites", default=",".join(B.ALL_SUITES))
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--init", default="0-29", help="初期状態の番号（課題あたり 50 通り）")
    ap.add_argument("--seed", type=int, default=1000, help="環境の種は seed + 初期状態の番号")
    ap.add_argument("--levels", default="E44b5", help="B1 で分岐する水準（, 区切り）")
    ap.add_argument("--bd-levels", default="", help="BD（決定点）で分岐する水準")
    ap.add_argument("--bo-levels", default="", help="BO（運搬中の落下を起こした開放の指令を出した推論）で分岐する水準（族 L の L2(b)）")
    ap.add_argument("--check-naive", action="store_true", help="B1 から naive のまま推論し直す腕も回す（決定性の確かめ）")
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--s", type=int, default=6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit-scale", type=float, default=1.0, help="課題の上限のステップ数の倍率（11/8 の探索。既定 1 は族 L と同じ）")
    ap.add_argument("--stems-file", default="", help="回す試行（<群>_t<課題>_k<初期状態> を 1 行に 1 つ）。空なら全部")
    ap.add_argument("--shadow", action="store_true",
                    help="S2（11/10）：分岐した腕で RTC の推論ごとにガイダンスなしのチャンクも控える（腕の <試行>_tape.npz の shadow_*）")
    ap.add_argument("--compare-out", default="",
                    help="前の記録の置き場所。前半と腕の状態の記録が全部一致するかを json の orig_identical に書く（S2 の回し直し）")
    ap.add_argument("--s3", action="store_true",
                    help="S3（11/11、事前登録 18 節）：B1 から腕 A（RTC＋影）・B（n_R のグリッパ成分を影に）・C（n_R のチャンクを影に）")
    ap.add_argument("--s6-src", default="",
                    help="S6（11/13、事前登録 19 節）：S3 の記録の置き場所（<設定>_S3）。--levels は主設定 1 つ（E44b5・E88b5）")
    ap.add_argument("--s6-arms", default="", help=f"S6 の腕（, 区切り、既定は全部）: {','.join(S6_ARMS)}（試しだけ {','.join(S6_CHECK)}）")
    # 方策の選択（π0.5 など）：run_libero_baseline.py と同じ意味の引数。既定は smolvla_libero
    ap.add_argument("--policy", default="", help="方策の置き場所（空なら smolvla_libero）")
    ap.add_argument("--rename-map", choices=("smolvla", "none"), default="smolvla")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--pi05-lowmem", action="store_true")
    ap.add_argument("--front-from-disk", action="store_true",
                    help="S4：前半の記録（<out>/front）があれば回し直さずに読み、そこから腕を分岐する")
    ap.add_argument("--s6-a-dir", default="",
                    help="S4：--s6-src の下の A の記録の置き場所（既定 <水準>_S3A。例 E44b5_B1、--shadow で回したもの）")
    ap.add_argument("--through-levels", default="",
                    help="S8（11/16）：通しの試行。失敗を選ばず、試行の始めからこの水準で回す（, 区切り）。記録は <out>/<水準>_T0。"
                         "最初の推論は前のチャンクがないのでガイダンスなし（前半と同じ）、2 回目の推論からガイダンスが入る")
    a = ap.parse_args()
    if a.s3:
        if len([x for x in a.levels.split(",") if x]) != 1 or a.bd_levels or a.bo_levels or a.check_naive:
            raise SystemExit("--s3 は水準 1 つ、BD・BO・--check-naive なし")
        a.shadow = True
    s6_arms = None
    if a.s6_src:
        lv6 = [x for x in a.levels.split(",") if x]
        if a.s3 or a.shadow or a.compare_out or a.bd_levels or a.bo_levels or a.check_naive or len(lv6) != 1 or lv6[0] not in ("E44b5", "E88b5"):
            raise SystemExit("--s6-src は --levels E44b5|E88b5 の 1 つだけ、--s3・--shadow・--compare-out・BD・BO・--check-naive なし")
        table = {**S6_ARMS, **S6_CHECK}
        names = [x for x in a.s6_arms.split(",") if x] or list(S6_ARMS)
        if any(x not in table for x in names):
            raise SystemExit(f"--s6-arms は {list(table)} から")
        s6_arms = {x: table[x] for x in names}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "STOP").exists():
        print("STOP file present")
        return 3
    levels = [x for x in a.levels.split(",") if x]
    bd_levels = [x for x in a.bd_levels.split(",") if x]
    bo_levels = [x for x in a.bo_levels.split(",") if x]
    through = [x for x in a.through_levels.split(",") if x]
    if through and (a.s3 or s6_arms is not None or a.compare_out):
        raise SystemExit("--through-levels は --s3・--s6-src・--compare-out と一緒に使わない")
    for lv in levels + bd_levels + bo_levels + through:
        if lv not in LEVELS or lv == "naive":
            raise SystemExit(f"unknown level {lv}")
    arms = ([("B1", lv) for lv in levels] + [("BD", lv) for lv in bd_levels] + [("BO", lv) for lv in bo_levels]
            + ([("B1", "naive")] if a.check_naive else []))
    if a.s3:
        arms = [(p, levels[0]) for p in ("S3A", "S3B", "S3C")]
    if s6_arms is not None:
        arms = [(f"S6{n}", levels[0]) for n in s6_arms]
    suites = [x for x in a.suites.split(",") if x]
    plan = [(su, t, k) for su in suites for t in B.parse_ids(a.tasks) for k in B.parse_ids(a.init)]
    if a.stems_file:
        keep = {x.strip() for x in Path(a.stems_file).read_text(encoding="utf-8").splitlines() if x.strip()}
        plan = [p for p in plan if f"{p[0]}_t{p[1]}_k{p[2]}" in keep]
    hdr = out / "run_header.json"
    want = {"d": a.d, "s": a.s, "seed": a.seed}
    if a.limit_scale != 1.0:                          # 既定のときは鍵を足さない（既定で実行した記録の run_header と比べられるように）
        want["limit_scale"] = a.limit_scale
    if a.policy:                                      # 既定（smolvla_libero）のときも同じく鍵を足さない
        want["policy"] = str(Path(a.policy))
    if hdr.exists():
        old = json.loads(hdr.read_text(encoding="utf-8"))
        if {k: old.get(k) for k in want} != want:
            raise SystemExit(f"STOP: {out} was made with {old}")
    if not B.take_lock(out):
        return 4
    throttle = disable_throttling()
    import torch
    from lerobot.envs import make_env, make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.utils.utils import init_logging
    import importlib.metadata as md
    init_logging()
    ctx = Ctx(a.env_root, policy=a.policy, rename_map=a.rename_map, no_compile=a.no_compile, pi05_lowmem=a.pi05_lowmem)
    B.write_json(hdr, {**want, "policy_path": ctx.policy_path, "rename_map": a.rename_map,
                       "compile_model": getattr(ctx.cfg, "compile_model", None), "pi05_lowmem": bool(a.pi05_lowmem), "levels": {lv: LEVELS[lv] for lv in levels + bd_levels + bo_levels + through},
                       "through": through or None, "argv": sys.argv, "tag": a.tag,
                       "shadow": bool(a.shadow), "compare_out": a.compare_out or None, "s3": bool(a.s3),
                       "s6": None if s6_arms is None else {"src": a.s6_src, "early_s": S6_EARLY_S,
                                                          "arms": {n: {"level": to[levels[0]], "switch": w} for n, (to, w) in s6_arms.items()}},
                       "torch": torch.__version__, "lerobot": md.version("lerobot"), "mujoco": md.version("mujoco"),
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       "power_throttling_off": throttle, "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    n_done = 0
    env_box = {}
    try:
        for su, tid, k in plan:
            stem = f"{su}_t{tid}_k{k}"
            need = [(p, lv) for p, lv in arms if not (out / f"{lv}_{p}" / f"{stem}.json").exists()]
            need_t = [lv for lv in through if not (out / f"{lv}_T0" / f"{stem}.json").exists()]
            if ((out / "front" / f"{stem}.json").exists() or s6_arms is not None) and not need and not need_t:
                n_done += 1
                continue
            if (out / "STOP").exists():
                print("STOPPED", flush=True)
                return 3
            def fresh_env():
                # 試行ごとに環境を作り直す（同じ環境を使い回すと、行動が同じでも物理の結果が前の試行に左右される）
                old = env_box.pop("venv", None)
                if old is not None:
                    old.close()
                env_cfg = LiberoEnvConfig(task=su, task_ids=[tid])
                pre, post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=ctx.cfg)
                env_box["venv"] = make_env(env_cfg, n_envs=1, use_async_envs=False)[su][tid]
                return env_box["venv"], pre, post
            seed = a.seed + k
            if s6_arms is not None:                                   # --s6-src：基準ロールアウトは実行せず、--s3 の条件 A の記録から分岐する
                src6 = Path(a.s6_src)
                if not (src6 / (a.s6_a_dir or f"{levels[0]}_S3A") / f"{stem}.json").exists():
                    raise SystemExit(f"STOP: S3 の腕 A の記録がない: {stem}")
                run_s6(a, out, src6, stem, ctx, fresh_env, seed, k, levels[0], {n: s6_arms[n] for n in s6_arms
                                                                                   if (f"S6{n}", levels[0]) in need})
                n_done += 1
                print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {stem} s6 [{n_done}/{len(plan)}]", flush=True)
                continue
            if a.front_from_disk and (out / "front" / f"{stem}.json").exists():   # 基準ロールアウトの記録から分岐する（--front-from-disk）
                fr, meta = load_front(out / "front", stem)
                ff = meta.get("failure")
                if int(meta["env_seed"]) != seed:
                    raise SystemExit(f"STOP: {stem} の前半の種 {meta['env_seed']} が {seed} と違う")
            else:
                t0 = time.time()
                venv, env_pre, env_post = fresh_env()
                fr = run_trial(ctx, venv, env_pre, env_post, seed, k, a.d, a.s, None, limit_scale=a.limit_scale)
                e = venv.envs[0].unwrapped._env.env
                meta = {"suite": su, "task_id": tid, "init_state": k, "env_seed": seed, "task": venv.envs[0].unwrapped.task_description,
                        "objects": fr["names"], "goal_targets": goal_targets(e), "success": fr["success"], "n_steps": fr["n_steps"],
                        "max_steps": fr["max_steps"], "d": a.d, "s": a.s, "log_inf": fr["log_inf"], "wall_s": round(time.time() - t0, 2)}
                ff = first_failure(meta, fr["arrays"]) if meta["goal_targets"] else None
                meta["failure"] = ff
                if ff is not None:
                    b1, bd = branch_points(fr, int(ff["c"]))
                    meta["branch_points"] = {"B1": b1, "BD": bd}
            cd = first_carry_drop(meta, fr["arrays"], ff) if meta["goal_targets"] else None
            bo = None
            if cd is not None:
                bo = int(fr["arrays"]["exec_chunk"][cd["step"]][0])   # 開放の指令（行動 step）を出したチャンクの推論
                bo = bo if bo >= 0 else None
            if a.compare_out:                                         # 前の記録の基準ロールアウトと、状態の記録が全部一致するか
                meta["orig_identical"] = same_all(Path(a.compare_out) / "front" / f"{stem}.npz", fr["arrays"])
            if not (out / "front" / f"{stem}.json").exists():         # 基準ロールアウトの json は書き換えない（BO の点は分岐ロールアウトの json に残す）
                save(out / "front", stem, meta, fr["arrays"], fr["chunks"])
            if a.s3:
                run_s3(a, out, stem, ctx, fresh_env, seed, k, levels[0], fr, ff, meta)
                need = []
            for p, lv in need:
                if p == "BO":
                    n, why = bo, ("no_carry_drop" if cd is None else "no_point")
                else:
                    n = None if ff is None else meta["branch_points"][p]
                    why = "no_failure" if ff is None else "no_point"
                if n is None:
                    save(out / f"{lv}_{p}", stem, {"branch_at": None, "reason": why, "carry_drop": cd if p == "BO" else None}, None)
                    continue
                t1 = time.time()
                venv, env_pre, env_post = fresh_env()
                br = run_trial(ctx, venv, env_pre, env_post, seed, k, a.d, a.s, LEVELS[lv], tape=fr["chunks"], n_replay=n,
                               limit_scale=a.limit_scale, shadow=a.shadow)
                k_act = next((x.get("k_act") for x in br["log_inf"] if x["i"] == n), None)
                k_act_f = next((x.get("k_act") for x in fr["log_inf"] if x["i"] == n), None)
                cut = min(v for v in (k_act, k_act_f, len(br["arrays"]["eef"]) - 1, len(fr["arrays"]["eef"]) - 1) if v is not None)
                bm = {"branch_at": n, "point": p, "level": lv, "rtc": br["rtc"], "success": br["success"], "n_steps": br["n_steps"],
                      "max_steps": br["max_steps"], "t_cut_step": int(cut), "prefix_identical": same_prefix(fr["arrays"], br["arrays"], cut),
                      "front_success": fr["success"], "failure": ff, "carry_drop": cd if p == "BO" else None,
                      "log_inf": br["log_inf"], "wall_s": round(time.time() - t1, 2)}
                if lv == "naive":
                    L = min(len(fr["arrays"]["eef"]), len(br["arrays"]["eef"]))
                    bm["identical_to_front_all"] = bool(len(fr["arrays"]["eef"]) == len(br["arrays"]["eef"])
                                                        and same_prefix(fr["arrays"], br["arrays"], L - 1))
                if a.compare_out:
                    bm["orig_identical"] = same_all(Path(a.compare_out) / f"{lv}_{p}" / f"{stem}.npz", br["arrays"])
                save(out / f"{lv}_{p}", stem, bm, br["arrays"], br["chunks"] if a.shadow else None)
            for lv in need_t:                                         # フルロールアウト（試行の最初から設定 lv。失敗を選ばない）
                t1 = time.time()
                venv, env_pre, env_post = fresh_env()
                tr = run_trial(ctx, venv, env_pre, env_post, seed, k, a.d, a.s, LEVELS[lv], limit_scale=a.limit_scale)
                e = venv.envs[0].unwrapped._env.env
                tm = {"suite": su, "task_id": tid, "init_state": k, "env_seed": seed, "task": venv.envs[0].unwrapped.task_description,
                      "objects": tr["names"], "goal_targets": goal_targets(e), "point": "T0", "level": lv, "rtc": tr["rtc"],
                      "success": tr["success"], "n_steps": tr["n_steps"], "max_steps": tr["max_steps"], "d": a.d, "s": a.s,
                      "front_success": fr["success"], "front_n_steps": fr["n_steps"], "log_inf": tr["log_inf"]}
                tf = first_failure(tm, tr["arrays"]) if tm["goal_targets"] else None
                tm["failure"] = tf                                    # この試行そのものの最初の失敗（基準ロールアウトのものとは別）
                if tf is not None:
                    tb1, tbd = branch_points(tr, int(tf["c"]))
                    tm["branch_points"] = {"B1": tb1, "BD": tbd}
                # 2 回目の推論のチャンクを使い始めるまでは、基準ロールアウトと同じはず（同じ種・同じ雑音で、最初の推論はガイダンスなし）
                k1 = next((x.get("k_act") for x in tr["log_inf"] if x["i"] == 1), None)
                k1f = next((x.get("k_act") for x in fr["log_inf"] if x["i"] == 1), None)
                cut = min(v for v in (k1, k1f, len(tr["arrays"]["eef"]) - 1, len(fr["arrays"]["eef"]) - 1) if v is not None)
                tm["t_cut_step"] = int(cut)
                tm["prefix_identical"] = same_prefix(fr["arrays"], tr["arrays"], cut)
                tm["wall_s"] = round(time.time() - t1, 2)
                save(out / f"{lv}_T0", stem, tm, tr["arrays"], tr["chunks"])
            n_done += 1
            print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {stem} failure={'yes' if ff else 'no'} [{n_done}/{len(plan)}]", flush=True)
    finally:
        if env_box.get("venv") is not None:
            env_box["venv"].close()
        try:
            if (out / "RUNNING.pid").read_text().strip() == str(os.getpid()):
                (out / "RUNNING.pid").unlink()
        except OSError:
            pass
    print("ALL TRIALS DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
