"""LIBERO で方策を同期実行し（lerobot-eval と同じ実行）、試行ごとの成否と成功率を求める。既定の方策は lerobot/smolvla_libero。

既定は 4 スイート × 課題 0〜9 × 試行 0〜9 の 400 試行。課題の試行 k は LIBERO の初期状態 k と環境の種 --seed + k を使う
（lerobot-eval --eval.n_episodes=10 --eval.batch_size=1 --seed=1000 と同じ）。1 試行は lerobot_eval.py の rollout() で実行する
（毎ステップ select_action を呼ぶ。推論遅延なし、RTC なし）。
途中から再開できるように、lerobot-eval と次の点を変えている：方策は 1 回だけ読み込み、環境は 1 課題ずつ作る。各試行の前に
torch・numpy の乱数を --seed + k で初期化する（再開しても、中断せずに実行したときと同じ試行になる）。終わった試行はすぐ
trials.jsonl に足し、再開のときは飛ばす。ステップごとの進み具合の表示と動画は出さない。
<out>/STOP を作ると次の試行の前に止まる（終了コード 3）。STOP を消して実行し直すと続きから再開する。
出力（--out）：trials.jsonl（1 試行 1 行）、trials.csv、summary.json・summary.csv（スイートごと・課題ごと・全体）、
run_meta_<時刻>.json、実行中は RUNNING.pid。方策の置き場所（POLICY_REL）・カメラ名の対応（RENAME_MAP）・試行の記録の読み書きは、
ほかのスクリプトもここから使う。

  python libero/run_libero_baseline.py --out <dir>
  python libero/run_libero_baseline.py --out <dir> --suites libero_spatial --tasks 0 --trials 2    動作の確かめ
  π0.5 では --policy <lerobot/pi05_libero_finetuned_v044 の置き場所> --rename-map none --no-compile --pi05-lowmem を足す。
python は libero/setup_libero_env.ps1 で作った LIBERO の環境のものを使う。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

ALL_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
POLICY_REL = r"hf_home\hub\models--lerobot--smolvla_libero\snapshots\31d453f7edd78c839a8bbc39744a292686daf0de"
# smolvla_libero は camera1・camera2 の名で学習されたが、LIBERO の環境は image・image2 の名で画像を返すので、名前を対応させる。
RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
# SmolVLA の論文の成功率 %（arXiv 2506.01844 の表 2、0.45B、課題ごとに 10 試行）。比べるために表に並べるだけ。
PUBLISHED = {"libero_spatial": 90.0, "libero_object": 96.0, "libero_goal": 92.0, "libero_10": 71.0,
             "mean_of_suites": 87.3}
CSV_COLS = ("suite", "task_id", "trial", "init_state", "env_seed", "success", "n_steps", "max_steps",
            "wall_s", "finished_at", "tag")


def parse_ids(text: str) -> list[int]:
    ids: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            ids.extend(range(int(lo), int(hi) + 1))
        elif part:
            ids.append(int(part))
    return sorted(set(ids))


def key(suite: str, task_id: int, trial: int) -> str:
    return f"{suite}/{task_id}/{trial}"


def load_done(path: Path) -> "OrderedDict[str, dict]":
    done: "OrderedDict[str, dict]" = OrderedDict()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # 電源断などで途中で切れた行。その試行はもう一度実行する
        done[key(r["suite"], r["task_id"], r["trial"])] = r
    return done


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_tables(out: Path, done: dict, plan: list[tuple[str, int, int]], tag: str) -> dict:
    recs = [done[key(*p)] for p in plan if key(*p) in done]
    with open(out / "trials.csv.tmp", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_COLS)
        for r in recs:
            w.writerow([r[c] for c in CSV_COLS])
    os.replace(out / "trials.csv.tmp", out / "trials.csv")

    planned_suites = list(OrderedDict.fromkeys(p[0] for p in plan))
    per_suite, per_task = {}, []
    for s in planned_suites:
        rs = [r for r in recs if r["suite"] == s]
        n_plan = sum(1 for p in plan if p[0] == s)
        n_succ = sum(1 for r in rs if r["success"])
        per_suite[s] = {"n_planned": n_plan, "n_done": len(rs), "n_success": n_succ,
                        "pc_success": round(100.0 * n_succ / len(rs), 2) if rs else None,
                        "published_pc": PUBLISHED.get(s)}
        for t in sorted({p[1] for p in plan if p[0] == s}):
            rt = [r for r in rs if r["task_id"] == t]
            per_task.append({"suite": s, "task_id": t, "n_done": len(rt),
                             "n_success": sum(1 for r in rt if r["success"]),
                             "task": rt[0]["task"] if rt else None})
    finished = [v for v in per_suite.values() if v["n_done"] == v["n_planned"]]
    summary = {
        "tag": tag,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_planned": len(plan),
        "n_done": len(recs),
        "n_success": sum(1 for r in recs if r["success"]),
        "pc_success_pooled": round(100.0 * sum(1 for r in recs if r["success"]) / len(recs), 2) if recs else None,
        "pc_success_mean_of_suites": (round(sum(v["pc_success"] for v in finished) / len(finished), 2)
                                      if finished and len(finished) == len(per_suite) else None),
        "published_mean_of_suites": PUBLISHED["mean_of_suites"],
        "mean_wall_s_per_trial": round(sum(r["wall_s"] for r in recs) / len(recs), 2) if recs else None,
        "per_suite": per_suite,
        "per_task": per_task,
    }
    write_json(out / "summary.json", summary)
    with open(out / "summary.csv.tmp", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("suite", "n_planned", "n_done", "n_success", "pc_success", "published_pc"))
        for s, v in per_suite.items():
            w.writerow((s, v["n_planned"], v["n_done"], v["n_success"], v["pc_success"], v["published_pc"]))
        w.writerow(("ALL(pooled)", len(plan), len(recs), summary["n_success"], summary["pc_success_pooled"], ""))
        w.writerow(("MEAN_OF_SUITES", "", "", "", summary["pc_success_mean_of_suites"],
                    PUBLISHED["mean_of_suites"]))
    os.replace(out / "summary.csv.tmp", out / "summary.csv")
    return summary


def take_lock(out: Path) -> bool:
    import psutil

    lock = out / "RUNNING.pid"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
        except ValueError:
            pid = -1
        if pid != os.getpid() and psutil.pid_exists(pid):
            try:
                name = psutil.Process(pid).name().lower()
            except psutil.Error:
                name = ""
            if "python" in name:
                print(f"STOP: another runner (pid {pid}) uses {out}")
                return False
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env-root", default=r"C:\PAI\libero_env")
    ap.add_argument("--suites", default=",".join(ALL_SUITES))
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1000, help="env seed of trial k is seed + k (lerobot-eval default)")
    ap.add_argument("--policy", default="", help="local snapshot folder (default: the one under --env-root)")
    ap.add_argument("--tag", default="", help="machine tag written into every record (A / B)")
    ap.add_argument("--device", default="", help="override the policy device (default: from the policy config)")
    ap.add_argument("--n-action-steps", type=int, default=0,
                    help="actions executed per policy query (synchronous); 0 = keep the policy config (50 for smolvla_libero)")
    ap.add_argument("--rename-map", choices=("smolvla", "none"), default="smolvla",
                    help="camera name mapping: smolvla = image->camera1, image2->camera2 (default); none = keep LIBERO names (pi05)")
    ap.add_argument("--no-compile", action="store_true",
                    help="set policy compile_model = False (pi05 config asks for torch.compile, which may fail on Windows)")
    ap.add_argument("--pi05-lowmem", action="store_true",
                    help="load pi05 with pi05_lowmem.py (lerobot's own loader runs out of commit memory on a machine with a small page file "
                         "and then silently returns random weights)")
    ap.add_argument("--dry-run", action="store_true",
                    help="build policy, processors and the first env, then exit: no reset, no step, no inference")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "STOP").exists():
        print(f"STOP file present: {out / 'STOP'} -- delete it to run")
        return 3
    suites = [s.strip() for s in a.suites.split(",") if s.strip()]
    for s in suites:
        if s not in ALL_SUITES:
            raise SystemExit(f"unknown suite {s}")
    tasks = parse_ids(a.tasks)
    plan = [(s, t, k) for s in suites for t in tasks for k in range(a.trials)]
    jsonl = out / "trials.jsonl"
    done = load_done(jsonl)
    # 別の --seed で作った記録と同じフォルダに混ぜない
    for r in done.values():
        if r["env_seed"] != a.seed + r["trial"]:
            raise SystemExit(f"STOP: {jsonl} was made with another --seed")
    nas_file = out / "n_action_steps.txt"                      # 1 つのフォルダには 1 つの --n-action-steps の値の記録だけを置く
    nas = str(a.n_action_steps)
    if nas_file.exists() and nas_file.read_text(encoding="utf-8").strip() != nas:
        raise SystemExit(f"STOP: {out} was made with --n-action-steps {nas_file.read_text(encoding='utf-8').strip()}")
    if not a.dry_run:
        nas_file.write_text(nas + "\n", encoding="utf-8", newline="\n")
    todo = [p for p in plan if key(*p) not in done]
    print(f"plan {len(plan)} trials, done {len(plan) - len(todo)}, to run {len(todo)}", flush=True)
    if not todo:
        s = write_tables(out, done, plan, a.tag)
        print(f"ALL TRIALS DONE n={s['n_done']} success={s['n_success']}", flush=True)
        return 0
    if not a.dry_run and not take_lock(out):
        return 4

    policy_path = Path(a.policy) if a.policy else Path(a.env_root) / POLICY_REL
    t_start = time.time()

    # 重い import は、軽い確かめを済ませてから行う
    from contextlib import nullcontext

    import torch

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import make_env, make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.scripts import lerobot_eval
    from lerobot.utils.device_utils import get_safe_torch_device
    from lerobot.utils.random_utils import set_seed
    from lerobot.utils.utils import init_logging

    init_logging()
    lerobot_eval.inside_slurm = lambda: True  # rollout() の中のステップごとの進み具合の表示を消すだけ

    policy_cfg = PreTrainedConfig.from_pretrained(str(policy_path))
    policy_cfg.pretrained_path = policy_path
    rename_map = RENAME_MAP if a.rename_map == "smolvla" else {}
    if a.no_compile and hasattr(policy_cfg, "compile_model"):
        policy_cfg.compile_model = False
    if a.device:
        policy_cfg.device = a.device
    if a.n_action_steps:
        if not 1 <= a.n_action_steps <= policy_cfg.chunk_size:
            raise SystemExit(f"--n-action-steps must be 1..{policy_cfg.chunk_size}")
        policy_cfg.n_action_steps = a.n_action_steps
    device = get_safe_torch_device(policy_cfg.device, log=True)
    torch.backends.cudnn.benchmark = True  # lerobot-eval と同じ
    torch.backends.cuda.matmul.allow_tf32 = True  # lerobot-eval と同じ

    first_env_cfg = LiberoEnvConfig(task=todo[0][0], task_ids=[todo[0][1]])
    if a.pi05_lowmem:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import pi05_lowmem

        pi05_lowmem.patch()
    policy = make_policy(cfg=policy_cfg, env_cfg=first_env_cfg, rename_map=rename_map)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_cfg.pretrained_path,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    import importlib.metadata as md

    meta = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": a.tag, "argv": sys.argv,
        "policy": str(policy_path), "seed": a.seed, "suites": suites, "tasks": tasks, "trials": a.trials,
        "torch": torch.__version__, "lerobot": md.version("lerobot"), "mujoco": md.version("mujoco"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "use_amp": bool(getattr(policy_cfg, "use_amp", False)), "n_action_steps": policy_cfg.n_action_steps,
        "load_s": round(time.time() - t_start, 1),
        "rename_map": a.rename_map, "compile_model": getattr(policy_cfg, "compile_model", None),
        "pi05_lowmem": a.pi05_lowmem,
    }
    if a.dry_run:
        s0, t0_ = todo[0][0], todo[0][1]
        env_cfg = LiberoEnvConfig(task=s0, task_ids=[t0_])
        make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
        venv = make_env(env_cfg, n_envs=1, use_async_envs=False)[s0][t0_]
        lenv = venv.envs[0].unwrapped
        print(f"DRY RUN OK: policy {type(policy).__name__} on {policy.config.device}, load {meta['load_s']} s; "
              f"env {s0} task {t0_}: \"{lenv.task_description}\", max_steps {lenv._max_episode_steps}, "
              f"init_state_id {lenv.init_state_id}, n_init_states {len(lenv._init_states)}, "
              f"sim built: {lenv._env is not None}", flush=True)
        venv.close()
        return 0
    write_json(out / f"run_meta_{time.strftime('%Y%m%d_%H%M%S')}.json", meta)
    print(f"policy loaded in {meta['load_s']} s on {meta['gpu']}", flush=True)
    amp = (lambda: torch.autocast(device_type=device.type)) if meta["use_amp"] else nullcontext

    groups: "OrderedDict[tuple[str, int], list[int]]" = OrderedDict()
    for s, t, k in todo:
        groups.setdefault((s, t), []).append(k)
    n_total, n_done0 = len(plan), len(plan) - len(todo)
    n_run = 0
    try:
        for (suite, tid), trials in groups.items():
            env_cfg = LiberoEnvConfig(task=suite, task_ids=[tid])
            env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
            venv = make_env(env_cfg, n_envs=1, use_async_envs=False)[suite][tid]
            lenv = venv.envs[0].unwrapped  # lerobot の LiberoEnv
            try:
                for k in trials:
                    if (out / "STOP").exists():
                        write_tables(out, done, plan, a.tag)
                        print(f"STOPPED by {out / 'STOP'} after {n_run} trials this run", flush=True)
                        return 3
                    seed = a.seed + k
                    lenv.init_state_id = k  # LIBERO の初期状態 k（lerobot-eval ではその課題の k 回目の reset にあたる）
                    set_seed(seed)
                    t0 = time.time()
                    with torch.no_grad(), amp():
                        data = lerobot_eval.rollout(
                            env=venv, policy=policy, env_preprocessor=env_pre, env_postprocessor=env_post,
                            preprocessor=preprocessor, postprocessor=postprocessor, seeds=[seed],
                        )
                    wall = time.time() - t0
                    if lenv.init_state_id != k + 1:
                        raise RuntimeError(f"init state bookkeeping: {lenv.init_state_id} != {k + 1}")
                    # 成否の判定は lerobot_eval.eval_policy と同じ
                    n = data["done"].shape[1]
                    done_idx = int(torch.argmax(data["done"][0].to(int)))
                    mask = torch.arange(n) <= done_idx + 1
                    success = bool((data["success"][0] & mask).any())
                    rec = {
                        "suite": suite, "task_id": tid, "trial": k, "init_state": k, "env_seed": seed,
                        "success": success, "n_steps": done_idx + 1, "max_steps": int(lenv._max_episode_steps),
                        "wall_s": round(wall, 2), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "tag": a.tag, "task": lenv.task_description,
                    }
                    with open(jsonl, "a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    done[key(suite, tid, k)] = rec
                    n_run += 1
                    print(f"{rec['finished_at']} {suite} task {tid} trial {k} success={int(success)} "
                          f"steps={rec['n_steps']} wall={wall:.1f}s  [{n_done0 + n_run}/{n_total}]", flush=True)
            finally:
                venv.close()
            write_tables(out, done, plan, a.tag)
    finally:
        try:
            if (out / "RUNNING.pid").read_text().strip() == str(os.getpid()):
                (out / "RUNNING.pid").unlink()
        except OSError:
            pass
    s = write_tables(out, done, plan, a.tag)
    try:
        import psutil
        mi = psutil.Process().memory_info()
        mem = (f" gpu_peak_GB={torch.cuda.max_memory_allocated() / 1e9:.2f}" if torch.cuda.is_available() else "") + \
              f" private_GB={getattr(mi, 'private', 0) / 1e9:.2f} peak_wset_GB={getattr(mi, 'peak_wset', 0) / 1e9:.2f}"
    except Exception:  # noqa: BLE001  メモリの値は表示のためだけ
        mem = ""
    print(f"ALL TRIALS DONE n={s['n_done']} success={s['n_success']} "
          f"total_wall_this_run={time.time() - t_start:.0f}s{mem}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
