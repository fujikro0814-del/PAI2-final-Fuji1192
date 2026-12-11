"""指標の候補 8 つと開発用の 6 設定の成功率の低下との Spearman の順位相関に、課題を単位にしたブートストラップの 95 % 区間を付ける。

組：s11_analysis.rows_of の運搬課題の対応のある組（π0.5 1,866、SmolVLA 1,862。38 課題）。
指標の値：outputs/libero/s11_posthoc_channels.json の indices（分岐点の中央値。x_s8・far_trans・near_all・exec_arm・exec_grip・
exec_all・exec_max・rows）。指標の値は引き直さず、成功率の側だけを引き直す。
設定 c の低下 ＝ 100 ×（ガイダンスなしの成功数 − c の成功数）÷ 組数。38 課題を復元抽出し（10,000 回）、各回の 6 設定の低下から
各候補の順位相関（s8_t1t2.spearman、同点は平均の順位）と、各候補 − rows（最大ガイダンス範囲）の差を求めて、2.5・97.5 パーセンタイルをとる。
順位相関が 1 の回と差が 0 より大きい回の割合も出す。点の値は s11_analysis.json・s11_posthoc_channels.json と照合し、合わなければ止める。
結果は outputs/libero/s11_rank_boot.json（原稿の、指標の候補 8 つと成功率の低下との順位相関の表）に書く。

  python scripts\\conf\\s11_rank_boot.py --counts    組数と課題数だけ数える
  python scripts\\conf\\s11_rank_boot.py             解析して json を書く
  python scripts\\conf\\s11_rank_boot.py --selftest"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "libero"))
import famL_analysis as F  # noqa: E402
import s8_analysis as S8  # noqa: E402
import s8_t1t2 as T  # noqa: E402  spearman（同点は平均の順位）
import s11_analysis as S11  # noqa: E402  rows_of・MODELS

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "s11_rank_boot.json"
SIX = ("ZEROSb5", "E10b5", "H44b5", "E10Lb10", "E44b1", "E44b5")
INDICES = ("x_s8", "far_trans", "near_all", "exec_arm", "exec_grip", "exec_all", "exec_max", "rows")
REF = "rows"
N_BOOT = 10_000
SEED = 20261125
N_PAIRS = {"pi05": 1866, "sv": 1862}
N_TASKS = 38
DEPS = ("s11_rank_boot.py", "s11_analysis.py", "s8_t1t2.py")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pick_rows(model: str):
    cfg = S11.MODELS[model]
    plan = F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    rows, _ = S11.rows_of(LIB / cfg["s8"], LIB / cfg["s10"], LIB / cfg["s11"], plan)
    return [r for r in rows if r["pick"]]


def task_table(pick) -> tuple[list[str], np.ndarray, np.ndarray]:
    """課題の名前、課題ごとの組数 n[t]、成功数 s[t, j]（j ＝ naive, SIX の順）を返す。"""
    tasks = sorted({r["task"] for r in pick})
    ti = {t: i for i, t in enumerate(tasks)}
    conds = ("naive",) + SIX
    n = np.zeros(len(tasks))
    s = np.zeros((len(tasks), len(conds)))
    for r in pick:
        i = ti[r["task"]]
        n[i] += 1
        for j, c in enumerate(conds):
            s[i, j] += bool(r[c])
    return tasks, n, s


def drops(w: np.ndarray, n: np.ndarray, s: np.ndarray) -> np.ndarray:
    """課題の重み w（引かれた回数）で数えた、6 設定の成功率の低下（ポイント）を返す。"""
    tot = float(w @ n)
    succ = w @ s
    return 100.0 * (succ[0] - succ[1:]) / tot


def rs_all(idx: dict, L: np.ndarray) -> dict:
    out = {}
    for ix in INDICES:
        x = [idx[c][ix] for c in SIX]
        out[ix] = None if any(v is None for v in x) else T.spearman(x, list(L))
    return out


def model_block(model: str, post: dict, s11: dict) -> dict:
    pick = pick_rows(model)
    tasks, n, s = task_table(pick)
    if len(pick) != N_PAIRS[model] or len(tasks) != N_TASKS:
        raise SystemExit(f"STOP: {model} pairs {len(pick)} tasks {len(tasks)}（期待 {N_PAIRS[model]}・{N_TASKS}）")
    L0 = drops(np.ones(len(tasks)), n, s)
    for c, v in zip(SIX, L0):
        ref = -s11["blocks"][model]["vs_naive_pick"][c]["diff_pt"]
        if abs(v - ref) > 1e-9:
            raise SystemExit(f"STOP: {model} {c} の低下 {v} が s11_analysis.json の {ref} と違う")
    idx = post["indices"][model]
    pt = rs_all(idx, L0)
    for ix in INDICES:
        ref = post["C"]["per_policy"][model][ix]["loss"]["spearman"]
        if pt[ix] is None or abs(pt[ix] - ref) > 1e-9:
            raise SystemExit(f"STOP: {model} {ix} の順位相関 {pt[ix]} が s11_posthoc_channels.json の {ref} と違う")
    rng = np.random.default_rng(SEED)
    T_ = len(tasks)
    bs = {ix: [] for ix in INDICES}
    diff = {ix: [] for ix in INDICES if ix != REF}
    undefined = 0
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, T_, T_), minlength=T_).astype(float)
        L = drops(w, n, s)
        r = rs_all(idx, L)
        if any(v is None for v in r.values()):
            undefined += 1
            continue
        for ix in INDICES:
            bs[ix].append(r[ix])
        for ix in diff:
            diff[ix].append(r[ix] - r[REF])
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    res = {"pairs": len(pick), "tasks": len(tasks), "drop_point_pt": dict(zip(SIX, map(float, L0))),
           "boot_valid": N_BOOT - undefined, "boot_undefined": undefined, "metrics": {}}
    for ix in INDICES:
        a = np.asarray(bs[ix])
        m = {"values": {c: idx[c][ix] for c in SIX}, "rs_point": pt[ix], "rs_ci95": q(a),
             "share_rs_eq_1": float(np.mean(np.isclose(a, 1.0)))}
        if ix != REF:
            d = np.asarray(diff[ix])
            m.update({"diff_vs_rows_point": pt[ix] - pt[REF], "diff_vs_rows_ci95": q(d), "share_diff_gt_0": float(np.mean(d > 0))})
        res["metrics"][ix] = m
    return res


def counts() -> None:
    for m in S11.MODELS:
        pick = pick_rows(m)
        print(f"{m}: pairs {len(pick)} (expect {N_PAIRS[m]})  tasks {len({r['task'] for r in pick})} (expect {N_TASKS})")


def report(res: dict) -> None:
    for m, b in res["blocks"].items():
        print(f"== {m}  pairs {b['pairs']}  tasks {b['tasks']}  boot valid {b['boot_valid']} undefined {b['boot_undefined']}")
        print("  drop (pt): " + "  ".join(f"{c} {v:+.2f}" for c, v in b["drop_point_pt"].items()))
        for ix in INDICES:
            v = b["metrics"][ix]
            ci = v["rs_ci95"]
            line = f"  {ix:9s} rs {v['rs_point']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  P(rs=1) {v['share_rs_eq_1']:.2f}"
            if ix != REF:
                d = v["diff_vs_rows_ci95"]
                line += f"  | minus rows {v['diff_vs_rows_point']:+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]  P(>0) {v['share_diff_gt_0']:.3f}"
            print(line)


def selftest() -> None:
    n = np.array([10.0, 10.0])
    s = np.array([[10, 9, 8, 7, 6, 5, 4], [10, 10, 10, 10, 10, 10, 10]], float)
    L = drops(np.ones(2), n, s)
    assert np.allclose(L, [5, 10, 15, 20, 25, 30])
    L2 = drops(np.array([2.0, 0.0]), n, s)
    assert np.allclose(L2, [10, 20, 30, 40, 50, 60])
    idx = {c: {ix: float(k) for ix in INDICES} for k, c in enumerate(SIX)}
    assert all(abs(v - 1.0) < 1e-12 for v in rs_all(idx, L).values())
    assert T.spearman([1, 1, 2], [1, 2, 3]) is not None
    print("selftest ok")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--counts", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    if a.counts:
        counts()
        return 0
    post = json.loads((LIB / "s11_posthoc_channels.json").read_text(encoding="utf-8"))
    s11 = json.loads((LIB / "s11_analysis.json").read_text(encoding="utf-8"))
    t0 = time.time()
    res = {"script": "scripts/conf/s11_rank_boot.py", "sha256": {d: sha(HERE / d) for d in DEPS},
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_boot": N_BOOT, "seed": SEED, "six": SIX, "indices": INDICES,
           "blocks": {m: model_block(m, post, s11) for m in S11.MODELS}}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    report(res)
    print(f"wrote {OUT}  ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
