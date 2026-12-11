"""状態に応じてガイダンスの設定を切り替える規則の合図（sw_rule.py）を、フルロールアウトの記録に当てはめて集計する（原稿の結果には使っていない）。

組：s10_analysis.rows_of と同じ運搬課題の組（ガイダンスなし・ZEROSb5・E10b5・E10Lb10・E44b5）。主に ZEROSb5 と E10b5 を比べる。
合図 H の閾値は、解析に使わない別のシードの基準ロールアウト（CALIB）から sw_rule.calibrate で方策ごとに決める。
A：ZEROSb5 と他の 3 設定の組の、最初の把持の成否と成功のクロス表。
B：チャンク境界での並進の指令の変化を、最初の把持の前・閉じる指令の間・その後の開く指令の間に分けた内訳。
C：合図ごとに、合図が 1 の推論の割合、境界での変化の平均、合図が 1 なら ZEROSb5・0 なら E10b5 にしたときの成功率の差の近似
   （課題を単位にしたブートストラップの 95 % 区間）と、それを確かめるのに要る組の数の目安。
結果は outputs/libero/sw0_libero.json に書く。attempts・load_full・boot_task は s11_posthoc_channels.py も使う。

  python scripts\\conf\\sw0_libero.py --counts    記録の数だけ数える
  python scripts\\conf\\sw0_libero.py             解析して json を書く
  python scripts\\conf\\sw0_libero.py --selftest"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "libero"))
import analyze_libero_survey as AN  # noqa: E402
import famL_analysis as F  # noqa: E402
import s4_analysis as S4  # noqa: E402
import s8_analysis as S8  # noqa: E402
import s8_benefit_side as BS  # noqa: E402
import s10_analysis as S10  # noqa: E402
import sw_rule as R  # noqa: E402

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "sw0_libero.json"
Z, E = "ZEROSb5", "E10b5"
CONDS = S10.CONDS                                         # naive・ZEROSb5・E10b5・E10Lb10・E44b5
OTHERS = ("E10b5", "E10Lb10", "E44b5")
WINDOW = 10                                               # N の合図で見る前チャンクの先頭のステップ数（推論遅延 d 4 ＋ 推論の間隔 s 6）
CALIB = {"pi05": ("s4_pi05_3000", "s4_pi05_5000"), "sv": ("s8_sv_3000",)}
CHECK = {"pi05": (66, 35), "sv": (122, 94)}               # ZEROSb5 だけ成功・E10b5 だけ成功の組の数（運搬課題。照合に使う）
FAIL = ("掴み損ね", "握ったまま止まった")
N_BOOT, SEED = 10000, 20261124
DEPS = ("sw0_libero.py", "sw_rule.py", "s10_analysis.py", "s8_benefit_side.py", "s8_analysis.py", "s4_analysis.py", "famL_analysis.py")


DEV = {}                                                  # 開発用（--dev）：方策 → 予備実行のフォルダ


def dir_of(m: str, c: str) -> Path:
    if m in DEV:
        return LIB / DEV[m] / ("front" if c == "naive" else f"{c}_T0")
    cfg = S10.MODELS[m]
    return S10.dir_of(LIB / cfg["s8"], LIB / cfg["s10"], c)


def load_full(dirp: Path, st: str, tape: bool):
    with np.load(dirp / f"{st}.npz") as z:
        arrs = {k: z[k] for k in z.files}
    tp = None
    if tape:
        with np.load(dirp / f"{st}_tape.npz") as z:
            tp = {"post": z["post"], "k_obs": z["k_obs"]}
    return arrs, F.read_json(dirp / f"{st}.json"), tp


def rec_of(meta: dict) -> dict:
    return {"objects": meta["objects"], "goal_targets": meta["goal_targets"], "success": meta["success"], "n_steps": meta["n_steps"]}


def attempts(meta, arrs) -> list:
    return [x for x in AN.attempts_of(rec_of(meta), arrs) if x["result"] != "短い閉じ（跳ね）"]


# ------------------------------------------------------------------ 合図

def closed_run(g: np.ndarray, k: int) -> int:
    n, i = 0, k - 1
    while i >= 0 and g[i]:
        n += 1
        i -= 1
    return n


def trial_signals(arrs: dict, tp: dict, g_thr: float) -> dict:
    """前チャンクのある推論 j（j ≥ 1）ごとの合図を求める。返り値 {j: {"k": 観測のステップ, **合図}}。"""
    act = np.asarray(arrs["action"], float)
    g = act[:, 6] > 0
    ch = np.asarray(arrs["exec_chunk"])
    gq = np.asarray(arrs["grip_q"], float)
    out = {}
    for j in range(1, len(tp["k_obs"])):
        k = int(tp["k_obs"][j])
        if k >= len(ch) or ch[k, 0] < 0:
            continue
        p, r = int(ch[k, 0]), int(ch[k, 1])
        open_now = True if k == 0 else not g[k - 1]
        sig = R.signals(open_now, tp["post"][p][r:, 6], WINDOW, closed_run(g, k), float(abs(gq[k, 0] - gq[k, 1])), g_thr)
        out[j] = {"k": k, **sig}
    return out


def calib_points(d: Path, plan) -> tuple:
    """H の閾値を決める点：運搬課題の基準ロールアウトで、閉じる指令が 20 ステップ以上続いたステップの開度と、目標の物を把持しているか。"""
    xs, ys = [], []
    for (suite, task, k) in plan:
        st = f"{suite}_t{task}_k{k}"
        if not (d / "front" / f"{st}.json").exists():
            continue
        arrs, meta, _ = load_full(d / "front", st, False)
        names = meta["objects"]
        tgt = [names.index(n) for n in meta["goal_targets"] if n in names]
        if not tgt:
            continue
        g = np.asarray(arrs["action"], float)[:, 6] > 0
        gq = np.asarray(arrs["grip_q"], float)
        gr = np.asarray(arrs["grasp"], bool)
        run = 0
        for s in range(1, len(gq)):
            run = run + 1 if g[s - 1] else 0
            if run >= R.CLOSED_RUN_MIN:
                xs.append(abs(gq[s, 0] - gq[s, 1]))
                ys.append(bool(gr[s, tgt].any()))
    return np.array(xs), np.array(ys, bool)


# ------------------------------------------------------------------ A・B：最初の把持の成否のクロス表と、区間ごとのチャンク境界での変化

def phase_seams(arrs, first_c) -> dict:
    a = np.asarray(arrs["action"], float)
    ch = np.asarray(arrs["exec_chunk"])[:, 0]
    out = {"pre": [], "closed": [], "open_after": []}
    for k in range(1, len(a)):
        if ch[k] < 0 or ch[k - 1] < 0 or ch[k] == ch[k - 1]:
            continue
        jt = float(np.linalg.norm(a[k, :3] - a[k - 1, :3]))
        if first_c is None or k < first_c:
            out["pre"].append(jt)
        elif a[k, 6] > 0:
            out["closed"].append(jt)
        else:
            out["open_after"].append(jt)
    return out


def cross(rows, ev, ref: str, new: str) -> dict:
    cell = Counter()
    for r in rows:
        st = r["stem"]
        cell[(ev[ref][st]["fcf"], ev[new][st]["fcf"], bool(r[ref]), bool(r[new]))] += 1
    key = lambda f1, f2, s1, s2: f"fcf_{ref}={int(f1)},fcf_{new}={int(f2)},succ_{ref}={int(s1)},succ_{new}={int(s2)}"
    tab = {key(*k): v for k, v in sorted(cell.items())}
    both_fail = {f"{int(s1)}{int(s2)}": cell[(True, True, s1, s2)] for s1 in (True, False) for s2 in (True, False)}
    both_ok = {f"{int(s1)}{int(s2)}": cell[(False, False, s1, s2)] for s1 in (True, False) for s2 in (True, False)}
    types = Counter((r["type"][ref], r["type"][new]) for r in rows)
    return {"n": len(rows), "cross16": tab, "both_first_close_failed_success_2x2": both_fail,
            "both_first_close_ok_success_2x2": both_ok,
            "first_close_failed": {"only_ref": sum(v for k, v in cell.items() if k[0] and not k[1]),
                                   "only_new": sum(v for k, v in cell.items() if k[1] and not k[0])},
            "first_failure_types": {f"{a}|{b}": v for (a, b), v in sorted(types.items())}}


# ------------------------------------------------------------------ C：合図を記録に当てる

def boot_task(contrib: np.ndarray, tasks: list) -> list:
    by = {}
    for i, t in enumerate(tasks):
        by.setdefault(t, []).append(i)
    ts = sorted(by)
    rng = np.random.default_rng(SEED)
    d = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = np.concatenate([by[ts[j]] for j in rng.integers(0, len(ts), len(ts))])
        d[b] = 100.0 * contrib[idx].mean()
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def need_pairs(p_disc: float, delta_pt: float):
    if delta_pt is None or abs(delta_pt) < 1e-9:
        return None
    z = 1.959964 + 0.841621
    return int(math.ceil(z * z * p_disc / (delta_pt / 100.0) ** 2))


def model_block(m: str, plan) -> dict:
    cfg = S10.MODELS[m]
    d8, d10 = (LIB / DEV[m], LIB / DEV[m]) if m in DEV else (LIB / cfg["s8"], LIB / cfg["s10"])
    rows, excl = S10.rows_of(d8, d10, plan)
    pick = [r for r in rows if r["pick"]]
    only = (sum(bool(r[Z]) and not r[E] for r in pick), sum(bool(r[E]) and not r[Z] for r in pick))
    if m in DEV:
        pass                                              # 予備実行の記録では照合しない
    elif only != CHECK[m]:
        raise SystemExit(f"STOP: {m} の成功の不一致 {only} が {CHECK[m]} と違う")
    ref_types = json.loads((LIB / "s10_analysis.json").read_text(encoding="utf-8"))["blocks"][m]["first_failure_types_pick"]
    mine = {c: dict(Counter(r["type"][c] for r in pick)) for c in CONDS}
    if mine != ref_types and m not in DEV:
        raise SystemExit(f"STOP: {m} の最初の失敗の類型の数が s10_analysis.json と違う")
    # 合図 H の閾値 g_thr を決める
    xs, ys = np.concatenate([calib_points(LIB / d, plan)[0] for d in CALIB[m]]), None
    ys = np.concatenate([calib_points(LIB / d, plan)[1] for d in CALIB[m]])
    cal = R.calibrate(xs, ys)
    g_thr = cal["g_thr"]
    # 試行ごとに、把持の試み・区間ごとの境界での変化・合図を集める
    ev = {c: {} for c in CONDS}
    phase = {c: {"pre": [], "closed": [], "open_after": []} for c in CONDS}
    sig = {c: {} for c in (Z, E)}
    seam_by_sig = {c: {s: {0: [], 1: []} for s in R.SIGNALS} for c in (Z, E)}
    tasks = [r["task"] for r in pick]
    for r in pick:
        st = r["stem"]
        for c in CONDS:
            arrs, meta, tp = load_full(dir_of(m, c), st, c in (Z, E))
            if bool(meta["success"]) is not bool(r[c]):
                raise SystemExit(f"STOP: {st} {c} success mismatch")
            at = attempts(meta, arrs)
            ch = np.asarray(arrs["exec_chunk"])[:, 0]
            first_c = at[0]["c"] if at else None
            ff = next((x for x in at if x["result"] in FAIL), None)
            ev[c][st] = {"fcf": bool(at) and at[0]["result"] != "掴めた", "first_c": first_c,
                         "first_inf": int(ch[first_c]) if first_c is not None and first_c < len(ch) else None,
                         "fail_inf": int(ch[ff["c"]]) if ff is not None and ff["c"] < len(ch) else None}
            for k, v in phase_seams(arrs, first_c).items():
                phase[c][k].append(v)
            if c in (Z, E):
                s = trial_signals(arrs, tp, g_thr)
                sig[c][st] = s
                a = np.asarray(arrs["action"], float)
                for j, v in s.items():
                    ks = np.where(ch == j)[0]
                    if not len(ks) or ks[0] < 1 or ch[ks[0] - 1] < 0:
                        continue
                    jt = float(np.linalg.norm(a[ks[0], :3] - a[ks[0] - 1, :3]))
                    for nm in R.SIGNALS:
                        seam_by_sig[c][nm][int(v[nm])].append(jt)
    blk = {"pairs_pick": len(pick), "excluded": excl, "calibration": {"seeds": CALIB[m], **cal},
           "A": {o: cross(pick, ev, Z, o) for o in OTHERS}}
    # B：区間ごとの内訳（大きい変化 ＝ ガイダンスなしの境界以外のステップでの変化の 99 パーセンタイルを超えるもの）
    thr = None
    nv = []
    for r in pick:
        arrs, _, _ = load_full(dir_of(m, "naive"), r["stem"], False)
        nv.append(BS.jumps(arrs)[1])
    thr = BS.pct(np.concatenate(nv), 99)
    blk["B"] = {"big_threshold": thr, **{c: {ph: {"n_seams": int(sum(len(x) for x in v)),
                                                  "mean": float(np.mean(np.concatenate([np.array(x) for x in v]))) if sum(len(x) for x in v) else None,
                                                  "p90": BS.pct(np.concatenate([np.array(x) for x in v]), 90) if sum(len(x) for x in v) else None,
                                                  "big_share": float(np.mean(np.concatenate([np.array(x) for x in v]) > thr)) if sum(len(x) for x in v) else None}
                                             for ph, v in phase[c].items()} for c in CONDS}}
    # C：合図ごとの集計
    C = {}
    n = len(pick)
    p_disc = (only[0] + only[1]) / n
    e_minus_z = 100.0 * (only[1] - only[0]) / n
    for nm in R.SIGNALS:
        cc = {}
        for c in (Z, E):
            allv = [v[nm] for s in sig[c].values() for v in s.values()]
            fi = [sig[c][r["stem"]].get(ev[c][r["stem"]]["first_inf"], {}).get(nm) for r in pick if ev[c][r["stem"]]["first_inf"] is not None]
            fi = [x for x in fi if x is not None]
            sb = seam_by_sig[c][nm]
            cc[c] = {"share_inferences_1": float(np.mean(allv)) if allv else None, "n_inferences": len(allv),
                     "share_first_close_inference_1": float(np.mean(fi)) if fi else None, "n_first_close": len(fi),
                     "seam_mean_sig1": float(np.mean(sb[1])) if sb[1] else None, "seam_mean_sig0": float(np.mean(sb[0])) if sb[0] else None,
                     "n_seam_sig1": len(sb[1]), "n_seam_sig0": len(sb[0]),
                     "seam_mean_all": float(np.mean(sb[0] + sb[1])) if sb[0] or sb[1] else None}
        pred_seam = []
        for c in (Z, E):
            q = cc[c]["n_seam_sig1"] / max(cc[c]["n_seam_sig1"] + cc[c]["n_seam_sig0"], 1)
            if cc[Z]["seam_mean_sig1"] is not None and cc[E]["seam_mean_sig0"] is not None:
                pred_seam.append(q * cc[Z]["seam_mean_sig1"] + (1 - q) * cc[E]["seam_mean_sig0"])
        # 成功が食い違う組を、失敗した側の推論の合図で分けた表と、規則で設定を替えたときの差の近似
        tab = Counter()
        contrib_s, contrib_f = np.zeros(n), np.zeros(n)
        for i, r in enumerate(pick):
            st = r["stem"]
            sz, se = bool(r[Z]), bool(r[E])
            if sz != se:
                fail_side = Z if not sz else E
                j = ev[fail_side][st]["fail_inf"]
                v = "試みの失敗なし" if j is None else ("合図なし" if j not in sig[fail_side][st] else int(sig[fail_side][st][j][nm]))
                tab[(f"only_{Z if sz else E}_success", v)] += 1
                if v == 0:
                    contrib_s[i] = 1.0 if fail_side == Z else -1.0
            fz, fe = ev[Z][st]["fcf"], ev[E][st]["fcf"]
            if fz != fe:
                fail_side = Z if fz else E
                j = ev[fail_side][st]["first_inf"]
                v = "合図なし" if j is None or j not in sig[fail_side][st] else int(sig[fail_side][st][j][nm])
                tab[(f"only_{fail_side}_first_close_failed", v)] += 1
                if v == 0:
                    contrib_f[i] = -1.0 if fail_side == Z else 1.0       # 規則の失敗率 − ZEROSb5 の失敗率への寄与
        d_s = 100.0 * contrib_s.mean()
        d_f = 100.0 * contrib_f.mean()
        fcf_z = 100.0 * np.mean([ev[Z][r["stem"]]["fcf"] for r in pick])
        fcf_e = 100.0 * np.mean([ev[E][r["stem"]]["fcf"] for r in pick])
        rule_minus_e = d_s - e_minus_z
        C[nm] = {**cc, "pred_seam_mean_range": [min(pred_seam), max(pred_seam)] if pred_seam else None,
                 "discordant_by_signal": {f"{a}|{b}": v for (a, b), v in sorted(tab.items(), key=lambda kv: str(kv[0]))},
                 "pred_success_rule_minus_ZEROSb5_pt": d_s, "pred_success_ci95": boot_task(contrib_s, tasks),
                 "pred_success_rule_minus_E10b5_pt": rule_minus_e,
                 "pred_first_close_failed_rule_pt": fcf_z + d_f, "first_close_failed_ZEROSb5_pt": fcf_z, "first_close_failed_E10b5_pt": fcf_e,
                 "pred_first_close_failed_minus_ZEROSb5_ci95": boot_task(contrib_f, tasks),
                 "pairs_needed_rule_vs_E10b5": need_pairs(p_disc, rule_minus_e)}
    blk["C"] = C
    blk["E10b5_minus_ZEROSb5_success_pt"] = e_minus_z
    return blk


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def counts() -> dict:
    out = {}
    for m in S10.MODELS:
        out[m] = {c: sum(1 for _ in dir_of(m, c).glob("*.json")) for c in CONDS}
        out[m]["tapes_Z_E"] = {c: sum(1 for _ in dir_of(m, c).glob("*_tape.npz")) for c in (Z, E)}
        out[m]["calibration_fronts"] = {d: sum(1 for _ in (LIB / d / "front").glob("*.json")) for d in CALIB[m]}
    return out


def selftest() -> int:
    ok = R.selftest()
    g = np.array([False, True, True, True, False, True])
    ok &= closed_run(g, 4) == 3 and closed_run(g, 0) == 0 and closed_run(g, 6) == 1
    act = np.zeros((8, 7))
    act[5:, 6] = 1.0
    act[:, 0] = [0, 0, 0, 1, 1, 1, 1, 1]
    ex = np.array([[-1, -1], [0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [2, 0], [2, 1]])
    ph = phase_seams({"action": act, "exec_chunk": ex}, 5)
    ok &= len(ph["pre"]) == 1 and abs(ph["pre"][0] - 1.0) < 1e-12 and len(ph["closed"]) == 1 and not ph["open_after"]
    post = np.zeros((3, 50, 7))
    post[0, 4:, 6] = 1.0
    tp = {"post": post, "k_obs": np.array([0, 2, 5])}
    arrs = {"action": act, "exec_chunk": ex, "grip_q": np.zeros((9, 2))}
    s = trial_signals(arrs, tp, 0.01)
    ok &= s[1]["k"] == 2 and s[1]["sigma1"] and s[1]["N"] and s[1]["P"]                  # 推論 1：チャンク 0 の行 1 から、閉は行 4 から → 窓 10 行の中
    post[0, 4:, 6] = 0.0
    post[0, 20, 6] = 1.0                                                                  # 閉は残りの 20 − 1 ＝ 19 行目 → 窓の外
    s = trial_signals(arrs, tp, 0.01)
    ok &= s[1]["sigma1"] and not s[1]["N"] and s[1]["P"] and s[1]["H"]
    ok &= 2 in s and s[2]["sigma1"] and not s[2]["P"] and s[2]["H"]                       # 推論 2：k ＝ 5、チャンク 1 の行 2 から（閉なし）
    ok &= need_pairs(0.05, 1.0) == int(math.ceil((1.959964 + 0.841621) ** 2 * 0.05 / 0.01 ** 2))
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dev", default="", help="道筋の確かめ用：<方策>=<予備実行のフォルダ>（, 区切り）。照合せず、libero_10 の課題 6・初期状態 0〜3、出力 sw0_libero_dev.json")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    cn = counts()
    if a.counts:
        print(json.dumps(cn, ensure_ascii=False, indent=1))
        return 0
    out = OUT
    if a.dev:
        DEV.update(kv.split("=") for kv in a.dev.split(","))
        plan = F.make_plan(["libero_10"], "6", "0-3")
        out = LIB / "sw0_libero_dev.json"
    else:
        if OUT.exists():
            raise SystemExit(f"STOP: {OUT} が既にある（上書きしない）")
        plan = F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    res = {"script": "scripts/conf/sw0_libero.py", "sha256": {f: sha(HERE / f) for f in DEPS}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "counts": cn, "blocks": {}}
    for m in (list(DEV) if a.dev else S10.MODELS):
        t0 = time.time()
        res["blocks"][m] = model_block(m, plan)
        print(f"{m}: done ({time.time() - t0:.0f} s)", flush=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
