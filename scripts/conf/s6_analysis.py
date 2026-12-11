"""自然な失敗からの分岐ロールアウトで、分岐点の後に設定を替えた条件の成功率を、失敗の類型ごとに組で比べる。

方策は confR1000hv2〜confR1004hv2。MAIN の基準ロールアウト（naive_NAT）が自然な掴み損ねの試みを main_analysis.classify で
empty＝空把持・held＝把持後停止・other＝対象外の物の把持に分け、次の条件の成否（60 s の窓）を組にする。
  A＝分岐点から E44b5（重複区間全体。MAIN の E44b5_NAT_S3A）、Z_B1・grip_B1＝分岐点から ZEROSb5（遅延区間のみ）・E44b5grip（score.csv）、
  Ze・He＝分岐点の 2 回後の推論から ZEROSb5・H44b5、Zl＝5 回後から ZEROSb5、H0＝分岐点から H44b5（--exp の E44b5_NAT_S6<条件>）。
基準ロールアウトが自然な落下の試みは、落下を起こした指令を出した推論（BD）からの Z＝ZEROSb5・H＝H44b5・R＝R44b5 を組にする
（閉じたまま 1 cm 未満の高さで抜けた落下は除く）。LIBERO の分岐ロールアウト（outputs/libero の LIB の 2 設定。条件 A・Z0・Ze・He）も並べる。
記録の欠け・監査の違反・分岐点までの不一致の件は除き、数を excluded に書く（切り替えの前に A が終わった件は、その条件の成否を A と同じとする）。
組の差は Newcombe の 95 % 区間と McNemar の正確検定（両側）。family_S6 の 5 つの比べ（空把持の A と Ze・A と He・Zl と Ze、
LIBERO の A と Ze、BD の Z と H）は Holm 法で調整する。把持後停止の件数と A・Z_B1 の成功率は own.describe.held にある。

  python scripts\\conf\\s6_analysis.py --counts-only   件数と除外の数だけ出す
  python scripts\\conf\\s6_analysis.py                 解析して outputs/conf/eval/MAIN/s6_analysis.json に書く"""
from __future__ import annotations

import argparse
import json
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import main_analysis as MA  # noqa: E402
from recovla.common import config as _config  # noqa: E402

_CFG = _config.load()
if "recovla.sim.frames" not in sys.modules:          # 解析の環境には mujoco がないので、failure_detect が使う定数だけを入れる（frames.py と同じ式）
    _fr = types.ModuleType("recovla.sim.frames")
    _fr.CUBE_REST_Z = float(_CFG["sim"]["table_top_z"]) + float(_CFG["scene"]["cube_size"]) / 2.0
    sys.modules["recovla.sim.frames"] = _fr
from recovla.eval.failure_detect import detect_trial  # noqa: E402

R_MODELS = tuple(f"confR{s}hv2" for s in range(1000, 1005))
KIND = {"空・目標に触れた": "empty", "空・触れず": "empty", "目標を握った": "held", "別の立方体を握った": "other"}
KINDS = ("empty", "held", "other")
OWN_ARMS = ("Ze", "He", "Zl", "H0")
OWN_EARLY = 2                                        # held_still を当てる推論（分岐点の 2 回後）
BD_ARMS = {"Z": "ZEROSb5", "H": "H44b5", "R": "R44b5"}
LIB = {"famM": {"level": "E44b5", "s3": "famM_S3", "s6": "famM_S6"},
       "famM_sec": {"level": "E88b5", "s3": "famM_sec_S3", "s6": "famM_sec_S6"}}
LIB_ARMS = ("Z0", "Ze", "He")
LIB_OUT = ROOT / "outputs" / "libero"
WINDOW_S = 60.0
BAND = (0.030, 0.047)
ALPHA = 0.05


# ------------------------------------------------------------------ 共通

def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def own_success(meta) -> bool | None:
    if meta is None or "success" not in meta:
        return None
    ts = meta.get("t_success")
    return ts is not None and ts <= WINDOW_S + 1e-9


def own_audit_ok(meta) -> bool:
    try:
        return int(meta["audit"]["g1"]["violations"]) == 0 and int(meta["audit"]["g2"]["world_stops"]) == 0
    except (KeyError, TypeError, ValueError):
        return False


def n_drops(npz: Path, meta) -> int | None:
    """落下の回数（conf_score.py の n_drop_all と同じ：failure_detect の drop_table・drop_other、成功の時刻と主の窓まで）。"""
    if not npz.is_file() or meta is None or "success" not in meta:
        return None
    with np.load(npz) as z:
        x = {k: z[k] for k in z.files}
    if "sim_time" not in x:
        return None
    ts = meta.get("t_success")
    ev = detect_trial(x, t_end=WINDOW_S if ts is None else min(ts, WINDOW_S))
    return sum(e.kind in ("drop_table", "drop_other") for e in ev)


def idx(t, when):
    return int(np.searchsorted(t, when - 1e-9))


def held_still(npz: Path, t_at: float) -> bool | None:
    """時刻 t_at に指が物を挟んで止まっているか：t_at − 0.3 s から閉じる指令が続き、左右の指の開き幅の和 w が BAND の中（0.030 < w < 0.047 m）で、
    0.2 s 前との差が 0.001 m 以内なら True。記録が t_at まで無ければ None。"""
    with np.load(npz) as z:
        t, fw, cl = z["sim_time"], z["fingers"].sum(1), z["gripper_closed"].astype(bool)
    k = idx(t, t_at)
    if k >= len(t):
        return None
    k3, k2 = idx(t, t[k] - 0.3), idx(t, t[k] - 0.2)
    if not cl[k3:k + 1].all() or abs(float(fw[k] - fw[k2])) > 0.001:
        return False
    return bool(BAND[0] < fw[k] < BAND[1])


def compare(rows, x, y) -> dict:
    """同じ件の条件 x と条件 y を組で比べる（差は y − x。Newcombe の 95 % 区間と McNemar の正確検定）。どちらかが None の件は除く。"""
    rows = [r for r in rows if r.get(x) is not None and r.get(y) is not None]
    a = sum(r[x] and r[y] for r in rows)
    b = sum(r[x] and not r[y] for r in rows)
    c = sum(r[y] and not r[x] for r in rows)
    d = len(rows) - a - b - c
    ci = MA.newcombe_paired(a, b, c, d) if rows else None
    return {"n": len(rows), f"only_{x}": b, f"only_{y}": c, "diff_pt": 100.0 * (c - b) / len(rows) if rows else None,
            "ci95_pt": [100.0 * ci[1], 100.0 * ci[2]] if ci else None, "mcnemar_p": MA.mcnemar(b, c) if rows else None}


def rates(rows, arms) -> dict:
    from statsmodels.stats.proportion import proportion_confint
    out = {}
    for c in arms:
        rr = [r[c] for r in rows if r.get(c) is not None]
        k = sum(rr)
        out[c] = {"k": k, "n": len(rr), "p": k / len(rr) if rr else None,
                  "wilson95": list(proportion_confint(k, len(rr), method="wilson")) if rr else None}
    return out


def verdict(cmp, x, y, rej) -> str:
    if cmp["mcnemar_p"] is None:
        return "判定不能"
    if not rej:
        return "支持されない"
    return "支持" if cmp[f"only_{y}"] > cmp[f"only_{x}"] else "支持されない（逆向き）"


# ------------------------------------------------------------------ 箱入れ課題（最初の自然な掴み損ねの分岐点から）

def score_arm(S, key, cond):
    """score.csv にある条件の成否（分岐点までの一致と監査が通らなければ None）。"""
    r = S.get(key, {}).get(cond)
    if r is None or str(r.get("prefix_identical")) != "True" or not MA.audit_ok(r):
        return None
    return MA.boolv(r.get("success60"))


def own_rows(exp: str, with_outcomes: bool):
    S = MA.load_scores("MAIN")
    out = []
    drop = Counter()
    ended = Counter()
    for key, conds in sorted(S.items()):
        model, seed, tgt = key
        if model not in R_MODELS or "naive_NAT" not in conds or conds["naive_NAT"]["induce"] != "NAT_GM":
            continue
        kind = KIND.get(MA.classify("MAIN", model, "naive_NAT", seed, tgt))
        if kind is None:
            drop["type_unknown"] += 1
            continue
        f = conds["naive_NAT"]
        y0 = MA.boolv(f.get("success60"))
        if y0 is None or not MA.audit_ok(f):
            drop["front_missing_or_audit"] += 1
            continue
        dA = MA.EVAL / "MAIN" / model / "E44b5_NAT_S3A"
        mA = read_json(dA / f"{seed}_{tgt}.json")
        if mA is None:
            drop["A_missing"] += 1
            continue
        if (mA.get("branch") or {}).get("branch_at") is None:
            drop["A_no_branch"] += 1
            continue
        if mA["branch"].get("prefix_identical") is not True or not own_audit_ok(mA):
            drop["A_prefix_or_audit"] += 1
            continue
        ms, why = {}, None
        for arm in OWN_ARMS:
            m = read_json(MA.EVAL / exp / model / f"E44b5_NAT_S6{arm}" / f"{seed}_{tgt}.json")
            br = (m or {}).get("branch") or {}
            if m is None:
                why = why or "arm_missing"
            elif br.get("reason") == "ended_before_switch":
                pass
            elif br.get("branch_at") is None:
                why = why or "arm_no_branch"
            elif br.get("prefix_identical_to_A") is not True:
                why = why or "arm_prefix_not_identical_to_A"
            elif not own_audit_ok(m):
                why = why or "arm_audit"
            ms[arm] = m
        if why:
            drop[why] += 1
            continue
        row = {"key": [model, seed, tgt], "kind": kind}
        for arm in OWN_ARMS:
            if ms[arm]["branch"].get("reason") == "ended_before_switch":
                ended[arm] += 1
        if with_outcomes:
            row.update(naive=y0, A=own_success(mA))
            for arm in OWN_ARMS:
                row[arm] = row["A"] if ms[arm]["branch"].get("reason") == "ended_before_switch" else own_success(ms[arm])
            for ref, cond in (("Z_B1", "ZEROSb5_NAT"), ("grip_B1", "E44b5grip_NAT"), ("main_B1_score", "E44b5_NAT")):
                row[ref] = score_arm(S, key, cond)
            for c in "BC":
                m3 = read_json(MA.EVAL / "MAIN" / model / f"E44b5_NAT_S3{c}" / f"{seed}_{tgt}.json")
                ok = m3 is not None and (m3.get("branch") or {}).get("prefix_identical_to_A") is True and own_audit_ok(m3)
                row[f"S3{c}"] = own_success(m3) if ok else None
            row["drops"] = {"A": n_drops(dA / f"{seed}_{tgt}.npz", mA)}
            for arm in OWN_ARMS:
                if ms[arm]["branch"].get("reason") == "ended_before_switch":
                    row["drops"][arm] = row["drops"]["A"]
                else:
                    row["drops"][arm] = n_drops(MA.EVAL / exp / model / f"E44b5_NAT_S6{arm}" / f"{seed}_{tgt}.npz", ms[arm])
            with np.load(dA / f"{seed}_{tgt}_chunks.npz") as z:
                kobs = z["k_obs"]
            j = int(mA["branch"]["branch_at"]) + OWN_EARLY
            row["rule_held"] = held_still(dA / f"{seed}_{tgt}.npz", float(kobs[j]) / 10.0) if j < len(kobs) else None
        out.append(row)
    return out, dict(drop), dict(ended)


def own_describe(rows) -> dict:
    if not rows:
        return {"n": 0}
    ok = [r for r in rows if r["naive"]]
    res = {"n": len(rows), "rate": rates(rows, ("naive", "A") + OWN_ARMS + ("Z_B1", "grip_B1", "S3B", "S3C")),
           "vs_A": {arm: compare(rows, "A", arm) for arm in OWN_ARMS},
           "delay": {"Ze_minus_Z_B1": compare(rows, "Z_B1", "Ze"), "Zl_minus_Z_B1": compare(rows, "Z_B1", "Zl"),
                     "Ze_minus_Zl": compare(rows, "Zl", "Ze"), "He_minus_H0": compare(rows, "H0", "He")},
           "component": {"He_minus_Ze": compare(rows, "Ze", "He"), "H0_minus_Z_B1": compare(rows, "Z_B1", "H0"),
                         "H0_minus_grip_B1": compare(rows, "grip_B1", "H0"), "H0_minus_naive": compare(rows, "naive", "H0")},
           "vs_naive": {arm: compare(rows, "naive", arm) for arm in ("A",) + OWN_ARMS},
           "loss_among_naive_ok": {c: {"lost": sum(not r[c] for r in ok if r[c] is not None),
                                       "naive_ok": sum(r[c] is not None for r in ok)} for c in ("A",) + OWN_ARMS}}
    dr = {}
    for c in ("A",) + OWN_ARMS:
        v = [r["drops"][c] for r in rows if r["drops"].get(c) is not None]
        dr[c] = {"n": len(v), "trials_with_drop": sum(x > 0 for x in v), "drops": int(sum(v))}
    res["drops"] = dr
    same = [r["A"] == r["main_B1_score"] for r in rows if r["main_B1_score"] is not None]
    res["A_same_as_main_E44b5_NAT_share"] = {"n": len(same), "share": float(np.mean(same)) if same else None}   # A（E44b5_NAT_S3A）と E44b5_NAT の成否が同じ割合
    return res


def rule_composite(rows) -> dict:
    """held_still が真なら A、偽なら Ze（He）の成否を取る組み合わせを、全類型（空把持・把持後停止・対象外の物の把持）で数える。"""
    rr = [r for r in rows if r["rule_held"] is not None]
    out = {"n": len(rr), "rule_undetermined_ended": len(rows) - len(rr),
           "rule_held_by_kind": {k: {"held": sum(r["rule_held"] for r in rr if r["kind"] == k),
                                     "n": sum(r["kind"] == k for r in rr)} for k in KINDS}}
    for arm in ("Ze", "He"):
        comp = [r["A"] if r["rule_held"] else r[arm] for r in rr]
        out[f"rule_{arm}"] = {"k": int(sum(comp)), "n": len(comp)}
    full = [r for r in rr if r["Z_B1"] is not None]
    out["refs"] = {"Z_B1": {"k": sum(r["Z_B1"] for r in full), "n": len(full)},
                   "A": {"k": sum(r["A"] for r in rr), "n": len(rr)},
                   "ideal": {"k": sum((r["Z_B1"] if r["kind"] == "empty" else r["A"]) for r in full), "n": len(full)},
                   "rule_Ze_on_same_cases": {"k": sum((r["A"] if r["rule_held"] else r["Ze"]) for r in full), "n": len(full)}}
    rows_c = [{**r, "rule_Ze": r["A"] if r["rule_held"] else r["Ze"]} for r in full]
    out["rule_Ze_minus_Z_B1"] = compare(rows_c, "Z_B1", "rule_Ze")
    out["rule_Ze_minus_A"] = compare(rows_c, "A", "rule_Ze")
    return out


# ------------------------------------------------------------------ 箱入れ課題（BD：落下を起こした指令を出した推論から）

def bd_rows(exp: str, with_outcomes: bool):
    S = MA.load_scores("MAIN")
    out, drop = [], Counter()
    for key, conds in sorted(S.items()):
        model, seed, tgt = key
        if model not in R_MODELS or "naive_NAT" not in conds or conds["naive_NAT"]["induce"] != "NAT_DROP":
            continue
        f = conds["naive_NAT"]
        m0 = read_json(MA.EVAL / "MAIN" / model / "naive_NAT" / f"{seed}_{tgt}.json")
        info = ((m0 or {}).get("induce") or {}).get("info") or {}
        h_ = info.get("release_height_m")
        if info.get("release_cmd") == "closed" and h_ is not None and float(h_) < 0.01:
            drop["closed_low_drop_H6"] += 1
            continue
        y0 = MA.boolv(f.get("success60"))
        if y0 is None or not MA.audit_ok(f):
            drop["front_missing_or_audit"] += 1
            continue
        ms, why = {}, None
        for arm, lv in BD_ARMS.items():
            m = read_json(MA.EVAL / exp / model / f"{lv}_NAT_BD" / f"{seed}_{tgt}.json")
            br = (m or {}).get("branch") or {}
            if m is None:
                why = why or "arm_missing"
            elif br.get("branch_at") is None:
                why = why or "arm_no_branch"
            elif br.get("naive_rerun_identical") is not True:
                why = why or "naive_rerun_not_identical"
            elif br.get("prefix_identical") is not True:
                why = why or "arm_prefix_not_identical"
            elif not own_audit_ok(m):
                why = why or "arm_audit"
            ms[arm] = m
        if why:
            drop[why] += 1
            continue
        row = {"key": [model, seed, tgt]}
        if with_outcomes:
            row.update(naive=y0, **{arm: own_success(ms[arm]) for arm in BD_ARMS},
                       main=score_arm(S, key, "E44b5_NAT_BD"), naiveK5=score_arm(S, key, "naiveK5_NAT_BD"))
        out.append(row)
    return out, dict(drop)


# ------------------------------------------------------------------ LIBERO

def lib_rows(exp: str, s6_out: str, with_outcomes: bool):
    cfg = LIB[exp]
    lv, d3, d6 = cfg["level"], LIB_OUT / cfg["s3"], LIB_OUT / s6_out
    stems = [x.strip() for x in (LIB_OUT / exp / "stems_empty.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    out, drop, ended = [], Counter(), Counter()
    for st in sorted(stems):
        fr = read_json(d3 / "front" / f"{st}.json")
        mA = read_json(d3 / f"{lv}_S3A" / f"{st}.json")
        if fr is None or mA is None:
            drop["A_missing"] += 1
            continue
        if mA.get("branch_at") is None:
            drop["A_no_branch"] += 1
            continue
        if mA.get("prefix_identical") is not True:
            drop["A_prefix"] += 1
            continue
        ms, why = {}, None
        for arm in LIB_ARMS:
            m = read_json(d6 / f"{lv}_S6{arm}" / f"{st}.json")
            if m is None:
                why = why or "arm_missing"
            elif m.get("reason") == "ended_before_switch":
                pass
            elif m.get("branch_at") is None:
                why = why or "arm_no_branch"
            elif m.get("prefix_identical_to_A") is not True or m.get("replayed_chunks_same_as_A") is not True:
                why = why or "arm_prefix_not_identical_to_A"
            ms[arm] = m
        if why:
            drop[why] += 1
            continue
        for arm in LIB_ARMS:
            if ms[arm].get("reason") == "ended_before_switch":
                ended[arm] += 1
        su, rest = st.rsplit("_t", 1)
        row = {"stem": st, "setting": exp, "suite": su, "task": f"{su}_t{rest.split('_k')[0]}"}
        if with_outcomes:
            row.update(naive=bool(fr["success"]), A=bool(mA["success"]))
            for arm in LIB_ARMS:
                row[arm] = row["A"] if ms[arm].get("reason") == "ended_before_switch" else bool(ms[arm]["success"])
        out.append(row)
    return out, dict(drop), dict(ended)


def lib_describe(rows) -> dict:
    if not rows:
        return {"n": 0}
    z0n = compare(rows, "naive", "Z0")
    res = {"n": len(rows), "rate": rates(rows, ("naive", "A") + LIB_ARMS),
           "Ze_minus_A": compare(rows, "A", "Ze"), "Z0_minus_naive": z0n,
           "Z0_minus_naive_within_5pt": z0n["ci95_pt"] is not None and -5 <= z0n["ci95_pt"][0] and z0n["ci95_pt"][1] <= 5,
           "Z0_minus_A": compare(rows, "A", "Z0"), "He_minus_A": compare(rows, "A", "He"), "He_minus_Ze": compare(rows, "Ze", "He"),
           "Ze_minus_Z0": compare(rows, "Z0", "Ze")}
    by = defaultdict(list)
    for r in rows:
        by[("suite", r["suite"])].append(r)
        by[("task", r["task"])].append(r)
    res["by_suite"] = {k[1]: {"n": len(v), **{c: sum(r[c] for r in v) for c in ("naive", "A") + LIB_ARMS}}
                       for k, v in sorted(by.items()) if k[0] == "suite"}
    res["by_task"] = {k[1]: {"n": len(v), **{c: sum(r[c] for r in v) for c in ("naive", "A") + LIB_ARMS}}
                      for k, v in sorted(by.items()) if k[0] == "task"}
    ex = [r for r in rows if r["task"] != "libero_10_t2"]
    res["excluding_libero_10_t2"] = {"n": len(ex), "Ze_minus_A": compare(ex, "A", "Ze"), "He_minus_A": compare(ex, "A", "He"),
                                     "Z0_minus_A": compare(ex, "A", "Z0")}
    return res


# ------------------------------------------------------------------ 本体

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts-only", action="store_true")
    ap.add_argument("--exp", default="MAIN", help="別の操作課題の、分岐点の後に設定を替えた条件の記録の置き場所（outputs/conf/eval の下。試しは S6SMOKE）")
    ap.add_argument("--lib-suffix", default="_S6", help="LIBERO の記録のフォルダ名の末尾（outputs/libero/<LIB の名前><末尾> を読む）")
    a = ap.parse_args()
    full = not a.counts_only
    own, own_drop, own_ended = own_rows(a.exp, full)
    bd, bd_drop = bd_rows(a.exp, full)
    lib = {exp: lib_rows(exp, exp + a.lib_suffix, full) for exp in LIB}
    res = {"script": "s6_analysis.py", "exp": a.exp,
           "own": {"by_kind": {k: sum(r["kind"] == k for r in own) for k in KINDS}, "excluded": own_drop,
                   "ended_before_switch": own_ended},
           "bd": {"pairs": len(bd), "excluded": bd_drop},
           "libero": {exp: {"pairs": len(r), "excluded": dr, "ended_before_switch": en} for exp, (r, dr, en) in lib.items()}}
    if a.counts_only:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0
    emp = [r for r in own if r["kind"] == "empty"]
    lib_all = [r for rows, _, _ in lib.values() for r in rows]
    fam = {"S6a": compare(emp, "A", "Ze"), "S6b": compare(emp, "A", "He"), "S6c": compare(emp, "Zl", "Ze"),
           "S6d": compare(lib_all, "A", "Ze"), "S6e": compare(bd, "Z", "H")}
    if any(v["mcnemar_p"] is None for v in fam.values()):
        raise SystemExit(f"検定の p が欠けた: {fam}")
    rej = MA.holm({k: v["mcnemar_p"] for k, v in fam.items()}, ALPHA)
    pairs = {"S6a": ("A", "Ze"), "S6b": ("A", "He"), "S6c": ("Zl", "Ze"), "S6d": ("A", "Ze"), "S6e": ("Z", "H")}
    for k, (x, y) in pairs.items():
        fam[k]["verdict"] = verdict(fam[k], x, y, rej[k])
        fam[k]["holm_threshold"] = MA.holm_threshold({kk: v["mcnemar_p"] for kk, v in fam.items()}, ALPHA, k)
    fam["S6d"]["by_setting"] = {exp: compare(rows, "A", "Ze") for exp, (rows, _, _) in lib.items()}
    res["family_S6"] = {**fam, "holm_0.05": rej}
    res["own"]["describe"] = {k: own_describe([r for r in own if r["kind"] == k]) for k in KINDS}
    res["own"]["rule_composite"] = rule_composite(own)
    res["bd"]["describe"] = {"rate": rates(bd, ("naive", "Z", "H", "R", "main", "naiveK5")),
                             "H_minus_Z": compare(bd, "Z", "H"), "R_minus_Z": compare(bd, "Z", "R"),
                             "H_minus_main": compare(bd, "main", "H"), "R_minus_main": compare(bd, "main", "R"),
                             "vs_naive": {c: compare(bd, "naive", c) for c in ("Z", "H", "R")}}
    for exp, (rows, _, _) in lib.items():
        res["libero"][exp]["describe"] = lib_describe(rows)
    res["libero"]["pooled"] = lib_describe(lib_all)
    (MA.EVAL / a.exp / "s6_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                                                      encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("own", "bd", "family_S6")}, ensure_ascii=False, indent=1, default=float)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
