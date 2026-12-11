"""別の操作課題（MuJoCo の立方体の箱入れ、SmolVLA の方策）の採点表から、基準ロールアウトと分岐ロールアウトの組を作り、成否を比べる。

ほかのスクリプトが使う関数：採点表の読み込み（load_scores）、成否の読み取り（boolv）、監査（audit_ok）、把持の試みの類型（classify。
EMPTY_TYPES＝空把持、HELD_TYPES＝目標を握った）、持ち上げの指標（lift_measures）、組（pairs・join）、組の集計（mc：McNemar の正確検定と
差の Newcombe の区間）、McNemar の正確検定（mcnemar）、Newcombe の区間（newcombe_paired）、Holm 法（holm・holm_threshold）、
傾向のスコア検定（score_trend）、並べ替えの検定（perm_test）。

単体では outputs/conf/eval/<exp>/score.csv（conf_score.py の出力）と各試行の記録を読み、自然に起きた把持の失敗（NAT_GM）の組について、
空把持の組でのガイダンスなし（naive_NAT）と E44b5_NAT の比較（main1）、類型による違い（main2）、ガイダンス範囲の秒数に対する傾向（main3）、
感度分析・記述・副の検定を求め、同じフォルダの main_analysis.json・.txt に書く。方策は R（confR*、回復の教示を含むデータで学習）と N（confN*）。

  python scripts\\conf\\conf_score.py --exp MAIN --quiet   先に採点する
  python scripts\\conf\\main_analysis.py --exp MAIN [--expect-front 300] [--secondary-json <p 値の json>]"""
import argparse
import csv
import hashlib
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, fisher_exact

ROOT = pathlib.Path(__file__).resolve().parents[2]
EVAL = ROOT / "outputs" / "conf" / "eval"
HELD = (0.030, 0.047)
EMPTY_TYPES = ("空・目標に触れた", "空・触れず")
HELD_TYPES = ("目標を握った",)
SERIES = [("naive_NAT", 0.0), ("E10b5_NAT", 1.0), ("E20b5_NAT", 2.0), ("E44b5_NAT", 4.4)]
H1_LEVELS = ("E10b5", "E20b5", "E44b1", "ZEROSb5", "E10Lb10")
CONTROLS = ("naiveK5", "E44b5arm", "E44b5grip")
EXTERNAL = ("H3b", "H5", "H8")


# ------------------------------------------------------------------ 記録

def load_scores(exp: str) -> dict:
    rows = list(csv.DictReader(open(EVAL / exp / "score.csv", encoding="utf-8")))
    out = defaultdict(dict)                      # {(model, seed, target): {cond: 行}}
    for r in rows:
        out[(r["model"], r["seed"], r["target"])][r["cond"]] = r
    return out


def boolv(v):
    """成否の値を True・False・欠け（None）に厳密に分ける。"""
    return True if str(v) == "True" else False if str(v) == "False" else None


def audit_ok(r) -> bool:
    """監査の違反（g1_violations・world_stops）が 0 と記録されていれば True（欠けは False）。"""
    try:
        return int(r.get("g1_violations")) == 0 and int(r.get("world_stops")) == 0
    except (TypeError, ValueError):
        return False


def classify(exp, model, cond, seed, target, dt=1.0, band=HELD, t_override=None, finger=False, require_closed=False):
    """把持の試みの類型を返す（目標を握った／別の立方体を握った／空・目標に触れた／空・触れず）。記録が無ければ None。
    閉じ始め t_c の dt 後の指の幅の和が band の中なら挟んだとし、t_c から 1 s の間の接触で触れた物体を決める。"""
    d = EVAL / exp / model / cond
    p, j = d / f"{seed}_{target}.npz", d / f"{seed}_{target}.json"
    if not p.exists() or not j.exists():
        return None
    meta = json.loads(j.read_text(encoding="utf-8"))
    t_c = t_override if t_override is not None else ((meta.get("induce") or {}).get("info") or {}).get("t_closed")
    if t_c is None:
        return None
    x = np.load(p)
    if "sim_time" not in x.files:
        return None
    t = x["sim_time"]
    k0 = int(np.searchsorted(t, t_c - 1e-9))
    k = int(np.searchsorted(t, t_c + dt - 1e-9))
    if k >= len(t):
        return None
    cl = x["gripper_closed"]
    ti = int(x["target"][0])
    win = slice(k0, int(np.searchsorted(t, t_c + 1.0 - 1e-9)) + 1)
    con = x["contact_robot"][win].any(0)
    touch_t = bool(con[ti])
    touch_o = bool(con[[i for i in range(3) if i != ti]].any())
    if finger:
        if "finger_contact_target" not in x.files:
            return None
        held = bool(x["finger_contact_target"][k].all())
    else:
        fw = float(x["fingers"][k].sum())
        held = band[0] < fw < band[1] and (not require_closed or bool(cl[k0:k + 1].all()))
    if held and touch_t:
        return "目標を握った"
    if held and touch_o:
        return "別の立方体を握った"
    if touch_t:
        return "空・目標に触れた"
    return "空・触れず"


def first_close(exp, model, seed, target, gap_s=1.0):
    """基準ロールアウト（naive_NAT）で、gap_s 未満の開きを挟んで続いた閉じの繰り返しの、最初の閉じの時刻を返す。"""
    d = EVAL / exp / model / "naive_NAT"
    meta = json.loads((d / f"{seed}_{target}.json").read_text(encoding="utf-8"))
    t_c = ((meta.get("induce") or {}).get("info") or {}).get("t_closed")
    x = np.load(d / f"{seed}_{target}.npz")
    t, cl = x["sim_time"], x["gripper_closed"].astype(bool)
    k = int(np.searchsorted(t, t_c + 1e-9))
    on = [i for i in range(1, min(k + 1, len(t))) if cl[i] and not cl[i - 1]]
    if not on:
        return t_c
    ends = [next((j for j in range(i + 1, len(t)) if not cl[j]), len(t) - 1) for i in on]
    first = float(t[on[-1]])
    for j in range(len(on) - 2, -1, -1):
        if t[on[j + 1]] - t[ends[j]] < gap_s:
            first = float(t[on[j]])
        else:
            break
    return first


def lift_measures(exp, model, cond, seed, target, t_c):
    """持ち上げの指標を返す。carry_empty：t_c から 5 s 以内に、閉じたまま指先が机上の立方体の高さより 8 cm 以上上がった。
    lift_cmd：t_c から 2 s 以内に、手先の高さの指令 x_des が t_c の値より 2 cm 以上上がった。"""
    d = EVAL / exp / model / cond
    p = d / f"{seed}_{target}.npz"
    if not p.exists():
        return None
    x = np.load(p)
    if "sim_time" not in x.files:
        return None
    from recovla.sim import frames
    t = x["sim_time"]
    cl = x["gripper_closed"].astype(bool)
    w5 = (t >= t_c) & (t <= t_c + 5.0)
    carry = bool((w5 & cl & (x["fingertip"][:, 2] - frames.CUBE_REST_Z >= 0.08)).any())
    k0 = int(np.searchsorted(t, t_c - 1e-9))
    w2 = (t >= t_c) & (t <= t_c + 2.0)
    lift_cmd = bool(((x["x_des"][:, 2] - x["x_des"][k0, 2] >= 0.02) & w2).any())
    return {"carry_empty": carry, "lift_cmd": lift_cmd}


# ------------------------------------------------------------------ 検定

def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else float(binomtest(min(b, c), n, 0.5).pvalue)


def score_trend(Y: np.ndarray, x: np.ndarray):
    """組を層にした傾向のスコア検定（超幾何分布による正規近似）。
    Y は (組, 条件) の成否（0・1）、x は条件の値。返り値 (z, 両側 p)。"""
    n = Y.shape[1]
    xb = x.mean()
    m = Y.sum(1)
    keep = (m > 0) & (m < n)
    U = float(((Y[keep] * x).sum(1) - m[keep] * xb).sum())
    V = float((m[keep] * (n - m[keep]) / (n * (n - 1)) * ((x - xb) ** 2).sum()).sum())
    if V <= 0:
        return 0.0, 1.0
    z = U / math.sqrt(V)
    return z, float(math.erfc(abs(z) / math.sqrt(2)))


def newcombe_paired(a: int, b: int, c: int, d: int, z=1.959964):
    """対応のある比率の差（条件 2 − 条件 1）と 95 % 区間（Newcombe の方法 10）を返す。
    a 両方成功、b 条件 1 だけ成功、c 条件 2 だけ成功、d 両方失敗。"""
    n = a + b + c + d
    if n == 0:
        return None

    def wilson(k, n_):
        p = k / n_
        den = 1 + z * z / n_
        cen = (p + z * z / (2 * n_)) / den
        half = z * math.sqrt(p * (1 - p) / n_ + z * z / (4 * n_ * n_)) / den
        return cen - half, cen + half
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    diff = p2 - p1
    num = (a * d - b * c)
    dd = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if dd == 0 else (max(num - n / 2, 0) if num > 0 else num) / math.sqrt(dd)
    lo = diff - math.sqrt(max((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2, 0))
    hi = diff + math.sqrt(max((u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2, 0))
    return diff, lo, hi


def holm(ps: dict, alpha: float) -> dict:
    """Holm 法。ps は {名前: p}、返り値は {名前: 棄却するか}。"""
    order = sorted(ps, key=lambda k: ps[k])
    out, stop = {}, False
    for i, k in enumerate(order):
        thr = alpha / (len(order) - i)
        out[k] = (not stop) and ps[k] < thr
        stop = stop or not out[k]
    return out


def holm_threshold(ps: dict, alpha: float, name: str) -> float:
    """Holm 法で name に当たる有意水準を返す。"""
    order = sorted(ps, key=lambda k: ps[k])
    return alpha / (len(order) - order.index(name))


# ------------------------------------------------------------------ 組

def pairs(S, models, arm, front="naive_NAT", induce="NAT_GM"):
    """基準ロールアウト（front）と分岐ロールアウト（arm）の組と、除いた理由ごとの数を返す。
    分岐までの記録が一致し（prefix_identical）、両方の成否（success60）があり、両方で監査の違反がない組だけを使う。"""
    out = []
    excl = defaultdict(int)
    for key, conds in S.items():
        if key[0] not in models or front not in conds:
            continue
        f = conds[front]
        if f["induce"] != induce:
            continue
        rec = conds.get(arm)
        y0 = boolv(f.get("success60"))
        if y0 is None:
            excl["front_success_missing"] += 1
            continue
        if not audit_ok(f):
            excl["front_audit"] += 1
            continue
        if rec is None:
            excl["arm_record_missing"] += 1
            continue
        if not str(rec.get("prefix_identical")) == "True":
            excl["prefix_not_identical"] += 1
            continue
        y1 = boolv(rec.get("success60"))
        if y1 is None:
            excl["arm_success_missing"] += 1
            continue
        if not audit_ok(rec):
            excl["arm_audit"] += 1
            continue
        out.append({"key": key, "y0": y0, "y1": y1})
    return out, dict(excl)


def join(S, models, arm0, arm1, induce="NAT_GM"):
    """同じ組の 2 つの分岐ロールアウト（y0 ＝ arm0、y1 ＝ arm1）を比べる組を返す。両方に pairs と同じ除外を当てる。"""
    a, _ = pairs(S, models, arm0, induce=induce)
    b, _ = pairs(S, models, arm1, induce=induce)
    bb = {p["key"]: p["y1"] for p in b}
    return [{"key": p["key"], "y0": p["y1"], "y1": bb[p["key"]]} for p in a if p["key"] in bb]


def tally(ps):
    b = sum(p["y0"] and not p["y1"] for p in ps)
    c = sum(p["y1"] and not p["y0"] for p in ps)
    a = sum(p["y0"] and p["y1"] for p in ps)
    d = len(ps) - a - b - c
    return a, b, c, d


def mc(ps):
    a_, b, c, d = tally(ps)
    ci = newcombe_paired(a_, b, c, d)
    return {"pairs": len(ps), "naive_only": b, "arm_only": c, "both": a_, "neither": d, "p": mcnemar(b, c),
            "diff_arm_minus_ref": None if ci is None else ci[0], "ci95": None if ci is None else [ci[1], ci[2]]}


def perm_test(ps, n_perm, rng):
    """key[1]（別の操作課題では配置、LIBERO では課題）ごとに組の符号をまとめて入れ替える並べ替えの検定の p 値を返す。
    統計量は |Σ(b − c)|（b・c は片方だけ成功した組の数）。"""
    by = defaultdict(int)
    for p in ps:
        by[p["key"][1]] += int(p["y0"] and not p["y1"]) - int(p["y1"] and not p["y0"])
    v = np.array(list(by.values()), float)
    if v.size == 0 or not v.any():
        return 1.0
    obs = abs(v.sum())
    sims = np.abs((rng.choice([-1.0, 1.0], size=(n_perm, v.size)) * v).sum(1))
    return float((np.sum(sims >= obs - 1e-12) + 1) / (n_perm + 1))


def boot_by_placement(ps_e, ps_h, n_boot, rng):
    """配置を単位にしたブートストラップで、main1 の差（E44b5 − naive）と、
    main2 の不一致の向きの対数オッズ比（各セルに 0.5 を足す）の 95 % 区間を求める。"""
    seeds = sorted({p["key"][1] for p in ps_e + ps_h})
    if not seeds:
        return None
    ge, gh = defaultdict(list), defaultdict(list)
    for p in ps_e:
        ge[p["key"][1]].append(p)
    for p in ps_h:
        gh[p["key"][1]].append(p)
    d1, lor = [], []
    for _ in range(n_boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        e = [p for s in pick for p in ge[s]]
        h = [p for s in pick for p in gh[s]]
        if e:
            _, b, c, _ = tally(e)
            d1.append((c - b) / len(e))
        _, be, ce, _ = tally(e) if e else (0, 0, 0, 0)
        _, bh, ch, _ = tally(h) if h else (0, 0, 0, 0)
        lor.append(math.log(((be + .5) * (ch + .5)) / ((ce + .5) * (bh + .5))))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None    # noqa: E731
    return {"main1_diff_ci95": q(d1), "main2_logOR_ci95": q(lor), "placements": len(seeds)}


def main12(p1, types, p_naiveK5=None):
    """main1（空把持の組の McNemar の正確検定）と main2（不一致の向きが類型で違うかの Fisher の正確検定と、
    目標を握った組の McNemar の正確検定）を計算する。感度分析でも使う。"""
    e = [p for p in p1 if types.get(p["key"]) in EMPTY_TYPES]
    h = [p for p in p1 if types.get(p["key"]) in HELD_TYPES]
    m1 = mc(e)
    mh = mc(h)
    tab = [[m1["naive_only"], m1["arm_only"]], [mh["naive_only"], mh["arm_only"]]]
    pa = float(fisher_exact(tab)[1]) if min(sum(r) for r in tab) > 0 else 1.0
    st = ("support" if m1["naive_only"] > m1["arm_only"] and m1["p"] < 0.05 else
          "refute" if m1["arm_only"] > m1["naive_only"] and m1["p"] < 0.05 else "inconclusive")
    return {"main1": {**m1, "state": st}, "main2": {"fisher_table_empty_held": tab, "p_a": pa, "held": mh, "p_b": mh["p"],
            "p": max(pa, mh["p"]), "direction_ok": mh["arm_only"] > mh["naive_only"] and m1["naive_only"] > m1["arm_only"]}}


# ------------------------------------------------------------------ 本体

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--expect-front", type=int, default=300, help="モデルごとの基準ロールアウトの予定の数（0 なら確かめない）")
    ap.add_argument("--secondary-json", default=None, help="H3b・H5・H8 の p 値（別のスクリプトの出力。{\"H3b\": p, ...}）")
    a = ap.parse_args(argv)
    S = load_scores(a.exp)
    models = sorted({k[0] for k in S})
    R = [m for m in models if m.startswith("confR")]
    N = [m for m in models if m.startswith("confN")]
    rng = np.random.default_rng(20261103)
    sha = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    res = {"exp": a.exp, "script_sha256": sha, "models": models}

    # 記録がそろったか：基準ロールアウトの数と、類型を決められない組
    fronts = defaultdict(int)
    for key, conds in S.items():
        if "naive_NAT" in conds:
            fronts[key[0]] += 1
    short = {m: n for m, n in fronts.items() if a.expect_front and n < a.expect_front}
    types = {}
    for key, conds in S.items():
        f = conds.get("naive_NAT")
        if f is not None and f["induce"] == "NAT_GM":
            types[key] = classify(a.exp, key[0], "naive_NAT", key[1], key[2])
    res["completeness"] = {"fronts_per_model": dict(fronts), "short_models": short,
                           "type_unclassified": sum(1 for v in types.values() if v is None),
                           "incomplete_rows": sum(1 for c in S.values() for r in c.values() if str(r.get("incomplete")) == "True")}
    complete = not short and res["completeness"]["incomplete_rows"] == 0
    res["complete"] = complete
    res["type_counts"] = {fam: {t: sum(1 for k, v in types.items() if v == t and k[0] in ms)
                                for t in sorted({v for v in types.values() if v})} for fam, ms in (("R", R), ("N", N))}

    # main1・main2
    p1, ex1 = pairs(S, R, "E44b5_NAT")
    m12 = main12(p1, types)
    m1, m2 = m12["main1"], m12["main2"]
    m1["excluded"] = ex1
    # main3：空把持の組で、ガイダンス範囲の秒数（SERIES）に対する成功の傾向のスコア検定
    rows, ex3 = [], defaultdict(int)
    e1 = [p for p in p1 if types.get(p["key"]) in EMPTY_TYPES]
    for p in e1:
        conds = S[p["key"]]
        ok = True
        for c, _ in SERIES[1:]:
            r = conds.get(c)
            if r is None or str(r.get("prefix_identical")) != "True" or boolv(r.get("success60")) is None or not audit_ok(r):
                ex3[c] += 1
                ok = False
        if ok:
            rows.append([int(boolv(conds[c]["success60"])) for c, _ in SERIES])
    Y = np.array(rows, int).reshape(-1, len(SERIES))
    xs = np.array([x for _, x in SERIES])
    z, p3 = score_trend(Y, xs) if len(Y) else (0.0, 1.0)
    z_g, p_g = score_trend(Y[:, 1:], xs[1:]) if len(Y) else (0.0, 1.0)
    m3 = {"pairs": int(len(Y)), "z": z, "p": p3, "rates": [float(v) for v in Y.mean(0)] if len(Y) else None,
          "levels": [c for c, _ in SERIES], "excluded_by_arm": dict(ex3),
          "descriptive_guided_only_trend": {"z": z_g, "p": p_g, "levels": [c for c, _ in SERIES[1:]]}}
    gate = m1["state"] == "support"
    fam1 = {"main2": m2["p"], "main3": p3}
    hz = holm(fam1, 0.05) if gate else {"main2": False, "main3": False}
    m2["support"] = bool(gate and hz["main2"] and m2["direction_ok"])
    m3["support"] = bool(gate and hz["main3"] and z < 0)
    res["main1"], res["main2"], res["main3"] = m1, m2, m3
    if m1["state"] == "refute":
        concl = "主 1 は逆向きに有意：空を掴んだ失敗でガイダンスが回復を妨げるという主張は反証された"
    elif not gate:
        concl = "主 1 が有意でない：害の側は本番で確かめられなかった（主 2・主 3 は記述のみ）"
    else:
        concl = {(False, False): "主 1 だけ有意：空を掴んだ失敗では、ガイダンスが回復を妨げる",
                 (True, False): "主 1・主 2 が有意：ガイダンスは計画を保ち、計画の正誤で回復への効果の向きが逆になる",
                 (False, True): "主 1・主 3 が有意：空を掴んだ失敗での害は、ガイダンスの範囲とともに大きくなる（ガイダンスのある水準どうしの傾きは記述を見る）",
                 (True, True): "主 1〜3 が有意：主張の全体"}[(m2["support"], m3["support"])]
        thr2 = holm_threshold(fam1, 0.05, "main2")
        if not m2["support"] and m2["p_a"] < thr2:
            concl += "（主 2 は (a) の Fisher だけが Holm の閾値を下回った：害の大きさは型で異なる、とだけ書く）"
    res["conclusion"] = ("【未完了の記録での集計】" if not complete else "") + concl

    # 感度分析（main1・main2）
    sens = {}
    R4 = [m for m in R if not m.startswith("confR1000")]
    sens["exclude_seed_1000"] = main12(pairs(S, R4, "E44b5_NAT")[0], types)
    mism = {p["key"] for p in p1 if classify(a.exp, p["key"][0], "E44b5_NAT", p["key"][1], p["key"][2]) != types.get(p["key"])}
    sens["type_mismatch_between_arms_n"] = len(mism)
    sens["exclude_type_mismatch"] = main12([p for p in p1 if p["key"] not in mism], types)
    for lab, kw in (("dt_1.2", {"dt": 1.2}), ("dt_1.5", {"dt": 1.5}), ("band_wide", {"band": (0.025, 0.050)}),
                    ("closed_throughout", {"require_closed": True})):
        tt = {k: classify(a.exp, k[0], "naive_NAT", k[1], k[2], **kw) for k in types}
        sens[f"type_{lab}"] = main12(p1, tt)
    tf = {k: classify(a.exp, k[0], "naive_NAT", k[1], k[2], finger=True) for k in types}
    sens["type_finger_contact"] = main12(p1, tf) if any(v is not None for v in tf.values()) else "記録なし（c035281 より前の記録）"
    tfc = {k: classify(a.exp, k[0], "naive_NAT", k[1], k[2], t_override=first_close(a.exp, *k)) for k in types}
    sens["type_origin_first_close_classification_only"] = main12(p1, tfc)
    sens["permutation_by_placement_main1_p"] = perm_test(e1, a.perm, rng)
    h1p = [p for p in p1 if types.get(p["key"]) in HELD_TYPES]
    sens["bootstrap_by_placement"] = boot_by_placement(e1, h1p, a.boot, rng)
    kk = join(S, R, "naiveK5_NAT", "E44b5_NAT")
    sens["main2_against_naiveK5"] = main12(kk, types)
    res["sensitivity"] = sens

    # 記述：学習シードごと、各設定・対照の条件ごと
    desc = {"main1_by_learning_seed": {m: mc([p for p in e1 if p["key"][0] == m]) for m in R}}
    lv = {}
    for name in H1_LEVELS + CONTROLS + ("E44b5m", "E44b5vjpm"):
        ps = [p for p in pairs(S, R, f"{name}_NAT")[0] if types.get(p["key"]) in EMPTY_TYPES]
        if ps:
            lv[name] = mc(ps)
    desc["R_empty_each_arm_vs_naive"] = lv
    h4 = {}
    for fam, ms in (("R", R), ("N", N)):
        for tl, tt in (("empty", EMPTY_TYPES), ("held", HELD_TYPES)):
            for lab, (x0, x1) in (("mask_effect_E44b5m_vs_E44b5", ("E44b5_NAT", "E44b5m_NAT")),
                                  ("jacobian_effect_E44b5vjpm_vs_E44b5m", ("E44b5m_NAT", "E44b5vjpm_NAT"))):
                ps = [p for p in join(S, ms, x0, x1) if types.get(p["key"]) in tt]
                h4[f"{fam}_{tl}_{lab}"] = mc(ps)
            ps = [p for p in pairs(S, ms, "E44b5vjpm_NAT")[0] if types.get(p["key"]) in tt]
            h4[f"{fam}_{tl}_vjpm_vs_naive"] = mc(ps)
    desc["H4"] = h4
    res["descriptive"] = desc

    # 副の検定（family2）
    sec = {}
    pb = join(S, R, "E44b1_NAT", "E44b5_NAT")
    sec["H1_beta_contrast_E44b1_vs_E44b5"] = mc([p for p in pb if types.get(p["key"]) in EMPTY_TYPES])
    for name in H1_LEVELS:
        sec[f"H1_{name}_vs_naive"] = lv.get(name, mc([]))
    car = []
    for p in e1:
        t_c = None
        jf = EVAL / a.exp / p["key"][0] / "naive_NAT" / f"{p['key'][1]}_{p['key'][2]}.json"
        if jf.exists():
            t_c = ((json.loads(jf.read_text(encoding="utf-8")).get("induce") or {}).get("info") or {}).get("t_closed")
        m0 = lift_measures(a.exp, p["key"][0], "naive_NAT", p["key"][1], p["key"][2], t_c) if t_c is not None else None
        m1_ = lift_measures(a.exp, p["key"][0], "E44b5_NAT", p["key"][1], p["key"][2], t_c) if t_c is not None else None
        if m0 and m1_:
            car.append({"key": p["key"], "y0": m0["carry_empty"], "y1": m1_["carry_empty"]})
    sec["H2_R_empty_carry_empty_E44b5_vs_naive"] = mc(car)      # ここでの「成功」は空のまま持ち上げたこと（arm_only が多いほど E44b5 で増えた）
    sec["H3a_N_empty"] = mc([p for p in pairs(S, N, "E44b5_NAT")[0] if types.get(p["key"]) in EMPTY_TYPES])
    p7 = []
    for key, conds in S.items():
        f, e = conds.get("naive"), conds.get("E44b5")
        if key[0] in R and f is not None and e is not None and f["induce"] == "P1" and boolv(f.get("fired")):
            y0, y1 = boolv(f.get("success60")), boolv(e.get("success60"))
            if None in (y0, y1) or str(e.get("prefix_identical")) != "True" or not (audit_ok(f) and audit_ok(e)):
                continue
            if classify(a.exp, key[0], "naive", key[1], key[2]) in EMPTY_TYPES:
                p7.append({"key": key, "y0": y0, "y1": y1})
    sec["H7_P1_empty_ITT_R"] = mc(p7)
    ext = json.loads(pathlib.Path(a.secondary_json).read_text(encoding="utf-8")) if a.secondary_json else {}
    fam2 = {"H1_beta": sec["H1_beta_contrast_E44b1_vs_E44b5"]["p"], **{f"H1_{n}": sec[f"H1_{n}_vs_naive"]["p"] for n in H1_LEVELS},
            "H2": sec["H2_R_empty_carry_empty_E44b5_vs_naive"]["p"], "H3a": sec["H3a_N_empty"]["p"], "H7": sec["H7_P1_empty_ITT_R"]["p"]}
    missing = [k for k in EXTERNAL if k not in ext]
    fam2.update({k: float(ext[k]) for k in EXTERNAL if k in ext})
    if not gate:
        sec["family2"] = {"state": "主 1 が支持でないので検定しない", "p": fam2}
    elif missing:
        sec["family2"] = {"state": f"未完了：{missing} の p 値がない（族から落とさない）", "p": fam2}
    else:
        sec["family2"] = {"state": "完了", "p": fam2, "holm_0.025": holm(fam2, 0.025)}
    # 副の検定（family3）
    drops = pairs(S, R, "E44b5_NAT_BD", induce="NAT_DROP")[0]
    excl6 = set()
    for p in drops + pairs(S, R, "naiveK5_NAT_BD", induce="NAT_DROP")[0]:
        jf = EVAL / a.exp / p["key"][0] / "naive_NAT" / f"{p['key'][1]}_{p['key'][2]}.json"
        info = ((json.loads(jf.read_text(encoding="utf-8")).get("induce") or {}).get("info") or {}) if jf.exists() else {}
        h_ = info.get("release_height_m")
        if info.get("release_cmd") == "closed" and h_ is not None and float(h_) < 0.01:
            excl6.add(p["key"])
    sec["H6_excluded_closed_low_drops"] = len(excl6)
    sec["H6_drop_BD_E44b5_vs_naive"] = mc([p for p in drops if p["key"] not in excl6])
    kd = [p for p in join(S, R, "naiveK5_NAT_BD", "E44b5_NAT_BD", induce="NAT_DROP") if p["key"] not in excl6]
    sec["H6_drop_BD_E44b5_vs_naiveK5"] = mc(kd)
    lift = []
    for p in h1p:
        jf = EVAL / a.exp / p["key"][0] / "naive_NAT" / f"{p['key'][1]}_{p['key'][2]}.json"
        t_c = ((json.loads(jf.read_text(encoding="utf-8")).get("induce") or {}).get("info") or {}).get("t_closed")
        m0 = lift_measures(a.exp, p["key"][0], "naive_NAT", p["key"][1], p["key"][2], t_c)
        m1_ = lift_measures(a.exp, p["key"][0], "E44b5_NAT", p["key"][1], p["key"][2], t_c)
        if m0 and m1_:
            lift.append({"key": p["key"], "y0": m0["lift_cmd"], "y1": m1_["lift_cmd"]})
    sec["held_mechanism_lift_cmd_E44b5_vs_naive"] = mc(lift)
    fam3 = {"H6_vs_naive": sec["H6_drop_BD_E44b5_vs_naive"]["p"], "H6_vs_naiveK5": sec["H6_drop_BD_E44b5_vs_naiveK5"]["p"],
            "held_lift": sec["held_mechanism_lift_cmd_E44b5_vs_naive"]["p"]}
    sec["family3"] = ({"state": "完了", "p": fam3, "holm_0.025": holm(fam3, 0.025)} if m2["support"]
                      else {"state": "主 2 が支持でないので検定しない", "p": fam3})
    res["secondary"] = sec

    out = EVAL / a.exp
    (out / "main_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                                            encoding="utf-8", newline="\n")
    L = [f"exp {a.exp}  script sha256 {sha[:16]}  complete {complete}", f"完全性 {res['completeness']}", f"型の数 {res['type_counts']}",
         f"主 1 {m1}", f"主 2 {m2}", f"主 3 {m3}", f"結論 {res['conclusion']}"]
    L += [f"感度分析 {k}: {v}" for k, v in sens.items()]
    L += [f"記述 {k}: {v}" for k, v in desc.items()]
    L += [f"副 {k}: {v}" for k, v in sec.items()]
    (out / "main_analysis.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out / 'main_analysis.json'} (complete={complete})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
