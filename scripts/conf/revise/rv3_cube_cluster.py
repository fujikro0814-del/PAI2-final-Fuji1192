"""再計算 R3-1：立方体の課題の成功率の差と境界の比を、配置（layout）を単位にして計算し直す（2026-12-15）。

目的
  立方体の課題では、1 つの配置（種 × 標的の色、60 個）を 5 つの方策が同じ配置・同じ乱数で走る。原稿の区間（Newcombe）と
  p 値（McNemar）は 300 対を独立とみなしているので、配置を単位にした 2 通りの方法で計算し直し、結論（0 を含むか、
  Holm の補正の後に棄却されるか）が変わる差を挙げる。
    (a) 配置を単位にしたブートストラップ（配置を重複ありで 60 個引き直す。百分位法の 95% 区間。p は区間の反転）
    (b) 配置に頑健な分散（CR1。差の平均の標準誤差を配置ごとの平均のばらつきから求め、自由度 59 の t 分布を使う）
  参考に、種（20 個。3 色をまとめる）を単位にした場合も出す。
  あわせて、フルロールアウトの境界の比 r_full にも、配置を単位にしたブートストラップの 95% 区間と、1.10 以下になる割合を付ける。

入力（読むだけ）
  outputs/conf/eval/{MAIN,S7,SEL}/<方策>/<条件>/<種>_<色>.json・_rt.json・.npz（sel_eval_own.full_rows で読む）
  outputs/libero/sel_eval_own.json（原稿の値の出どころ。並べて比べる）
  outputs/libero/sel_eval_own_e06.json（範囲 6 の確認の実行の原稿の値）
出力
  outputs/libero/revise_20261215/rv3_cube_cluster.json

動かし方（リポジトリの根で、解析の環境の python を使う）
  python scripts\\conf\\revise\\rv3_cube_cluster.py

読む順（依存の順）
  1. load()          試行ごとの成否と境界の跳びを読む（sel_eval_own.full_rows をそのまま使う。範囲 6 だけ置き場所を足す）
  2. check()         試行を独立とみなした値（Newcombe・McNemar）が sel_eval_own.json・_e06.json と一致することを確かめる
  3. compare()       1 つの差について、原稿の方法・配置のブートストラップ・配置に頑健な分散・種の単位を並べる
  4. FAMILIES        Holm の補正の族（原稿と同じ。下の説明）。族ごとに 3 通りの p で補正し直す
  5. rfull_block()   境界の比の配置ブートストラップ
既存の台本・結果は変えない（sel_eval_own の FULL_DIRS にこのプロセスの中だけで範囲 6 を足す。ファイルは書かない）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
CONF = HERE.parent                                        # scripts/conf
ROOT = CONF.parents[1]                                    # リポジトリの根
sys.path.insert(0, str(CONF))
import sel_eval as SE  # noqa: E402
import sel_eval_own as SO  # noqa: E402
import sel_stats as TA  # noqa: E402   （Newcombe・McNemar・Holm。原稿の表と同じ式。研究のコードの同名の関数と同じ計算）

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "revise_20261215" / "rv3_cube_cluster.json"
N_BOOT = 10000                     # ブートストラップの回数
SEED = 20261215                    # 乱数の種（この再計算の日付）
ALPHA = 0.05

# 条件の短い名前（原稿の表 1 と同じ） → 記録の置き場所の名前
SHORT = {"none": "naive", "delay": "ZEROSb5", "E10": "E10b5", "E20": "E20b5", "default": "E10Lb10", "beta1": "E44b1",
         "full": "E44b5", "grip": "H44b5", "arm": "R44b5", "H6": "E06b5"}

# Holm の補正の族（原稿の 3.4 節「同じ問いに答える比べ方の組ごと」）。
#   vs_none ：8 設定とガイダンスなし（表 5 の p。sel_eval_own.paired_block で 8 本に Holm をかけている）
#   within44：範囲 44 の中の比べ方 3 本（5.3 節の β=1・グリッパのみ・並進回転のみ − 重複区間全体）
#   H6      ：範囲 6 の確認の 3 本（ガイダンスなし・範囲 10・既定との差。付録と 6.3 節）
#   それ以外（範囲 10 と既定・範囲 20・遅延区間のみの差）は、原稿では区間だけで p を出していないので補正しない
FAMILIES = {
    "vs_none": [(f"{c}-none", c, "none") for c in ("delay", "E10", "E20", "default", "beta1", "full", "grip", "arm")],
    "within44": [("beta1-full", "beta1", "full"), ("grip-full", "grip", "full"), ("arm-full", "arm", "full")],
    "H6": [("H6-none", "H6", "none"), ("H6-E10", "H6", "E10"), ("H6-default", "H6", "default")],
    "unadjusted": [("E10-default", "E10", "default"), ("E10-E20", "E10", "E20"), ("E10-delay", "E10", "delay"),
                   ("default-E20", "default", "E20")],
}


# ------------------------------------------------------------------ 1. 読む

def load():
    """試行ごとの成否（真偽）と境界の跳び。対は 10 条件のすべてで記録が揃い監査を通った試行（同じ方策・種・色）。"""
    SO.FULL_DIRS["E06b5"] = ("SEL", "E06b5_measured")      # 範囲 6 の置き場所（e06_check_own.py と同じ）。メモリの中だけ
    names = tuple(SHORT.values())
    rows = SO.full_rows(names)
    keys = [k for k in rows if all(rows[k][nm]["state"] == "ok" for nm in names)]
    succ = {c: np.array([rows[k][nm]["success"] for k in keys], bool) for c, nm in SHORT.items()}
    seams = {c: [(rows[k][nm]["seam"], rows[k][nm]["else"]) for k in keys] for c, nm in SHORT.items()}
    layout = np.array([f"{k[1]}_{k[2]}" for k in keys])     # 配置 ＝ 種 × 色（5 方策を含む）
    seed = np.array([str(k[1]) for k in keys])               # 種（3 色 × 5 方策を含む）
    return keys, succ, seams, layout, seed


# ------------------------------------------------------------------ 2. 原稿の方法（試行を独立とみなす）

def iid_compare(y: np.ndarray, x: np.ndarray) -> dict:
    """y − x の対の差：Newcombe の 95% 区間と McNemar の正確検定（両側）。sel_eval_own.paired_block と同じ式。"""
    a11, a10, a01, a00 = int((y & x).sum()), int((y & ~x).sum()), int((~y & x).sum()), int((~y & ~x).sum())
    ci = TA.newcombe_pair(a11, a10, a01, a00)
    return {"diff_pt": 100.0 * (y.mean() - x.mean()), "ci95_pt": [100.0 * ci[0], 100.0 * ci[1]],
            "p": TA.exact_two_sided(a10, a01), "only_y": a10, "only_x": a01}


def check(succ) -> list:
    """試行を独立とみなした値が、原稿の出どころ（sel_eval_own.json・_e06.json）と一致するか。違う項目の一覧。"""
    own = json.loads((LIB / "sel_eval_own.json").read_text(encoding="utf-8"))["paired"]
    e06 = json.loads((LIB / "sel_eval_own_e06.json").read_text(encoding="utf-8"))
    ref = {f"{c}-none": own["vs_none"][c] for c in ("delay", "E10", "E20", "default", "beta1", "full", "grip", "arm")}
    ref.update({"beta1-full": own["within"]["beta1_minus_full"], "grip-full": own["within"]["grip_minus_full"],
                "arm-full": own["within"]["arm_minus_full"], "E10-default": own["within"]["E10_minus_default"],
                "E10-E20": own["within"]["E10_minus_E20"], "E10-delay": own["within"]["E10_minus_delay"],
                "H6-none": e06["vs_none"], "H6-E10": e06["vs_E10"], "H6-default": e06["vs_default"]})
    bad = []
    for fam in FAMILIES.values():
        for name, y, x in fam:
            if name not in ref:
                continue
            v = iid_compare(succ[y], succ[x])
            r = ref[name]
            if abs(v["diff_pt"] - r["diff_pt"]) > 1e-9 or abs(v["p"] - r["p"]) > 1e-12 or \
                    max(abs(a - b) for a, b in zip(v["ci95_pt"], r["ci95_pt"])) > 1e-9:
                bad.append(name)
    return bad


# ------------------------------------------------------------------ 3. 配置を単位にした 2 通り

def cluster_means(d: np.ndarray, unit: np.ndarray):
    """試行ごとの差 d を、単位（配置か種）ごとの平均にする。単位の大きさはどれも同じ（配置 5 試行、種 15 試行）。"""
    us = np.unique(unit)
    sizes = {int((unit == u).sum()) for u in us}
    if len(sizes) != 1:
        raise SystemExit(f"STOP: 単位の大きさが揃っていない {sizes}")
    return np.array([d[unit == u].mean() for u in us])


def cr_block(cm: np.ndarray, d: np.ndarray) -> dict:
    """配置に頑健な分散（CR1）：大きさの揃った単位では、差の平均の分散 ＝ 単位ごとの平均の分散 ÷ 単位の数。t（G − 1）を使う。
    design effect ＝（この分散）÷（試行を独立とみなした分散）。"""
    G = len(cm)
    m = float(cm.mean())
    se = float(cm.std(ddof=1) / np.sqrt(G))
    tq = float(stats.t.ppf(0.975, G - 1))
    p = float(2 * stats.t.sf(abs(m) / se, G - 1)) if se > 0 else (1.0 if m == 0 else 0.0)
    se_iid = float(d.std(ddof=1) / np.sqrt(len(d)))
    return {"diff_pt": 100 * m, "se_pt": 100 * se, "ci95_pt": [100 * (m - tq * se), 100 * (m + tq * se)], "p": p,
            "df": G - 1, "design_effect": (se / se_iid) ** 2 if se_iid > 0 else None}


def boot_block(cm: np.ndarray, draws: np.ndarray) -> dict:
    """配置を単位にしたブートストラップ：引き直した単位の平均の平均。百分位法の 95% 区間。
    p は区間の反転（0 を含まなくなる最小の両側の水準 ＝ 2 × min(割合(≤0), 割合(≥0))）。0 のときは 1/回数 未満と書く。"""
    bs = cm[draws].mean(axis=1) * 100
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = float(2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))
    return {"ci95_pt": [float(lo), float(hi)], "p": min(1.0, p), "p_is_below_resolution": p == 0.0,
            "p_used_for_holm": min(1.0, max(p, 1.0 / draws.shape[0]))}


def compare(succ, y, x, layout, seed, draws_l, draws_s) -> dict:
    d = succ[y].astype(float) - succ[x].astype(float)
    cm_l, cm_s = cluster_means(d, layout), cluster_means(d, seed)
    return {"iid": iid_compare(succ[y], succ[x]),
            "layout_cr": cr_block(cm_l, d), "layout_boot": boot_block(cm_l, draws_l),
            "seed_cr": cr_block(cm_s, d), "seed_boot": boot_block(cm_s, draws_s)}


def holm_family(res: dict, fam: list) -> None:
    """族の中で、3 通りの p（McNemar・配置の CR・配置のブートストラップ）それぞれに Holm をかけて書き足す。"""
    for key, getp in (("iid", lambda v: v["iid"]["p"]), ("layout_cr", lambda v: v["layout_cr"]["p"]),
                      ("layout_boot", lambda v: v["layout_boot"]["p_used_for_holm"])):
        h = TA.holm({name: getp(res[name]) for name, _, _ in fam})
        for name, _, _ in fam:
            res[name][key]["p_holm"] = h[name]["p_holm"]
            res[name][key]["rejected_holm"] = bool(h[name]["rejected"])


def verdicts(v: dict, adjusted: bool) -> dict:
    """結論の印：区間が 0 を含まないか、Holm の後に棄却されるか（族のあるものだけ）。"""
    def excl(ci):
        return bool(ci[0] > 0 or ci[1] < 0)
    out = {"ci_excludes0": {k: excl(v[k]["ci95_pt"]) for k in ("iid", "layout_cr", "layout_boot", "seed_cr", "seed_boot")}}
    if adjusted:
        out["holm_rejected"] = {k: v[k]["rejected_holm"] for k in ("iid", "layout_cr", "layout_boot")}
    ce = out["ci_excludes0"]
    out["ci_changed"] = ce["iid"] != ce["layout_cr"] or ce["iid"] != ce["layout_boot"]
    if adjusted:
        hr = out["holm_rejected"]
        out["holm_changed"] = hr["iid"] != hr["layout_cr"] or hr["iid"] != hr["layout_boot"]
    return out


# ------------------------------------------------------------------ 5. 境界の比

def rfull_block(seams, layout, draws_l) -> dict:
    """r_full（境界の跳びの 90 パーセンタイル ÷ それ以外の 90 パーセンタイル、300 試行をまとめる）の配置ブートストラップ。
    速くするため、配置ごとに 5 試行の跳びを先につなげておき、引いた配置の分だけつなぐ。"""
    us = np.unique(layout)
    out = {}
    for c, per in seams.items():
        point = SE.pooled_ratio(per)
        sb = [np.concatenate([per[i][0] for i in np.where(layout == u)[0]]) for u in us]
        rb = [np.concatenate([per[i][1] for i in np.where(layout == u)[0]]) for u in us]
        bs = np.empty(draws_l.shape[0])
        for j, idx in enumerate(draws_l):
            b = np.concatenate([sb[i] for i in idx])
            r = np.concatenate([rb[i] for i in idx])
            bs[j] = np.percentile(b, 90) / np.percentile(r, 90)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[c] = {"rfull": point, "layout_boot_ci95": [float(lo), float(hi)], "p_le_1.10": float(np.mean(bs <= SE.CUT)),
                  "meets_bound_point": point <= SE.CUT}
    return out


# ------------------------------------------------------------------ 本体

def main() -> int:
    t0 = time.time()
    keys, succ, seams, layout, seed = load()
    print(f"pairs {len(keys)}  layouts {len(np.unique(layout))}  seeds {len(np.unique(seed))}  ({time.time() - t0:.0f} s)", flush=True)
    if len(keys) != 300:
        raise SystemExit(f"STOP: 対が 300 でない（{len(keys)}）")
    bad = check(succ)
    if bad:
        raise SystemExit("STOP: 試行を独立とみなした値が sel_eval_own(_e06).json と違う: " + ", ".join(bad))
    print("check vs sel_eval_own.json / _e06.json: ok", flush=True)
    rng = np.random.default_rng(SEED)
    G_l, G_s = len(np.unique(layout)), len(np.unique(seed))
    draws_l = rng.integers(0, G_l, size=(N_BOOT, G_l))      # 全部の比べ方で同じ引き直しを使う
    draws_s = rng.integers(0, G_s, size=(N_BOOT, G_s))
    res = {}
    for fam_name, fam in FAMILIES.items():
        for name, y, x in fam:
            res[name] = compare(succ, y, x, layout, seed, draws_l, draws_s)
            res[name]["family"] = fam_name
        if fam_name != "unadjusted":
            holm_family(res, fam)
    for name, v in res.items():
        v["verdict"] = verdicts(v, v["family"] != "unadjusted")
    rf = rfull_block(seams, layout, rng.integers(0, G_l, size=(N_BOOT, G_l)))
    out = {"script": "rtc_exp/scripts/conf/revise/rv3_cube_cluster.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "n_boot": N_BOOT, "seed": SEED, "pairs": len(keys), "n_layouts": G_l, "n_seeds": G_s,
           "units": {"layout": "種 × 標的の色（60）。1 つの配置に 5 方策の試行", "seed": "種（20）。3 色 × 5 方策の試行（参考）"},
           "methods": {"iid": "原稿の方法：Newcombe の 95% 区間、McNemar の正確検定（試行を独立とみなす）",
                       "layout_cr": "配置に頑健な分散（CR1）。差の平均 ± t(59) × SE、SE ＝ 配置ごとの平均の標準偏差 ÷ √60",
                       "layout_boot": f"配置を単位にしたブートストラップ（{N_BOOT} 回、百分位法）。p は区間の反転",
                       "seed_cr / seed_boot": "種を単位にした同じ計算（参考）"},
           "families": {k: [n for n, _, _ in v] for k, v in FAMILIES.items()},
           "rates": {c: float(succ[c].mean()) for c in SHORT}, "comparisons": res, "rfull": rf}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    report(out)
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")
    return 0


def report(out: dict) -> None:
    f = lambda ci: f"[{ci[0]:+.1f}, {ci[1]:+.1f}]"  # noqa: E731
    print("name          diff  | iid CI  p  holm | layout CR CI  p  holm | layout boot CI  p  holm | deff | seed CR CI | changed")
    for name, v in out["comparisons"].items():
        i, c, b, s = v["iid"], v["layout_cr"], v["layout_boot"], v["seed_cr"]
        hh = lambda x: f"{x.get('p_holm', float('nan')):.2g}"  # noqa: E731
        print(f"{name:12s} {i['diff_pt']:+5.1f} | {f(i['ci95_pt'])} {i['p']:.2g} {hh(i)} | {f(c['ci95_pt'])} {c['p']:.2g} {hh(c)} | "
              f"{f(b['ci95_pt'])} {b['p']:.2g} {hh(b)} | {c['design_effect']:.2f} | {f(s['ci95_pt'])} | "
              f"ci {v['verdict']['ci_changed']} holm {v['verdict'].get('holm_changed')}")
    for c, v in out["rfull"].items():
        print(f"  rfull {c:8s} {v['rfull']:.3f}  [{v['layout_boot_ci95'][0]:.3f}, {v['layout_boot_ci95'][1]:.3f}]  P(<=1.10) {v['p_le_1.10']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
