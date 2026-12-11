"""参照チャンク（同じ観測と雑音から作ったガイダンスなしのチャンク）を使い、分岐点 B1 の後でグリッパを開く計画がガイダンスで抑えられたかを調べる。

参照チャンクは、分岐ロールアウト（E44b5）の各推論で同じ観測・同じ初期雑音から生成したもの（実行はしない）。置き場所は、別の操作課題が
outputs/conf/eval/MAIN/<モデル>/E44b5_NAT_SH、LIBERO が outputs/libero/famM_SH・famM_sec_SH。1 s は別の操作課題で 10 ステップ、LIBERO で 20 ステップ。
グリッパは action[:, 6] < 0 が開く。
ほかのスクリプトが使う関数：opens（最初の rows ステップのうちグリッパを開くステップの数）、proj（追従度：dims の成分について、区間のステップで足した変位
Σ(g − u) を Σ(p − u) の向きへ射影した係数。g はガイダンスあり、u は参照チャンク、p は時刻をそろえた前チャンク）、measures、describe、lib_rows。

対は空把持の組（別の操作課題は R の 5 方策、LIBERO は famM_confirm.empty_rows）で、記録が元の実行と一致しない対は除く。
LIBERO では、n* で閉じたままの対と開いた対で、成功を失った（基準ロールアウトは成功し、分岐ロールアウトは失敗した）割合を比べる（2 設定を層にした CMH 検定）。
別の操作課題では、基準ロールアウトが成功した対のうち、成功を失った対と保った対で lock_s を比べる（Mann–Whitney の片側検定）。
2 つの p を Holm 法で調整し、outputs/conf/eval/MAIN/s2_analysis.json に書く。

  python scripts\\conf\\s2_analysis.py --counts-only   対と除外の数だけ（成否は出さない）
  python scripts\\conf\\s2_analysis.py"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import famM_confirm as FM  # noqa: E402
import main_analysis as MA  # noqa: E402

R_MODELS = tuple(f"confR{s}hv2" for s in range(1000, 1005))
OWN = {"orig": "E44b5_NAT", "sh": "E44b5_NAT_SH", "rows": 10, "s": 6, "hz": 10.0, "rot": (5,)}
LIB = {"famM": {"level": "E44b5", "s": 6}, "famM_sec": {"level": "E88b5", "s": 12}}
LIB_ROWS, LIB_HZ, LIB_ROT = 20, 20.0, (3, 4, 5)
STATE_KEYS = ("eef", "grip_q", "obj_pos", "pad_l", "pad_r", "grasp", "action")    # 記録が一致するかを比べる欄（branch_libero.same_all と同じ）
ALPHA = 0.05


def opens(c, rows) -> int:
    return int((np.asarray(c)[:rows, 6] < 0).sum())


def proj(g, u, p, dims) -> float:
    v = p[:, dims].sum(0) - u[:, dims].sum(0)
    return float(np.dot(g[:, dims].sum(0) - u[:, dims].sum(0), v) / max(np.dot(v, v), 1e-12))


def measures(post, shadow, k_obs, b1, rows, s, hz, rot) -> dict:
    """推論ごとのチャンク（ガイダンスあり post・参照チャンク shadow。第 1 軸が推論の番号）から次を求める。
    n*：b1 以後で、参照チャンクが最初の 1 s の半分以上でグリッパを開く最初の推論（delay_s は b1 からの遅れ）。
    held：n* のガイダンスありのチャンクが閉じたまま（開くステップが半分未満）か。
    lock_s：n* から「参照チャンクは開く・ガイダンスありは閉じたまま」が続いた推論の数 × s ／ hz（秒）。
    pull_*：n* での前チャンクへの追従度（proj。並進 xyz と回転 rot、0〜1 s と 1〜2 s）。"""
    idx = [i for i in range(b1, len(post)) if np.isfinite(shadow[i]).all()]
    ns = next((i for i in idx if opens(shadow[i], rows) >= rows / 2), None)
    if ns is None:
        return {"n_star": None, "n_rtc": len(idx)}
    held = opens(post[ns], rows) < rows / 2
    lock = 0
    if held:
        for i in range(ns, len(post)):
            if not (np.isfinite(shadow[i]).all() and opens(shadow[i], rows) >= rows / 2 and opens(post[i], rows) < rows / 2):
                break
            lock += 1
    g, u = post[ns].astype(float), shadow[ns].astype(float)
    sh = int(k_obs[ns] - k_obs[ns - 1])
    p = post[ns - 1].astype(float)
    pl = {}
    for nm, a, b in (("0_1s", 0, rows), ("1_2s", rows, 2 * rows)):
        if sh + b <= len(p):
            pl[f"pull_xyz_{nm}"] = proj(g[a:b], u[a:b], p[sh + a:sh + b], [0, 1, 2])
            pl[f"pull_rot_{nm}"] = proj(g[a:b], u[a:b], p[sh + a:sh + b], list(rot))
    return {"n_star": int(ns), "delay_s": (int(k_obs[ns]) - int(k_obs[b1])) / hz, "held": bool(held), "lock_s": lock * s / hz,
            "u_open": opens(u, rows), "g_open": opens(g, rows), **pl}


# ------------------------------------------------------------------ 別の操作課題

def own_rows():
    S = MA.load_scores("MAIN")
    ps, excl = MA.pairs(S, R_MODELS, OWN["orig"])
    out, drop = [], {"sh_missing": 0, "not_identical": 0, "no_n_star": 0}
    held_rows = []
    for p in ps:
        model, seed, tgt = p["key"]
        typ = MA.classify("MAIN", model, "naive_NAT", seed, tgt)
        if typ not in MA.EMPTY_TYPES + MA.HELD_TYPES:
            continue
        d = MA.EVAL / "MAIN" / model / OWN["sh"]
        j, c = d / f"{seed}_{tgt}.json", d / f"{seed}_{tgt}_chunks.npz"
        if not j.exists() or not c.exists():
            drop["sh_missing"] += 1
            continue
        m = json.loads(j.read_text(encoding="utf-8"))
        chk = m.get("shadow_check") or {}
        if not (chk.get("naive_rerun_identical") and chk.get("arm_identical_to_orig")):
            drop["not_identical"] += 1
            continue
        z = np.load(c)
        b1 = int(m["branch"]["branch_at"])
        if typ in MA.HELD_TYPES:                                  # 目標を握った類型（記述）：B1 から 3 s（5 推論）の各推論の、最初の 1 s の高さの指令の和
            idx = [i for i in range(b1, min(b1 + 5, len(z["post"]))) if np.isfinite(z["shadow_post"][i]).all()]
            held_rows.append({"key": list(p["key"]), "naive": p["y0"], "arm": p["y1"],
                              "dz_u": [float(z["shadow_post"][i][:OWN["rows"], 2].sum()) for i in idx],
                              "dz_g": [float(z["post"][i][:OWN["rows"], 2].sum()) for i in idx]})
            continue
        r = measures(z["post"], z["shadow_post"], z["k_obs"], b1, OWN["rows"], OWN["s"], OWN["hz"], OWN["rot"])
        if r["n_star"] is None:
            drop["no_n_star"] += 1
            continue
        out.append({"key": list(p["key"]), "naive": p["y0"], "arm": p["y1"], **r})
    return out, drop, held_rows


# ------------------------------------------------------------------ LIBERO

def same_all(a_path: Path, b_path: Path):
    if not a_path.is_file() or not b_path.is_file():
        return False
    with np.load(a_path) as a, np.load(b_path) as b:
        return all(k in a.files and k in b.files and a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in STATE_KEYS)


def lib_rows(exp):
    cfg = LIB[exp]
    lv = cfg["level"]
    stems, _ = FM.empty_rows(exp)
    d0, d1 = FM.OUT / exp, FM.OUT / f"{exp}_SH"
    out, drop = [], {"sh_missing": 0, "not_identical": 0, "no_n_star": 0}
    for st in sorted(stems):
        aj, tp = d1 / f"{lv}_B1" / f"{st}.json", d1 / f"{lv}_B1" / f"{st}_tape.npz"
        if not aj.exists() or not tp.exists():
            drop["sh_missing"] += 1
            continue
        a = FM.F.read_json(aj)
        if not (a.get("prefix_identical") and same_all(d0 / "front" / f"{st}.npz", d1 / "front" / f"{st}.npz")
                and same_all(d0 / f"{lv}_B1" / f"{st}.npz", d1 / f"{lv}_B1" / f"{st}.npz")):
            drop["not_identical"] += 1
            continue
        z = np.load(tp)
        r = measures(z["post"], z["shadow_post"], z["k_obs"], int(a["branch_at"]), LIB_ROWS, cfg["s"], LIB_HZ, LIB_ROT)
        if r["n_star"] is None:
            drop["no_n_star"] += 1
            continue
        fr = FM.F.read_json(d0 / "front" / f"{st}.json")
        a0 = FM.F.read_json(d0 / f"{lv}_B1" / f"{st}.json")
        out.append({"stem": st, "naive": bool(fr["success"]), "arm": bool(a0["success"]), **r})
    return out, drop


# ------------------------------------------------------------------ 集計

def describe(rows) -> dict:
    keys = [k for k in ("delay_s", "lock_s", "pull_xyz_0_1s", "pull_xyz_1_2s", "pull_rot_0_1s", "pull_rot_1_2s") if any(k in r for r in rows)]
    q = {k: [float(x) for x in np.nanpercentile([r.get(k, np.nan) for r in rows], [25, 50, 75])] for k in keys}
    return {"n": len(rows), "held_share": float(np.mean([r["held"] for r in rows])) if rows else None,
            "n_star_at_b1_share": float(np.mean([r["delay_s"] == 0 for r in rows])) if rows else None, "quartiles": q}


def cells(rows):
    from statsmodels.stats.proportion import proportion_confint
    ok = [r for r in rows if r["naive"]]
    out = {}
    for nm, sel in (("held", True), ("opens", False)):
        rr = [r for r in ok if r["held"] == sel]
        lost = sum(not r["arm"] for r in rr)
        lo, hi = proportion_confint(lost, len(rr), method="wilson") if rr else (None, None)
        out[nm] = {"naive_ok": len(rr), "lost": lost, "rate": lost / len(rr) if rr else None, "wilson95": [lo, hi]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts-only", action="store_true")
    a = ap.parse_args()
    from scipy.stats import fisher_exact, mannwhitneyu
    from statsmodels.stats.contingency_tables import StratifiedTable
    own, own_drop, held = own_rows()
    lib = {exp: lib_rows(exp) for exp in LIB}
    res = {"script": "s2_analysis.py", "own": {"pairs": len(own), "excluded": own_drop, "held_type_pairs": len(held)},
           "libero": {exp: {"pairs": len(r), "excluded": dr} for exp, (r, dr) in lib.items()}}
    if a.counts_only:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0
    # LIBERO（出力の S2a）：n* で閉じたままの対と開いた対で、成功を失った割合を比べる（2 設定を層にした CMH 検定）
    tables = []
    for exp, (rows, _) in lib.items():
        c = cells(rows)
        t = np.array([[c["held"]["lost"], c["held"]["naive_ok"] - c["held"]["lost"]],
                      [c["opens"]["lost"], c["opens"]["naive_ok"] - c["opens"]["lost"]]])
        res["libero"][exp].update(cells=c, describe=describe(rows),
                                  fisher_p=float(fisher_exact(t)[1]) if t.sum(1).min() > 0 else None)
        if t.sum(1).min() > 0:
            tables.append(t)
    held_ok = sum(res["libero"][e]["cells"]["held"]["naive_ok"] for e in LIB)
    open_ok = sum(res["libero"][e]["cells"]["opens"]["naive_ok"] for e in LIB)
    s2a = {"held_naive_ok": held_ok, "opens_naive_ok": open_ok}
    if held_ok < FM.MIN_CELL or open_ok < FM.MIN_CELL or not tables:
        s2a.update(p=None, verdict="判定不能")
    else:
        st = StratifiedTable(tables)
        s2a.update(p=float(st.test_null_odds(correction=True).pvalue), mh_odds_ratio=float(st.oddsratio_pooled))
    # 別の操作課題（出力の S2b）：基準ロールアウトが成功した対のうち、成功を失った対と保った対で lock_s を比べる（Mann–Whitney の片側検定）
    ok = [r for r in own if r["naive"]]
    lost, kept = [r["lock_s"] for r in ok if not r["arm"]], [r["lock_s"] for r in ok if r["arm"]]
    s2b = {"lost_n": len(lost), "kept_n": len(kept),
           "lock_s_median_lost_kept": [float(np.median(lost)) if lost else None, float(np.median(kept)) if kept else None],
           "lock_s_mean_lost_kept": [float(np.mean(lost)) if lost else None, float(np.mean(kept)) if kept else None],
           "p": float(mannwhitneyu(lost, kept, alternative="greater").pvalue) if lost and kept else None}
    res["own"].update(describe=describe(own), cells=cells(own), S2b=s2b)
    mu = [float(np.mean(r["dz_u"])) for r in held if r["dz_u"]]
    mg = [float(np.mean(r["dz_g"])) for r in held if r["dz_g"]]
    res["own"]["held_type_dz_1s_median_u_g"] = [float(np.median(mu)) if mu else None, float(np.median(mg)) if mg else None]
    ps = {k: v["p"] for k, v in (("S2a", s2a), ("S2b", s2b)) if v["p"] is not None}
    rej = MA.holm(ps, ALPHA) if len(ps) == 2 else {}
    s2a["verdict"] = s2a.get("verdict") or ("支持" if rej.get("S2a") and s2a["mh_odds_ratio"] > 1 else
                                            "支持されない（逆向き）" if rej.get("S2a") else "支持されない")
    s2b["verdict"] = ("支持" if rej.get("S2b") else "支持されない") if s2b["p"] is not None else "判定不能"
    res["family_S2"] = {"S2a": s2a, "S2b": s2b, "holm_0.05": rej}
    (MA.EVAL / "MAIN" / "s2_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                                                       encoding="utf-8", newline="\n")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
