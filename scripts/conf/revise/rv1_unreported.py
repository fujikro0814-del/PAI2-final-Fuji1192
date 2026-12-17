"""再計算 R1 の手順 5：立方体の課題で、原稿と同じ 300 の対（5 方策 × 20 種 × 3 色、実測の遅れ、s = 8）で全試行を回したのに、
原稿に載っていない設定の成績を集める（2026-12-15）。

目的
  原稿の 8 設定と範囲 6（E06）のほかに、同じ初期状態で回したフルロールアウトがある。成功率（60 s 以内）、ガイダンスなしとの対の差、
  フルロールアウトの境界の比 r_full を、原稿の表と同じ式（sel_eval_own.py の measure・seams、sel_eval.pooled_ratio、
  sel_stats.py の Newcombe の区間と McNemar の正確検定）で出す。
  記録の再生（SEL/<方策>/sample）の 15 候補にこれらの設定は入っていないので、κ と r_rec は出せない（出せないことを書く）。
対象（outputs/conf/eval 以下）
  T44b5（S7、並進だけ範囲 44）、Q44b5（S7、回転だけ範囲 44）、E44b5_vjp_mask（MAIN、元の定式のヤコビアン〔ベクトル・ヤコビアン積〕
  ＋詰め物のマスクでの Full）、SW_N・SW_P（SW1、状態に応じた ZEROSb5／E10b5 の切り替えの規則）。
  照合用に原稿にある E44b5（Full）・E06b5（範囲 6）・E10b5 も同じ式で出す。
  対ではない別の形の実験（MAIN の *_NAT〔固定の遅れの分岐〕、*_P1off〔誘発の分岐〕、S7 の 6 試行の再現の確かめ）は数えない。
入力（読むだけ）
  outputs/conf/eval/{MAIN,S7,SEL,SW1}/<方策>/<条件>/*.json・*.npz・*_rt.json、S7/s7_analysis.json、SW1/sw1_analysis.json、
  outputs/libero/sel_eval_own.json（ガイダンスなしの率・r_full の照合）
出力
  outputs/libero/revise_20261215/rv1_unreported.json
動かし方（リポジトリの根で、解析の環境の python を使う）
  python scripts\\conf\\revise\\rv1_unreported.py
読む順：rows_of()（試行ごとの成否と継ぎ目）→ compare()（ガイダンスなしとの対）→ main()。既存のファイルは何も変えない。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                 # scripts/conf/revise
CONF = HERE.parent                                     # scripts/conf
ROOT = CONF.parents[1]                                 # リポジトリの根
sys.path.insert(0, str(CONF))
import sel_eval as SE          # noqa: E402  pooled_ratio（境界の比）
import sel_eval_own as SO      # noqa: E402  measure（成否・監査・継ぎ目）、MODELS・SEEDS・COLORS
import sel_stats as TA         # noqa: E402  newcombe_pair・exact_two_sided（研究のコードの同名の関数と同じ計算）

EVAL = ROOT / "outputs" / "conf" / "eval"
OUT = ROOT / "outputs" / "libero" / "revise_20261215" / "rv1_unreported.json"
OWN = ROOT / "outputs" / "libero" / "sel_eval_own.json"
# 名前: (実験, 条件のフォルダ, 説明, 原稿にあるか)
ARMS = {
    "naive": ("MAIN", "naive_measured", "ガイダンスなし", True),
    "T44b5": ("S7", "T44b5_measured", "並進だけ範囲 44（回転・グリッパは遅延区間だけ）、指数、β=5", False),
    "Q44b5": ("S7", "Q44b5_measured", "回転だけ範囲 44（並進・グリッパは遅延区間だけ）、指数、β=5", False),
    "E44b5_vjp_mask": ("MAIN", "E44b5_vjp_mask_measured", "Full（範囲 44、指数、β=5）を元の定式のヤコビアン（VJP）＋詰め物のマスクで", False),
    "SW_N": ("SW1", "SW_N_measured", "切り替えの規則 N（閉の予定が先頭 16 行にあれば ZEROSb5、それ以外 E10b5）", False),
    "SW_P": ("SW1", "SW_P_measured", "切り替えの規則 P（閉の予定が残りのどこかにあれば ZEROSb5、それ以外 E10b5）", False),
    "E44b5": ("MAIN", "E44b5_measured", "Full（照合用、原稿にある）", True),
    "E10b5": ("MAIN", "E10b5_measured", "範囲 10（照合用、原稿にある）", True),
    "E06b5": ("SEL", "E06b5_measured", "範囲 6（照合用、原稿にある）", True),
}


def rows_of(name: str) -> dict:
    exp, cond, _, _ = ARMS[name]
    out = {}
    for m in SO.MODELS:
        for s in SO.SEEDS:
            for t in SO.COLORS:
                out[(m, s, t)] = SO.measure(EVAL / exp / m / cond, s, t)
    return out


def mtime_range(name: str):
    exp, cond, _, _ = ARMS[name]
    ts = [p.stat().st_mtime for m in SO.MODELS for p in (EVAL / exp / m / cond).glob("*_rt.json")]
    f = lambda x: dt.datetime.fromtimestamp(x).strftime("%Y-%m-%d %H:%M")   # noqa: E731
    return [f(min(ts)), f(max(ts))] if ts else None


def lag_dist(name: str):
    """そのフルロールアウトで実際に引き継いだ行（k_act − k_obs、最初の推論は除く）の分布。"""
    exp, cond, _, _ = ARMS[name]
    lag = []
    for m in SO.MODELS:
        for p in (EVAL / exp / m / cond).glob("*_rt.json"):
            for e in json.loads(p.read_text(encoding="utf-8"))["runtime"]["inference"]:
                if e.get("k_act") is not None and int(e["offset"]) != 0:
                    lag.append(int(e["k_act"]) - int(e["k_obs"]))
    v, c = np.unique(lag, return_counts=True)
    return {int(a): round(float(b) / len(lag), 4) for a, b in zip(v, c)}


def compare(base: dict, arm: dict) -> dict:
    """ガイダンスなしとの対（両方の記録が揃い監査を通った初期状態）：率、差（arm − なし）、Newcombe の 95% 区間、McNemar の正確検定。"""
    keys = [k for k in base if base[k]["state"] == "ok" and arm[k]["state"] == "ok"]
    x = np.array([base[k]["success"] for k in keys], bool)
    y = np.array([arm[k]["success"] for k in keys], bool)
    a11, a10, a01, a00 = int((y & x).sum()), int((y & ~x).sum()), int((~y & x).sum()), int((~y & ~x).sum())
    ci = TA.newcombe_pair(a11, a10, a01, a00)
    return {"n_pairs": len(keys), "rate_none": float(x.mean()), "rate": float(y.mean()), "diff_pt": 100.0 * (y.mean() - x.mean()),
            "ci95_pt": [100.0 * ci[0], 100.0 * ci[1]], "only_arm": a10, "only_none": a01, "p_mcnemar": TA.exact_two_sided(a10, a01)}


def main() -> int:
    t0 = time.time()
    if OUT.exists():
        raise SystemExit(f"STOP: {OUT} が既にある（上書きしない）")
    rows = {nm: rows_of(nm) for nm in ARMS}
    own = json.loads(OWN.read_text(encoding="utf-8"))
    res = {"script": "rtc_exp/scripts/conf/revise/rv1_unreported.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "success_window_s": SO.WINDOW_S, "arms": {}}
    for nm, (exp, cond, desc, in_paper) in ARMS.items():
        r = rows[nm]
        ok = [k for k in r if r[k]["state"] == "ok"]
        per = [(r[k]["seam"], r[k]["else"]) for k in ok]
        sm, el = np.concatenate([p[0] for p in per]), np.concatenate([p[1] for p in per])
        blk = {"dir": f"{exp}/<方策>/{cond}", "desc": desc, "in_paper": in_paper,
               "counts": {st: sum(r[k]["state"] == st for k in r) for st in ("ok", "missing", "audit")},
               "success_k": int(sum(r[k]["success"] for k in ok)), "n_ok": len(ok),
               "rate": float(np.mean([r[k]["success"] for k in ok])),
               "rfull": SE.pooled_ratio(per), "seam_p90": float(np.percentile(sm, 90)), "else_p90": float(np.percentile(el, 90)),
               "n_seams": int(sm.size), "files_mtime": mtime_range(nm), "lag_dist": lag_dist(nm),
               "replay_record": "なし（SEL/<方策>/sample の 15 候補に含まれない）" if not in_paper else "8 設定・15 候補は rv1_start_sens.json"}
        if nm != "naive":
            blk["vs_none"] = compare(rows["naive"], r)
        res["arms"][nm] = blk
        print(f"{nm:15s} ok {blk['n_ok']} succ {blk['success_k']} ({100 * blk['rate']:.1f}%)  rfull {blk['rfull']:.3f}  "
              + (f"diff {blk['vs_none']['diff_pt']:+.1f} [{blk['vs_none']['ci95_pt'][0]:+.1f}, {blk['vs_none']['ci95_pt'][1]:+.1f}] "
                 f"p {blk['vs_none']['p_mcnemar']:.2g}" if nm != "naive" else "") + f"  files {blk['files_mtime']}", flush=True)
    # 照合：原稿の数（sel_eval_own.json）と s7_analysis.json・sw1_analysis.json
    chk = {}
    tr = own["truth"]
    chk["naive_rate_vs_sel_eval_own"] = [res["arms"]["naive"]["rate"], tr["rate_naive"]]
    chk["naive_rfull_vs_sel_eval_own"] = [res["arms"]["naive"]["rfull"], tr["rfull_naive"]]
    chk["full_rfull_vs_sel_eval_own"] = [res["arms"]["E44b5"]["rfull"], tr["rfull"]["full"]]
    chk["E10_rfull_vs_sel_eval_own"] = [res["arms"]["E10b5"]["rfull"], tr["rfull"]["E10"]]
    s7 = json.loads((EVAL / "S7" / "s7_analysis.json").read_text(encoding="utf-8"))["describe"]
    for nm, arm in (("T44b5", "T"), ("Q44b5", "Q")):
        ref = s7["rate"][arm]["success"]
        chk[f"{nm}_vs_s7_analysis"] = {"success": [res["arms"][nm]["success_k"], res["arms"][nm]["n_ok"], ref["k"], ref["n"]],
                                       "seam_p90": [res["arms"][nm]["seam_p90"], s7["seam"][arm]["p90"]],
                                       "else_p90": [res["arms"][nm]["else_p90"], s7["seam"][arm]["else_p90"]]}
    sw = EVAL / "SW1" / "sw1_analysis.json"
    if sw.is_file():
        chk["sw1_analysis_top_keys"] = list(json.loads(sw.read_text(encoding="utf-8")).keys())
    res["checks"] = chk
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps(chk, ensure_ascii=False))
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
