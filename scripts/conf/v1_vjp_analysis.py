"""RTC の原論文のヤコビアン（方策を通したベクトル・ヤコビアン積、VJP）で測った追従度を、J = I（LeRobot の実装と同じ計算）の値と比べる。

読む記録：outputs/libero/m1vjp_open_*（ベクトル・ヤコビアン積での再生）と m1_open_*（J = I でのガイダンスなしの記録の再生）。
同じ試行の組だけで比べる。計算には m1_analysis.py の関数（load_dir・collect・select_at・spearman・flips）を使う。
出力 outputs/libero/v1_vjp_analysis.json（キー vjp・identity が VJP と J = I の値）：
  (a) 15 候補（と 8 設定）の κ_exec（arm・grip・max）と記録による境界の比の、J = I と VJP の Spearman の順位相関と、順の入れ替わった組
  (b) 上限 1.10 での選定（VJP の記録による境界の比が 1.10 以下で、VJP の κ_exec^max が最小）を 8 設定と 15 候補で求め、J = I の選定と比べる。
      境目 1.05〜1.20 での選定も出す
  (c) 参考：8 設定で、κ_exec と J = I のフルロールアウトの成功率の低下（s12_analysis.json）との順位相関

  python scripts\\conf\\v1_vjp_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1_analysis as M  # noqa: E402

LIB = M.LIB
OUT = LIB / "v1_vjp_analysis.json"
VJP_DIRS = {"pi05": "m1vjp_open_pi05_7000", "sv": "m1vjp_open_sv_3000"}
KEYS = ("exec_arm", "exec_grip", "exec_max")


def drops(model: str) -> dict:
    """8 設定の成功率の低下（ポイント）を返す（J = I のフルロールアウトの運搬課題で 8 設定がそろった組。s12_analysis.json の vs_naive_pick）。"""
    j = json.loads((LIB / "s12_analysis.json").read_text(encoding="utf-8"))
    v = j["blocks"][model]["vs_naive_pick"]
    return {c: -float(v[c]["diff_pt"]) for c in M.FULL_CONDS if c in v}


def block(model: str) -> dict | None:
    dv, di = LIB / VJP_DIRS[model], LIB / M.OPEN_DIRS[model]
    if not dv.exists():
        return None
    hv, iv = M.load_dir(dv)
    hi, ii = M.load_dir(di)
    # vjp_header.json（実行の設定の記録）も *.json なので load_dir が試行として読む。試行の記録（stem のあるもの）だけ残す
    iv = [x for x in iv if "stem" in x[0]]
    ii = [x for x in ii if "stem" in x[0]]
    conds = hv["conds"]
    done_v = {m["stem"] for m, _, _ in iv}
    ii = [x for x in ii if x[0]["stem"] in done_v]          # VJP の再生が途中までのときも、同じ試行の組で比べる
    mv, rv, nv = M.collect(iv, conds)
    mi, ri, ni = M.collect(ii, hi["conds"])
    out = {"vjp_dir": dv.name, "identity_dir": di.name, "n_trials": len(iv), "n_points_vjp": nv, "n_points_identity": ni,
           "replay_identical": sum(bool(m.get("replay_identical_eef")) for m, _, _ in iv),
           "vjp": {c: {k: mv[c]["all"][k] for k in KEYS} | {"replay_ratio": rv[c]["ratio"]} for c in conds},
           "identity": {c: {k: mi[c]["all"][k] for k in KEYS} | {"replay_ratio": ri[c]["ratio"]} for c in conds}}
    # (a) J = I と VJP の順位の一致
    out["a"] = {}
    for k in KEYS + ("replay_ratio",):
        xs = [out["identity"][c][k] for c in conds]
        ys = [out["vjp"][c][k] for c in conds]
        out["a"][k] = {"spearman_15": M.spearman(xs, ys), "flips_15": M.flips(conds, xs, ys)}
        e8 = [c for c in conds if c in M.FULL_CONDS]
        out["a"][k]["spearman_8"] = M.spearman([out["identity"][c][k] for c in e8], [out["vjp"][c][k] for c in e8])
    # (b) 上限 1.10 での選定と、境目を動かしたときの選定
    e8 = [c for c in conds if c in M.FULL_CONDS]
    out["b"] = {}
    for name, cs in (("8", e8), ("15", conds)):
        cv, sv_ = M.select_at(cs, mv, rv, M.RATIO_CUT)
        ci, si = M.select_at(cs, mi, ri, M.RATIO_CUT)
        out["b"][name] = {"vjp_within_bound": cv, "vjp_select": sv_, "identity_within_bound": ci, "identity_select": si,
                          "same_max": sv_["exec_max"] == si["exec_max"]}
    out["b"]["sweep_vjp_15"] = {f"{cut:.2f}": M.select_at(conds, mv, rv, cut)[1]["exec_max"] for cut in M.CUTS}
    out["b"]["sweep_identity_15"] = {f"{cut:.2f}": M.select_at(conds, mi, ri, cut)[1]["exec_max"] for cut in M.CUTS}
    # (c) 参考：J = I のフルロールアウトの成功率の低下との順位相関
    dr = drops(model)
    names = [c for c in e8 if c in dr]
    out["c"] = {k: {"vjp": M.spearman([out["vjp"][c][k] for c in names], [dr[c] for c in names]),
                    "identity": M.spearman([out["identity"][c][k] for c in names], [dr[c] for c in names])} for k in KEYS}
    out["c"]["drops_pt"] = dr
    return out


def main() -> int:
    res = {"script": "scripts/conf/v1_vjp_analysis.py", "plan": "docs/計画_原論文のヤコビアンでの追従度_20261129.md",
           "blocks": {m: block(m) for m in VJP_DIRS}}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    for m, b in res["blocks"].items():
        if b is None:
            print(m, "no data")
            continue
        print(f"== {m}: trials {b['n_trials']}, points vjp {b['n_points_vjp']} / identity {b['n_points_identity']}, replay identical {b['replay_identical']}")
        for k, v in b["a"].items():
            print(f"  (a) {k}: spearman 15 = {v['spearman_15']:.3f}, 8 = {v['spearman_8']:.3f}, flips {len(v['flips_15'])}")
        for n in ("8", "15"):
            x = b["b"][n]
            print(f"  (b) {n}: vjp select {x['vjp_select']['exec_max']} / identity {x['identity_select']['exec_max']} same={x['same_max']}")
        for k in KEYS:
            print(f"  (c) {k}: vjp {b['c'][k]['vjp']:.3f} / identity {b['c'][k]['identity']:.3f}")
    print("saved", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
