"""ガイダンスなしの記録の再生から、候補の設定の実行区間の追従度と記録による境界の比を集計し、選定法が選ぶ設定を求める。

読む記録（libero/adherence_sample.py の出力。成否は読まない）：outputs/libero/m1_open_*（open：ガイダンスなしの記録の再生、15 候補）と
m1_closed_*（closed：各設定のフルロールアウトの記録の再生。前チャンク自体がガイダンス付き）。
追従度 κ ＝ Σ(g − u)(p − u) ÷ Σ(p − u)²（正規化の空間。g はガイダンス付き、u は同じ観測と雑音から作ったガイダンスなしのチャンク、
p は前チャンクの未実行部分。分母が 1e-12 以下の推論は除く）。設定ごとの値は推論の中央値。
区間：delay＝第 0〜3 ステップ（推論遅延の区間）、exec＝第 4〜9（実行区間）、first＝第 4。次元：arm＝並進・回転（0〜5）、grip＝グリッパ（6）。
exec_max は exec_arm と exec_grip の大きい方。pre／post は記録で最初にグリッパが閉じたステップより前／以降の推論（閉じない記録はすべて pre）。
記録による境界の比（並進、後処理の後の空間、全推論をまとめる）＝ ‖g[d] − p[d−1]‖ の 90 パーセンタイル ÷ 実行区間の中の隣り合うステップの差の
90 パーセンタイル（ガイダンスなし none は g の代わりに u）。
出力 outputs/libero/m1_analysis.json：A 分岐点の追従度（s11_posthoc_channels.json の indices）との順位相関、B フルロールアウトの境界の比
（s12_analysis.json、なければ s11_analysis.json）と上限 1.10 の判定の一致、C closed と open の比べ、D 開発用の 6 設定の成功率の低下
（同 targets）との順位相関、E 選定法（記録による比が 1.10 以下の設定のうち追従度が最小）の選ぶ設定、F 境目を 1.05〜1.20 で動かしたときの E と B。

  python scripts\\conf\\m1_analysis.py --selftest
  python scripts\\conf\\m1_analysis.py --counts    記録の数だけ数える
  python scripts\\conf\\m1_analysis.py             集計して json を書く
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "outputs" / "libero"
OUT = LIB / "m1_analysis.json"
D, S = 4, 6
WIN = {"delay": (0, 4), "exec": (4, 10), "first": (4, 5)}
DIMG = {"arm": [0, 1, 2, 3, 4, 5], "grip": [6]}
RATIO_CUT = 1.10
CUTS = tuple(round(1.05 + 0.01 * k, 2) for k in range(16))          # 境目の感度（F）で試す境目 1.05〜1.20（0.01 刻み）
SEL_KEYS = ("exec_arm", "exec_grip", "exec_max")
FULL_CONDS = ("ZEROSb5", "E10b5", "H44b5", "E10Lb10", "E44b1", "E44b5", "E20b5", "R44b5")
OPEN_DIRS = {"pi05": "m1_open_pi05_7000", "sv": "m1_open_sv_3000"}
CLOSED_PREFIX = {"pi05": "m1_closed_pi05_7000_", "sv": "m1_closed_sv_4000_"}
FULL_SEAM = {"pi05": ("s12_analysis.json", "s11_analysis.json"), "sv": ("s12_analysis.json", "s11_analysis.json")}


def kappa(g, u, p, win, dims):
    a, b = win
    gg, uu, pp = g[a:b, dims], u[a:b, dims], p[a:b, dims]
    ok = np.isfinite(gg).all(1) & np.isfinite(uu).all(1) & np.isfinite(pp).all(1)
    if not ok.any():
        return None
    num = float(((gg[ok] - uu[ok]) * (pp[ok] - uu[ok])).sum())
    den = float(((pp[ok] - uu[ok]) ** 2).sum())
    return num / den if den > 1e-12 else None


def first_close_k(rec_npz: Path) -> int | None:
    with np.load(rec_npz) as z:
        act = np.asarray(z["action"])
    idx = np.flatnonzero(act[:, -1] > 0)
    return int(idx[0]) if idx.size else None


def jumps(g_post, left_post):
    b = float(np.linalg.norm(g_post[D, :3] - left_post[D - 1, :3]))
    r = [float(np.linalg.norm(g_post[k + 1, :3] - g_post[k, :3])) for k in range(D, D + S - 1)]
    return b, r


def load_dir(d: Path):
    hdr = json.loads((d / "m1_header.json").read_text(encoding="utf-8"))
    rec_dir = Path(hdr["rec_dir"])
    items = []
    for js in sorted(d.glob("*.json")):
        if js.name == "m1_header.json":
            continue
        m = json.loads(js.read_text(encoding="utf-8"))
        if not m.get("n_points"):
            items.append((m, None, None))
            continue
        with np.load(d / f"{m['stem']}.npz") as z:
            arr = {k: z[k] for k in z.files}
        items.append((m, arr, first_close_k(rec_dir / f"{m['stem']}.npz")))
    return hdr, items


def collect(items, conds):
    """設定ごと・局面（all・pre・post）ごとの κ の中央値、設定ごとの記録による境界の比（none はガイダンスなし）、推論の数を返す。"""
    keys = [f"{w}_{dg}" for w in WIN for dg in DIMG]
    val = {c: {ph: {k: [] for k in keys} for ph in ("all", "pre", "post")} for c in conds}
    jb = {c: [] for c in ["none"] + list(conds)}
    jr = {c: [] for c in ["none"] + list(conds)}
    n_pts = 0
    for m, arr, kc in items:
        if arr is None:
            continue
        for pi in range(len(arr["points"])):
            n_pts += 1
            ph = "pre" if kc is None or int(arr["k_obs"][pi]) < kc else "post"
            p, u = arr["left_raw"][pi], arr["u_raw"][pi]
            for ci, c in enumerate(conds):
                g = arr["g_raw"][ci, pi]
                for w, win in WIN.items():
                    for dg, dims in DIMG.items():
                        v = kappa(g, u, p, win, dims)
                        if v is not None:
                            val[c]["all"][f"{w}_{dg}"].append(v)
                            val[c][ph][f"{w}_{dg}"].append(v)
                b, r = jumps(arr["g_post"][ci, pi], arr["left_post"][pi])
                if np.isfinite(b) and np.isfinite(r).all():
                    jb[c].append(b)
                    jr[c].extend(r)
            b, r = jumps(arr["u_post"][pi], arr["left_post"][pi])
            if np.isfinite(b) and np.isfinite(r).all():
                jb["none"].append(b)
                jr["none"].extend(r)
    med = {c: {ph: {k: (float(np.median(v)) if v else None) for k, v in val[c][ph].items()} | {"n": len(val[c][ph]["exec_arm"])}
               for ph in val[c]} for c in conds}
    for c in conds:
        for ph in med[c]:
            a_, g_ = med[c][ph]["exec_arm"], med[c][ph]["exec_grip"]
            med[c][ph]["exec_max"] = max(a_, g_) if a_ is not None and g_ is not None else None
    ratio = {c: {"p90_boundary": float(np.percentile(jb[c], 90)) if jb[c] else None,
                 "p90_rest": float(np.percentile(jr[c], 90)) if jr[c] else None} for c in jb}
    for c in ratio:
        r = ratio[c]
        r["ratio"] = r["p90_boundary"] / r["p90_rest"] if r["p90_boundary"] is not None and r["p90_rest"] else None
        r["removed"] = None if r["ratio"] is None else bool(r["ratio"] <= RATIO_CUT)
    return med, ratio, n_pts


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    rx, ry = x.argsort().argsort().astype(float), y.argsort().argsort().astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def flips(names, x, y):
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if (x[i] - x[j]) * (y[i] - y[j]) < 0:
                out.append([names[i], names[j]])
    return out


def seam_of(blk: dict) -> dict:
    """フルロールアウトの解析の出力（blocks.<方策>）から、チャンク境界の表を取り出す（s11_analysis.json は seam.seam、s12_analysis.json は trial.seam）。"""
    return blk.get("seam", {}).get("seam", {}) or blk.get("trial", {}).get("seam", {})


def full_seam(model):
    for fn in FULL_SEAM[model]:
        p = LIB / fn
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            s = seam_of(j.get("blocks", {}).get(model, {}))
            if s:
                return fn, {c: (v["cmd_trans"]["p90"] / v["cmd_trans"]["rest_p90"]) if v["cmd_trans"]["p90"] else None for c, v in s.items()}
    return None, {}


def model_block(model: str) -> dict | None:
    od = LIB / OPEN_DIRS[model]
    if not od.exists():
        return None
    hdr, items = load_dir(od)
    conds = hdr["conds"]
    med, ratio, n_pts = collect(items, conds)
    out = {"open_dir": od.name, "conds": conds, "n_trials": len(items), "n_points": n_pts,
           "replay_identical": sum(bool(m.get("replay_identical_eef")) for m, _, _ in items), "open": med, "open_ratio": ratio}
    post = json.loads((LIB / "s11_posthoc_channels.json").read_text(encoding="utf-8"))
    bp = post["indices"][model]
    base = [c for c in conds if c in bp]
    out["A"] = {}
    for ph in ("all", "pre", "post"):
        for key in ("exec_arm", "exec_grip"):
            xs = [bp[c][key] for c in base]
            ys = [med[c][ph][key] for c in base]
            if all(y is not None for y in ys):
                out["A"][f"{ph}_{key}"] = {"spearman": spearman(xs, ys), "flips": flips(base, xs, ys),
                                           "branch": dict(zip(base, xs)), "open": dict(zip(base, ys))}
    fn, fr = full_seam(model)
    out["B"] = {"full_source": fn, "rows": {}}
    agree = n = 0
    for c in ["none"] + [c for c in conds if c in FULL_CONDS]:
        fk = "naive" if c == "none" else c
        f = fr.get(fk)
        o = ratio.get(c, {}).get("ratio")
        row = {"open_ratio": o, "full_ratio": f}
        if f is not None and o is not None:
            row["agree"] = bool((o <= RATIO_CUT) == (f <= RATIO_CUT))
            agree += row["agree"]
            n += 1
        out["B"]["rows"][c] = row
    out["B"]["agree"] = f"{agree}/{n}"
    out["C"] = {}
    closed = {}
    for c in FULL_CONDS:
        cd = LIB / f"{CLOSED_PREFIX[model]}{c}"
        if not cd.exists():
            continue
        h2, it2 = load_dir(cd)
        m2, r2, n2 = collect(it2, [c])
        rep = [m.get("repro_maxabs") for m, _, _ in it2 if m.get("repro_maxabs") is not None]
        closed[c] = {"n_points": n2, "kappa": m2[c], "ratio": r2[c], "repro_le_1e-3": (sum(x <= 1e-3 for x in rep), len(rep)),
                     "replay_identical": sum(bool(m.get("replay_identical_eef")) for m, _, _ in it2), "n_trials": len(it2)}
    if closed:
        names = [c for c in closed if c in med]
        for key in ("exec_arm", "exec_grip"):
            xs = [med[c]["all"][key] for c in names]
            ys = [closed[c]["kappa"]["all"][key] for c in names]
            out["C"][key] = {"spearman": spearman(xs, ys), "flips": flips(names, xs, ys), "open": dict(zip(names, xs)), "closed": dict(zip(names, ys))}
        out["C"]["per_cond"] = closed
    tg = post["targets"][model]
    six = [c for c in tg if c in med]
    out["D"] = {}
    for ph in ("all", "pre"):
        for key in ("exec_arm", "exec_grip", "exec_max"):
            xs = [med[c][ph][key] for c in six]
            if all(x is not None for x in xs):
                out["D"][f"{ph}_{key}"] = spearman(xs, [tg[c]["loss"] for c in six])
    cand = [c for c in conds if ratio.get(c, {}).get("removed")]
    out["E"] = {"removed": cand}
    for key in SEL_KEYS:
        vals = {c: med[c]["all"][key] for c in cand if med[c]["all"][key] is not None}
        out["E"][f"select_by_{key}"] = min(vals, key=vals.get) if vals else None
    out["F"] = sweep(conds, med, ratio, fr)
    return out


def select_at(conds, med, ratio, cut):
    """境目 cut で、記録による境界の比が cut 以下の設定と、exec_arm・exec_grip・exec_max のそれぞれで追従度が最小の設定を返す。"""
    cand = [c for c in conds if ratio.get(c, {}).get("ratio") is not None and ratio[c]["ratio"] <= cut]
    sel = {}
    for key in SEL_KEYS:
        vals = {c: med[c]["all"][key] for c in cand if med[c]["all"][key] is not None}
        sel[key] = min(vals, key=vals.get) if vals else None
    return cand, sel


def stable_range(cuts, sels, ref):
    """1.10 での選定 ref と同じ選定になる、1.10 を含む連続した境目の区間 [下端, 上端] を返す（1.10 で違えば None）。"""
    i0 = cuts.index(RATIO_CUT)
    if sels[i0] != ref:
        return None
    lo = hi = i0
    while lo - 1 >= 0 and sels[lo - 1] == ref:
        lo -= 1
    while hi + 1 < len(cuts) and sels[hi + 1] == ref:
        hi += 1
    return [cuts[lo], cuts[hi]]


def sweep(conds, med, ratio, fr):
    e_sweep, b_sweep = {}, {}
    sels = {key: [] for key in SEL_KEYS}
    for cut in CUTS:
        cand, sel = select_at(conds, med, ratio, cut)
        e_sweep[f"{cut:.2f}"] = {"removed": cand, **{f"select_by_{k}": v for k, v in sel.items()}}
        for key in SEL_KEYS:
            sels[key].append(sel[key])
        agree = n = 0
        for c in ["none"] + [c for c in conds if c in FULL_CONDS]:
            f = fr.get("naive" if c == "none" else c)
            o = ratio.get(c, {}).get("ratio")
            if f is not None and o is not None:
                agree += int((o <= cut) == (f <= cut))
                n += 1
        b_sweep[f"{cut:.2f}"] = f"{agree}/{n}"
    i0 = CUTS.index(RATIO_CUT)
    stable = {key: stable_range(list(CUTS), sels[key], sels[key][i0]) for key in SEL_KEYS}
    return {"cuts": list(CUTS), "E_sweep": e_sweep, "B_sweep": b_sweep, "same_as_1.10": stable}


def counts() -> None:
    for model, dn in OPEN_DIRS.items():
        d = LIB / dn
        n = len([p for p in d.glob("*.json") if p.name != "m1_header.json"]) if d.exists() else 0
        print(f"{model} open {dn}: {n} trials")
        for c in FULL_CONDS:
            cd = LIB / f"{CLOSED_PREFIX[model]}{c}"
            if cd.exists():
                print(f"  closed {c}: {len([p for p in cd.glob('*.json') if p.name != 'm1_header.json'])} trials")


def report(res: dict) -> None:
    for model, b in res["blocks"].items():
        if b is None:
            continue
        print(f"== {model}  trials {b['n_trials']}  points {b['n_points']}  replay_identical {b['replay_identical']}")
        print("  open kappa (median, all / pre / post)  exec_arm  exec_grip  first_arm  delay_arm   | open boundary ratio")
        for c in b["conds"]:
            o = b["open"][c]
            r = b["open_ratio"].get(c, {})
            f = lambda ph, k: "  -  " if o[ph][k] is None else f"{o[ph][k]:.2f}"  # noqa: E731
            print(f"  {c:8s} " + "  ".join(f"{f('all', k)}/{f('pre', k)}/{f('post', k)}" for k in ("exec_arm", "exec_grip", "first_arm", "delay_arm"))
                  + f"   | {r.get('ratio') and round(r['ratio'], 2)}")
        print(f"  none (unguided) boundary ratio {b['open_ratio']['none']['ratio'] and round(b['open_ratio']['none']['ratio'], 2)}")
        print("  A open vs branch point: " + "  ".join(f"{k} rs {v['spearman']:.2f} flips {len(v['flips'])}" for k, v in b["A"].items()))
        print(f"  B open vs full ratio ({b['B']['full_source']}): agree {b['B']['agree']}  "
              + "  ".join(f"{c} {v['open_ratio'] and round(v['open_ratio'], 2)}/{v['full_ratio'] and round(v['full_ratio'], 2)}" for c, v in b["B"]["rows"].items()))
        if b["C"]:
            print("  C closed vs open: " + "  ".join(f"{k} rs {v['spearman']:.2f} flips {v['flips']}" for k, v in b["C"].items() if k != "per_cond"))
            for c, v in b["C"]["per_cond"].items():
                print(f"    {c:8s} closed exec_arm {v['kappa']['all']['exec_arm']:.2f} grip {v['kappa']['all']['exec_grip']:.2f}  "
                      f"ratio {v['ratio']['ratio'] and round(v['ratio']['ratio'], 2)}  repro {v['repro_le_1e-3']}")
        print("  D (post hoc) rs with full-rollout loss: " + "  ".join(f"{k} {v:.2f}" for k, v in b["D"].items() if v is not None))
        print(f"  E removed {b['E']['removed']}  select arm {b['E']['select_by_exec_arm']}  grip {b['E']['select_by_exec_grip']}  max {b['E']['select_by_exec_max']}")
        fs = b["F"]
        print(f"  F same selection as 1.10 for cuts: " + "  ".join(f"{k} {v}" for k, v in fs["same_as_1.10"].items()))
        for cut in fs["cuts"]:
            e = fs["E_sweep"][f"{cut:.2f}"]
            print(f"    cut {cut:.2f}: max {e['select_by_exec_max']}  arm {e['select_by_exec_arm']}  grip {e['select_by_exec_grip']}  "
                  f"agree {fs['B_sweep'][f'{cut:.2f}']}  removed {len(e['removed'])}")


def selftest() -> None:
    rng = np.random.default_rng(0)
    u = rng.normal(size=(50, 7))
    p = rng.normal(size=(50, 7))
    for lam in (0.0, 0.3, 1.0):
        g = u + lam * (p - u)
        assert abs(kappa(g, u, p, WIN["exec"], DIMG["arm"]) - lam) < 1e-12
    pn = p.copy()
    pn[4:10] = np.nan
    assert kappa(u, u, pn, WIN["exec"], DIMG["arm"]) is None
    lp = np.zeros((50, 7))
    gp = np.zeros((50, 7))
    gp[D:, 0] = 1.0
    b, r = jumps(gp, lp)
    assert abs(b - 1.0) < 1e-12 and max(r) == 0.0 and len(r) == S - 1
    assert spearman([1, 2, 3], [3, 2, 1]) == -1.0
    assert flips(["a", "b", "c"], [1, 2, 3], [1, 3, 2]) == [["b", "c"]]
    row = {"cmd_trans": {"p90": 1.0, "rest_p90": 0.5}}
    assert seam_of({"seam": {"seam": {"naive": row}}}) == {"naive": row} and seam_of({"trial": {"seam": {"E20b5": row}}}) == {"E20b5": row}
    assert seam_of({}) == {}
    assert len(CUTS) == 16 and CUTS[0] == 1.05 and CUTS[-1] == 1.20 and RATIO_CUT in CUTS
    # 境目の感度の確かめ：設定 A は比 1.04・κ 0.5、B は比 1.12・κ 0.2、C は比 1.30・κ 0.1 → 境目 1.05〜1.11 では A、1.12〜1.20 では B を選ぶ
    conds = ["A", "B", "C"]
    med = {c: {"all": {k: v for k in SEL_KEYS}} for c, v in (("A", 0.5), ("B", 0.2), ("C", 0.1))}
    ratio = {"A": {"ratio": 1.04}, "B": {"ratio": 1.12}, "C": {"ratio": 1.30}, "none": {"ratio": 2.0}}
    fs = sweep(conds, med, ratio, {"naive": 2.0, "A": 1.02})
    assert fs["E_sweep"]["1.10"]["select_by_exec_max"] == "A" and fs["E_sweep"]["1.12"]["select_by_exec_max"] == "B"
    assert fs["same_as_1.10"]["exec_max"] == [1.05, 1.11]
    assert fs["B_sweep"]["1.10"] == "1/1"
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
    res = {"script": "scripts/conf/m1_analysis.py", "ratio_cut": RATIO_CUT, "blocks": {m: model_block(m) for m in OPEN_DIRS}}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    report(res)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
