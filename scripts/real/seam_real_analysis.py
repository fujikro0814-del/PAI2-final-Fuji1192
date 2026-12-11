"""実機で再生した記録から手先の加速度と指令への追従の誤差を求め、チャンク境界の窓と境界以外の窓を設定の間で比べる。numpy だけで動く（リポジトリの中のモジュールを読まない）。

入力：export_seam_replay.py の <名前>.csv（1 kHz の指令 q_cmd とその手先 ee_cmd、シミュレーションの手先 ee_sim）・<名前>_seams.csv（チャンク境界の時刻）と、
実機の記録（<記録>/arm.csv・meta.json。名前は meta.json の name。同じ名前が 2 つあれば後のもの＝止まった回の流し直しを使い、両方を書く）。
- 区間は tail = 0 の行（試行の中）。境界の窓は新しいチャンクが効き始めた時刻 t_act（i ≥ 1。i = 0 は静止からの始まり）から 0.1 s、
  境界以外の窓は同じチャンクの中で行動が切り替わる時刻（t_act + m·0.1 s、m ≥ 1、次の t_act より前）から 0.1 s。どちらも区間に収まる窓だけ。
- 手先の位置 p：指令＝ee_cmd、シミュレーション＝ee_sim、実機＝O_T_EE の 12・13・14 番（どれも台座の座標）。
- 加速度：p を 11 点の中心移動平均でならし、h = 10 ms の 2 階差分の大きさ |p(t+h) − 2p(t) + p(t−h)| / h²。窓の値 A ＝ 窓の中の最大 [m/s²]。
- 追従の誤差：e(t) = |p(t) − p_cmd(t − L)|（L は記録ごとに 0〜30 ms で、区間の e の二乗平均を最小にする遅れ）。窓の値 E ＝ 窓の中の最大 [mm]。
- 記録ごとに、境界の窓の平均（seam）、境界以外の窓の平均（ref）、その差（excess）を出す。シミュレーションと実機の窓ごとの値の順位相関も出す。
- 比べ：初期状態ごとの対で E10b5 − ZEROSb5（主）と naive − ZEROSb5（naive＝ガイダンスなし、ZEROSb5＝遅延区間のみ、E10b5＝範囲 10）。
  差の平均、初期状態を単位にしたブートストラップ（10,000 回）の 95 % 区間、差が負の初期状態の数。3 設定がそろった初期状態だけを使う。
  主の読み（実機の境界の窓の A）：区間が 0 より下なら「下がる」、0 より上なら「上がる」、0 を含めば「差が検出されない」。
- 実機の記録の確かめ：meta.json の errors が空、指令が受け付けられた割合（success_rate）の最小が 0.9 以上（0.1 s 以降）、記録が区間を覆うこと。
  満たさない記録は比べから除き、理由を書く。

  python scripts\\real\\seam_real_analysis.py --replay outputs\\real\\seam_v1 --out seam_sim.json                        指令とシミュレーションだけ
  python scripts\\real\\seam_real_analysis.py --replay outputs\\real\\seam_v1 --real <実機の記録の親> --out seam_real.json   実機の記録も比べる"""
import argparse
import csv
import json
import pathlib

import numpy as np

DT = 1e-3
CONDS = ["naive", "ZEROSb5", "E10b5"]
SMOOTH = 11
H = 10
WIN = 0.1
LAG_MAX = 30
BOOT = 10000
BOOT_SEED = 20261124


def read_cols(path: pathlib.Path) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        head = next(r)
        rows = [x for x in r if x]
    out = {}
    for j, h in enumerate(head):
        col = [x[j] for x in rows]
        try:
            out[h] = np.array([float(v) if v != "" else np.nan for v in col])
        except ValueError:
            out[h] = np.array(col)
    return out


def smooth(p: np.ndarray) -> np.ndarray:
    k = np.ones(SMOOTH) / SMOOTH
    pad = SMOOTH // 2
    q = np.pad(p, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(q[:, j], k, mode="valid") for j in range(p.shape[1])], axis=1)


def accel(p: np.ndarray) -> np.ndarray:
    s = smooth(p)
    a = np.full(len(s), np.nan)
    a[H:-H] = np.linalg.norm(s[2 * H:] - 2 * s[H:-H] + s[:-2 * H], axis=1) / (H * DT) ** 2
    return a


def best_lag(p: np.ndarray, pc: np.ndarray, mask: np.ndarray) -> int:
    best, arg = np.inf, 0
    for L in range(LAG_MAX + 1):
        sh = np.vstack([np.repeat(pc[:1], L, axis=0), pc[:len(pc) - L]]) if L else pc
        e = np.linalg.norm(p - sh, axis=1)[mask]
        v = float(np.mean(e ** 2))
        if v < best:
            best, arg = v, L
    return arg


def windows(t: np.ndarray, main_end: float, seams: dict) -> tuple:
    ta = sorted(float(x) for x, i in zip(seams["t_act"], seams["i"]) if not np.isnan(x) and int(i) >= 1)
    seam_w = [(x, x + WIN) for x in ta if x + WIN <= main_end + 1e-9]
    ref_w = []
    for j, x in enumerate(ta):
        nxt = ta[j + 1] if j + 1 < len(ta) else main_end
        m = 1
        while x + m * WIN + WIN <= min(nxt, main_end) + 1e-9:
            ref_w.append((x + m * WIN, x + (m + 1) * WIN))
            m += 1
    return seam_w, ref_w


def win_vals(t, sig, ws) -> np.ndarray:
    out = []
    for a, b in ws:
        m = (t >= a - 1e-9) & (t < b - 1e-9)
        v = sig[m]
        v = v[~np.isnan(v)]
        out.append(float(v.max()) if v.size else np.nan)
    return np.array(out)


def summarize(vals_seam, vals_ref) -> dict:
    s, r = float(np.nanmean(vals_seam)), float(np.nanmean(vals_ref))
    return {"seam": s, "ref": r, "excess": s - r, "n_seam": int(np.sum(~np.isnan(vals_seam))), "n_ref": int(np.sum(~np.isnan(vals_ref)))}


def spearman(x, y) -> float:
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x[m])).astype(float)
    ry = np.argsort(np.argsort(y[m])).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def analyze_run(rep: dict, seams: dict, real: dict = None) -> dict:
    t = rep["t"]
    main = rep["tail"] == 0
    main_end = float(t[main].max())
    seam_w, ref_w = windows(t, main_end, seams)
    pc = np.stack([rep["ee_cmd_x"], rep["ee_cmd_y"], rep["ee_cmd_z"]], axis=1)
    srcs = {"cmd": pc, "sim": np.stack([rep["ee_sim_x"], rep["ee_sim_y"], rep["ee_sim_z"]], axis=1)}
    if real is not None:
        srcs["real"] = real["p"]
    out, per_win = {}, {}
    for k, p in srcs.items():
        a = accel(p)
        va_s, va_r = win_vals(t, a, seam_w), win_vals(t, a, ref_w)
        o = {"A": summarize(va_s, va_r)}
        per_win[k] = {"A": np.concatenate([va_s, va_r])}
        if k != "cmd":
            L = best_lag(p, pc, main)
            sh = np.vstack([np.repeat(pc[:1], L, axis=0), pc[:len(pc) - L]]) if L else pc
            e = np.linalg.norm(p - sh, axis=1) * 1e3
            ve_s, ve_r = win_vals(t, e, seam_w), win_vals(t, e, ref_w)
            o["E_mm"] = summarize(ve_s, ve_r)
            o["lag_ms"] = L
            per_win[k]["E"] = np.concatenate([ve_s, ve_r])
        out[k] = o
    if real is not None:
        out["sim_real_spearman"] = {q: spearman(per_win["sim"][q], per_win["real"][q]) for q in ("A", "E")}
    out["n_seam_windows"], out["n_ref_windows"] = len(seam_w), len(ref_w)
    return out


def load_real(root: pathlib.Path) -> dict:
    """実機の記録を meta.json の name ごとに集める（name → 記録のフォルダの一覧。比べには最後のものを使う）。"""
    found = {}
    for mf in sorted(root.rglob("meta.json")):
        meta = json.loads(mf.read_text(encoding="utf-8"))
        nm = meta.get("name") or pathlib.Path(str(meta.get("replay", ""))).stem
        found.setdefault(nm, []).append(mf.parent)
    return found


def read_real(d: pathlib.Path, rep: dict) -> tuple:
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    arm = read_cols(d / "arm.csv")
    problems = []
    if meta.get("errors"):
        problems.append(f"errors: {meta['errors']}")
    t_r = arm["t"]
    sr = arm["success_rate"][t_r >= 0.1]
    if sr.size and float(sr.min()) < 0.9:
        problems.append(f"success_rate の最小 {float(sr.min()):.3f}")
    t = rep["t"]
    if t_r.max() < t[rep["tail"] == 0].max() - 1e-6:
        problems.append(f"記録が区間を覆わない（{t_r.max():.3f} s）")
    p = np.stack([np.interp(t, t_r, arm[f"O_T_EE{j}"]) for j in (12, 13, 14)], axis=1)
    return {"p": p, "success_rate_min": float(sr.min()) if sr.size else None, "meta": meta}, problems


def boot_ci(d: np.ndarray) -> list:
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(d), size=(BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def contrasts(runs: dict, src: str) -> dict:
    states = sorted({(r["policy"], r["seed"], r["target"]) for r in runs.values()})
    out = {}
    for qty in ("A", "E_mm"):
        if src == "cmd" and qty == "E_mm":
            continue
        for part in ("seam", "excess"):
            for a, b in (("E10b5", "ZEROSb5"), ("naive", "ZEROSb5")):
                ds = []
                for st in states:
                    ra, rb = runs.get((*st, a)), runs.get((*st, b))
                    if ra is None or rb is None or src not in ra["res"] or src not in rb["res"]:
                        continue
                    ds.append(ra["res"][src][qty][part] - rb["res"][src][qty][part])
                ds = np.array(ds)
                key = f"{qty}.{part}.{a}-{b}"
                out[key] = {"n": int(len(ds)), "mean": float(ds.mean()) if len(ds) else None,
                            "ci95": boot_ci(ds) if len(ds) >= 2 else None, "n_negative": int((ds < 0).sum())}
    return out


def reading(c: dict) -> str:
    ci = c.get("ci95")
    if ci is None:
        return "判定できない（対が足りない）"
    if ci[1] < 0:
        return "実機でも E10b5 で境界の加速度が下がる"
    if ci[0] > 0:
        return "実機では E10b5 で境界の加速度が上がる"
    return "実機では差が検出されない"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replay", required=True)
    ap.add_argument("--real", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rd = pathlib.Path(a.replay)
    mf = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    real_idx = load_real(pathlib.Path(a.real)) if a.real else {}
    runs, excluded = {}, []
    for e in mf["entries"]:
        rep = read_cols(rd / f"{e['name']}.csv")
        seams = read_cols(rd / f"{e['name']}_seams.csv")
        real, info = None, None
        if a.real:
            ds = real_idx.get(e["name"], [])
            if not ds:
                excluded.append({"name": e["name"], "why": "実機の記録がない"})
            else:
                real, probs = read_real(ds[-1], rep)
                info = {"dir": str(ds[-1]), "all_dirs": [str(x) for x in ds], "success_rate_min": real["success_rate_min"]}
                if probs:
                    excluded.append({"name": e["name"], "why": probs, "dir": str(ds[-1])})
                    real = None
        res = analyze_run(rep, seams, real)
        runs[(e["policy"], e["seed"], e["target"], e["cond"])] = {"policy": e["policy"], "seed": e["seed"], "target": e["target"],
                                                                  "cond": e["cond"], "res": res, "real": info}
    srcs = ["cmd", "sim"] + (["real"] if a.real else [])
    result = {"definitions_fixed": "2026-11-24（docstring）", "manifest_created": mf.get("created"),
              "runs": [{**{k: v for k, v in r.items() if k != "res"}, **r["res"]} for r in runs.values()],
              "contrasts": {s: contrasts(runs, s) for s in srcs}, "excluded": excluded}
    if a.real:
        result["reading_primary"] = reading(result["contrasts"]["real"]["A.seam.E10b5-ZEROSb5"])
    pathlib.Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    for s in srcs:
        print(f"== {s}")
        for k, v in result["contrasts"][s].items():
            ci = "" if v["ci95"] is None else f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
            print(f"  {k:28s} n={v['n']:2d} mean={v['mean']:+.3f} {ci} neg={v['n_negative']}")
    for s in srcs:
        for qty in ("A", "E_mm"):
            if s == "cmd" and qty == "E_mm":
                continue
            line = []
            for c in CONDS:
                vs = [r["res"][s][qty] for r in runs.values() if r["cond"] == c and s in r["res"]]
                if vs:
                    line.append(f"{c} seam {np.mean([v['seam'] for v in vs]):.3f} ref {np.mean([v['ref'] for v in vs]):.3f}")
            print(f"  [{s} {qty}] " + " | ".join(line))
    if a.real:
        print("reading:", result["reading_primary"], "excluded:", len(excluded))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
