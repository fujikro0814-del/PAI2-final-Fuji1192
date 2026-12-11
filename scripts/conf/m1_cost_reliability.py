"""試行の数を変えたときの選定の再現性を、選定法と成功率による選定で比べる。選定法の計算の費用も集計する（記述のみで検定はしない）。

選定法：ガイダンスなしの記録の再生（m1_open_*）から試行を抽出し（n＝5・10・20 は課題を n 個選んで課題ごとに 1 試行、38・76 は全課題で
  課題ごとに 1・2 試行、task_bootstrap は課題を単位にした再抽出。各 N_DRAW 回）、その推論だけで m1_analysis と同じ計算をして選ぶ。
  候補は ALL（15 候補）と FULL（フルロールアウトのある 8 設定）。same_as_all＝全記録での選定と同じになった割合。FULL では hit＝総当たりの選択と
  同じになった割合、viol＝フルロールアウトの境界の比が 1.10 を超える設定を選んだ割合、mean_delta_pt＝選んだ設定のガイダンスなしとの成功率の差の平均（ポイント）。
成功率による選定：運搬課題のフルロールアウトの対応のある試行（s12_analysis.rows_of）から候補 1 つあたり n 試行（5・10・20 は課題ごとに 1、
  38〜950 は全課題で課題ごとに 1〜25）を抽出し、成功数が最大の設定を選ぶ（同数は等分）。候補はフルロールアウトの境界の比（全試行の値）が
  1.10 以下の設定で、どの候補も同じ試行で比べる。hit＝総当たりの選択（全組で成功率が最大の候補）と同じになった割合、regret_pt＝それとの成功率の差の期待値。
費用（記録の json の wall_s の和、秒）：method_s＝記録の再生（候補 C 個ぶん）、per_cand_s＝method_s ÷ C（再生とガイダンスなしの生成も含む上側の見積もり）、
  baseline_s＝同じ試行の基準ロールアウト、full_mean_s＝フルロールアウト（2,000 試行）の設定の平均。比は full_mean_s ÷ per_cand_s と
  C × full_mean_s ÷ (baseline_s ＋ method_s)。SmolVLA はフルロールアウトと記録の再生で計算機が違うので、比は参考。
出力は outputs/libero/m1_cost_reliability.json（m1_analysis.json・s12_analysis.json が要り、全記録での値と選定が m1_analysis と違えば止める）。
--dev6 は開発用の 6 設定（s11_analysis の記録）で成功率による選定と費用だけを求め、m1_cost_reliability_dev.json に書く。

  python scripts\\conf\\m1_cost_reliability.py --selftest
  python scripts\\conf\\m1_cost_reliability.py --counts    入力の有無と記録の数を見る
  python scripts\\conf\\m1_cost_reliability.py --dev6
  python scripts\\conf\\m1_cost_reliability.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import m1_analysis as M1  # noqa: E402  kappa・jumps・collect・select_at・full_seam を使う

LIB = ROOT / "outputs" / "libero"
OUT = LIB / "m1_cost_reliability.json"
OUT_DEV = LIB / "m1_cost_reliability_dev.json"
SEED = 20261125
N_DRAW = 2000
N_SMALL = (5, 10, 20)                    # 課題を n 個選び、課題ごとに 1 試行
PER_TASK_METHOD = (1, 2)                 # 選定法：全課題で課題ごとに 1・2 試行（38・76）
PER_TASK_BRUTE = (1, 2, 3, 5, 10, 25)    # 成功率による選定：全課題で課題ごとの試行の数（38〜950）
N_TRIALS = 2000
PC_NOTE = {"pi05": "基準ロールアウト・フルロールアウト・M1 とも PC A",
           "sv": "フルロールアウトは PC B、M1 とその元の基準ロールアウトは PC A（機械が違うので比は参考）"}


def task_of(stem: str) -> str:
    """試行の名前 <スイート>_t<課題>_k<初期状態> から課題の名前を取り出す。"""
    return stem.rsplit("_k", 1)[0]


# ------------------------------------------------------------------ 計算の費用

def wall_sum(d: Path, stems=None) -> dict:
    """記録の json の wall_s と n_steps の和を返す（成否は使わない）。wall_s のない json（見出しなど）は数えない。"""
    n, w, steps = 0, 0.0, 0
    files = sorted(d.glob("*.json")) if stems is None else [d / f"{s}.json" for s in stems]
    for f in files:
        if not f.exists():
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(m, dict) or "wall_s" not in m:
            continue
        n += 1
        w += float(m["wall_s"])
        steps += int(m.get("n_steps") or 0)
    return {"trials": n, "wall_s": w, "n_steps": steps}


def m1_cost(d: Path) -> dict:
    n, w, pts, infs = 0, 0.0, 0, 0
    stems = []
    for f in sorted(d.glob("*.json")):
        if f.name == "m1_header.json":
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        n += 1
        w += float(m.get("wall_s") or 0.0)
        pts += int(m.get("n_points") or 0)
        infs += int(m.get("n_inferences") or 0)
        stems.append(m["stem"])
    return {"trials": n, "wall_s": w, "points": pts, "inferences_in_records": infs, "stems": stems}


def time_block(model: str, full_dirs: dict, with_m1: bool) -> dict:
    full = {c: wall_sum(d) for c, d in full_dirs.items() if d.exists()}
    ok = [v["wall_s"] for v in full.values() if v["trials"] == N_TRIALS]
    out = {"full": full, "full_complete": len(ok), "full_mean_s": float(np.mean(ok)) if ok else None, "pc_note": PC_NOTE.get(model)}
    if not with_m1:
        return out
    od = LIB / M1.OPEN_DIRS[model]
    hdr = json.loads((od / "m1_header.json").read_text(encoding="utf-8"))
    mc = m1_cost(od)
    stems = mc.pop("stems")
    base = wall_sum(Path(hdr["rec_dir"]), stems)
    C = len(hdr["conds"])
    per = mc["wall_s"] / C if C else None
    out.update({"n_candidates": C, "method": mc, "per_candidate_s": per, "baseline_same_trials": base})
    if out["full_mean_s"] and per:
        out["ratio_full_per_candidate"] = out["full_mean_s"] / per
        out["ratio_brute_total"] = C * out["full_mean_s"] / (base["wall_s"] + mc["wall_s"])
    return out


# ------------------------------------------------------------------ 選定法の再現性

def point_table(items, conds) -> list:
    """試行ごとに、推論（点）ごとの量を表にする。ka・kg [P, C]：実行区間の追従度（並進・回転／グリッパ）、
    b [P, C+1]・r [P, C+1, s−1]：チャンク境界での並進の変化と実行区間の中の変化（最後の列はガイダンスなし）。数えない点は nan。"""
    C = len(conds)
    out = []
    for m, arr, _ in items:
        if arr is None:
            continue
        P = len(arr["points"])
        ka = np.full((P, C), np.nan)
        kg = np.full((P, C), np.nan)
        b = np.full((P, C + 1), np.nan)
        r = np.full((P, C + 1, M1.S - 1), np.nan)
        for pi in range(P):
            p, u = arr["left_raw"][pi], arr["u_raw"][pi]
            for ci in range(C):
                g = arr["g_raw"][ci, pi]
                v = M1.kappa(g, u, p, M1.WIN["exec"], M1.DIMG["arm"])
                if v is not None:
                    ka[pi, ci] = v
                v = M1.kappa(g, u, p, M1.WIN["exec"], M1.DIMG["grip"])
                if v is not None:
                    kg[pi, ci] = v
                bb, rr = M1.jumps(arr["g_post"][ci, pi], arr["left_post"][pi])
                if np.isfinite(bb) and np.isfinite(rr).all():
                    b[pi, ci] = bb
                    r[pi, ci] = rr
            bb, rr = M1.jumps(arr["u_post"][pi], arr["left_post"][pi])
            if np.isfinite(bb) and np.isfinite(rr).all():
                b[pi, C] = bb
                r[pi, C] = rr
        out.append({"stem": m["stem"], "task": task_of(m["stem"]), "ka": ka, "kg": kg, "b": b, "r": r})
    return out


def aggregate(tab, idx, conds):
    """選んだ試行（idx。重複してよい）の推論だけで、設定ごとの追従度の中央値と記録による境界の比を求める（m1_analysis.collect と同じ計算）。"""
    idx = list(idx)
    ka = np.concatenate([tab[i]["ka"] for i in idx])
    kg = np.concatenate([tab[i]["kg"] for i in idx])
    b = np.concatenate([tab[i]["b"] for i in idx])
    r = np.concatenate([tab[i]["r"] for i in idx])
    med, ratio = {}, {}
    for ci, c in enumerate(conds):
        a_ = ka[:, ci][np.isfinite(ka[:, ci])]
        g_ = kg[:, ci][np.isfinite(kg[:, ci])]
        ma = float(np.median(a_)) if a_.size else None
        mg = float(np.median(g_)) if g_.size else None
        med[c] = {"all": {"exec_arm": ma, "exec_grip": mg, "exec_max": max(ma, mg) if ma is not None and mg is not None else None}}
    for ci, c in enumerate(list(conds) + ["none"]):
        ok = np.isfinite(b[:, ci])
        pb = float(np.percentile(b[ok, ci], 90)) if ok.any() else None
        pr = float(np.percentile(r[ok, ci].ravel(), 90)) if ok.any() else None
        ratio[c] = {"p90_boundary": pb, "p90_rest": pr, "ratio": pb / pr if pb is not None and pr else None}
    return med, ratio


def same_as_collect(items, tab, conds) -> list:
    """全試行での値が m1_analysis.collect と一致するか。違う項目の一覧を返す（空なら一致）。"""
    med0, ratio0, _ = M1.collect(items, conds)
    med1, ratio1 = aggregate(tab, range(len(tab)), conds)
    bad = []
    for c in conds:
        for k in M1.SEL_KEYS:
            x, y = med0[c]["all"][k], med1[c]["all"][k]
            if (x is None) != (y is None) or (x is not None and abs(x - y) > 1e-12):
                bad.append(f"{c} {k}")
    for c in list(conds) + ["none"]:
        x, y = ratio0[c]["ratio"], ratio1[c]["ratio"]
        if (x is None) != (y is None) or (x is not None and abs(x - y) > 1e-12):
            bad.append(f"{c} ratio")
    return bad


def method_plans(tab, rng, n_draw: int) -> dict:
    """試行の選び方ごとに、抽出した試行の番号の列を n_draw 個返す。"""
    by_task = {}
    for i, t in enumerate(tab):
        by_task.setdefault(t["task"], []).append(i)
    tasks = sorted(by_task)
    plans = {}
    for n in N_SMALL:
        if n < len(tasks):
            plans[f"n{n}"] = [[int(rng.choice(by_task[t])) for t in rng.choice(tasks, size=n, replace=False)] for _ in range(n_draw)]
    for k in PER_TASK_METHOD:
        if all(len(v) > k for v in by_task.values()):
            plans[f"n{k * len(tasks)}"] = [[int(i) for t in tasks for i in rng.choice(by_task[t], size=k, replace=False)] for _ in range(n_draw)]
    plans["task_bootstrap"] = [[i for t in rng.choice(tasks, size=len(tasks), replace=True) for i in by_task[t]] for _ in range(n_draw)]
    return plans


def method_block(tab, conds, sets: dict, rng, n_draw: int, best=None, viol=(), delta=None) -> dict:
    """選定法の再現性を試行の選び方ごとに求める。sets＝{名前: 候補の列}。best・viol・delta は成功率による選定の側の値（FULL の集合にだけ使う）。"""
    med, ratio = aggregate(tab, range(len(tab)), conds)
    ref = {k: M1.select_at(cs, med, ratio, M1.RATIO_CUT)[1]["exec_max"] for k, cs in sets.items()}
    out = {"n_trials": len(tab), "n_tasks": len({t["task"] for t in tab}), "n_points": int(sum(len(t["ka"]) for t in tab)),
           "ref_selection": ref, "budgets": {}}
    for label, draws in method_plans(tab, rng, n_draw).items():
        cnt = {k: Counter() for k in sets}
        for idx in draws:
            m_, r_ = aggregate(tab, idx, conds)
            for k, cs in sets.items():
                cnt[k][str(M1.select_at(cs, m_, r_, M1.RATIO_CUT)[1]["exec_max"])] += 1
        row = {"draws": len(draws), "mean_trials": float(np.mean([len(d) for d in draws]))}
        for k in sets:
            dist = {c: v / len(draws) for c, v in sorted(cnt[k].items(), key=lambda kv: -kv[1])}
            e = {"dist": dist, "same_as_all": dist.get(str(ref[k]), 0.0)}
            if k == "FULL" and best is not None:
                known = {c: p for c, p in dist.items() if delta and c in delta}
                e["hit"] = dist.get(best, 0.0)
                e["viol"] = float(sum(p for c, p in dist.items() if c in viol))
                e["share_without_delta"] = float(1.0 - sum(known.values()))
                e["mean_delta_pt"] = float(sum(p * delta[c] for c, p in known.items()) / sum(known.values())) if known else None
            row[k] = e
        out["budgets"][label] = row
    return out


# ------------------------------------------------------------------ 成功率による選定の再現性

def brute_block(rows, cands, conds_full, rng, n_draw: int) -> dict:
    """成功率による選定の再現性を、候補 1 つあたりの試行の数ごとに求める。rows＝対応のある試行（stem・pick・設定ごとの成否）、
    cands＝フルロールアウトの境界の比が 1.10 以下の設定、conds_full＝フルロールアウトのある設定。"""
    pick = [r for r in rows if r["pick"]]
    n_all = len(pick)
    rate = {c: float(np.mean([bool(r[c]) for r in pick])) for c in ["naive"] + list(conds_full)}
    delta = {c: 100.0 * (rate[c] - rate["naive"]) for c in conds_full}
    out = {"pairs": n_all, "candidates": list(cands), "delta_pt": delta, "budgets": {}}
    if not cands:
        out["best"] = None
        return out
    dl = np.array([delta[c] for c in cands])
    best_i = int(np.argmax([rate[c] for c in cands]))
    out["best"] = cands[best_i]
    out["best_ties_in_full"] = [c for c in cands if rate[c] == rate[cands[best_i]]]
    by_task = {}
    for r in pick:
        by_task.setdefault(task_of(r["stem"]), []).append([bool(r[c]) for c in cands])
    S = {t: np.asarray(v, int) for t, v in by_task.items()}
    tasks = sorted(S)
    out["n_tasks"] = len(tasks)

    def run(label, n_tasks, per_task, draws):
        w_sum = np.zeros(len(cands))
        n_used = []
        for _ in range(draws):
            ts = tasks if n_tasks is None else rng.choice(tasks, size=n_tasks, replace=False)
            succ = np.zeros(len(cands), int)
            used = 0
            for t in ts:
                a_ = S[t]
                k = len(a_) if per_task is None else min(per_task, len(a_))
                sel = a_ if per_task is None else a_[rng.choice(len(a_), size=k, replace=False)]
                succ += sel.sum(0)
                used += k
            top = (succ == succ.max()).astype(float)
            w_sum += top / top.sum()
            n_used.append(used)
        w = w_sum / draws
        out["budgets"][label] = {"draws": draws, "mean_trials_per_candidate": float(np.mean(n_used)),
                                 "mean_trials_total": float(np.mean(n_used)) * len(cands),
                                 "dist": {c: float(w[i]) for i, c in enumerate(cands)}, "hit": float(w[best_i]),
                                 "regret_pt": float((w * (dl[best_i] - dl)).sum())}

    for n in N_SMALL:
        if n < len(tasks):
            run(f"n{n}", n, 1, n_draw)
    for k in PER_TASK_BRUTE:
        run(f"n{k * len(tasks)}", None, k, n_draw)
    run("all", None, None, 1)
    return out


# ------------------------------------------------------------------ 本体

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def counts() -> None:
    for fn in ("s12_analysis.json", "m1_analysis.json", OUT.name):
        print(f"{fn}: {'ある' if (LIB / fn).exists() else 'ない'}")
    for model, dn in M1.OPEN_DIRS.items():
        d = LIB / dn
        n = len([p for p in d.glob("*.json") if p.name != "m1_header.json"]) if d.exists() else 0
        print(f"{model} open {dn}: {n} trials")


def report(res: dict) -> None:
    for model, b in res["blocks"].items():
        t = b["time"]
        print(f"== {model}  ({t.get('pc_note')})")
        fm = t.get("full_mean_s")
        print(f"  T full rollout per setting: mean {fm and round(fm / 3600, 2)} h over {t['full_complete']} settings"
              + ("" if "method" not in t else
                 f" | method {t['method']['wall_s'] / 3600:.2f} h for {t['n_candidates']} candidates ({t['method']['trials']} trials, {t['method']['points']} points),"
                 f" per candidate {t['per_candidate_s'] / 60:.1f} min, baseline {t['baseline_same_trials']['wall_s'] / 60:.1f} min"
                 f" | ratio per candidate {t.get('ratio_full_per_candidate') and round(t['ratio_full_per_candidate'], 1)}"
                 f"  total {t.get('ratio_brute_total') and round(t['ratio_brute_total'], 1)}"))
        br = b["brute"]
        print(f"  brute force: candidates {br['candidates']}  best {br.get('best')}  pairs {br['pairs']}")
        for lab, v in br["budgets"].items():
            print(f"    {lab:6s} hit {v['hit']:.3f}  regret {v['regret_pt']:.2f} pt  total trials {v['mean_trials_total']:.0f}  "
                  + "  ".join(f"{c} {p:.2f}" for c, p in v["dist"].items()))
        me = b.get("method")
        if me:
            print(f"  method: trials {me['n_trials']}  points {me['n_points']}  selection with all trials {me['ref_selection']}")
            for lab, v in me["budgets"].items():
                for k in ("ALL", "FULL"):
                    e = v[k]
                    extra = "" if "hit" not in e else f"  hit {e['hit']:.3f}  viol {e['viol']:.3f}  mean delta {e['mean_delta_pt'] and round(e['mean_delta_pt'], 2)}"
                    print(f"    {lab:14s} {k:4s} same {e['same_as_all']:.3f}{extra}  " + "  ".join(f"{c} {p:.2f}" for c, p in list(e["dist"].items())[:4]))


def selftest() -> int:
    rng = np.random.default_rng(0)
    conds = ["A", "B"]
    items = []
    for t in range(6):
        P = 5
        arr = {"points": np.arange(P), "k_obs": np.arange(P) * 6, "left_raw": rng.normal(size=(P, 50, 7)), "u_raw": rng.normal(size=(P, 50, 7)),
               "g_raw": rng.normal(size=(2, P, 50, 7)), "left_post": rng.normal(size=(P, 50, 7)), "u_post": rng.normal(size=(P, 50, 7)),
               "g_post": rng.normal(size=(2, P, 50, 7))}
        arr["left_post"][0, 3] = np.nan        # 境界の変化を数えない点
        arr["left_raw"][1, 8:] = np.nan        # 前チャンクのステップが足りない点（あるステップだけで計算）
        items.append(({"stem": f"s_t{t // 3}_k{t % 3}", "n_points": P}, arr, None))
    tab = point_table(items, conds)
    assert [t["task"] for t in tab] == ["s_t0"] * 3 + ["s_t1"] * 3
    assert same_as_collect(items, tab, conds) == []
    assert np.isnan(tab[0]["b"][0]).all() and np.isfinite(tab[0]["b"][1:]).all()
    plans = method_plans(tab, np.random.default_rng(1), 20)
    assert set(plans) == {"n2", "n4", "task_bootstrap"} and all(len(d) == 2 for d in plans["n2"]) and all(len(d) == 4 for d in plans["n4"])
    assert all(len({tab[i]["task"] for i in d}) == 2 for d in plans["n2"]) and all(len(set(d)) == 4 for d in plans["n4"])
    mb = method_block(tab, conds, {"ALL": conds, "FULL": ["A"]}, np.random.default_rng(2), 20, best="A", viol=("B",), delta={"A": -1.0})
    assert set(mb["budgets"]) == {"n2", "n4", "task_bootstrap"} and mb["n_points"] == 30
    for v in mb["budgets"].values():
        assert abs(sum(v["ALL"]["dist"].values()) - 1.0) < 1e-12 and 0.0 <= v["FULL"]["hit"] <= 1.0
    # 成功率による選定の確かめ：X は常に成功、Y は半分 → 総当たりの選択は X で、どの試行の数でも X を選ぶ（同数なら等分）
    rows = [{"stem": f"s_t{t}_k{k}", "pick": True, "naive": True, "X": True, "Y": k % 2 == 0, "Z": False} for t in range(30) for k in range(30)]
    b = brute_block(rows, ["X", "Y"], ["X", "Y", "Z"], np.random.default_rng(3), 30)
    assert b["best"] == "X" and abs(b["delta_pt"]["Y"] + 50.0) < 1e-9 and abs(b["delta_pt"]["Z"] + 100.0) < 1e-9
    assert set(b["budgets"]) == {"n5", "n10", "n20", "n30", "n60", "n90", "n150", "n300", "n750", "all"}
    assert b["budgets"]["all"]["hit"] == 1.0 and b["budgets"]["all"]["regret_pt"] == 0.0 and b["budgets"]["n750"]["hit"] == 1.0
    assert all(v["hit"] >= 0.5 and v["regret_pt"] >= 0.0 for v in b["budgets"].values())
    assert b["budgets"]["n300"]["mean_trials_per_candidate"] == 300 and b["budgets"]["n300"]["mean_trials_total"] == 600
    # 同じ成否の 2 候補 → 等分で 0.5
    rows = [{"stem": f"s_t{t}_k{k}", "pick": True, "naive": True, "X": k % 3 == 0, "Y": k % 3 == 0} for t in range(8) for k in range(6)]
    b = brute_block(rows, ["X", "Y"], ["X", "Y"], np.random.default_rng(4), 10)
    assert all(abs(v["hit"] - 0.5) < 1e-12 and abs(v["regret_pt"]) < 1e-12 for v in b["budgets"].values())
    assert task_of("libero_10_t3_k12") == "libero_10_t3"
    print("selftest ok")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--dev6", action="store_true", help="道筋の確かめ：開発用の 6 設定（s11_analysis の記録）で成功率による選定の側だけを求める（記録の再生と s12_analysis の記録は読まない）")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.counts:
        counts()
        return 0
    sys.path.insert(0, str(ROOT / "libero"))
    import famL_analysis as F  # noqa: E402
    import s8_analysis as S8  # noqa: E402
    import s11_analysis as S11  # noqa: E402
    plan = F.make_plan(list(S8.SUITES), S8.TASKS, S8.INITS)
    if a.dev6:
        models = {m: (LIB / c["s8"], LIB / c["s10"], LIB / c["s11"]) for m, c in S11.MODELS.items()}
        conds_all = S11.CONDS
        rows_of, dir_of, deps = S11.rows_of, S11.dir_of, ("m1_cost_reliability.py", "m1_analysis.py", "s11_analysis.py")
    else:
        import s12_analysis as S12  # noqa: E402
        for need in ("s12_analysis.json", "m1_analysis.json"):
            if not (LIB / need).exists():
                raise SystemExit(f"STOP: {need} がない（s12_analysis.py・m1_analysis.py の後に実行する）")
        if OUT.exists():
            raise SystemExit(f"STOP: {OUT} が既にある（上書きしない）")
        models = {m: (LIB / c["s8"], LIB / c["s10"], LIB / c["s11"], LIB / c["s12"]) for m, c in S12.MODELS.items()}
        conds_all = S12.CONDS
        rows_of, dir_of, deps = S12.rows_of, S12.dir_of, ("m1_cost_reliability.py", "m1_analysis.py", "s12_analysis.py", "s11_analysis.py")
    conds_full = [c for c in conds_all if c != "naive"]
    res = {"script": "scripts/conf/m1_cost_reliability.py", "sha256": {f: sha(HERE / f) for f in deps}, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "dev6": bool(a.dev6), "seed": SEED, "n_draw": N_DRAW, "ratio_cut": M1.RATIO_CUT, "blocks": {}}
    for mi, (model, dirs) in enumerate(models.items()):
        t0 = time.time()
        rows, _ = rows_of(*dirs, plan)
        src, fr = M1.full_seam(model)
        cands = [c for c in conds_full if fr.get(c) is not None and fr[c] <= M1.RATIO_CUT]
        viol = [c for c in conds_full if fr.get(c) is not None and fr[c] > M1.RATIO_CUT]
        blk = {"full_ratio_source": src, "full_ratio": {c: fr.get(c) for c in conds_full},
               "time": time_block(model, {c: dir_of(*dirs, c) for c in conds_full}, with_m1=not a.dev6),
               "brute": brute_block(rows, cands, conds_full, np.random.default_rng([SEED, mi, 0]), N_DRAW)}
        if not a.dev6:
            od = LIB / M1.OPEN_DIRS[model]
            hdr, items = M1.load_dir(od)
            conds = hdr["conds"]
            tab = point_table(items, conds)
            bad = same_as_collect(items, tab, conds)
            if bad:
                raise SystemExit(f"STOP: {model} 全試行の値が m1_analysis.collect と合わない: {bad[:6]}")
            sets = {"ALL": list(conds), "FULL": [c for c in conds if c in M1.FULL_CONDS]}
            blk["method"] = method_block(tab, conds, sets, np.random.default_rng([SEED, mi, 1]), N_DRAW,
                                         best=blk["brute"].get("best"), viol=viol, delta=blk["brute"]["delta_pt"])
            e = json.loads((LIB / "m1_analysis.json").read_text(encoding="utf-8"))["blocks"][model]["E"]["select_by_exec_max"]
            if blk["method"]["ref_selection"]["ALL"] != e:
                raise SystemExit(f"STOP: {model} 全候補の選定が m1_analysis.json の E と合わない: {blk['method']['ref_selection']['ALL']} / {e}")
        res["blocks"][model] = blk
        print(f"{model}: done ({time.time() - t0:.0f} s)", flush=True)
    out = OUT_DEV if a.dev6 else OUT
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    report(res)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
