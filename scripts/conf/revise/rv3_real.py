"""再計算 R3-3：実機の再生（Franka Panda、10 初期状態 × 3 設定）の差を、いくつかの区間と検定で並べる（2026-12-15）。

目的
  原稿の 5 章と付録（Robot playback）は、境界の後 0.1 s の手先の加速度のピーク（記録ごとの平均）の差
  「範囲 10（E10b5）− 遅延区間だけ（ZEROSb5）」を、10 初期状態の百分位ブートストラップの 95% 区間（−0.037 〜 −0.001）で報告している。
  単位が 10 個しかないので、同じ 10 個の差に次を当てて並べる。
    - 百分位ブートストラップ（原稿と同じ種・回数で再現）と、BCa（偏りと歪みを直したブートストラップ）
    - t 区間と対の t 検定
    - 符号検定（負の数が 10 中いくつか、二項分布の正確な両側 p）
    - Wilcoxon の符号付き順位和検定（対あり、正確な p）
    - 順位和の検定（Mann–Whitney の U。対を無視して 2 群として比べる。参考）
    - 符号の入れ替えの並べ替え検定（2^10 ＝ 1,024 通りの正確な p。平均の差）
  主の比べのほか、参考にシミュレーションの同じ差、実機の超過（境界 − 比べの窓）、ガイダンスなし − 遅延区間だけ も出す。

入力（読むだけ）
  outputs/real/seam_v1_real.json（scripts/real/seam_real_analysis.py の出力。リポジトリの results/real/seam_v1_real.json と同じもの。
  runs に記録ごとの値、contrasts に原稿の値）。実機の生の記録は読まず、この JSON の runs[].real（実機の記録から求めた値）を使う。
出力
  outputs/libero/revise_20261215/rv3_real.json

動かし方（リポジトリの根で、解析の環境の python を使う）
  python scripts\\conf\\revise\\rv3_real.py

読む順
  1. diffs()     初期状態（方策・種・色）ごとに、2 つの設定の値の差を作る（seam_real_analysis.contrasts と同じ対）
  2. tests()     差の 10 個に区間と検定を当てる
  3. main()      原稿の値（contrasts.real の平均と区間）を再現できたかを確かめてから書き出す
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                   # リポジトリの根（HERE ＝ scripts/conf/revise）
SRC = ROOT / "outputs" / "real" / "seam_v1_real.json"
OUT = ROOT / "outputs" / "libero" / "revise_20261215" / "rv3_real.json"
BOOT = 10000
BOOT_SEED = 20261124                                     # seam_real_analysis.py と同じ（原稿の区間の再現）


def diffs(R: dict, src: str, qty: str, part: str, a: str, b: str):
    """初期状態ごとの a − b。値は runs[].<src>.<qty>.<part>（例：real.A.seam）。返り値は（差, a の値, b の値, 状態の名前）。"""
    by = {}
    for r in R["runs"]:
        by.setdefault((r["policy"], r["seed"], r["target"]), {})[r["cond"]] = r
    st = sorted(by)
    da, db = [], []
    for k in st:
        da.append(by[k][a][src][qty][part])
        db.append(by[k][b][src][qty][part])
    da, db = np.array(da), np.array(db)
    return da - db, da, db, [f"{k[0]}_{k[1]}_{k[2]}" for k in st]


def boot_percentile(d, seed=BOOT_SEED):
    """seam_real_analysis.boot_ci と同じ作り（同じ種なら原稿と同じ区間になる）。"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def tests(d: np.ndarray, xa: np.ndarray, xb: np.ndarray) -> dict:
    n = len(d)
    m, s = float(d.mean()), float(d.std(ddof=1))
    tq = float(stats.t.ppf(0.975, n - 1))
    tt = stats.ttest_1samp(d, 0.0)
    n_neg = int((d < 0).sum())
    n_nonzero = int((d != 0).sum())
    sign = stats.binomtest(n_neg, n_nonzero, 0.5)
    wil = stats.wilcoxon(d, method="exact")
    mw = stats.mannwhitneyu(xa, xb, alternative="two-sided", method="exact")
    # 符号の入れ替え（各状態の差の符号を ± に入れ替える 2^n 通り）。|平均| が観測以上の割合
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    perm_means = (signs * d).mean(axis=1)
    p_perm = float(np.mean(np.abs(perm_means) >= abs(m) - 1e-15))
    bca = stats.bootstrap((d,), np.mean, n_resamples=BOOT, confidence_level=0.95, method="BCa",
                          random_state=np.random.default_rng(BOOT_SEED))
    return {"n": n, "mean": m, "sd": s, "median": float(np.median(d)),
            "boot_percentile_ci95": boot_percentile(d), "boot_percentile_ci95_otherseed": boot_percentile(d, seed=20261215),
            "boot_bca_ci95": [float(bca.confidence_interval.low), float(bca.confidence_interval.high)],
            "t_ci95": [m - tq * s / np.sqrt(n), m + tq * s / np.sqrt(n)], "t_p": float(tt.pvalue),
            "sign_n_negative": n_neg, "sign_n_nonzero": n_nonzero, "sign_p": float(sign.pvalue),
            "wilcoxon_signed_rank_stat": float(wil.statistic), "wilcoxon_signed_rank_p": float(wil.pvalue),
            "mannwhitney_rank_sum_U": float(mw.statistic), "mannwhitney_rank_sum_p": float(mw.pvalue),
            "signflip_perm_p": p_perm, "mean_b": float(xb.mean()), "mean_a": float(xa.mean()),
            "relative_to_b_mean": m / float(xb.mean())}


ROWS = [  # （名前, 出どころ, 指標, 部分, a, b, 主か）
    ("real.A.seam.E10b5-ZEROSb5", "real", "A", "seam", "E10b5", "ZEROSb5", True),
    ("sim.A.seam.E10b5-ZEROSb5", "sim", "A", "seam", "E10b5", "ZEROSb5", False),
    ("real.A.excess.E10b5-ZEROSb5", "real", "A", "excess", "E10b5", "ZEROSb5", False),
    ("real.A.seam.naive-ZEROSb5", "real", "A", "seam", "naive", "ZEROSb5", False),
]


def main() -> int:
    R = json.loads(SRC.read_text(encoding="utf-8"))
    # "source" は絶対の道ではなく、リポジトリの根からの道（"outputs/real/seam_v1_real.json"）で書く
    out = {"script": "rtc_exp/scripts/conf/revise/rv3_real.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": SRC.relative_to(ROOT).as_posix(),
           "n_runs": len(R["runs"]), "excluded": R.get("excluded"), "reading_primary": R.get("reading_primary"),
           "units": "m/s^2（A：窓の中の加速度の最大を記録ごとに平均）", "rows": {}}
    for name, src, qty, part, a, b, primary in ROWS:
        d, xa, xb, states = diffs(R, src, qty, part, a, b)
        t = tests(d, xa, xb)
        ref = R["contrasts"][src][f"{qty}.{part}.{a}-{b}"]
        t["manuscript_source"] = ref
        t["reproduced"] = bool(abs(ref["mean"] - t["mean"]) < 1e-12 and
                               max(abs(x - y) for x, y in zip(ref["ci95"], t["boot_percentile_ci95"])) < 1e-12 and
                               ref["n_negative"] == t["sign_n_negative"])
        t["primary"] = primary
        t["diffs"] = dict(zip(states, d.tolist()))
        out["rows"][name] = t
        if primary and not t["reproduced"]:
            raise SystemExit("STOP: 原稿の値（contrasts.real）を再現できない")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    for name, t in out["rows"].items():
        f = lambda c: f"[{c[0]:+.4f}, {c[1]:+.4f}]"  # noqa: E731
        print(f"{name}: mean {t['mean']:+.4f} pct {f(t['boot_percentile_ci95'])} (other seed {f(t['boot_percentile_ci95_otherseed'])}) "
              f"BCa {f(t['boot_bca_ci95'])} t {f(t['t_ci95'])} p_t {t['t_p']:.3f} | sign {t['sign_n_negative']}/{t['sign_n_nonzero']} p {t['sign_p']:.3f} | "
              f"wilcoxon p {t['wilcoxon_signed_rank_p']:.3f} | MW p {t['mannwhitney_rank_sum_p']:.3f} | perm p {t['signflip_perm_p']:.3f} | "
              f"rel {t['relative_to_b_mean']:+.3f} reproduced {t['reproduced']}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
