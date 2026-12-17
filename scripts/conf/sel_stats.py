"""記録からの選定の評価（sel_eval.py・sel_eval_own.py・e06_check_own.py）が使う、対応のある 2 つの設定の比べの統計と追従度の式。
研究の原稿の第 5 版の再計算（scripts/conf/revise/ の rv1_unreported・rv3_cube_cluster・rv4_rules・rv5_text_values・rv6_common）も、
TA の名前で読み込んで exact_two_sided・newcombe_pair・holm を使う。

結果の JSON（results/libero の sel_eval.json・sel_eval_own.json・sel_eval_own_e06.json）を作ったときに使った関数（研究のコードの
同名の関数）を、計算を変えずに写した。
main_analysis.py の mcnemar・newcombe_paired・holm と同じ値を求めるが、計算の細部（正規分布の 97.5 % 点の桁数、p 値の計算の仕方、
返り値の形）が違うので、この解析では JSON と同じ値になるようにこちらを使う。
  exact_two_sided(b, c)：McNemar の正確検定（両側）の p 値。b・c は片方の設定だけが成功した組の数
  wilson95(k, n)：比率 k / n の Wilson の 95 % 区間
  newcombe_pair(a11, a10, a01, a00)：対応のある 2 つの成功率の差 p1 − p2 の Newcombe の 95 % 区間
      （a11 両方成功、a10 設定 1 だけ成功、a01 設定 2 だけ成功、a00 両方失敗）
  holm(pvals)：Holm 法（有意水準 SIG）。{名前: p 値} から、名前ごとの調整した p 値（p_holm）と棄却するか（rejected）を返す
  kappa(g, u, p, a, b, dims)：追従度 κ ＝ Σ(g − u)(p − u) ÷ Σ(p − u)²（第 a〜b − 1 ステップ、dims の次元。nan のステップは数えない）
"""
from __future__ import annotations

import math
import statistics

import numpy as np

SIG = 0.05                                       # Holm 法の全体の有意水準
Z95 = statistics.NormalDist().inv_cdf(0.975)     # 正規分布の 97.5 % 点（約 1.96）


def exact_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    lo = min(b, c)
    tail = sum(math.comb(n, i) for i in range(lo + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def wilson95(k, n):
    if n == 0:
        return None
    ph = k / n
    den = 1.0 + Z95 ** 2 / n
    mid = (ph + Z95 ** 2 / (2.0 * n)) / den
    half = Z95 * math.sqrt(ph * (1.0 - ph) / n + Z95 ** 2 / (4.0 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def newcombe_pair(a11, a10, a01, a00):
    n = a11 + a10 + a01 + a00
    if n == 0:
        return None
    p1, p2 = (a11 + a10) / n, (a11 + a01) / n
    l1, u1 = wilson95(a11 + a10, n)
    l2, u2 = wilson95(a11 + a01, n)
    den = (a11 + a10) * (a01 + a00) * (a11 + a01) * (a10 + a00)
    if den == 0:
        phi = 0.0
    else:
        num = a11 * a00 - a10 * a01
        if num > n / 2.0:                        # 連続修正つきの相関係数 φ（Newcombe の方法 10）
            num = num - n / 2.0
        elif num >= 0:
            num = 0.0
        phi = num / math.sqrt(den)
    d = p1 - p2
    lower = d - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    upper = d + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return [lower, upper]


def holm(pvals: dict) -> dict:
    names = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(names)
    out, best, still = {}, 0.0, True
    for idx, k in enumerate(names):
        mult = m - idx
        best = max(best, min(1.0, mult * pvals[k]))
        if still and not (pvals[k] <= SIG / mult + 1e-15):
            still = False
        out[k] = {"p": pvals[k], "p_holm": best, "rejected": still}
    return out


def kappa(g, u, p, a, b, dims):
    gg, uu, pp = g[a:b, dims], u[a:b, dims], p[a:b, dims]
    ok = np.isfinite(gg).all(1) & np.isfinite(uu).all(1) & np.isfinite(pp).all(1)
    if not ok.any():
        return None
    num = float(((gg[ok] - uu[ok]) * (pp[ok] - uu[ok])).sum())
    den = float(((pp[ok] - uu[ok]) ** 2).sum())
    return num / den if den > 1e-12 else None
