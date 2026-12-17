"""説明資料の図 1（研究の原稿の第 5 版の図 2 を日本語で描いたもの）：境界の比と成功率の差の兼ね合い。

目的
  3 つの場合（LIBERO の π0.5、LIBERO の SmolVLA、立方体の課題）を 1 段に並べ、設定ごとに
    横軸：フルロールアウトの境界の比 r_full（対数の目盛り）
    縦軸：ガイダンスなしとの成功率の差 Δ（ポイント、95% 区間の誤差の線）
  を描く。r_full ≤ 1.10（境界の基準を満たす）の領域に薄い帯を引く。
  立方体の課題の面には、8 設定に加えて、立方体の課題だけで試した 4 設定（並進だけ範囲 44、回転だけ範囲 44、
  重複区間全体を VJP でガイド、範囲 6）を灰色の印で描く。図の下に設定の表（印の決まりは fig_rtc_common.py）。
入力（読むだけ。読み込みは fig_rtc_common.load_v5）
  LIBERO：results/libero/sel_eval.json（r_full）、s12_analysis.json（Δ と区間。8 設定がそろう対の組、π0.5 1862 対・SmolVLA 1858 対）
  立方体の課題：results/libero/sel_eval_own.json・sel_eval_own_e06.json、revise_20261215/rv1_unreported.json（r_full と Δ）、
                revise_20261215/rv6_seed.json の seed_cr（場面の種 20 を単位にした頑健な区間）
  （先に scripts/conf/revise/values_v5.py で values_v5.json を作っておく）
出力
  figures/fig_tradeoff.png
動かし方（リポジトリの根で）
  python figures\\make_fig_tradeoff.py
重なり（文字・印・誤差の線）は描いた後に機械で数え、残っていれば終了コード 1 で止まる。印が重なる組は横にずらし、ずらした幅を出力する。
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import fig_rtc_common as C  # noqa: E402  データ・印・表・重なりの検査

W = 181                     # 図の幅（mm）。高さは表の長さから決める
T = {"titles": ("(a) LIBERO・$\\pi_{0.5}$", "(b) LIBERO・SmolVLA", "(c) 立方体の課題"),
     "x": "フルロールアウトの境界の比 $r_{\\rm full}$（対数の目盛り）",
     "y": "ガイダンスなしとの成功率の差（ポイント）",
     "band": "境界の基準を満たす（$r_{\\rm full}$ ≤ 1.10）",
     "foot": ["誤差の線：95% 区間。LIBERO は試行の対の Newcombe の区間、",
              "立方体の課題は場面の種（20）を単位にした頑健な区間。"]}
LEFTS, PW, PH, TOP = (15.5, 70.0, 124.5), 45.0, 50.0, 13.0
COLX = [9, 36, 55, 69, 88, 118]
XLIM = (0.93, 2.25)                       # 横軸（r_full）の範囲。全面で同じ
XTICKS = (1.1, 1.5, 2.0)                  # 数を書く目盛り（1.0 は 1.1 と文字がくっつくので、数なしの短い目盛りにする）
XMINOR = (1.0,)
ORDER_LIB = C.KEYS                                        # LIBERO の 8 設定
ORDER_CUBE = C.KEYS + ("T44", "Q44", "vjp", "E06")        # 立方体の課題は 12 設定
TABLE_KEYS = C.TABLE_ORDER + ("T44", "Q44", "vjp", "E06")


def ylim_of(pts, keys):
    """誤差の線がすべて入る縦の範囲（上下に少し余白）。"""
    lo = min(pts[k]["lo"] for k in keys)
    hi = max(pts[k]["hi"] for k in keys)
    pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def main() -> int:
    C.apply_rc()
    data, _thr = C.load_v5()
    reg = C.Reg()
    tab_top = TOP + PH + 13.0                              # 表の上端（mm）
    H = tab_top + C.table_height(TABLE_KEYS, T["foot"]) + 1.5     # 図の高さ（mm）は表の長さで決まる
    fig = plt.figure(figsize=(W * C.MM, H * C.MM))
    for c, case in enumerate(C.CASES):
        pts = data[case]["pts"]
        keys = ORDER_CUBE if case == "cube" else ORDER_LIB
        ax = C.ax_mm(fig, LEFTS[c], TOP, PW, PH, W, H)
        ax.set_xscale("log")
        ax.set_xlim(*XLIM)
        ax.set_ylim(*ylim_of(pts, keys))
        ax.xaxis.set_major_locator(FixedLocator(XTICKS))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{t:.1f}" for t in XTICKS]))
        ax.xaxis.set_minor_locator(FixedLocator(XMINOR))
        ax.xaxis.set_minor_formatter(NullFormatter())
        # 境界の基準を満たす領域（r_full ≤ 1.10）の薄い帯と、上限 1.10 の破線
        ax.axvspan(XLIM[0], C.CUT_R, color=C.FS.BAND, lw=0, zorder=0)
        ax.axvline(C.CUT_R, color=C.FS.MUTED, lw=.8, ls=(0, (3, 2)), zorder=1)
        ax.axhline(0, color=C.GREY, lw=.6, zorder=1)
        ax.set_title(T["titles"][c], loc="left", fontsize=7.8)
        rows = [(k, pts[k]["r_full"], pts[k]["d"], pts[k]["lo"], pts[k]["hi"], C.color_of(k)) for k in keys]
        xs = C.place(reg, ax, fig, rows, T["titles"][c])
        # ずらした印が上限 1.10 の反対側へ渡っていないか（渡っていたら止まる）
        for k in keys:
            if (xs[k] <= C.CUT_R) != (pts[k]["r_full"] <= C.CUT_R):
                raise SystemExit(f"STOP: {k} の印が 1.10 の反対側へずれた（{pts[k]['r_full']:.3f} → {xs[k]:.3f}）")
        if c == 0:
            ax.set_ylabel(T["y"], fontsize=7.5)
        if c == 1:
            ax.set_xlabel(T["x"], fontsize=8)
    fig.legend(handles=[Patch(facecolor=C.FS.BAND, edgecolor=C.FS.MUTED, lw=.6, ls=(0, (3, 2)), label=T["band"])],
               loc="upper left", bbox_to_anchor=(LEFTS[0] / W, 1 - 1.0 / H), frameon=False, fontsize=7.2,
               handlelength=1.6, borderaxespad=0)
    tab = C.ax_mm(fig, 12, tab_top, 165, H - tab_top, W, H)
    C.key_table(tab, TABLE_KEYS, T["foot"], 165, COLX)
    probs = C.check(fig, reg)
    fig.savefig(OUT / "fig_tradeoff.png", dpi=200)
    plt.close(fig)
    print(f"saved fig_tradeoff.png ({W} x {H:.1f} mm)")
    return C.report("fig_tradeoff", probs, reg)


if __name__ == "__main__":
    sys.exit(main())
