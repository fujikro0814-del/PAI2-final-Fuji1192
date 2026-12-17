"""説明資料の図 3（研究の原稿の第 5 版の図 4 を日本語で描いたもの）：記録の再生による境界の比と、
フルロールアウトの境界の比を設定ごとに並べる。

目的
  3 つの面（LIBERO の π0.5、LIBERO の SmolVLA、立方体の課題）で、8 設定を行にして
    印（設定の印）：フルロールアウトの境界の比 r_full（正解）
    小さい点      ：ガイダンスなしの記録の再生による境界の比 r_rec
  を対数の横軸に並べる。r_full ≤ 1.10（境界の基準を満たす）の領域に薄い帯を引く。
  2 つの比で判定（1.10 以下か）が食い違う設定は、点を赤くし、「*」と r_rec の値を添える。
  立方体の課題では、r_rec が記録した推論に割り当てる遅れ（使った遅れ・実際の遅れ・ガイダンス付きの遅れ）で動く。
  使った遅れの値を点で描き、3 通りの最小から最大までを、点の後ろの太い薄い線で示す。印の決まりと図の下の表は fig_rtc_common.py。
入力（読むだけ）
  results/libero/sel_eval.json（LIBERO の truth.rfull と eval.rec_ratio）
  results/libero/sel_eval_own.json（立方体の課題の truth.rfull と eval.rec_ratio＝使った遅れ）
  results/libero/revise_20261215/rv1_start_sens.json（遅れの割り当て a_incl・b_incl・c1_incl の rec_ratio）
  （読み込みは fig_rtc_common.load_v5。使った遅れの値が sel_eval_own.json と一致することをここで確かめる）
出力
  figures/fig_screening.png
動かし方（リポジトリの根で）
  python figures\\make_fig_screening.py
重なり（文字・印・線）は描いた後に機械で数え、残っていれば終了コード 1 で止まる。
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import fig_rtc_common as C  # noqa: E402  データ・印・表・重なりの検査

W = 181
ORDER = ("E10", "E20", "default", "full", "arm", "delay", "beta1", "grip")   # 上から（基準を満たす 5 設定、満たさない 3 設定）
T = {"titles": ("(a) LIBERO・$\\pi_{0.5}$", "(b) LIBERO・SmolVLA", "(c) 立方体の課題"),
     "x": "境界の比（対数の目盛り）",
     "h_full": "フルロールアウトの $r_{\\rm full}$（設定の印）",
     "h_rec": "ガイダンスなしの記録の再生による $r_{\\rm rec}$",
     "h_span": "立方体の課題：遅れの割り当て（使った遅れ・実際の遅れ・ガイダンス付きの遅れ）による幅。点は使った遅れ",
     "h_flip": "判定が食い違う（*：$r_{\\rm rec}$）",
     "h_band": "境界の基準を満たす（1.10 以下）"}
LEFTS, PW, PH, TOP = (12.0, 68.5, 125.0), 51.0, 50.0, 17.0
COLX = [9, 36, 55, 69, 88, 118]
XLIM = (0.93, 2.0)
XTICKS, XMINOR = (1.1, 1.5, 2.0), (1.0,)
DY_FULL, DY_REC = 0.16, -0.17          # 行の中での上下：設定の印は少し上、記録の点は少し下
SPAN_COL = "#cdcdcd"                   # 遅れの割り当ての幅の線の色


def main() -> int:
    C.apply_rc()
    data, _thr = C.load_v5()
    # 使った遅れの値が sel_eval_own.json の eval.rec_ratio と一致するか
    own = json.loads((C.L / "sel_eval_own.json").read_text(encoding="utf-8"))
    for k in ORDER:
        if abs(data["cube"]["pts"][k]["r_rec"]["a_incl"] - own["eval"]["rec_ratio"][k]) > 1e-12:
            raise SystemExit(f"STOP: 使った遅れの r_rec が sel_eval_own.json と違う（{k}）")
    reg = C.Reg()
    tab_top = TOP + PH + 11.0
    H = tab_top + C.table_height(C.TABLE_ORDER, []) + 1.5
    fig = plt.figure(figsize=(W * C.MM, H * C.MM))
    n = len(ORDER)
    flips = {}
    for c, case in enumerate(C.CASES):
        pts = data[case]["pts"]
        ax = C.ax_mm(fig, LEFTS[c], TOP, PW, PH, W, H)
        ax.set_xscale("log")
        ax.set_xlim(*XLIM)
        ax.set_ylim(-0.6, n - 0.4)
        ax.xaxis.set_major_locator(FixedLocator(XTICKS))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{t:.1f}" for t in XTICKS]))
        ax.xaxis.set_minor_locator(FixedLocator(XMINOR))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.axvspan(XLIM[0], C.CUT_R, color=C.FS.BAND, lw=0, zorder=0)
        ax.axvline(C.CUT_R, color=C.FS.MUTED, lw=.8, ls=(0, (3, 2)), zorder=1)
        for r in range(n - 1):                              # 行の区切りの細い線
            ax.axhline(r + 0.5, color="#e4e4e4", lw=.5, zorder=0.5)
        ax.set_title(T["titles"][c], loc="left", fontsize=7.8)
        ax.set_xlabel(T["x"], fontsize=7.5)
        flips[case] = []
        for i, k in enumerate(ORDER):
            y = n - 1 - i
            p = pts[k]
            f = p["r_full"]
            rr = p["r_rec"]
            r = rr["a_incl"] if isinstance(rr, dict) else rr
            flip = (f <= C.CUT_R) != (r <= C.CUT_R)
            if flip:
                flips[case].append(k)
            right = max(f, r)
            if isinstance(rr, dict):                        # 立方体の課題：3 通りの遅れの割り当ての幅
                lo, hi = min(rr.values()), max(rr.values())
                bar, = ax.plot([lo, hi], [y + DY_REC] * 2, color=SPAN_COL, lw=3.4, solid_capstyle="butt", zorder=1.5)
                reg.bars.append((ax, bar))
                right = max(right, hi)
            C.pt(reg, ax, f, y + DY_FULL, k, C.color_of(k))
            dot, = ax.plot([r], [y + DY_REC], ls="", marker="o", ms=3.6, color=C.RED if flip else C.INK, zorder=3.2)
            reg.points.append((ax, dot))
            if flip:
                ax.annotate(f"* {r:.3f}", (right, y + DY_REC), xytext=(4, 0), textcoords="offset points", fontsize=6.5,
                            va="center", ha="left", color=C.RED)
        if c == 0:                                          # 行の見出し：設定の印を軸の左に
            for i, k in enumerate(ORDER):
                C.draw_marker(ax, -0.05, n - 1 - i, k, C.color_of(k), clip=False, transform=ax.get_yaxis_transform())
    handles = [Line2D([], [], ls="", marker="s", ms=5.5, color=C.INK, label=T["h_full"]),
               Line2D([], [], ls="", marker="o", ms=3.6, color=C.INK, label=T["h_rec"]),
               Line2D([], [], color=SPAN_COL, lw=3.4, label=T["h_span"]),
               Line2D([], [], ls="", marker="o", ms=3.6, color=C.RED, label=T["h_flip"]),
               Patch(facecolor=C.FS.BAND, edgecolor=C.FS.MUTED, lw=.6, ls=(0, (3, 2)), label=T["h_band"])]
    # 凡例は 2 段：1 段目に印・点・食い違い、2 段目に遅れの割り当ての幅と帯
    fig.legend(handles=[handles[0], handles[1], handles[3]], loc="upper left", bbox_to_anchor=(LEFTS[0] / W, 1 - 0.8 / H),
               ncol=3, frameon=False, fontsize=6.8, handletextpad=.4, columnspacing=1.2, borderaxespad=0, handlelength=1.4)
    fig.legend(handles=[handles[2], handles[4]], loc="upper left", bbox_to_anchor=(LEFTS[0] / W, 1 - 5.6 / H), ncol=2,
               frameon=False, fontsize=6.8, handletextpad=.4, columnspacing=1.2, borderaxespad=0, handlelength=1.4)
    tab = C.ax_mm(fig, 12, tab_top, 165, H - tab_top, W, H)
    C.key_table(tab, C.TABLE_ORDER, [], 165, COLX)
    probs = C.check(fig, reg)
    fig.savefig(OUT / "fig_screening.png", dpi=200)
    plt.close(fig)
    print(f"saved fig_screening.png ({W} x {H:.1f} mm)")
    for case, ks in flips.items():
        print(f"[fig_screening] judgments differ in {case}: {', '.join(ks) or 'none'}")
    return C.report("fig_screening", probs, reg)


if __name__ == "__main__":
    sys.exit(main())
