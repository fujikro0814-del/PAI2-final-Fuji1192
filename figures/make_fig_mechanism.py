"""実行区間の最初のステップの追従度と、それ以降の追従度が何を分けるかの図（fig_mechanism.png）。

上の段：最初のステップの並進・回転の追従度（ガイダンスなしの記録の推論の中央値）と、フルロールアウトの境界の比。
        破線は境界の比の上限 1.10、点線は最初のステップの追従度の閾値 0.50。
下の段：それ以降（実行区間の 2 番目のステップから最後まで）の並進・回転の追従度と、ガイダンスなしとの成功率の差 Δ（95 % 信頼区間）。
境界の基準（比 ≤ 1.10）を満たす設定を塗りの丸、満たさない設定を×で描く。左から LIBERO の π0.5、SmolVLA（この関係を見つけるのに
使った記録）、別の操作課題（図では「立方体の課題」。見つけるのに使っていない記録）。範囲 10 だけ強調の色で描く。
立方体の課題の白抜きの四角は範囲 6（最初のステップによる選定法が 15 候補から選び、8 設定の評価の後に実行した確認）。
値：LIBERO は first_step_libero.json（追従度と境界の比）と s11_analysis.json・s12_analysis.json（Δ と区間。fig_core.png と同じ）。
    立方体の課題は sel_eval_own.json（windows と paired）、範囲 6 は sel_eval_own_cands15.json と sel_eval_own_e06.json。
results/libero の JSON だけを読む。

  python figures/make_fig_mechanism.py      同じフォルダに fig_mechanism.png を書く"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import fig_style as FS  # noqa: E402  色と字体

L = OUT.parent / "results" / "libero"
MM = 1 / 25.4                                      # mm → インチ
CUT_R, CUT_F = 1.10, 0.50                          # 境界の比の上限、最初のステップの追従度の閾値
COMMON = ("delay", "E10", "E20", "default", "beta1", "full", "grip", "arm")   # 共通の 8 設定の呼び名（sel_eval.py と同じ）
LIB_NAME = {"delay": "ZEROSb5", "E10": "E10b5", "E20": "E20b5", "default": "E10Lb10", "beta1": "E44b1", "full": "E44b5",
            "grip": "H44b5", "arm": "R44b5"}
LAB = {"delay": "遅延のみ", "E10": "範囲10", "E20": "範囲20", "default": "既定", "beta1": "全体β=1", "full": "全体",
       "grip": "グリッパのみ", "arm": "並進回転のみ"}
T = {"titles": ("(a) LIBERO・$\\pi_{0.5}$", "(b) LIBERO・SmolVLA", "(c) 立方体の課題"),
     "titles2": ("(d) LIBERO・$\\pi_{0.5}$", "(e) LIBERO・SmolVLA", "(f) 立方体の課題"),
     "x1": "最初のステップの追従度（並進・回転）", "y1": "フルロールアウトの境界の比",
     "x2": "それ以降の追従度（並進・回転）", "y2": "ガイダンスなしとの差 $\\Delta$（ポイント）",
     "elig": "なめらか（比 1.10 以下）", "inel": "なめらかでない（比 1.10 超）", "h6": "範囲 6（15 候補から）", "h6lab": "範囲 6", "ci": "95 % 信頼区間"}


def load():
    """3 つの場合の点の一覧と、範囲 6 の点を返す。点は設定・最初のステップ・それ以降の追従度・境界の比・Δ とその 95 % 区間。"""
    fs = json.loads((L / "first_step_libero.json").read_text(encoding="utf-8"))["cases"]
    s11 = json.loads((L / "s11_analysis.json").read_text(encoding="utf-8"))["blocks"]
    s12 = json.loads((L / "s12_analysis.json").read_text(encoding="utf-8"))["blocks"]
    held = ("E20b5", "R44b5")                      # 評価用の 2 設定の Δ は s12_analysis.json から読む
    cases = []
    for label, m in (("libero_pi05", "pi05"), ("libero_sv", "sv")):
        pts = []
        for c in COMMON:
            v = fs[label]["by_setting"][c]
            nm = LIB_NAME[c]
            src = s12 if nm in held else s11
            dd = src[m]["vs_naive_pick"][nm]
            pts.append({"c": c, "first": v["first"], "rest": v["rest"], "ratio": v["rfull"],
                        "d": dd["diff_pt"], "lo": dd["ci95_pt"][0], "hi": dd["ci95_pt"][1]})
        cases.append(pts)
    own = json.loads((L / "sel_eval_own.json").read_text(encoding="utf-8"))
    pts = []
    for c in COMMON:
        w = own["windows"]["by_setting"][c]
        pv = own["paired"]["vs_none"][c]
        pts.append({"c": c, "first": w["first"], "rest": w["rest"], "ratio": w["rfull"],
                    "d": pv["diff_pt"], "lo": pv["ci95_pt"][0], "hi": pv["ci95_pt"][1]})
    cases.append(pts)
    # 範囲 6（最初のステップによる選定法が 15 候補から選び、8 設定の評価の後に実行した確認。sel_eval_own_cands15.json と sel_eval_own_e06.json）
    c15 = json.loads((L / "sel_eval_own_cands15.json").read_text(encoding="utf-8"))["cands"]["E06b5"]
    e06 = json.loads((L / "sel_eval_own_e06.json").read_text(encoding="utf-8"))
    h6 = {"first": c15["first"], "rest": c15["later"], "ratio": e06["rfull"], "d": e06["vs_none"]["diff_pt"],
          "lo": e06["vs_none"]["ci95_pt"][0], "hi": e06["vs_none"]["ci95_pt"][1]}
    return cases, h6


# 名前の置き場所（ポイント単位のずらし。面の番号 → {呼び名: ずらし}）。指定のない点は (4, 3)。
# 上の段：基準を外れた点（×）と範囲 10 だけに名前を付ける（基準を満たす点は 1 か所に固まるので名前を付けない）。下の段は全部の点に付ける。
NUDGE_TOP = {
    0: {"delay": (0, -10), "grip": (0, 9), "beta1": (5, -1), "E10": (-4, 8)},
    1: {"delay": (6, -4), "grip": (6, 0), "beta1": (5, 5), "E10": (-4, 8), "arm": (5, 7)},
    2: {"delay": (5, -1), "grip": (5, -1), "beta1": (5, -1), "E10": (-4, 8)},
}
NUDGE_BOT = {
    0: {"delay": (5, 12), "beta1": (5, 5), "E10": (5, -7), "grip": (5, -7), "E20": (-5, -9), "default": (5, 5), "arm": (-6, 0), "full": (5, -6)},
    1: {"delay": (5, 12), "beta1": (5, 10), "E10": (6, -2), "grip": (5, -9), "E20": (-5, -9), "default": (5, 5), "arm": (-6, 0), "full": (5, -6)},
    2: {"delay": (0, 22), "beta1": (5, 12), "E10": (5, -7), "grip": (0, -22), "E20": (-5, -9), "default": (5, 6), "arm": (-6, 2), "full": (5, -6)},
}


def put(ax, text, xy, dxdy, colr):
    """点 xy の名前を、ポイント単位で dxdy だけずらして書く（dx の符号で左寄せ・中央・右寄せを決める）。"""
    dx, dy = dxdy
    ha = "left" if dx > 0 else ("center" if dx == 0 else "right")
    ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", fontsize=7, color=colr, ha=ha, va="center")


def main():
    FS.apply("ja", size=8.5)
    cases, h6 = load()
    fig, axes = plt.subplots(2, 3, figsize=(181 * MM, 124 * MM))
    for col, pts in enumerate(cases):
        ax = axes[0, col]
        ax.axhspan(0.5, CUT_R, color=FS.BAND, lw=0, zorder=0)
        ax.axhline(CUT_R, color=FS.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axvline(CUT_F, color=FS.MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
        for p in pts:
            colr = FS.ACCENT if p["c"] == "E10" else FS.INK
            elig = p["ratio"] <= CUT_R
            if elig:
                ax.plot(p["first"], p["ratio"], marker="o", ms=5, color=colr, zorder=3)
            else:
                ax.plot(p["first"], p["ratio"], marker="x", ms=5.5, color=colr, mew=1.4, ls="", zorder=3)
            if not elig or p["c"] == "E10":
                put(ax, LAB[p["c"]], (p["first"], p["ratio"]), NUDGE_TOP[col].get(p["c"], (4, 3)), colr)
        if col == 2:     # 範囲 6（白抜きの四角）
            ax.plot(h6["first"], h6["ratio"], marker="s", ms=5, mfc="white", mec=FS.INK, mew=1.1, zorder=4)
            put(ax, T["h6lab"], (h6["first"], h6["ratio"]), (-5, 7), FS.INK)
        ax.set_xlim(0.0, 1.05)
        ax.set_ylim(0.8, max(2.0, max(p["ratio"] for p in pts) + 0.12))
        ax.set_title(T["titles"][col], fontsize=8.5, loc="left")
        ax.set_xlabel(T["x1"], fontsize=8)
        if col == 0:
            ax.set_ylabel(T["y1"], fontsize=8)
        ax2 = axes[1, col]
        ax2.axhline(0, color=FS.AXIS, lw=0.8, zorder=0)
        for p in pts:
            colr = FS.ACCENT if p["c"] == "E10" else FS.INK
            elig = p["ratio"] <= CUT_R
            ax2.plot([p["rest"], p["rest"]], [p["lo"], p["hi"]], color=colr, lw=0.9, zorder=2)
            if elig:
                ax2.plot(p["rest"], p["d"], marker="o", ms=5, color=colr, zorder=3)
            else:
                ax2.plot(p["rest"], p["d"], marker="x", ms=5.5, color=colr, mew=1.4, ls="", zorder=3)
            put(ax2, LAB[p["c"]], (p["rest"], p["d"]), NUDGE_BOT[col].get(p["c"], (4, 3)), colr)
        if col == 2:
            ax2.plot([h6["rest"], h6["rest"]], [h6["lo"], h6["hi"]], color=FS.INK, lw=0.9, zorder=2)
            ax2.plot(h6["rest"], h6["d"], marker="s", ms=5, mfc="white", mec=FS.INK, mew=1.1, zorder=4)
            put(ax2, T["h6lab"], (h6["rest"], h6["d"]), (8, 10), FS.INK)
            ax2.set_ylim(top=14)       # 遅延のみの名前を縦線の上に置く余白
        ax2.set_xlim(-0.03, 1.0)
        ax2.set_title(T["titles2"][col], fontsize=8.5, loc="left")
        ax2.set_xlabel(T["x2"], fontsize=8)
        if col == 0:
            ax2.set_ylabel(T["y2"], fontsize=8)
        for a in (ax, ax2):
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
    h1 = plt.Line2D([], [], marker="o", ls="", color=FS.INK, ms=5, label=T["elig"])
    h2 = plt.Line2D([], [], marker="x", ls="", color=FS.INK, mew=1.4, ms=5.5, label=T["inel"])
    h4 = plt.Line2D([], [], marker="s", ls="", mfc="white", mec=FS.INK, mew=1.1, ms=5, label=T["h6"])
    h3 = plt.Line2D([], [], color=FS.INK, lw=0.9, label=T["ci"])
    fig.legend(handles=[h1, h2, h4, h3], loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=1.3, w_pad=1.0)
    fig.savefig(OUT / "fig_mechanism.png", dpi=200)
    plt.close(fig)
    print("saved", OUT / "fig_mechanism.png")


if __name__ == "__main__":
    main()
