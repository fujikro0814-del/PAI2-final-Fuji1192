"""共通の 8 設定の境界の比を、フルロールアウトとガイダンスなしの記録の再生で比べる図（fig_screening.png）。

左から LIBERO の π0.5、SmolVLA、別の操作課題（図では「立方体の課題」）。白抜きの四角はフルロールアウトの境界の比、塗りの丸は
記録による境界の比。帯は比が 1.10 以下（基準を満たす範囲）。2 つの比で判定（1.10 以下か）が一致しない設定は強調の色で描き、
* と記録による比を添える。各面の下に、全記録で選ばれる設定を書く：記録による選定法（記録による比 ≤ 1.10 の中で κmax が最小。
選び方 M1）、最初のステップによる選定法（最初のステップの追従度 ≥ 0.50 の中で κmax が最小）、閉ループの判定（フルロールアウトの
比 ≤ 1.10 の中で κmax が最小。O1）。LIBERO の最初のステップの閾値はこのデータで決めたもの。
値：sel_eval.json（LIBERO の truth.rfull・eval.rec_ratio・eval.point）、sel_eval_own.json（立方体の課題）、first_step_libero.json
（LIBERO の最初のステップによる選定法）。results/libero の JSON だけを読む。

  python figures/make_fig_screening.py      同じフォルダに fig_screening.png を書く"""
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
CUT = 1.10                                         # 境界の比の上限
ORDER = ["E10", "E20", "default", "full", "arm", "delay", "beta1", "grip"]   # 上から並べる順（共通の 8 設定の呼び名）
LABEL = {"E10": "範囲10", "E20": "範囲20", "default": "既定", "full": "全体", "arm": "並進回転のみ", "delay": "遅延のみ",
         "beta1": "全体β=1", "grip": "グリッパのみ"}
KEYS = ["libero_pi05", "libero_sv", "own"]          # own：別の操作課題（立方体の箱入れ。sel_eval_own.json）
T = {"titles": ("(a) LIBERO・$\\pi_{0.5}$", "(b) LIBERO・SmolVLA", "(c) 立方体の課題"),
     "x": "境界の比", "rep": "記録による選定法：{}", "fs": "最初のステップによる選定法：{}", "full": "閉ループの判定：{}", "sep": "，",
     "h1": "フルロールアウト", "h2": "ガイダンスなしの記録の再生", "h3": "上限 1.10",
     "h4": "判定が一致しない（*：記録による比）", "left": 0.115, "none": "なし"}


def main():
    FS.apply("ja", size=8.5)
    sel = json.loads((L / "sel_eval.json").read_text(encoding="utf-8"))["cases"]
    own = json.loads((L / "sel_eval_own.json").read_text(encoding="utf-8"))
    sel["own"] = {"truth": own["truth"], "eval": own["eval"]}
    # 最初のステップによる選定法（最初のステップの追従度 ≥ 0.50 の中で κmax が最小）の全記録での選択。LIBERO は閾値を決めたデータ
    fsl = json.loads((L / "first_step_libero.json").read_text(encoding="utf-8"))["cases"]
    fs_sel = {"libero_pi05": fsl["libero_pi05"]["rule_8"]["selection"], "libero_sv": fsl["libero_sv"]["rule_8"]["selection"],
              "own": own["prospective"]["H2"]["point_8"]["selection"]}
    fig, axes = plt.subplots(1, 3, figsize=(181 * MM, 84 * MM), sharey=True)
    for ax, key, title in zip(axes, KEYS, T["titles"]):
        b = sel[key]
        full, rec = b["truth"]["rfull"], b["eval"]["rec_ratio"]
        ax.axvspan(0.6, CUT, color=FS.ACCENT_TINT, lw=0, zorder=0)
        ax.axvline(CUT, color=FS.MUTED, lw=0.9, ls=(0, (3, 2)), zorder=1)
        for k, c in enumerate(ORDER):
            y = len(ORDER) - 1 - k
            f, r = full[c], rec[c]
            flip = (f <= CUT) != (r <= CUT)          # 2 つの比で判定が一致しない
            col = FS.ACCENT if flip else FS.INK
            ax.plot([f, r], [y, y], color=col, lw=1.1, zorder=2)
            ax.plot(f, y, marker="s", ms=5, mfc="white", mec=FS.INK, mew=1.1, zorder=3)
            ax.plot(r, y, marker="o", ms=5, color=FS.INK if not flip else FS.ACCENT, zorder=3)
            if flip:
                ax.annotate(f"* {r:.3f}", (max(f, r), y), xytext=(5, 0), textcoords="offset points", fontsize=7.5,
                            va="center", ha="left", color=FS.ACCENT)
        ax.set_xlim(0.6, 1.95)
        ax.set_xticks([0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9])
        ax.set_yticks(range(len(ORDER)))
        ax.set_yticklabels([LABEL[c] for c in reversed(ORDER)])
        ax.set_ylim(-0.6, len(ORDER) - 0.4)
        ax.set_xlabel(T["x"])
        ax.set_title(title, fontsize=8.5, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        m1 = b["eval"]["point"]["M1"]["selection"]
        o1 = b["eval"]["point"]["O1"]["selection"]
        txt = (T["rep"].format(T["sep"].join(LABEL[c] for c in m1) or T["none"]) + "\n"
               + T["fs"].format(T["sep"].join(LABEL[c] for c in fs_sel[key]) or T["none"]) + "\n"
               + T["full"].format(T["sep"].join(LABEL[c] for c in o1) or T["none"]))
        ax.text(0.5, -0.29, txt, transform=ax.transAxes, ha="center", va="top", fontsize=8, color=FS.TEXT)
    h1 = plt.Line2D([], [], marker="s", ls="", mfc="white", mec=FS.INK, mew=1.1, ms=5, label=T["h1"])
    h2 = plt.Line2D([], [], marker="o", ls="", color=FS.INK, ms=5, label=T["h2"])
    h3 = plt.Line2D([], [], color=FS.MUTED, lw=0.9, ls=(0, (3, 2)), label=T["h3"])
    h4 = plt.Line2D([], [], marker="o", ls="-", color=FS.ACCENT, ms=5, lw=1.1, label=T["h4"])
    fig.legend(handles=[h1, h2, h3, h4], loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.4, columnspacing=1.2)
    fig.subplots_adjust(left=T["left"], right=0.99, top=0.85, bottom=0.36, wspace=0.14)
    fig.savefig(OUT / "fig_screening.png", dpi=200)
    plt.close(fig)
    print("saved", OUT / "fig_screening.png")


if __name__ == "__main__":
    main()
