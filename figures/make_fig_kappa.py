"""説明資料の模式図：追従度 κ の意味（u から p への方向へ、g − u がどれだけ進んだか）と、その式。
データは読まない。色は fig_style.py（選ばれた設定と同じ青）。
  python figures/make_fig_kappa.py   -> figures/fig_kappa.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as FS  # noqa: E402

OUT = Path(__file__).resolve().parent
FS.apply("ja", size=11)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.0), gridspec_kw={"width_ratios": [1.0, 1.05]})
u, p, g = (0.0, 0.0), (1.0, 0.0), (0.38, 0.42)
kw = dict(arrowstyle="-|>", mutation_scale=14, lw=1.8)
ax.annotate("", p, u, arrowprops=dict(color=FS.INK, ls="--", **kw))      # u → p（前のチャンクの方向）
ax.annotate("", g, u, arrowprops=dict(color=FS.ACCENT, **kw))            # u → g（ガイダンスによる変位）
ax.plot([g[0], g[0]], [g[1], 0], color=FS.MUTED, lw=1.0, ls=":")         # 射影
ax.plot([0, g[0]], [-0.06, -0.06], color=FS.ACCENT, lw=4, solid_capstyle="butt")
for (x, y), name, dx, dy in ((u, "$u$", -0.06, -0.02), (p, "$p$", 0.03, -0.02), (g, "$g$", 0.03, 0.02)):
    ax.plot([x], [y], "o", color=FS.ACCENT if name == "$g$" else FS.INK, ms=7, zorder=3)
    ax.text(x + dx, y + dy, name, fontsize=15, ha="right" if dx < 0 else "left", va="center")
ax.text(0.5, 0.05, "前のチャンクの方向 $p-u$", ha="center", va="bottom", fontsize=10, color=FS.INK)
ax.text(0.19, 0.30, "ガイダンスによる\n変位 $g-u$", ha="right", va="center", fontsize=10, color=FS.ACCENT)
ax.text(0.19, -0.11, "$\\kappa$（ここでは約 0.4）", ha="center", va="top", fontsize=10.5, color=FS.ACCENT)
ax.text(0.0, -0.30, "$\\kappa=0$：前のチャンクの方へ動かない", ha="left", fontsize=9.5, color=FS.TEXT)
ax.text(0.0, -0.40, "$\\kappa=1$：$p$ と同じところまで動く", ha="left", fontsize=9.5, color=FS.TEXT)
ax.set_xlim(-0.15, 1.12)
ax.set_ylim(-0.45, 0.55)
ax.axis("off")
ax2.axis("off")
ax2.text(0.0, 0.78, "$\\kappa(R,D)=\\dfrac{\\sum_{i\\in R}\\;\\;\\sum_{k\\in D}\\;(g_{ik}-u_{ik})(p_{ik}-u_{ik})}"
                    "{\\sum_{i\\in R}\\;\\;\\sum_{k\\in D}\\;(p_{ik}-u_{ik})^2}$", fontsize=13, va="center", ha="left")
ax2.text(0.0, 0.40, "$u$：ガイダンスなしのチャンク　$g$：ガイダンスありのチャンク\n"
                    "$p$：前のチャンクの未実行部分（同じ時刻にそろえる）\n"
                    "$R$：ステップの集合（実行区間）　$D$：次元の集合\n"
                    "（並進・回転の 6 次元、グリッパの 1 次元）", fontsize=9.5, va="top", ha="left", linespacing=1.6)
fig.tight_layout()
fig.savefig(OUT / "fig_kappa.png", dpi=220)
print("saved", OUT / "fig_kappa.png")
