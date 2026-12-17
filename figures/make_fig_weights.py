"""説明資料の図 4（研究の原稿の第 5 版の図 1 を日本語で描いたもの）：新しいチャンクの各ステップのガイダンスの重み W_i
（LIBERO：チャンクの長さ H = 50、実行の間隔 s = 6、推論遅延 d = 4）。
(a) チャンク全体、(b) 実行区間（ステップ 4〜9、制御器に送る 6 ステップ）を拡大。
データは読まない（重みは LeRobot 0.6.1 の get_prefix_weights と同じ式）。範囲 10・指数減衰だけを強調の色（青）で描く。
図の重みは、ガイダンスの係数 min(β, c_τ) を含まない。

出力：figures/fig_weights.png
動かし方（リポジトリの根で）：python figures\\make_fig_weights.py
"""
from pathlib import Path
import math
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import fig_style as FS  # noqa: E402  色と字体

H, D, S = 50, 4, 6
OVERLAP = H - S          # 前のチャンクと重なる最後のステップの次（44）
MM = 1 / 25.4


def weights(E, sched):
    """推論遅延の区間（ステップ 0〜d−1）は 1、範囲 E の手前まで減衰、その先は 0。"""
    i = np.arange(H)
    w = np.zeros(H)
    w[i < D] = 1.0
    if sched == "hard":
        return w
    c = (E - i) / (E - D + 1)
    mid = (i >= D) & (i < E)
    w[mid] = c[mid] * np.expm1(c[mid]) / (math.e - 1) if sched == "exp" else c[mid]
    return w


# (範囲, 重みの形, 線の種類, 色, 太さ, 呼び名の鍵)
CURVES = [(D, "hard", (0, (1, 1.2)), FS.INK, 1.6, "hard"),
          (10, "exp", "-", FS.ACCENT, 2.0, "e10"),
          (10, "lin", "--", FS.INK, 1.3, "default"),
          (OVERLAP, "exp", (0, (5, 1.5, 1, 1.5)), FS.INK, 1.3, "full")]

T = {"hard": "遅延のみ（推論遅延の区間だけ）", "e10": "範囲10・指数減衰",
     "default": "範囲10・線形減衰（LeRobot 既定）", "full": "全体（重なり 44 ステップ）・指数減衰",
     "delay": "遅延", "exec": "実行区間", "ovl": "重なりの終わり", "sent": "制御器に送るステップ",
     "x": "新しいチャンクのステップ $i$", "y": "ガイダンスの重み $W_i$",
     "ta": "(a) チャンク全体", "tb": "(b) 実行区間（ステップ 4〜9）"}


def main():
    FS.apply("ja", size=8.5)
    fig, axes = plt.subplots(1, 2, figsize=(181 * MM, 62 * MM), gridspec_kw={"width_ratios": [1.55, 1.0]})
    for k, ax in enumerate(axes):
        lo, hi = (-0.5, H - 0.5) if k == 0 else (D - 0.5, D + S - 0.5)
        if k == 0:
            ax.axvspan(-0.5, D - 0.5, color=FS.BAND, lw=0)
            ax.axvspan(D - 0.5, D + S - 0.5, color=FS.ACCENT_TINT, lw=0)
            ax.axvline(OVERLAP - 0.5, color=FS.MUTED, lw=0.8, ls=(0, (3, 2)))
            ax.text(D - 0.8, 1.12, T["delay"], ha="right", va="bottom", fontsize=8, color=FS.TEXT)
            ax.text(D + 0.2, 1.12, T["exec"], ha="left", va="bottom", fontsize=8, color=FS.ACCENT)
            ax.text(OVERLAP - 1.0, 1.12, T["ovl"], ha="right", va="bottom", fontsize=8, color=FS.MUTED)
            ax.set_xticks([0, D, D + S, 20, 30, 40, OVERLAP, H])
        else:
            ax.axvspan(lo, hi, color=FS.ACCENT_TINT, lw=0)
            ax.set_xticks(range(D, D + S))
            ax.text((lo + hi) / 2, 1.12, T["sent"], ha="center", va="bottom", fontsize=8, color=FS.ACCENT)
        for E, sch, ls, col, lw_, key in CURVES:
            ax.step(np.arange(H), weights(E, sch), where="mid", ls=ls, color=col, lw=lw_, label=T[key])
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xlabel(T["x"])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(T["ta"] if k == 0 else T["tb"], fontsize=8.5, loc="left", pad=14)
    axes[0].set_ylabel(T["y"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(OUT / "fig_weights.png", dpi=200)
    plt.close(fig)
    print("saved fig_weights.png")


if __name__ == "__main__":
    main()
