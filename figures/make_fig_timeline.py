"""新しいチャンクの各ステップのガイダンスの重み W_i と、推論遅延の区間・実行区間の模式図を、日本語版と英語版で描く。
データは読まず、重みは論文の式（指数減衰・線形減衰）で計算する。H=50、s=6、d=4（LIBERO の実験と同じ）。
範囲 10・指数減衰だけを強調の色（fig_style.py の ACCENT）で描き、ほかは灰色の線の種類で分ける。
このスクリプトと同じフォルダに fig_timeline.pdf・.png（日本語）と fig_timeline_en.pdf・.png（英語）を書く。

  python figures\\make_fig_timeline.py"""
from pathlib import Path
import math
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import fig_style as FS  # noqa: E402

H, D, S = 50, 4, 6
OVERLAP = H - S


def w(E, sched):
    i = np.arange(H)
    out = np.zeros(H)
    out[i < D] = 1.0
    if sched == "hard":
        return out
    c = (E - i) / (E - D + 1)
    mid = (i >= D) & (i < E)
    out[mid] = c[mid] * (np.exp(c[mid]) - 1) / (math.e - 1) if sched == "exp" else c[mid]
    return out


LAB = {"ja": {"x": "新しいチャンクのステップ $i$", "y": "重み $W_i$", "delay": "推論遅延の区間", "exec": "実行区間",
              "ovl": "前チャンクとの重なりの終わり", "s": ["遅延区間のみ（hard masking）", "範囲 10・指数減衰", "LeRobot 既定（範囲 10・線形減衰）", "重複区間全体（44・指数減衰）"]},
       "en": {"x": "Step $i$ of the new chunk", "y": "Weight $W_i$", "delay": "delay window", "exec": "execution window",
              "ovl": "end of overlap", "s": ["Delay-only (hard masking)", "Horizon 10, exponential decay", "LeRobot default (10, linear decay)", "Full-overlap (44, exponential decay)"]}}
# (ガイダンス範囲 E, 重みの形, 線の種類, 色, 太さ)。範囲 10・指数減衰（選定法が選ぶ設定）だけ強調の色
CURVES = [(D, "hard", "-", FS.INK, 2.0), (10, "exp", "-", FS.ACCENT, 2.0), (10, "lin", "--", FS.INK, 1.4), (OVERLAP, "exp", ":", FS.INK, 1.8)]

for lang, lab in LAB.items():
    FS.apply(lang)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.axvspan(-0.5, D - 0.5, color=FS.BAND, lw=0)
    ax.axvspan(D - 0.5, D + S - 0.5, color=FS.ACCENT_TINT, lw=0)
    ax.text(-0.3, 1.17, lab["delay"], ha="left", va="center", fontsize=8, color=FS.TEXT)
    ax.text(D - 0.3, 1.05, lab["exec"], ha="left", va="center", fontsize=8, color=FS.TEXT)
    ax.axvline(OVERLAP - 0.5, color=FS.MUTED, lw=0.8)
    ax.text(OVERLAP - 0.9, 1.17, lab["ovl"], ha="right", va="center", fontsize=8, color=FS.MUTED)
    for (E, sch, ls, col, lw_), name in zip(CURVES, lab["s"]):
        ax.step(np.arange(H), w(E, sch), where="mid", ls=ls, color=col, lw=lw_, label=name)
    ax.set_xlim(-0.5, H - 0.5)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks(sorted({0, D, D + S, 10, 20, 30, OVERLAP, H}))   # D + S と 10 は同じ値なので 1 つにまとめる
    ax.set_xlabel(lab["x"])
    ax.set_ylabel(lab["y"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(0.97, 0.5), frameon=False, fontsize=7.5)
    fig.tight_layout()
    suffix = "" if lang == "ja" else "_en"
    fig.savefig(OUT / f"fig_timeline{suffix}.pdf")
    fig.savefig(OUT / f"fig_timeline{suffix}.png", dpi=200)
    plt.close(fig)
print("saved")
