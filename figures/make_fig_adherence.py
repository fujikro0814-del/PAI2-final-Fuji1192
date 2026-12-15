"""実行区間の追従度と、ガイダンスなしとの成功率の差の図（fig_adherence.png）。

上の段は並進・回転とグリッパの追従度の大きい方（κmax）、下の段は並進・回転の追従度（κarm）。左から LIBERO の π0.5、SmolVLA、
別の操作課題（図では「立方体の課題」）。LIBERO の追従度は分岐点の中央値（s11_posthoc_channels.json の indices）、差は開発用の 6 設定が
s11_analysis.json（1,866・1,862 組）、評価用の 2 設定が s12_analysis.json（1,862・1,858 組）の vs_naive_pick。
立方体の課題の追従度はガイダンスなしの記録（120 試行）の推論の中央値（sel_eval_own.json の eval.kappa）、差は sel_eval_own.json の
paired（300 組）。立方体の課題は指標を決めるのに使っていないので、8 設定とも評価用として描く。
塗りの丸は開発用、白抜きの菱形は評価用の設定、縦の線は対の差の 95 % 信頼区間。範囲 10 だけ強調の色で描く。
results/libero の JSON だけを読む。

  python figures/make_fig_adherence.py      同じフォルダに fig_adherence.png を書く"""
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
# 設定 → 短い名前の鍵（点の名前の置き場所の表もこの鍵で引く）
SHORT = {"ZEROSb5": "Delay", "E10b5": "E10", "E20b5": "E20", "E10Lb10": "Default", "E44b1": "Full β=1", "E44b5": "Full",
         "H44b5": "Grip", "R44b5": "Arm"}
# 図に出す名前
LABEL_JA = {"Delay": "遅延のみ", "E10": "範囲10", "E20": "範囲20", "Default": "既定", "Full β=1": "全体β=1", "Full": "全体",
            "Grip": "グリッパのみ", "Arm": "並進回転のみ"}
DEV_L = ("ZEROSb5", "E10b5", "H44b5", "E10Lb10", "E44b1", "E44b5")    # LIBERO の開発用の 6 設定
HELD_L = ("E20b5", "R44b5")                                           # LIBERO の評価用の 2 設定
CUBE = {"delay": "ZEROSb5", "E10": "E10b5", "E20": "E20b5", "default": "E10Lb10", "beta1": "E44b1", "full": "E44b5",
        "grip": "H44b5", "arm": "R44b5"}                              # sel_eval_own.json の共通名 → 設定
T = {"titles": ("(a) LIBERO・$\\pi_{0.5}$", "(b) LIBERO・SmolVLA", "(c) 立方体の課題（評価用）"),
     "xmax": "実行区間の追従度（並進・回転とグリッパの大きい方，$\\kappa^{\\max}_{\\mathrm{exec}}$）",
     "xarm": "実行区間の追従度（並進・回転，$\\kappa^{\\mathrm{arm}}_{\\mathrm{exec}}$）",
     "y": "ガイダンスなしとの成功率の差（ポイント）",
     "dev": "開発用の設定", "held": "評価用の設定", "ci": "95 % 信頼区間"}


def load():
    """3 つの面の (題, 点の一覧) を返す。点は設定・評価用か・κmax・κarm・差とその 95 % 区間。"""
    titles = T["titles"]
    post = json.loads((L / "s11_posthoc_channels.json").read_text(encoding="utf-8"))["indices"]
    s11 = json.loads((L / "s11_analysis.json").read_text(encoding="utf-8"))["blocks"]
    s12 = json.loads((L / "s12_analysis.json").read_text(encoding="utf-8"))["blocks"]
    cases = []
    for m, title in (("pi05", titles[0]), ("sv", titles[1])):
        pts = []
        for c in DEV_L + HELD_L:
            src = s11 if c in DEV_L else s12
            v = src[m]["vs_naive_pick"][c]
            pts.append({"c": c, "held": c in HELD_L, "kmax": post[m][c]["exec_max"], "karm": post[m][c]["exec_arm"],
                        "d": v["diff_pt"], "lo": v["ci95_pt"][0], "hi": v["ci95_pt"][1]})
        cases.append((title, pts))
    own = json.loads((L / "sel_eval_own.json").read_text(encoding="utf-8"))
    pts = []
    for c, nm in CUBE.items():
        v = own["paired"]["vs_none"][c]
        k = own["eval"]["kappa"][c]
        pts.append({"c": nm, "held": True, "kmax": k["exec_max"], "karm": k["exec_arm"],
                    "d": v["diff_pt"], "lo": v["ci95_pt"][0], "hi": v["ci95_pt"][1]})
    cases.append((titles[2], pts))
    return cases


# 点の名前の置き場所（x, y のずらし、ポイント単位）。重なる点だけ手で決める。(段の量, 面の番号) → {短い名前: ずらし}
NUDGE = {
    ("kmax", 0): {"Delay": (2, 11), "Full β=1": (5, 6), "E10": (-6, -8), "Grip": (-6, -8), "Default": (5, 3), "Full": (5, -8), "E20": (-6, -10), "Arm": (-8, -3)},
    ("kmax", 1): {"Delay": (2, 20), "Full β=1": (2, 14), "E10": (-6, -14), "Grip": (5, 3), "Default": (5, 3), "Full": (5, -9), "E20": (-6, -8), "Arm": (-8, 3)},
    ("kmax", 2): {"Delay": (5, 3), "Full β=1": (5, 6), "E10": (5, -7), "Grip": (-6, -9), "Default": (6, 6), "Full": (5, -4), "E20": (6, -7), "Arm": (-6, 0)},
    ("karm", 0): {"Delay": (2, 11), "Full β=1": (5, 6), "E10": (5, -8), "Grip": (5, -10), "Default": (5, 3), "Full": (5, -8), "E20": (-6, -10), "Arm": (-8, -3)},
    ("karm", 1): {"Delay": (2, 20), "Full β=1": (2, 14), "E10": (5, -8), "Grip": (3, -16), "Default": (5, 3), "Full": (5, -9), "E20": (-6, -8), "Arm": (-8, 3)},
    ("karm", 2): {"Delay": (5, 3), "Full β=1": (5, 6), "E10": (5, -7), "Grip": (5, -6), "Default": (6, 6), "Full": (5, -4), "E20": (6, -7), "Arm": (-6, 0)},
}


def main():
    FS.apply("ja", size=8.5)
    cases = load()
    fig, axes = plt.subplots(2, 3, figsize=(181 * MM, 118 * MM), sharex=True)
    for row, key, xlabel in ((0, "kmax", T["xmax"]), (1, "karm", T["xarm"])):
        for col, (title, pts) in enumerate(cases):
            ax = axes[row, col]
            ax.axhline(0, color=FS.AXIS, lw=0.8, zorder=0)
            for p in pts:
                name = SHORT[p["c"]]
                shown = LABEL_JA[name]
                col_ = FS.ACCENT if name == "E10" else FS.INK
                x = p[key]
                ax.plot([x, x], [p["lo"], p["hi"]], color=col_, lw=0.9, zorder=2)
                if p["held"]:
                    ax.plot(x, p["d"], marker="D", ms=5, mfc="white", mec=col_, mew=1.2, zorder=3)
                else:
                    ax.plot(x, p["d"], marker="o", ms=5, color=col_, zorder=3)
                dx, dy = NUDGE[(key, col)].get(name, (5, 3))
                ha = "left" if dx > 0 else ("center" if dx == 0 else "right")   # dx = 0 は点の真上・真下に置く
                ax.annotate(shown, (x, p["d"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                            ha=ha, va="center", color=col_)
            ax.set_xlim(-0.03, 1.0)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=8.5, loc="left")
        axes[row, 1].set_xlabel(xlabel, fontsize=8.5)
    for col in range(3):
        lo = min(p["lo"] for p in cases[col][1])
        hi = max(p["hi"] for p in cases[col][1])
        for row in range(2):
            axes[row, col].set_ylim(lo - 1.0, hi + 1.5)
    h1 = plt.Line2D([], [], marker="o", ls="", color=FS.INK, ms=5, label=T["dev"])
    h2 = plt.Line2D([], [], marker="D", ls="", mfc="white", mec=FS.INK, mew=1.2, ms=5, label=T["held"])
    h3 = plt.Line2D([], [], color=FS.INK, lw=0.9, label=T["ci"])
    fig.legend(handles=[h1, h2, h3], loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.005))
    # 縦軸の見出しは長いので、上下の段に共通の 1 つにする
    fig.tight_layout(rect=(0.025, 0.05, 1, 1), h_pad=1.2, w_pad=1.0)
    fig.text(0.008, 0.55, T["y"], rotation=90, va="center", ha="left", fontsize=8.5, color=FS.TEXT)
    fig.savefig(OUT / "fig_adherence.png", dpi=200)
    plt.close(fig)
    print("saved", OUT / "fig_adherence.png")


if __name__ == "__main__":
    main()
