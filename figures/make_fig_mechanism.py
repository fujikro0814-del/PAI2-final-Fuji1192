"""最初のステップの追従度が閉ループの境界の基準を予測し、それ以降の追従度が成功率の差を並べる図（fig_mechanism.png）。

(a) 3 つの場合を行にした 1 枚の帯。横軸は最初のステップの並進・回転の追従度（ガイダンスなしの記録の中央値）。
    黒＝フルロールアウトの境界の比が 1.10 以下（閉ループで基準を満たす）、赤＝1.10 超（満たさない）。灰色の帯と破線は 0.50。
    0.50 以上を「基準を満たす」と予測したとき、正しく当たった設定の数を右に書く。予測が外れた印の横にだけ比を書く。
(b)(c)(d) 基準を満たす設定だけについて、それ以降（実行区間の 2 番目のステップから最後まで）の並進・回転の追従度と、
    ガイダンスなしとの成功率の差 Δ（95 % 信頼区間）。立方体の課題には範囲 6（15 候補から）を灰色の逆三角で加える。
    各パネルの題の 2 行目に、成功率の低下とのそれ以降の追従度の順位相関 ρ（かっこ内は最初のステップの追従度）を書く。
設定には名前を付けず、印の形と塗り、および図の下の表で区別する（決まりは fig_rtc_common.py）。
値は results/libero の JSON だけから読む（読み込みは fig_rtc_common.load_cases）：
  LIBERO：first_step_libero.json（追従度・比・ρ）と s11・s12_analysis.json（Δ と区間。fig_adherence.png と同じ）
  立方体の課題：sel_eval_own.json（windows、paired、spearman_loss）。範囲 6：sel_eval_own_cands15.json と sel_eval_own_e06.json
重なりは描いた後に機械で数え、残っていれば終了コード 1 で止まる。印が重なる組は横にずらし、量を出力する。

  python figures/make_fig_mechanism.py      同じフォルダに fig_mechanism.png を書く"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import fig_rtc_common as C  # noqa: E402  データ・印・表・重なりの検査

W, H = 181, 201.5           # 図の大きさ（mm）
TXT = {
    "band_title": "(a) 閉ループの境界の基準に対する、最初のステップの追従度",
    "rows": ("LIBERO・$\\pi_{0.5}$", "LIBERO・SmolVLA", "立方体の課題（評価用）"),
    "meets": "閉ループで境界の基準を満たす（比 1.10 以下）", "fails": "満たさない（比 1.10 超）",
    "pred_fail": "満たさないと予測", "pred_meet": "基準を満たすと予測（0.50 以上）",
    "correct": "8 設定中 {n} 正解", "ratio": "比 {r:.2f}",
    "x1": "最初のステップの追従度（並進・回転、ガイダンスなしの記録）",
    "x2": "それ以降の追従度（並進・回転、ガイダンスなしの記録）",
    "y2": "ガイダンスなしとの成功率の差（ポイント）",
    "sec": "基準を満たす設定：それ以降の追従度と成功率の差",
    "titles": ("(b) LIBERO・$\\pi_{0.5}$", "(c) LIBERO・SmolVLA", "(d) 立方体の課題（評価用）"),
    "rho": "ρ = {l:.2f}（最初のステップ：{f:.2f}）",
    "foot": ["LIBERO：閾値 0.50 とそれ以降の追従度の関係は 8 設定すべてで見つけた。評価用は立方体の課題だけ。"],
}
COLX = [9, 36, 55, 69, 88, 118]                                  # 表の列の x（mm）
BAND = dict(left=40.0, top=18.0, w=114.0, h=34.5)                # (a) の帯の位置（mm）
PLEFT, PW, PH, PTOP = (16.0, 73.0, 130.0), 45.0, 50.0, 85.5      # (b)(c)(d) のパネルの左端・幅・高さ・上端（mm）


def main() -> int:
    T = TXT
    C.apply_rc()
    cases, h6 = C.load_cases()
    reg = C.Reg()
    fig = plt.figure(figsize=(W * C.MM, H * C.MM))
    # ---------------- (a) 帯
    ax = C.ax_mm(fig, BAND["left"], BAND["top"], BAND["w"], BAND["h"], W, H)
    ax.set_xlim(0, 1)
    ax.set_ylim(-.55, 2.95)
    ax.axvspan(C.CUT_F, 1, color=C.FS.BAND, zorder=0)
    ax.axvline(C.CUT_F, color=C.GREY, ls="--", lw=.8)
    for c, case in enumerate(cases):
        pts = case["pts"]
        y0 = 2 - c                                                # 1 行 = 1 つの場合
        ys = C.swarm(ax, fig, {k: pts[k]["first"] for k in C.KEYS}, y0, 0.2)
        for k in C.KEYS:
            p = pts[k]
            meets = p["ratio"] <= C.CUT_R
            col = C.BLUE if k == "E10" else (C.INK if meets else C.RED)
            C.pt(reg, ax, p["first"], ys[k], k, col)
            if (p["first"] >= C.CUT_F) != meets:                  # 予測が外れた印の横にだけ比を書く
                ax.annotate(T["ratio"].format(r=p["ratio"]), (p["first"], ys[k]), xytext=(9, -1), textcoords="offset points",
                            fontsize=6.8, color=C.RED, ha="left", va="center")
        ax.text(1.015, y0, T["correct"].format(n=C.n_correct(pts)), va="center", fontsize=7.2, transform=ax.get_yaxis_transform())
    ax.text(C.CUT_F + .005, 2.78, T["pred_meet"], fontsize=6.8, color="#555", va="center")
    ax.text(C.CUT_F - .005, 2.78, T["pred_fail"], fontsize=6.8, color="#555", va="center", ha="right")
    ax.set_yticks([2, 1, 0], list(T["rows"]))
    ax.set_xlabel(T["x1"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(T["band_title"], loc="left", fontsize=8, pad=20)
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color=C.INK, label=T["meets"]),
                       Line2D([], [], marker="s", ls="", color=C.RED, label=T["fails"])],
              loc="lower left", bbox_to_anchor=(-0.01, 0.98), ncol=2, frameon=False, fontsize=7, handletextpad=.2, columnspacing=1.2)
    # ---------------- (b)(c)(d) 基準を満たす設定だけ
    fig.text(PLEFT[0] / W, 1 - 69.5 / H, T["sec"], fontsize=8, va="top")
    for c, case in enumerate(cases):
        ax = C.ax_mm(fig, PLEFT[c], PTOP, PW, PH, W, H)
        rows = [(k, p["rest"], p["d"], p["lo"], p["hi"], C.BLUE if k == "E10" else C.INK)
                for k, p in ((k, case["pts"][k]) for k in C.KEYS) if p["ratio"] <= C.CUT_R]
        if c == 2:
            rows.append(("E06", h6["rest"], h6["d"], h6["lo"], h6["hi"], C.GREY))      # 範囲 6 は立方体の課題だけ
            ax.plot([.5], [h6["hi"] + 6.0], alpha=0)           # 範囲 6 の上に比の文字を置く余白
        ax.set_title(f"{T['titles'][c]}\n" + T["rho"].format(l=case["rho"]["later"], f=case["rho"]["first"]),
                     loc="left", fontsize=7.5)
        C.scatter_panel(reg, ax, fig, rows, T["titles"][c])
        if c == 2:
            ax.annotate(T["ratio"].format(r=h6["ratio"]), (h6["rest"], h6["hi"]), xytext=(0, 3), textcoords="offset points",
                        fontsize=6.5, color="#666", ha="center")
        ax.axhline(0, color=C.GREY, lw=.6, zorder=1)
        if c == 0:
            ax.set_ylabel(T["y2"], fontsize=7.5)
        if c == 1:
            ax.set_xlabel(T["x2"])
    tab_top = PTOP + PH + 16.0                                   # パネルの下に設定の表を置く
    tab = C.ax_mm(fig, 12, tab_top, 165, H - tab_top - 1.0, W, H)
    C.key_table(tab, C.TABLE_ORDER + ("E06",), T["foot"], 165, COLX)
    probs = C.check(fig, reg)
    fig.savefig(OUT / "fig_mechanism.png", dpi=200)
    plt.close(fig)
    print("saved", OUT / "fig_mechanism.png")
    return C.report("fig_mechanism", probs, reg)


if __name__ == "__main__":
    sys.exit(main())
