"""実行区間の追従度と、ガイダンスなしとの成功率の差 Δ の図（fig_adherence.png。3 つの場合を 1 段に並べる）。

左から (a) LIBERO・π0.5、(b) LIBERO・SmolVLA、(c) 立方体の課題。横軸は実行区間の追従度（並進・回転とグリッパの大きい方、κmax）、
縦軸はガイダンスなしとの成功率の差 Δ（95 % 信頼区間つき）。各パネルの題の 2 行目に、成功率の低下と κmax の順位相関 ρ と、
比べる相手の最大ガイダンス範囲の ρ を書く。設定には名前を付けず、印の形（範囲）と塗り（基準との違い）で区別し、
図の下の表で全設定の 4 つの設定値（範囲・重みの形・β の上限・掛ける次元）を数で示す（印と表の決まりは fig_rtc_common.py）。
値は results/libero の JSON だけから読む（読み込みは fig_rtc_common.load_cases）。
  LIBERO の κmax：s11_posthoc_channels.json の indices（分岐点の中央値）、ρ：同ファイルの C.per_policy（開発用 6 設定、損失との Spearman）
  LIBERO の Δ：開発用 6 設定が s11_analysis.json、評価用 2 設定（範囲 20、範囲 44 の並進・回転のみ）が s12_analysis.json
  立方体の課題（8 設定すべて評価用）：sel_eval_own.json（eval.kappa、paired.vs_none、rank.all8）
重なり（文字・印・誤差棒）は描いた後に機械で数え、残っていれば終了コード 1 で止まる。印が重なる組は横にずらし、量を出力する。

  python figures/make_fig_adherence.py      同じフォルダに fig_adherence.png を書く"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import fig_rtc_common as C  # noqa: E402  データ・印・表・重なりの検査

W, H = 181, 124            # 図の大きさ（mm）
TXT = {
    "titles": ("(a) LIBERO・$\\pi_{0.5}$", "(b) LIBERO・SmolVLA", "(c) 立方体の課題（全設定が評価用）"),
    "rho": "ρ = {k:.2f}（範囲のみ：{h:.2f}）",
    "x": "実行区間の追従度（並進・回転とグリッパの大きい方）",
    "y": "ガイダンスなしとの成功率の差（ポイント）",
    "foot": ["評価用（指標の選定に使っていない設定）：LIBERO の範囲 20 と範囲 44 の並進・回転のみ、立方体の課題の全設定。",
             "LIBERO のそれ以外の 6 設定は開発用。"],
}
LEFTS, PW, PH, TOP = (15.5, 70.0, 124.5), 45.0, 50.0, 12.0      # パネルの左端・幅・高さ・上端（mm）
COLX = [9, 36, 55, 69, 88, 118]                                  # 表の列の x（mm）


def main() -> int:
    T = TXT
    C.apply_rc()
    cases, _h6 = C.load_cases()
    reg = C.Reg()
    fig = plt.figure(figsize=(W * C.MM, H * C.MM))
    for c, case in enumerate(cases):
        ax = C.ax_mm(fig, LEFTS[c], TOP, PW, PH, W, H)
        rho = case["rho"]
        ax.set_title(f"{T['titles'][c]}\n" + T["rho"].format(k=rho["kmax"], h=rho["horizon"]), loc="left", fontsize=7.5)
        C.scatter_panel(reg, ax, fig, [(k, p["kmax"], p["d"], p["lo"], p["hi"], C.BLUE if k == "E10" else C.INK)
                                       for k, p in ((k, case["pts"][k]) for k in C.KEYS)], T["titles"][c])
        ax.axhline(0, color=C.GREY, lw=.6, zorder=1)
        if c == 0:
            ax.set_ylabel(T["y"], fontsize=7.5)
        if c == 1:
            ax.set_xlabel(T["x"], fontsize=8)
    tab_top = TOP + PH + 13.5                                    # パネルの下に設定の表を置く
    tab = C.ax_mm(fig, 12, tab_top, 165, H - tab_top - 1.0, W, H)
    C.key_table(tab, C.TABLE_ORDER, T["foot"], 165, COLX)
    probs = C.check(fig, reg)
    fig.savefig(OUT / "fig_adherence.png", dpi=200)
    plt.close(fig)
    print("saved", OUT / "fig_adherence.png")
    return C.report("fig_adherence", probs, reg)


if __name__ == "__main__":
    sys.exit(main())
