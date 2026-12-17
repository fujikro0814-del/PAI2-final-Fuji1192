"""説明資料の図 2（研究の原稿の第 5 版の図 3 を日本語で描いたもの）：最初に実行するステップのガイダンスの強さが
境界の基準を分け、基準を満たす設定の中では、実行区間の平均の強さが大きいほど成功率が下がる。

目的
  (a) 3 つの場合（LIBERO の π0.5、LIBERO の SmolVLA、立方体の課題）を横に 3 つの小さな面に分け、設定ごとに
        横軸：最初に実行するステップでの並進のガイダンスの強さ s_first（設定の値だけで計算する）
        縦軸：フルロールアウトの境界の比 r_full（対数の目盛り）
      を描く。上限 1.10 の横線、LIBERO の 2 方策で決まる閾値の区間（約 0.938〜2.392）の帯、中点 t*（約 1.665）の縦の破線。
      s_first ≥ t* を「基準を満たす」と予測したとき、当たった設定の数を面の題に書き、外れた印の横にだけ r_full を赤で書く。
      立方体の課題には、並進だけ範囲 44・回転だけ範囲 44・範囲 6 も入れる（灰色）。VJP の重複区間全体は、ガイダンスが
      方策のヤコビアンを通るので設定の値では予測できず、描かない。
  (b)〜(d) 基準を満たす設定（r_full ≤ 1.10）だけについて
        横軸：実行区間の平均の強さ s_exec（設定の値）
        縦軸：ガイダンスなしとの成功率の差 Δ（95% 区間）
      面の題に、成功率の低下との順位相関 ρ（s_exec・最大ガイダンス範囲・κlater）を書く（values_v5.json の rank.F）。
      立方体の課題の面には、並進だけ範囲 44（r_full 1.012 で基準を満たす）を灰色で足す。ρ には入っていない
      （記録の再生が無く κlater が無いため。ρ は 8 設定のうち基準を満たす 5 設定の値）。
  図の下に設定の表（印の決まりは fig_rtc_common.py）。
入力（読むだけ。読み込みは fig_rtc_common.load_v5）
  results/libero/revise_20261215/rv4_rules.json（s_first・s_exec、閾値の区間と t*、t* での当たりの数）
  results/libero/revise_20261215/values_v5.json（s_first・s_exec の照合、順位相関 ρ。scripts/conf/revise/values_v5.py が作る）
  ほかは図 1（make_fig_tradeoff.py）と同じ（r_full と Δ と区間）
出力
  figures/fig_mechanism.png
動かし方（リポジトリの根で）
  python figures\\make_fig_mechanism.py
重なり（文字・印・誤差の線）は描いた後に機械で数え、残っていれば終了コード 1 で止まる。印が重なる組は横にずらし、ずらした幅を出力する。
ずらした印が t*（(a)）の反対側へ渡ったら止まる。
"""
from pathlib import Path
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
T = {"a_title": "(a) 境界の比と、最初に実行するステップのガイダンスの強さ",
     "facets": ("LIBERO・$\\pi_{0.5}$", "LIBERO・SmolVLA", "立方体の課題"),
     "hits": "$t^*$ で {m} 設定中 {n} 正解",
     "xa": "最初に実行するステップのガイダンスの強さ $s_{\\rm first}$",
     "ya": "境界の比 $r_{\\rm full}$",
     "h_band": "LIBERO で決まる閾値の区間（{lo:.3f}〜{hi:.3f}）",
     "h_mid": "中点 $t^*$ = {mid:.3f}", "h_bound": "上限 1.10",
     "sec": "境界の基準を満たす設定：実行区間の平均の強さと成功率の差",
     "titles": ("(b) LIBERO・$\\pi_{0.5}$", "(c) LIBERO・SmolVLA", "(d) 立方体の課題"),
     "rho": "ρ：$s_{{\\rm exec}}$ {s:.2f}、範囲 {h:.2f}、$\\kappa_{{\\rm later}}$ {k:.2f}",
     "xb": "実行区間の平均の強さ $s_{\\rm exec}$",
     "yb": "ガイダンスなしとの成功率の差（ポイント）",
     "foot": ["(a) 閾値の区間と $t^*$ は LIBERO の 2 方策だけで決めた。赤い数：$t^*$ で判定を誤った設定の $r_{\\rm full}$。",
              "(b)〜(d) ρ：境界の基準を満たす設定（5・4・5 個）での、成功率の低下（−Δ）との順位相関。",
              "立方体の課題の ρ は並進のみの設定を含まない（記録の再生が無いため）。誤差の線は図 1 と同じ。"]}
COLX = [9, 36, 55, 69, 88, 118]
LEFTS, PW = (16.0, 73.0, 130.0), 45.0
A_TOP, A_H = 21.0, 40.0                     # (a) の小さな面の上端と高さ（mm）
B_TOP, B_H = 90.0, 46.0                     # (b)〜(d) の面の上端と高さ（mm）
YA_LIM = (0.93, 2.25)                       # (a) の縦軸（r_full、対数）
YA_TICKS, YA_MINOR = (1.1, 1.5, 2.0), (1.0,)
XA_LIM = (-0.4, 4.7)                        # (a) の横軸（s_first）
XB_LIM = (0.55, 3.05)                       # (b)〜(d) の横軸（s_exec）
KEYS_A = {"libero_pi05": C.KEYS, "libero_sv": C.KEYS, "cube": C.KEYS + ("T44", "Q44", "E06")}
TABLE_KEYS = C.TABLE_ORDER + ("T44", "Q44", "E06")


def main() -> int:
    C.apply_rc()
    data, thr = C.load_v5()
    rv4 = C.load_rv4()
    reg = C.Reg()
    tab_top = B_TOP + B_H + 13.0
    H = tab_top + C.table_height(TABLE_KEYS, T["foot"]) + 1.5
    fig = plt.figure(figsize=(W * C.MM, H * C.MM))
    # ---------------- (a) s_first と r_full（3 つの小さな面）
    fig.text(LEFTS[0] / W, 1 - 1.5 / H, T["a_title"], fontsize=8, va="top")
    hits_report = {}
    for c, case in enumerate(C.CASES):
        pts = data[case]["pts"]
        keys = KEYS_A[case]
        ax = C.ax_mm(fig, LEFTS[c], A_TOP, PW, A_H, W, H)
        ax.set_yscale("log")
        ax.set_xlim(*XA_LIM)
        ax.set_ylim(*YA_LIM)
        ax.yaxis.set_major_locator(FixedLocator(YA_TICKS))
        ax.yaxis.set_major_formatter(FixedFormatter([f"{t:.1f}" for t in YA_TICKS] if c == 0 else [""] * len(YA_TICKS)))
        ax.yaxis.set_minor_locator(FixedLocator(YA_MINOR))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.axvspan(thr["lo"], thr["hi"], color=C.FS.BAND, lw=0, zorder=0)            # LIBERO で決まる閾値の区間
        ax.axvline(thr["mid"], color=C.FS.MUTED, lw=.9, ls=(0, (4, 2)), zorder=1)     # 中点 t*
        ax.axhline(C.CUT_R, color=C.FS.MUTED, lw=.8, ls=(0, (1, 1.5)), zorder=1)      # 上限 1.10
        # 当たりの数：s_first ≥ t* を「満たす」と予測し、r_full ≤ 1.10 と合うか
        miss = [k for k in keys if (pts[k]["s_first"] >= thr["mid"]) != (pts[k]["r_full"] <= C.CUT_R)]
        n_hit = len(keys) - len(miss)
        hits_report[case] = (n_hit, len(keys), miss)
        ax.set_title(f"{T['facets'][c]}\n" + T["hits"].format(n=n_hit, m=len(keys)), loc="left", fontsize=7.4)
        rows = [(k, pts[k]["s_first"], pts[k]["r_full"], None, None, C.color_of(k)) for k in keys]
        xs = C.place(reg, ax, fig, rows, f"(a) {T['facets'][c]}", bars=False)
        for k in keys:
            if (xs[k] >= thr["mid"]) != (pts[k]["s_first"] >= thr["mid"]):
                raise SystemExit(f"STOP: {k} の印が t* の反対側へずれた")
        for k in miss:                                     # 外れた印の横にだけ r_full を書く
            ax.annotate(f"{pts[k]['r_full']:.3f}", (xs[k], pts[k]["r_full"]), xytext=(4, 3.5), textcoords="offset points",
                        fontsize=6.5, color=C.RED, ha="left", va="bottom")      # 上限 1.10 の線に重ならないよう少し上に
        if c == 0:
            ax.set_ylabel(T["ya"], fontsize=7.5)
        if c == 1:
            ax.set_xlabel(T["xa"], fontsize=7.8)
    # rv4 の当たりの数と合うか（rv4：threshold.at_t_star。立方体の課題は 8 設定 ＋ 追加 3 ＝ cube11）
    for case, key4 in (("libero_pi05", "libero_pi05"), ("libero_sv", "libero_sv"), ("cube", "cube11")):
        ref = rv4["threshold"]["at_t_star"][key4]
        if ref.get("n_hit") is not None and ref["n_hit"] != hits_report[case][0]:
            raise SystemExit(f"STOP: 当たりの数が rv4 と違う（{case}：{hits_report[case][0]} 対 {ref['n_hit']}）")
    fig.legend(handles=[Patch(facecolor=C.FS.BAND, edgecolor="none", label=T["h_band"].format(**thr)),
                        Line2D([], [], color=C.FS.MUTED, lw=.9, ls=(0, (4, 2)), label=T["h_mid"].format(**thr)),
                        Line2D([], [], color=C.FS.MUTED, lw=.8, ls=(0, (1, 1.5)), label=T["h_bound"])],
               loc="upper left", bbox_to_anchor=(LEFTS[0] / W, 1 - 6.3 / H), ncol=3, frameon=False, fontsize=6.8,
               handletextpad=.4, columnspacing=1.4, borderaxespad=0, handlelength=1.8)
    # ---------------- (b)〜(d) 基準を満たす設定だけ：s_exec と Δ
    fig.text(LEFTS[0] / W, 1 - (B_TOP - 14.0) / H, T["sec"], fontsize=8, va="top")
    for c, case in enumerate(C.CASES):
        pts = data[case]["pts"]
        keys = [k for k in C.KEYS if pts[k]["r_full"] <= C.CUT_R]
        if sorted(keys) != sorted(data[case]["F"]):
            raise SystemExit(f"STOP: 基準を満たす設定が values_v5 と違う（{case}）")
        if case == "cube":
            keys = keys + ["T44"]
            if pts["T44"]["r_full"] > C.CUT_R:
                raise SystemExit("STOP: T44 が基準を満たしていない")
        ax = C.ax_mm(fig, LEFTS[c], B_TOP, PW, B_H, W, H)
        ax.set_xlim(*XB_LIM)
        lo = min(pts[k]["lo"] for k in keys)
        hi = max(max(pts[k]["hi"] for k in keys), 0.0)
        pad = 0.06 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        rk = data[case]["rank"]
        ax.set_title(f"{T['titles'][c]}\n" + T["rho"].format(s=rk["s_exec"]["rho"], h=rk["horizon"]["rho"],
                                                             k=rk["k_later"]["rho"]), loc="left", fontsize=7.1)
        ax.axhline(0, color=C.GREY, lw=.6, zorder=1)
        rows = [(k, pts[k]["s_exec"], pts[k]["d"], pts[k]["lo"], pts[k]["hi"], C.color_of(k)) for k in keys]
        C.place(reg, ax, fig, rows, T["titles"][c], separate_bars=True)    # 誤差の線どうしの重なりも横に離す
        if c == 0:
            ax.set_ylabel(T["yb"], fontsize=7.5)
        if c == 1:
            ax.set_xlabel(T["xb"], fontsize=7.8)
    tab = C.ax_mm(fig, 12, tab_top, 165, H - tab_top, W, H)
    C.key_table(tab, TABLE_KEYS, T["foot"], 165, COLX)
    probs = C.check(fig, reg)
    fig.savefig(OUT / "fig_mechanism.png", dpi=200)
    plt.close(fig)
    print(f"saved fig_mechanism.png ({W} x {H:.1f} mm)")
    for case, (n_hit, m, miss) in hits_report.items():
        print(f"[fig_mechanism] (a) {case}: {n_hit} of {m} correct at t* = {thr['mid']:.4f}; misjudged: {', '.join(miss) or 'none'}")
    return C.report("fig_mechanism", probs, reg)


if __name__ == "__main__":
    sys.exit(main())
