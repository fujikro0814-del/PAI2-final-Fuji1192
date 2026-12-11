"""選定法の考え方を示す図（fig_rule_concept.pdf・.png、英語版は fig_rule_concept_en.pdf・.png）。

  python figures/make_fig_rule_concept.py ja
  python figures/make_fig_rule_concept.py en

左（a）：チャンク境界で指令が跳ねる様子の模式図（作った波形で、実データではない）。
右（b）：π0.5 の 8 設定の実際の値（実行区間の追従度の大きい方と、フルロールアウトの境界の比）で、境界の比 1.10 以下の設定の中から
追従度が最も小さい設定を選ぶ様子。値は results/libero の s12_analysis.json（追従度と成功率の差。8 設定がそろった組）と
m1_cost_reliability.json（フルロールアウトの境界の比。8 設定がそろった試行）から読む。"""
import json
import re
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as FS  # noqa: E402  色と字体

LANG = sys.argv[1] if len(sys.argv) > 1 else "ja"
FS.apply(LANG, size=9)
L = Path(__file__).resolve().parents[1] / "results" / "libero"
OUT = Path(__file__).resolve().parent

idx = json.loads((L / "s12_analysis.json").read_text(encoding="utf-8"))["idx"]["pi05"]
# m1_cost_reliability.json の pi05 の full_ratio（フルロールアウトの境界の比）だけを、文字列から正規表現で取り出す
raw = (L / "m1_cost_reliability.json").read_text(encoding="utf-8", errors="replace")
blk = raw.split('"pi05"')[1].split('"full_ratio"')[1].split("}")[0]
ratio = {k: float(v) for k, v in re.findall(r'"(\w+)":\s*([0-9.]+)', blk)}
d_pt = json.loads((L / "s12_analysis.json").read_text(encoding="utf-8"))["blocks"]["pi05"]["vs_naive_pick"]

# 図の中の文字（日本語と英語）
T = {
    "ja": dict(
        name={"ZEROSb5": "遅延区間のみ", "E44b1": "重複区間全体・β=1", "E10b5": "範囲 10", "H44b5": "グリッパのみ重複区間全体",
              "E10Lb10": "LeRobot 既定", "E20b5": "範囲 20", "R44b5": "並進・回転のみ重複区間全体", "E44b5": "重複区間全体"},
        jump="境目で跳ねる（境界の比が大きい）", smooth="境目の変化が小さい（境界の比 ≈ 1）",
        big="境目での変化（大きい）", small="境目以外の変化（小さい）",
        dashed="破線＝チャンクの境目（新しいチャンクに切り替わる時点）",
        def_="境界の比 ＝ 境目での指令の変化 ÷ 境目以外のステップの変化",
        xa="制御ステップ", ya="並進の指令（模式）", ta="（a）境目での指令の跳ね（模式図）",
        cut="上限 1.10", keep="基準を満たす設定（候補に残す）", drop="基準を超える設定\n→ 候補から外す",
        pick="残った中で追従度が\n最も小さい → これを選ぶ", lower="追従度が小さい方へ",
        xb="実行区間の追従度（並進・回転とグリッパの大きい方）", yb="境界の比（フルロールアウト）",
        tb="（b）π0.5 の 8 設定での選定（括弧内は成功率の差［ポイント］）", lp="（", rp="）", out="fig_rule_concept"),
    "en": dict(
        name={"ZEROSb5": "Hard masking", "E44b1": "Full-overlap, β=1", "E10b5": "Horizon 10", "H44b5": "Gripper-only full-overlap",
              "E10Lb10": "LeRobot default", "E20b5": "Horizon 20", "R44b5": "Arm-only full-overlap", "E44b5": "Full-overlap"},
        jump="Jumps at boundaries (large boundary ratio)", smooth="Small change at boundaries (ratio ≈ 1)",
        big="change at a boundary (large)", small="change at another step (small)",
        dashed="Dashed lines: chunk boundaries (a new chunk takes over)",
        def_="Boundary ratio = change at boundaries / change at other steps",
        xa="Control step", ya="Translation command (schematic)", ta="(a) Command change at chunk boundaries (schematic)",
        cut="bound 1.10", keep="meets the criterion (kept)", drop="exceeds the criterion\n→ discarded",
        pick="lowest adherence among\nthe kept settings → selected", lower="lower adherence",
        xb="Execution-window adherence (larger of arm and gripper)", yb="Boundary ratio (full rollouts)",
        tb="(b) Selection among the eight settings of π0.5 (Δ in pp)", lp=" (", rp=")", out="fig_rule_concept_en"),
}[LANG]
CUT = 1.10

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1, 1.15]})

# ---- 左：模式図 ----
rng = np.random.default_rng(3)
t = np.arange(0, 36)
base = 0.6 * np.sin(t / 6.0)
s = 6  # 1 回の推論で実行するステップ数（実行区間の長さ）


def cmd(offset_scale):
    y = base.copy()
    for c in range(0, len(t), s):
        y[c:c + s] += offset_scale * rng.normal()
    return y


y_jump = cmd(0.28) + 1.6
y_smooth = cmd(0.03)
for c in range(s, len(t), s):
    a1.axvline(c - 0.5, color=FS.AXIS, lw=0.8, ls="--", zorder=0)
a1.step(t, y_jump, where="post", color=FS.INK, lw=1.6)        # 境界で跳ねる指令：灰色
a1.step(t, y_smooth, where="post", color=FS.ACCENT, lw=1.8)   # 境界でつながる指令：強調の色
a1.text(0, 3.05, T["jump"], color=FS.TEXT, fontsize=9)
a1.text(0, 0.85, T["smooth"], color=FS.TEXT, fontsize=9)
# 跳ねの注記：いちばん大きく跳ねた境界に付ける
cs = list(range(s, len(t), s))
c = max(cs, key=lambda k: abs(y_jump[k] - y_jump[k - 1]))
a1.annotate("", xy=(c - 0.5, y_jump[c]), xytext=(c - 0.5, y_jump[c - 1]),
            arrowprops=dict(arrowstyle="<->", color=FS.TEXT, lw=1.3))
a1.annotate(T["big"], xy=(c - 0.3, (y_jump[c] + y_jump[c - 1]) / 2), xytext=(18.5, 2.4),
            fontsize=8, color=FS.TEXT, va="center", arrowprops=dict(arrowstyle="->", color=FS.TEXT, lw=0.9))
k = 14  # 境界でない 1 ステップ（12〜17 のチャンクの中）
a1.annotate(T["small"], xy=(k - 0.5, (y_jump[k] + y_jump[k - 1]) / 2), xytext=(18.5, 2.85),
            fontsize=8, color=FS.MUTED, va="center", arrowprops=dict(arrowstyle="->", color=FS.MUTED, lw=0.9))
a1.text(0.0, -1.2, T["dashed"], fontsize=8, color=FS.MUTED, ha="left")
a1.text(0.0, -1.6, T["def_"], fontsize=8.5, ha="left")
a1.set_xlabel(T["xa"])
a1.set_ylabel(T["ya"])
a1.set_yticks([])
a1.set_ylim(-1.8, 3.4)
a1.set_title(T["ta"], fontsize=10, loc="left")
for sp in ("top", "right"):
    a1.spines[sp].set_visible(False)

# ---- 右：実際の値で選ぶ ----
a2.axhspan(0.86, CUT, color=FS.BAND, zorder=0)
a2.axhline(CUT, color=FS.INK, lw=1.0, ls="--")
a2.text(0.995, CUT + 0.008, T["cut"], color=FS.MUTED, fontsize=8, ha="right", va="bottom", transform=a2.get_yaxis_transform())
a2.text(0.01, CUT - 0.012, T["keep"], color=FS.TEXT, fontsize=8.5, ha="left", va="top", transform=a2.get_yaxis_transform())
a2.text(0.995, 1.28, T["drop"], color=FS.MUTED, fontsize=8.5, ha="right", va="center", transform=a2.get_yaxis_transform())
# ラベルの置き場所（データ座標）。引き出し線で点とつなぐ
POS = {"ZEROSb5": (0.02, 1.455), "E44b1": (0.20, 1.30), "H44b5": (0.42, 1.455), "E10b5": (0.08, 0.94),
       "E20b5": (0.38, 0.925), "E10Lb10": (0.46, 0.972), "R44b5": (0.62, 1.077), "E44b5": (0.64, 0.94)}
for k, nm in T["name"].items():
    x, y = idx[k]["exec_max"], ratio[k]
    ok = y <= CUT
    sel = k == "E10b5"
    # 選ばれた設定は強調の色、上限を満たす設定は灰色、外した設定は薄い灰色
    a2.scatter([x], [y], s=85 if sel else 36, color=FS.ACCENT if sel else (FS.INK if ok else FS.FAINT),
               edgecolor="white" if sel else "none", lw=1.0, zorder=3)
    dd = d_pt[k]["diff_pt"]
    a2.annotate(f"{nm}{T['lp']}{dd:+.1f}{T['rp']}", xy=(x, y), xytext=POS[k], fontsize=7.6, ha="left", va="center",
                color=FS.TEXT if ok else FS.MUTED, fontweight="bold" if sel else "normal",
                arrowprops=dict(arrowstyle="-", color=FS.FAINT, lw=0.6, shrinkA=2, shrinkB=4))
x0, y0 = idx["E10b5"]["exec_max"], ratio["E10b5"]
a2.annotate(T["pick"], xy=(x0, y0), xytext=(0.08, 1.19), fontsize=8.5, color=FS.TEXT,
            arrowprops=dict(arrowstyle="->", color=FS.TEXT, lw=1.0), ha="left")
a2.annotate("", xy=(0.40, 0.885), xytext=(0.90, 0.885),
            arrowprops=dict(arrowstyle="->", color=FS.MUTED, lw=1.0))
a2.text(0.65, 0.89, T["lower"], color=FS.MUTED, fontsize=8, ha="center", va="bottom")
a2.set_xlim(0, 1.0)
a2.set_ylim(0.86, 1.5)
a2.set_xlabel(T["xb"])
a2.set_ylabel(T["yb"])
a2.set_title(T["tb"], fontsize=10, loc="left")
for sp in ("top", "right"):
    a2.spines[sp].set_visible(False)

fig.tight_layout()
fig.savefig(OUT / f"{T['out']}.pdf")
fig.savefig(OUT / f"{T['out']}.png", dpi=200)
print("saved", OUT / f"{T['out']}.pdf")
