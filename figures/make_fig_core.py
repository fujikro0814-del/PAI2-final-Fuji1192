"""原稿の結果の図（fig_core.pdf・.png）：ガイダンスなしとの成功率の差を、最大ガイダンス範囲と実行区間の追従度（並進・回転、グリッパ）に対して描く。

解析済みの JSON（results/libero の s11_analysis.json・s12_analysis.json・s11_posthoc_channels.json）だけを読む。
点 1〜6（開発用の 6 設定）は s11_analysis.json の組、点 7・8（白抜き。評価用の R44b5・E20b5）は s12_analysis.json の組の差。
横軸の追従度は s11_posthoc_channels.json の indices（分岐点で測った中央値）。選定法が選ぶ範囲 10（点 2）だけ強調の色で描く。

  python figures/make_fig_core.py      同じフォルダに fig_core.pdf と fig_core.png を書く"""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as FS  # noqa: E402

FS.apply("ja")
L = Path(__file__).resolve().parents[1] / "results" / "libero"
OUT = Path(__file__).resolve().parent
a = json.loads((L / "s11_analysis.json").read_text(encoding="utf-8"))
b = json.loads((L / "s12_analysis.json").read_text(encoding="utf-8"))   # 評価用の 2 設定（R44b5・E20b5）の差はこちらから読む
p = json.loads((L / "s11_posthoc_channels.json").read_text(encoding="utf-8"))
CONDS = ["ZEROSb5", "E10b5", "H44b5", "E10Lb10", "E44b1", "E44b5", "R44b5", "E20b5"]   # 図の番号 1〜8 の順
ADDED = {"R44b5", "E20b5"}   # 評価用の 2 設定（白抜きで描く）
SELECTED = "E10b5"           # 選定法が選ぶ設定（強調の色）
COLS = [("rows", "最大ガイダンス範囲［ステップ］"), ("exec_arm", "実行区間の追従度（並進・回転）"), ("exec_grip", "実行区間の追従度（グリッパ）")]
# 番号の置き場所（点からのずれ、単位はポイント）。近くに並ぶ点（2 と 5、3 と 4、6 と 7、4 と 8）が重ならないように左右に分ける
OFF = {"ZEROSb5": (5, 4), "E10b5": (-5, -11), "H44b5": (-5, 4), "E10Lb10": (5, -11),
       "E44b1": (-5, 4), "E44b5": (-5, -11), "R44b5": (5, 4), "E20b5": (-5, -11)}
OFF_ONE = {("sv", "exec_grip", "E44b1"): (5, 4)}   # この図だけ 1 と 5 が重なるので向きを変える
# 同じ範囲の点を横にずらす量（範囲 44 は 4 設定が重なる）
JIT = {"rows": {"E10b5": -0.9, "E10Lb10": 0.9, "H44b5": -2.7, "E44b1": -0.9, "E44b5": 0.9, "R44b5": 2.7}}
fig, axs = plt.subplots(2, 3, figsize=(7.8, 4.6), sharey="row")
for r, (m, name) in enumerate((("pi05", "π0.5"), ("sv", "SmolVLA"))):
    for c, (key, xl) in enumerate(COLS):
        ax = axs[r, c]
        ax.axhline(0, color=FS.AXIS, lw=0.8, zorder=0)
        for i, cd in enumerate(CONDS):
            blk = (b if cd in ADDED else a)["blocks"][m]["vs_naive_pick"]
            x = p["indices"][m][cd][key] + JIT.get(key, {}).get(cd, 0.0)
            d = blk[cd]["diff_pt"]; lo, hi = blk[cd]["ci95_pt"]
            col = FS.ACCENT if cd == SELECTED else FS.INK
            ax.errorbar([x], [d], yerr=[[d - lo], [hi - d]], fmt="o", color=col, ms=4.5 if cd == SELECTED else 4, lw=0.9,
                        capsize=2, mfc="white" if cd in ADDED else col, mec=col, zorder=3 if cd == SELECTED else 2)
            off = OFF_ONE.get((m, key, cd), OFF[cd])
            ax.annotate(str(i + 1), (x, d), textcoords="offset points", xytext=off, fontsize=8, color=FS.TEXT,
                        ha="right" if off[0] < 0 else "left", fontweight="bold" if cd == SELECTED else "normal")
        if key == "rows":
            ax.set_xlim(0, 48); ax.set_xticks([4, 10, 20, 30, 44])
        else:
            ax.set_xlim(0, 1.0)
        if r == 1:
            ax.set_xlabel(xl, fontsize=7.8)
        if c == 0:
            ax.set_ylabel(f"{name}\n成功率の差［ポイント］")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_core.pdf")
fig.savefig(OUT / "fig_core.png", dpi=200)
print("saved", OUT / "fig_core.png")
