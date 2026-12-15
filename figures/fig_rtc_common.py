"""fig_adherence.png と fig_mechanism.png の共通部品（2026-12-15 の新しい配置）。
読む順：データの読み込み（JSON → 3 つの場合 × 8 設定）→ 印の形 → 設定の表 → 描画の部品 → 重なりの自動検査。
図の決まり：
  * 設定に短い名前を付けない。印の形＝ガイダンス範囲、印の塗り＝同じ形の基準の設定との違い。
      ● 推論遅延の区間のみ　▲ 範囲 10（選定、青）　◆ 範囲 20　■ 範囲 44　▼ 範囲 6（15 候補から、灰色）
      白抜きの▲＝線形減衰・β=10（LeRobot 既定）、白抜きの■＝β=1、点入りの■＝グリッパのみ、×入りの■＝並進・回転のみ。
  * 図の下の表に、すべての設定の 4 つの設定値（重みの形・β の上限・係数・掛ける次元）を数で書く。
    基準の塗りの印と違うセルは太字（表の値から自動で決める）。
  * 重なり（文字どうし・文字と印・文字と誤差棒・印どうし・図の外へのはみ出し）は、描いた後に機械で数える。
値は results/libero の JSON だけから読む。
"""
import math
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib.transforms import Bbox

import fig_style as FS                                  # 色と字体（範囲 10 の青はこのファイルの色）

L = Path(__file__).resolve().parent.parent / "results" / "libero"      # この .py の場所から決める
MM = 1 / 25.4                                           # mm → インチ
BLUE, RED, INK, GREY = FS.ACCENT, "#c81010", FS.TEXT, "#9a9a9a"

# ---------------------------------------------------------------- 設定とデータ
KEYS = ("delay", "E10", "E20", "default", "beta1", "full", "grip", "arm")          # 8 設定の呼び名（JSON の鍵）
TABLE_ORDER = ("delay", "E10", "default", "E20", "full", "beta1", "grip", "arm")   # 表の行の順
LIB_NAME = {"delay": "ZEROSb5", "E10": "E10b5", "E20": "E20b5", "default": "E10Lb10", "beta1": "E44b1", "full": "E44b5",
            "grip": "H44b5", "arm": "R44b5"}              # 呼び名 → LIBERO の JSON での設定名
HELD_L = ("E20b5", "R44b5")                               # LIBERO の評価用の 2 設定（残り 6 は開発用）
CUT_R, CUT_F = 1.10, 0.50                                 # 閉ループの境界の比の基準、最初のステップの追従度のしきい値
# 設定の定義：範囲（ステップ。None は推論遅延の区間のみ）、重みの形、β の上限、掛ける次元
SPEC = {
    "delay": dict(h=None, decay="none", cap=5, dims="all", note=""),
    "E10": dict(h=10, decay="exp", cap=5, dims="all", note="selected"),
    "default": dict(h=10, decay="lin", cap=10, dims="all", note="default"),
    "E20": dict(h=20, decay="exp", cap=5, dims="all", note=""),
    "full": dict(h=44, decay="exp", cap=5, dims="all", note="black"),
    "beta1": dict(h=44, decay="exp", cap=1, dims="all", note=""),
    "grip": dict(h=44, decay="exp", cap=5, dims="grip", note=""),
    "arm": dict(h=44, decay="exp", cap=5, dims="arm", note=""),
    "E06": dict(h=6, decay="exp", cap=5, dims="all", note="cand15"),
}
# 印：形＝範囲、塗り＝基準との違い
STYLE = {
    "delay": dict(marker="o", fillstyle="full"),
    "E10": dict(marker="^", fillstyle="full"),
    "default": dict(marker="^", fillstyle="none"),
    "E20": dict(marker="D", fillstyle="full"),
    "full": dict(marker="s", fillstyle="full"),
    "beta1": dict(marker="s", fillstyle="none"),
    "grip": dict(marker="s", fillstyle="none", inner="o"),
    "arm": dict(marker="s", fillstyle="none", inner="x"),
    "E06": dict(marker="v", fillstyle="full"),
}
MS = {"o": 6, "^": 6.5, "D": 5, "s": 6.5, "v": 6.5}       # 印の大きさ（形ごと）
REF_OF_SHAPE = {"o": "delay", "^": "E10", "D": "E20", "s": "full", "v": "E06"}     # 同じ形の基準（塗り）の設定
DESC = {"delay": "丸（推論遅延のみ）", "E10": "塗りの三角（範囲 10）", "default": "白抜きの三角（範囲 10・線形・β=10）",
        "E20": "菱形（範囲 20）", "full": "塗りの四角（範囲 44）", "beta1": "白抜きの四角（範囲 44・β=1）",
        "grip": "四角に点（範囲 44・グリッパのみ）", "arm": "四角に×（範囲 44・並進回転のみ）", "E06": "逆三角（範囲 6）"}


def _j(name):
    """results/libero の JSON を 1 つ読む。"""
    return json.loads((L / name).read_text(encoding="utf-8"))


def load_cases():
    """3 つの場合（LIBERO π0.5、LIBERO SmolVLA、立方体の課題）× 8 設定の値を JSON から読む。
    LIBERO の κmax は s11_posthoc_channels.json の indices（分岐点の中央値）、最初・それ以降の追従度と閉ループの比は
    first_step_libero.json、Δ は s11（開発用 6 設定）・s12（評価用 2 設定）_analysis.json。
    立方体の課題は sel_eval_own.json（eval.kappa、windows、paired）。ρ も JSON にある値をそのまま読む。
    戻り値は (3 つの場合の一覧, 範囲 6 の点)。"""
    fs = _j("first_step_libero.json")["cases"]
    post = _j("s11_posthoc_channels.json")
    s11, s12 = _j("s11_analysis.json")["blocks"], _j("s12_analysis.json")["blocks"]
    own = _j("sel_eval_own.json")
    cases = []
    for label, m in (("libero_pi05", "pi05"), ("libero_sv", "sv")):
        pts = {}
        for c in KEYS:
            nm = LIB_NAME[c]
            v = fs[label]["by_setting"][c]
            dd = (s12 if nm in HELD_L else s11)[m]["vs_naive_pick"][nm]       # 評価用 2 設定だけ s12
            pts[c] = dict(first=v["first"], rest=v["rest"], ratio=v["rfull"], kmax=post["indices"][m][nm]["exec_max"],
                          d=dd["diff_pt"], lo=dd["ci95_pt"][0], hi=dd["ci95_pt"][1])
        pp = post["C"]["per_policy"][m]
        sl = fs[label]["spearman_loss"]["F"]
        cases.append(dict(pts=pts, rho=dict(kmax=pp["exec_max"]["loss"]["spearman"], horizon=pp["rows"]["loss"]["spearman"],
                                            later=sl["rest"], first=sl["first"])))
    pts = {}
    for c in KEYS:
        w, pv, k = own["windows"]["by_setting"][c], own["paired"]["vs_none"][c], own["eval"]["kappa"][c]
        pts[c] = dict(first=w["first"], rest=w["rest"], ratio=w["rfull"], kmax=k["exec_max"],
                      d=pv["diff_pt"], lo=pv["ci95_pt"][0], hi=pv["ci95_pt"][1])
    sl = own["windows"]["spearman_loss"]["F"]
    cases.append(dict(pts=pts, rho=dict(kmax=own["rank"]["all8"]["kappa_max"], horizon=own["rank"]["all8"]["max_horizon"],
                                        later=sl["rest"], first=sl["first"])))
    # 範囲 6（15 候補から。8 設定の評価の後に回した確認。sel_eval_own_cands15.json と sel_eval_own_e06.json）
    c15 = _j("sel_eval_own_cands15.json")["cands"]["E06b5"]
    e06 = _j("sel_eval_own_e06.json")
    h6 = dict(first=c15["first"], rest=c15["later"], ratio=e06["rfull"], d=e06["vs_none"]["diff_pt"],
              lo=e06["vs_none"]["ci95_pt"][0], hi=e06["vs_none"]["ci95_pt"][1])
    return cases, h6


def n_correct(pts):
    """最初のステップの追従度が 0.50 以上＝基準を満たすと予測、が閉ループの比 ≤ 1.10 と合う設定の数。"""
    return sum((p["first"] >= CUT_F) == (p["ratio"] <= CUT_R) for p in pts.values())


# ---------------------------------------------------------------- 文字（表）
TABLE_TXT = {
    "head": ["ガイダンス範囲\n（ステップ）", "重みの形", "β の上限", "ガイダンス\n係数¹", "掛ける次元", "備考"],
    "h_delay": "推論遅延の区間のみ", "decay": {"exp": "指数減衰", "lin": "線形減衰", "none": "—"},
    "dims": {"all": "全次元", "grip": "グリッパのみ²", "arm": "並進・回転のみ²"},
    "note": {"": "", "selected": "選定された設定", "default": "LeRobot 既定", "black": "Black らの設定",
             "cand15": "15 候補から"},
    "foot": ["¹ 生成の 10 ステップにわたる min(β, $c_\\tau$) の範囲。$c_\\tau$ ≥ 2 なので β=1 では係数が常に 1",
             "² 他の次元は推論遅延の区間だけガイドする。   太字：同じ形の塗りの印と違う値。"],
}


def table_rows(keys):
    """表の行（印の鍵、6 つのセル、太字にする列）。
    太字は、同じ形の基準（塗り）の設定と値が違う列（重みの形・β・係数・次元）。"""
    T = TABLE_TXT
    out = []
    for k in keys:
        s = SPEC[k]
        ref = SPEC[REF_OF_SHAPE[STYLE[k]["marker"]]]
        coef = lambda sp: "1" if sp["cap"] <= 1 else f"2–{sp['cap']}"      # min(β, c_τ)、c_τ ≥ 2
        cells = [T["h_delay"] if s["h"] is None else str(s["h"]), T["decay"][s["decay"]], str(s["cap"]), coef(s),
                 T["dims"][s["dims"]], T["note"][s["note"]]]
        bold = [i for i, key in ((1, "decay"), (2, "cap"), (3, None), (4, "dims"))
                if (coef(s) != coef(ref) if key is None else s[key] != ref[key])]
        out.append((k, cells, bold))
    return out


# ---------------------------------------------------------------- 描画の部品
class Reg:
    """1 枚の図の印・誤差棒・ずらした量の記録（重なりの検査に使う）。"""
    def __init__(self):
        self.points, self.bars, self.nudges = [], [], []


def ax_mm(fig, left, top, w, h, W, H, **kw):
    """図の左上からの mm で軸を置く（W, H は図の大きさ mm）。"""
    return fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H], **kw)


def apply_rc():
    """字体と線の設定（日本語）。上と右の枠線は消す。"""
    FS.apply("ja", size=8)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7})


def draw_marker(ax, x, y, key, col, z=3, clip=True):
    """設定の印を 1 つ描く。四角の中の点・× は、白抜きの四角に小さい印を重ねて作る。"""
    st = STYLE[key]
    ln, = ax.plot([x], [y], ls="", marker=st["marker"], fillstyle=st["fillstyle"], ms=MS[st["marker"]], color=col, mec=col,
                  mew=1.2, mfc=col if st["fillstyle"] == "full" else "white", zorder=z, clip_on=clip)
    if st.get("inner") == "o":
        ax.plot([x], [y], ls="", marker="o", ms=2.4, color=col, zorder=z + .1, clip_on=clip)
    elif st.get("inner") == "x":
        ax.plot([x], [y], ls="", marker="x", ms=4.2, mew=1.0, color=col, zorder=z + .1, clip_on=clip)
    return ln


def pt(reg, ax, x, y, key, col, z=3):
    """印を描いて、重なりの検査用に記録する。"""
    ln = draw_marker(ax, x, y, key, col, z)
    reg.points.append((ax, ln))
    return ln


def scatter_panel(reg, ax, fig, pts, name):
    """pts: [(鍵, x, Δ, 下限, 上限, 色)]。誤差棒と印を描く。印が重なる組は横へ必要なだけ離す（reg.nudges に記録）。"""
    for key, x, d, lo, hi, col in pts:
        ax.plot([x, x], [lo, hi], color=col, lw=0, alpha=0)          # 見えない線。軸の範囲を決めるため
    ax.set_xlim(0, 1)
    fig.canvas.draw()
    x0 = {key: x for key, x, *_ in pts}
    xs = dict(x0)
    px = {key: ax.transData.transform((x, d)) for key, x, d, *_ in pts}                 # 画面上の位置（ピクセル）
    rad = {key: MS[STYLE[key]["marker"]] * fig.dpi / 72 / 2 for key, *_ in pts}         # 印の半径（ピクセル）
    keys = [k for k, *_ in pts]
    per_px = 1.0 / (ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            ka, kb = keys[a], keys[b]
            dx, dy = px[kb][0] - px[ka][0], px[kb][1] - px[ka][1]
            need = 0.85 * (rad[ka] + rad[kb])
            if math.hypot(dx, dy) < 0.9 * (rad[ka] + rad[kb]):         # 近すぎる組だけ、左右に開く
                want = math.sqrt(max(need ** 2 - dy ** 2, 0))
                shift_px = (want - abs(dx)) / 2
                sgn = 1 if dx >= 0 else -1
                xs[ka] -= sgn * shift_px * per_px
                xs[kb] += sgn * shift_px * per_px
    for key in keys:
        if abs(xs[key] - x0[key]) > 1e-9:
            reg.nudges.append((name, key, x0[key], xs[key]))
    for key, x, d, lo, hi, col in pts:
        bar, = ax.plot([xs[key], xs[key]], [lo, hi], color=col, lw=.9, alpha=.75, zorder=2)
        reg.bars.append((ax, bar))
        pt(reg, ax, xs[key], d, key, col)


def swarm(ax, fig, xs, y0, step):
    """同じ行の印が重ならないように、x の順に縦へ逃がす（x は変えない）。戻り値は各点の y。"""
    fig.canvas.draw()
    out, placed = {}, []
    for key, x in sorted(xs.items(), key=lambda kv: kv[1]):
        rad = MS[STYLE[key]["marker"]] * fig.dpi / 72 / 2
        for off in (0, 1, -1, 2, -2, 3, -3):
            y = y0 + off * step
            px, py = ax.transData.transform((x, y))
            if all(math.hypot(px - qx, py - qy) >= 1.15 * (rad + qr) for qx, qy, qr in placed):
                break
        placed.append((px, py, rad))
        out[key] = y
    return out


def key_table(ax, keys, extra_foot, w, colx, pitch=3.3, head_h=7.0):
    """設定の表。ax は w mm 幅、y は上から mm。印と 4 つの設定値を、すべての設定について値で書く。"""
    T = TABLE_TXT
    n = len(keys)
    ax.set_axis_off()
    ax.set_xlim(0, w)
    ax.set_ylim(ax.get_position().height * ax.figure.get_figheight() * 25.4, 0)
    for x, h in zip(colx, T["head"]):
        ax.text(x, head_h - 0.8, h, fontsize=6.8, va="bottom", color="#333", linespacing=1.0)
    ax.plot([0, w], [head_h, head_h], color="#555", lw=.6)
    for r, (key, cells, bold) in enumerate(table_rows(keys)):
        y = head_h + pitch * (r + 0.5) + 0.3
        col = BLUE if key == "E10" else (GREY if key == "E06" else INK)
        draw_marker(ax, 4.0, y, key, col, clip=False)
        for k, (x, s) in enumerate(zip(colx, cells)):
            ax.text(x, y, s, fontsize=7, va="center", color=col if key == "E10" else INK,
                    fontweight="bold" if k in bold else "normal")
    y = head_h + pitch * n + 2.2
    for line in list(T["foot"]) + list(extra_foot):
        ax.text(0.0, y, line, fontsize=6.3, va="top", color="#444")
        y += 3.0


# ---------------------------------------------------------------- 重なりの自動検査
def check(fig, reg):
    """見えている文字どうし、文字と印、文字と誤差棒、印どうし、図の外へのはみ出しを数える。問題の一覧を返す。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hidden = set()                       # 軸の外にある目盛りの文字は数えない
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tick in axis.get_major_ticks():
                if not ax.axison or not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    hidden.add(id(tick.label1)); hidden.add(id(tick.label2))
    texts = [t for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    tb = [(t.get_text()[:24].replace("\n", " "), mtext.Text.get_window_extent(t, r)) for t in texts]
    probs = []
    W, H = fig.bbox.width, fig.bbox.height
    for name, bx in tb:                                         # 図の外へのはみ出し
        if bx.x0 < -0.5 or bx.y0 < -0.5 or bx.x1 > W + 0.5 or bx.y1 > H + 0.5:
            probs.append(f"図の外 {name!r}")
    for a in range(len(tb)):                                    # 文字どうし
        for b in range(a + 1, len(tb)):
            if tb[a][1].overlaps(tb[b][1]):
                probs.append(f"文字と文字 {tb[a][0]!r} x {tb[b][0]!r}")
    pb = []
    for ax, ln in reg.points:                                   # 文字と印
        x, y = ln.get_transform().transform((ln.get_xdata()[0], ln.get_ydata()[0]))
        rad = ln.get_markersize() * fig.dpi / 72 / 2
        pb.append((ax, x, y, rad))
        for name, bx in tb:
            if bx.overlaps(Bbox.from_extents(x - rad, y - rad, x + rad, y + rad)):
                probs.append(f"文字と印 {name!r}")
    for ax, bar in reg.bars:                                    # 文字と誤差棒
        q = bar.get_transform().transform(list(zip(bar.get_xdata(), bar.get_ydata())))
        bb = Bbox.from_extents(q[:, 0].min() - 1, q[:, 1].min(), q[:, 0].max() + 1, q[:, 1].max())
        for name, bx in tb:
            if bx.overlaps(bb):
                probs.append(f"文字と誤差棒 {name!r}")
    for a in range(len(pb)):                                    # 印どうし（同じ軸の中）
        for b in range(a + 1, len(pb)):
            if pb[a][0] is pb[b][0] and math.hypot(pb[a][1] - pb[b][1], pb[a][2] - pb[b][2]) < 0.8 * (pb[a][3] + pb[b][3]):
                probs.append(f"印と印 {pb[a][0].get_title(loc='left')[:14]!r}")
    return probs


def report(tag, probs, reg):
    """検査の結果とずらした量を出力する。重なりが残っていれば 1 を返す。"""
    print(f"[{tag}] 重なり:", "なし" if not probs else "")
    for p in probs:
        print("   ", p)
    for name, key, a, b in reg.nudges:
        print(f"[{tag}] ずらし {name.split(chr(10))[0]!r} {DESC[key]}: x {a:.3f} -> {b:.3f} ({b - a:+.3f})")
    return 1 if probs else 0
