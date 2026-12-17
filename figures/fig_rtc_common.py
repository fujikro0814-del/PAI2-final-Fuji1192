"""説明資料の図（研究の原稿の第 5 版の図を日本語で描いたもの）の共通部品。
使うスクリプト：make_fig_tradeoff.py（境界の比と成功率の差）、make_fig_mechanism.py（最初のステップの強さと境界の比、
実行区間の強さと成功率の差）、make_fig_screening.py（記録の再生とフルロールアウトの境界の比）。make_fig_weights.py は使わない。
読む順（依存の順）：データの読み込み（JSON → 3 つの場合 × 設定）→ 印の形 → 設定の表 → 印の置き方 → 重なりの自動検査。
図の決まり：
  * 設定に短い名前を付けない。印の形＝ガイダンス範囲、印の塗り＝同じ形の基準の設定との違い。
      ● 推論遅延の区間のみ　▲ 範囲 10（青）　◆ 範囲 20　■ 範囲 44　▼ 範囲 6
      塗り＝指数減衰・β=5・全次元。白抜きの▲＝線形減衰・β=10（LeRobot 既定）、白抜きの■＝β=1、
      点入りの■＝グリッパのみ、×入りの■＝並進・回転のみ。
      立方体の課題だけで試した設定（灰色）：▼ 範囲 6、横棒入りの■＝並進のみ、縦棒入りの■＝回転のみ、
      左半分を塗った■＝重複区間全体を VJP（方策のヤコビアン）でガイド。
  * 図の下の表に、すべての設定について 4 つの設定値を数で書く。基準の塗りの印と違うセルは太字（表の値から自動で決める）。
  * 重なり（文字どうし・文字と印・文字と誤差の線・印どうし・図の外へのはみ出し）は、描いた後に機械で数える。
値はリポジトリの results/ の JSON だけから読む（試行ごとの記録は読まない）。
"""
import math
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib.transforms import Bbox

import fig_style as FS                                  # 色と字体（範囲 10 の青はこのファイルの色）

L = Path(__file__).resolve().parent.parent / "results" / "libero"      # この .py の場所から決める
REV = L / "revise_20261215"                             # 第 5 版の再計算の結果
MM = 1 / 25.4                                           # mm → インチ
BLUE, RED, INK, GREY = FS.ACCENT, "#c81010", FS.TEXT, "#9a9a9a"

# ---------------------------------------------------------------- 設定とデータ
KEYS = ("delay", "E10", "E20", "default", "beta1", "full", "grip", "arm")          # 8 設定の呼び名（JSON の鍵）
TABLE_ORDER = ("delay", "E10", "default", "E20", "full", "beta1", "grip", "arm")   # 表の行の順
LIB_NAME = {"delay": "ZEROSb5", "E10": "E10b5", "E20": "E20b5", "default": "E10Lb10", "beta1": "E44b1", "full": "E44b5",
            "grip": "H44b5", "arm": "R44b5"}              # 呼び名 → JSON での設定名
CUT_R = 1.10                                              # 境界の基準：フルロールアウトの境界の比 ≤ 1.10
CASES = ("libero_pi05", "libero_sv", "cube")              # 図の面の順（LIBERO の π0.5、SmolVLA、立方体の課題）
# 設定の定義：範囲（ステップ。None は推論遅延の区間のみ）、重みの形、β の上限、掛ける次元
SPEC = {
    "delay": dict(h=None, decay="none", cap=5, dims="all", note=""),
    "E10": dict(h=10, decay="exp", cap=5, dims="all", note=""),
    "default": dict(h=10, decay="lin", cap=10, dims="all", note="default"),
    "E20": dict(h=20, decay="exp", cap=5, dims="all", note=""),
    "full": dict(h=44, decay="exp", cap=5, dims="all", note="black"),
    "beta1": dict(h=44, decay="exp", cap=1, dims="all", note=""),
    "grip": dict(h=44, decay="exp", cap=5, dims="grip", note=""),
    "arm": dict(h=44, decay="exp", cap=5, dims="arm", note=""),
    "E06": dict(h=6, decay="exp", cap=5, dims="all", note="cand15"),
    # 立方体の課題だけで試した 3 設定（rv1_unreported.json）。update="vjp" は方策のヤコビアンを通すガイダンス
    "T44": dict(h=44, decay="exp", cap=5, dims="trans", note=""),
    "Q44": dict(h=44, decay="exp", cap=5, dims="rot", note=""),
    "vjp": dict(h=44, decay="exp", cap=5, dims="all", note="vjp", update="vjp"),
}
CUBE_ONLY = ("T44", "Q44", "vjp", "E06")                  # 立方体の課題だけで試した設定（図と表で灰色）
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
    "T44": dict(marker="s", fillstyle="none", inner="_"),
    "Q44": dict(marker="s", fillstyle="none", inner="|"),
    "vjp": dict(marker="s", fillstyle="left"),
}
MS = {"o": 6, "^": 6.5, "D": 5, "s": 6.5, "v": 6.5}       # 印の大きさ（形ごと）
REF_OF_SHAPE = {"o": "delay", "^": "E10", "D": "E20", "s": "full", "v": "E06"}     # 同じ形の基準（塗り）の設定
DESC = {"delay": "丸（推論遅延のみ）", "E10": "塗りの三角（範囲 10）", "default": "白抜きの三角（範囲 10・線形・β=10）",
        "E20": "菱形（範囲 20）", "full": "塗りの四角（範囲 44）", "beta1": "白抜きの四角（範囲 44・β=1）",
        "grip": "四角に点（範囲 44・グリッパのみ）", "arm": "四角に×（範囲 44・並進回転のみ）", "E06": "逆三角（範囲 6）",
        "T44": "四角に横棒（範囲 44・並進のみ）", "Q44": "四角に縦棒（範囲 44・回転のみ）", "vjp": "左半分の四角（範囲 44・VJP）"}


def color_of(key):
    """印の色：範囲 10 は青、立方体の課題だけの設定は灰色、ほかは黒に近い灰色。"""
    return BLUE if key == "E10" else (GREY if key in CUBE_ONLY else INK)


def _j(p):
    """results/libero の JSON を 1 つ読む。"""
    return json.loads((L / p).read_text(encoding="utf-8"))


def _rj(p):
    """results/libero/revise_20261215 の JSON を 1 つ読む。"""
    return json.loads((REV / p).read_text(encoding="utf-8"))


EXTRA_UNREPORTED = {"T44": "T44b5", "Q44": "Q44b5", "vjp": "E44b5_vjp_mask"}   # rv1_unreported.json の名前
START_VARIANTS = ("a_incl", "b_incl", "c1_incl")      # 立方体の課題の記録の遅れの割り当て：使った遅れ・実際の遅れ・ガイダンス付きの遅れ


def load_rv4():
    """rv4_rules.json（S_first・S_exec、閾値の区間と t*、t* での当たりの数）。"""
    return _rj("rv4_rules.json")


def load_v5():
    """3 つの場合の設定ごとの値。戻り値 {場合: dict(pts={設定: dict(...)}, rank=..., F=...)} と、閾値の区間。
    各設定の欄：
      r_full      フルロールアウトの境界の比
      d, lo, hi   ガイダンスなしとの成功率の差 Δ と 95% 区間（ポイント）
      s_first     最初に実行するステップでの並進のガイダンスの強さ（設定の値）
      s_exec      実行区間の平均の強さ（設定の値）
      r_rec       記録の再生による境界の比（立方体の課題は遅れの割り当てごとの dict）
    出どころ：
      LIBERO：r_full と r_rec は sel_eval.json（truth.rfull、eval.rec_ratio）。Δ と区間は s12_analysis.json の
              vs_naive_pick（8 設定がそろう対の組。sel_eval.json の truth.delta と同じ Δ）。
      立方体の課題：r_full と Δ は sel_eval_own.json（truth、paired.vs_none）・sel_eval_own_e06.json・rv1_unreported.json。
              区間は場面の種（20）を単位にした頑健な区間（rv6_seed.json の seed_cr）。Δ が rv3_cube_cluster.json・
              rv4_rules.json の値と一致することも確かめる。r_rec は rv1_start_sens.json の 3 通りの遅れの割り当て。
      S_first・S_exec と閾値の区間・中点 t*：rv4_rules.json。values_v5.json（公開の JSON と設定の値から計算し直したもの）と
              一致することを確かめる。VJP は設定の値で予測できないので値を持たない。
      ρ（基準を満たす設定の中の順位相関）：values_v5.json の rank.<場合>.F。"""
    sel = _j("sel_eval.json")["cases"]
    s12 = _j("s12_analysis.json")["blocks"]
    own, e06 = _j("sel_eval_own.json"), _j("sel_eval_own_e06.json")
    rv1s, rv1u = _rj("rv1_start_sens.json")["variants"], _rj("rv1_unreported.json")["arms"]
    rv3, rv4, v5 = _rj("rv3_cube_cluster.json"), load_rv4(), _rj("values_v5.json")

    def setting_values(case, c):
        """S_first・S_exec（rv4）。values_v5.json の計算し直した値と一致するかを確かめる。"""
        v4 = (rv4["settings_cube"] if case == "cube" else rv4["settings_libero"][case])[c]
        v5c = v5["setting_values"]["cube" if case == "cube" else "libero"]["values"][c]
        if abs(v4["s_first"] - v5c["s_first"]) > 1e-12 or abs(v4["s_exec"] - v5c["s_exec"]) > 1e-12:
            raise SystemExit(f"STOP: S_first・S_exec が rv4 と values_v5 で違う（{case} {c}）")
        return v4["s_first"], v4["s_exec"]

    out = {}
    for case, m in (("libero_pi05", "pi05"), ("libero_sv", "sv")):
        pts = {}
        for c in KEYS:
            dd = s12[m]["vs_naive_pick"][LIB_NAME[c]]
            if abs(dd["diff_pt"] - sel[case]["truth"]["delta"][c]) > 1e-9:
                raise SystemExit(f"STOP: LIBERO の Δ が s12 と sel_eval で違う（{case} {c}）")
            sf, se = setting_values(case, c)
            pts[c] = dict(r_full=sel[case]["truth"]["rfull"][c], r_rec=sel[case]["eval"]["rec_ratio"][c],
                          d=dd["diff_pt"], lo=dd["ci95_pt"][0], hi=dd["ci95_pt"][1], s_first=sf, s_exec=se)
        out[case] = dict(pts=pts)
    pts = {}
    tr = own["truth"]["rfull"]
    for c in KEYS:
        if abs(rv3["comparisons"][f"{c}-none"]["layout_cr"]["diff_pt"] - own["paired"]["vs_none"][c]["diff_pt"]) > 1e-9:
            raise SystemExit(f"STOP: 立方体の課題の Δ が rv3 と sel_eval_own で違う（{c}）")
        sf, se = setting_values("cube", c)
        pts[c] = dict(r_full=tr[c], d=own["paired"]["vs_none"][c]["diff_pt"], s_first=sf, s_exec=se,
                      r_rec={vn: rv1s[vn]["candidates"][LIB_NAME[c]]["rec_ratio"] for vn in START_VARIANTS})
    sf, se = setting_values("cube", "E06")
    pts["E06"] = dict(r_full=e06["rfull"], d=e06["vs_none"]["diff_pt"], s_first=sf, s_exec=se,
                      r_rec={vn: rv1s[vn]["candidates"]["E06b5"]["rec_ratio"] for vn in START_VARIANTS})
    for c, nm in EXTRA_UNREPORTED.items():
        a = rv1u[nm]
        k4 = "VJP" if c == "vjp" else c
        if abs(rv4["cube_added"]["by_setting"][k4]["layout_cr"]["diff_pt"] - a["vs_none"]["diff_pt"]) > 1e-9:
            raise SystemExit(f"STOP: 追加の設定の Δ が rv4 と rv1_unreported で違う（{c}）")
        v4 = rv4["settings_cube"][k4]
        pts[c] = dict(r_full=a["rfull"], d=a["vs_none"]["diff_pt"], s_first=v4["s_first"], s_exec=v4["s_exec"], r_rec=None)
        if abs(v4["rfull"] - a["rfull"]) > 1e-12:
            raise SystemExit(f"STOP: 追加の設定の r_full が rv4 と rv1_unreported で違う（{c}）")
    # 立方体の課題の区間：場面の種（20）を単位にした頑健な区間（rv6_seed.json の seed_cr）。Δ が一致しなければ止まる
    rv6 = _rj("rv6_seed.json")["seed_cr"]
    for c, p in pts.items():
        s = rv6["VJP" if c == "vjp" else c]
        if abs(s["diff_pt"] - p["d"]) > 1e-9:
            raise SystemExit(f"STOP: 立方体の課題の Δ が rv6_seed と違う（{c}）")
        p["lo"], p["hi"] = s["ci95_pt"]
    out["cube"] = dict(pts=pts)
    for case in CASES:
        F = v5["rank"][case]["F"]
        out[case]["rank"] = {k: F[k] for k in ("s_exec", "horizon", "k_later")}
        out[case]["F"] = list(F["settings"])
    # LIBERO で決まる S_first の閾値の区間と中点 t*（rv4 の threshold。values_v5 と一致するか確かめる）
    lo, hi = rv4["threshold"]["interval_open_closed"]
    if abs(lo - v5["threshold"]["interval_open_closed"][0]) > 1e-12 or abs(hi - v5["threshold"]["interval_open_closed"][1]) > 1e-12:
        raise SystemExit("STOP: 閾値の区間が rv4 と values_v5 で違う")
    thr = dict(lo=lo, hi=hi, mid=rv4["threshold"]["t_star"])
    return out, thr


# ---------------------------------------------------------------- 文字（表）
TABLE_TXT = {
    "head": ["ガイダンス範囲\n（ステップ）", "重みの形", "β の上限", "ガイダンス\n係数¹", "掛ける次元", "備考"],
    "h_delay": "推論遅延の区間のみ", "decay": {"exp": "指数減衰", "lin": "線形減衰", "none": "—"},
    "dims": {"all": "全次元", "grip": "グリッパのみ²", "arm": "並進・回転のみ²", "trans": "並進のみ²", "rot": "回転のみ²"},
    "note": {"": "", "default": "LeRobot 既定", "black": "Black らの設定", "cand15": "15 候補から", "vjp": "VJP でガイド³"},
    "foot": ["¹ 生成の 10 ステップにわたる min(β, $c_\\tau$) の範囲。$c_\\tau$ ≥ 2 なので β=1 では係数が常に 1",
             "² 他の次元は推論遅延の区間だけガイドする。   太字：同じ形の塗りの印と違う値。"],
    "foot_vjp": "³ 方策のベクトル・ヤコビアン積（詰め物のマスク付き、元の RTC の定式）でガイドする。ほかの設定はすべて J = I。",
    "foot_grey": "灰色：立方体の課題だけで試した設定。",
}


def table_rows(keys):
    """表の行（印の鍵、6 つのセル、太字にする列）。太字は同じ形の基準（塗り）の設定と値が違う列（重みの形・β・係数・次元）。"""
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
        if s.get("update", "identity") != ref.get("update", "identity"):      # ガイダンスの更新の違い（VJP）は備考を太字
            bold.append(5)
        out.append((k, cells, bold))
    return out


# ---------------------------------------------------------------- 描画の部品
class Reg:
    """1 枚の図の印・誤差の線・ずらした幅の記録（重なりの検査に使う）。"""
    def __init__(self):
        self.points, self.bars, self.nudges = [], [], []


def ax_mm(fig, left, top, w, h, W, H, **kw):
    """図の左上からの mm で軸を置く（W, H は図の大きさ mm）。"""
    return fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H], **kw)


def apply_rc():
    """字体と線の設定（日本語）。上と右の枠線は消す。"""
    FS.apply("ja", size=8)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7})


def draw_marker(ax, x, y, key, col, z=3, clip=True, transform=None):
    """設定の印を 1 つ描く。四角の中の点・×・棒は、白抜きの四角に小さい印を重ねて作る。
    transform を渡すと、その座標で置く（行の見出しを軸の外に置くときなど）。"""
    st = STYLE[key]
    fs = st["fillstyle"]
    kw = {} if transform is None else {"transform": transform}
    ln, = ax.plot([x], [y], ls="", marker=st["marker"], fillstyle=fs, ms=MS[st["marker"]], color=col, mec=col,
                  mew=1.2, mfc="white" if fs == "none" else col, mfcalt="white", zorder=z, clip_on=clip, **kw)
    if st.get("inner") == "o":
        ax.plot([x], [y], ls="", marker="o", ms=2.4, color=col, zorder=z + .1, clip_on=clip, **kw)
    elif st.get("inner") == "x":
        ax.plot([x], [y], ls="", marker="x", ms=4.2, mew=1.0, color=col, zorder=z + .1, clip_on=clip, **kw)
    elif st.get("inner") in ("_", "|"):                    # 横棒（並進のみ）・縦棒（回転のみ）
        ax.plot([x], [y], ls="", marker=st["inner"], ms=4.6, mew=1.2, color=col, zorder=z + .1, clip_on=clip, **kw)
    return ln


def pt(reg, ax, x, y, key, col, z=3):
    """印を描いて、重なりの検査用に記録する。"""
    ln = draw_marker(ax, x, y, key, col, z)
    reg.points.append((ax, ln))
    return ln


def table_height(keys, extra_foot, pitch=3.3, head_h=7.0):
    """key_table が使う高さ（mm）。図の高さを先に決めるのに使う（key_table の行の置き方と同じ計算）。"""
    n_foot = 2 + ("vjp" in keys) + any(k in CUBE_ONLY for k in keys) + len(extra_foot)
    return head_h + pitch * len(keys) + 2.2 + 3.0 * n_foot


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
        col = color_of(key)
        draw_marker(ax, 4.0, y, key, col, clip=False)
        for k, (x, s) in enumerate(zip(colx, cells)):
            ax.text(x, y, s, fontsize=7, va="center", color=INK if col == INK else col,
                    fontweight="bold" if k in bold else "normal")
    y = head_h + pitch * n + 2.2
    foot = list(T["foot"])
    if "vjp" in keys:
        foot.append(T["foot_vjp"])
    if any(k in CUBE_ONLY for k in keys):
        foot.append(T["foot_grey"])
    for line in foot + list(extra_foot):
        ax.text(0.0, y, line, fontsize=6.3, va="top", color="#444")
        y += 3.0
    return y          # 表の一番下（mm）


def place(reg, ax, fig, pts, name, bars=True, separate_bars=False):
    """pts: [(鍵, x, y, 下限, 上限, 色)]。軸の範囲を先に決めてから呼ぶ（対数の軸でもよい）。
    印が重なる組は、画面の上で横へ必要なだけ離す（y は変えない）。ずらした幅は reg.nudges に記録して出力する。
    下限・上限が None の点は誤差の線を描かない。
    separate_bars=True なら、誤差の線どうしが縦に重なり、横にほぼ同じ位置にある組も、印の幅だけ横に離す
    （2 本の線が 1 本の切れた線に見えるのを避ける）。"""
    fig.canvas.draw()
    T = ax.transData
    P = {k: np.array(T.transform((x, y)), float) for k, x, y, *_ in pts}
    R = {k: MS[STYLE[k]["marker"]] * fig.dpi / 72 / 2 for k, *_ in pts}
    keys = [k for k, *_ in pts]
    if separate_bars:                                      # 誤差の線の縦の範囲（画面の上の y）
        Y = {k: sorted((T.transform((x, lo))[1], T.transform((x, hi))[1])) for k, x, y, lo, hi, _ in pts if lo is not None}
        for _ in range(40):
            moved = False
            for a in range(len(keys)):
                for b in range(a + 1, len(keys)):
                    ka, kb = keys[a], keys[b]
                    if ka not in Y or kb not in Y or Y[ka][1] < Y[kb][0] or Y[kb][1] < Y[ka][0]:
                        continue
                    dx = P[kb][0] - P[ka][0]
                    need = 0.95 * (R[ka] + R[kb])
                    if abs(dx) < need:
                        shift = (need - abs(dx)) / 2 + 0.2
                        sgn = 1 if dx >= 0 else -1
                        P[ka][0] -= sgn * shift
                        P[kb][0] += sgn * shift
                        moved = True
            if not moved:
                break
    for _ in range(40):                                    # 3 つ以上が重なるときのため、重なりが無くなるまで繰り返す
        moved = False
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                ka, kb = keys[a], keys[b]
                dx, dy = P[kb][0] - P[ka][0], P[kb][1] - P[ka][1]
                if math.hypot(dx, dy) < 0.9 * (R[ka] + R[kb]):
                    need = 0.95 * (R[ka] + R[kb])
                    want = math.sqrt(max(need ** 2 - dy ** 2, 0))
                    shift = (want - abs(dx)) / 2 + 0.2
                    sgn = 1 if dx >= 0 else -1
                    P[ka][0] -= sgn * shift
                    P[kb][0] += sgn * shift
                    moved = True
        if not moved:
            break
    inv = T.inverted()
    for key, x, y, lo, hi, col in pts:
        xs = float(inv.transform(P[key])[0])
        if abs(xs - x) > 1e-12 * max(1.0, abs(x)):
            reg.nudges.append((name, key, x, xs))
        if bars and lo is not None:
            bar, = ax.plot([xs, xs], [lo, hi], color=col, lw=.9, alpha=.75, zorder=2)
            reg.bars.append((ax, bar))
        pt(reg, ax, xs, y, key, col)
    return {key: float(inv.transform(P[key])[0]) for key in keys}


def check(fig, reg):
    """見えている文字どうし、文字と印、文字と誤差の線、印どうし、図の外へのはみ出しを数える。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hidden = set()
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
    for name, bx in tb:
        if bx.x0 < -0.5 or bx.y0 < -0.5 or bx.x1 > W + 0.5 or bx.y1 > H + 0.5:
            probs.append(f"outside figure {name!r}")
    for a in range(len(tb)):
        for b in range(a + 1, len(tb)):
            if tb[a][1].overlaps(tb[b][1]):
                probs.append(f"text/text {tb[a][0]!r} x {tb[b][0]!r}")
    pb = []
    for ax, ln in reg.points:
        x, y = ln.get_transform().transform((ln.get_xdata()[0], ln.get_ydata()[0]))
        rad = ln.get_markersize() * fig.dpi / 72 / 2
        pb.append((ax, x, y, rad))
        for name, bx in tb:
            if bx.overlaps(Bbox.from_extents(x - rad, y - rad, x + rad, y + rad)):
                probs.append(f"text/marker {name!r}")
    for ax, bar in reg.bars:
        q = bar.get_transform().transform(list(zip(bar.get_xdata(), bar.get_ydata())))
        bb = Bbox.from_extents(q[:, 0].min() - 1, q[:, 1].min(), q[:, 0].max() + 1, q[:, 1].max())
        for name, bx in tb:
            if bx.overlaps(bb):
                probs.append(f"text/errorbar {name!r}")
    for a in range(len(pb)):
        for b in range(a + 1, len(pb)):
            if pb[a][0] is pb[b][0] and math.hypot(pb[a][1] - pb[b][1], pb[a][2] - pb[b][2]) < 0.8 * (pb[a][3] + pb[b][3]):
                probs.append(f"marker/marker in {pb[a][0].get_title(loc='left')[:14]!r}")
    return probs


def report(tag, probs, reg):
    """検査の結果とずらした幅を出力する。重なりが残っていれば 1 を返す。"""
    print(f"[{tag}] overlaps:", "none" if not probs else "")
    for p in probs:
        print("   ", p)
    for name, key, a, b in reg.nudges:
        print(f"[{tag}] nudge {name.split(chr(10))[0]!r} {DESC[key]}: x {a:.3f} -> {b:.3f} ({b - a:+.3f})")
    return 1 if probs else 0
