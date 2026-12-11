"""設定値だけから求めたガイダンスの強さ S（方策を動かさない）を、実行区間の追従度の代わりに使った場合を計算する。

(1) 境界の比の上限 1.10 の下で S が最小の設定を選び、追従度で選んだ設定と同じかを見る
    （フルロールアウトの比での 8 候補、記録による比での 8 候補と 15 候補）。
(2) S を、開発用の 6 設定から評価用の 2 設定（R44b5・E20b5）を区分線形に内挿する指標に使ったときの、内挿値と実測の誤差
    （2 設定 × 2 方策の二乗平均平方根。比べる相手は s12_analysis.json の実行区間の追従度の大きい方による内挿値）。
S は、生成の 10 ステップにわたる min(β, c_τ) の平均（τ = 0 では β）に、実行区間の 6 × 7 の要素の重みの平均を掛けた値。
内挿は s11_analysis.py の pull_pred と同じ。results/libero/s12_analysis.json を読む。

  python scripts/conf/check_setting_strength.py"""
import json
import math
import sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
LIB = Path(__file__).resolve().parents[2] / "results" / "libero"
d, s = 4, 6


def w(E, i, kind):
    if i < d:
        return 1.0
    if i >= E:
        return 0.0
    c = (E - i) / (E - d + 1)
    return c * (math.exp(c) - 1) / (math.e - 1) if kind == "exp" else c


def strength(Ea, Eg, kind, beta):
    clip = [beta] + [min(beta, ((1 - t) ** 2 + t ** 2) / (t * (1 - t))) for t in [k / 10 for k in range(1, 10)]]
    ws = [w(Ea, i, kind) for i in range(d, d + s) for _ in range(6)] + [w(Eg, i, kind) for i in range(d, d + s)]
    return sum(clip) / len(clip) * sum(ws) / len(ws)


CFG = {"ZEROSb5": (4, 4, "exp", 5), "E06b5": (6, 6, "exp", 5), "E08b5": (8, 8, "exp", 5), "E10b5": (10, 10, "exp", 5),
       "E12b5": (12, 12, "exp", 5), "E14b5": (14, 14, "exp", 5), "E20b5": (20, 20, "exp", 5), "E30b5": (30, 30, "exp", 5),
       "E10Lb5": (10, 10, "lin", 5), "E10b10": (10, 10, "exp", 10), "E10Lb10": (10, 10, "lin", 10), "E44b1": (44, 44, "exp", 1),
       "E44b5": (44, 44, "exp", 5), "H44b5": (4, 44, "exp", 5), "R44b5": (44, 4, "exp", 5)}
S = {k: strength(*v) for k, v in CFG.items()}

# 記録による境界の比（m1_analysis.json の値を 3 桁に丸めたもの。原稿の表と同じ）
REPLAY = {
    "pi05": {"ZEROSb5": 1.595, "E06b5": 1.283, "E08b5": 1.169, "E10b5": 1.128, "E12b5": 1.106, "E14b5": 1.099, "E20b5": 1.074,
             "E30b5": 1.060, "E10Lb5": 1.094, "E10b10": 1.040, "E10Lb10": 1.024, "E44b1": 1.571, "E44b5": 1.053, "H44b5": 1.534, "R44b5": 1.069},
    "sv": {"ZEROSb5": 1.524, "E06b5": 1.200, "E08b5": 1.110, "E10b5": 1.091, "E12b5": 1.089, "E14b5": 1.105, "E20b5": 1.108,
           "E30b5": 1.104, "E10Lb5": 1.091, "E10b10": 1.039, "E10Lb10": 1.078, "E44b1": 1.612, "E44b5": 1.108, "H44b5": 1.530, "R44b5": 1.112}}
# フルロールアウトの境界の比（m1_cost_reliability.json の full_ratio、丸める前の値）
FULL = {"pi05": {"ZEROSb5": 1.36504729813973, "E10b5": 1.0263416626828266, "H44b5": 1.3812454767686362, "E10Lb10": 1.018536667184245,
                 "E44b1": 1.3653093958573934, "E20b5": 1.0131267728973545, "R44b5": 1.0218836239557771, "E44b5": 1.0090998567377965},
        "sv": {"ZEROSb5": 1.4368825398018399, "E10b5": 1.0275522776713628, "H44b5": 1.5160105945290658, "E10Lb10": 1.05406790028199,
               "E44b1": 1.6284347129877577, "E20b5": 1.044580617493806, "R44b5": 1.1132523853497547, "E44b5": 1.0852433175333929}}
EIGHT = list(FULL["pi05"])


def pick(ratios, cands):
    ok = [c for c in cands if ratios[c] <= 1.10]
    return min(ok, key=lambda c: S[c]) if ok else None


print("S（設定値から求めた強さ）:", {k: round(v, 3) for k, v in sorted(S.items(), key=lambda kv: kv[1])})
for m in ("pi05", "sv"):
    print(f"[{m}] 8 候補・フル: {pick(FULL[m], EIGHT)} / 8 候補・記録: {pick(REPLAY[m], EIGHT)} / 15 候補・記録: {pick(REPLAY[m], list(CFG))}")

# (2) 内挿による予測
s12 = json.loads((LIB / "s12_analysis.json").read_text(encoding="utf-8"))
KNOWN = ["ZEROSb5", "E10b5", "H44b5", "E10Lb10", "E44b1", "E44b5"]
D_KNOWN = {"pi05": {"ZEROSb5": 0.8039, "E10b5": -0.8574, "H44b5": -1.7685, "E10Lb10": -1.8757, "E44b1": 0.3215, "E44b5": -5.1447},
           "sv": {"ZEROSb5": -0.1074, "E10b5": -1.6112, "H44b5": -1.8797, "E10Lb10": -5.1557, "E44b1": -0.8056, "E44b5": -8.8614}}


def pull_pred(x_pts, d_pts, x_new):
    pts = sorted([(0.0, 0.0)] + [(x_pts[k], d_pts[k]) for k in d_pts])
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    if x_new <= xs[-1]:
        return float(np.interp(x_new, xs, ys))
    return float(ys[-2] + (ys[-1] - ys[-2]) * (x_new - xs[-2]) / (xs[-1] - xs[-2]))


errS, errM = [], []
for m in ("pi05", "sv"):
    for c in ("R44b5", "E20b5"):
        obs = s12["blocks"][m]["vs_naive_pick"][c]["diff_pt"]
        lo, hi = s12["blocks"][m]["vs_naive_pick"][c]["ci95_pt"]
        pS = pull_pred({k: S[k] for k in KNOWN}, D_KNOWN[m], S[c])
        pM = s12["pred_fixed"][m][c]["M"]
        errS.append(pS - obs)
        errM.append(pM - obs)
        print(f"[{m}] {c}: 観測 {obs:+.2f} [{lo:+.2f}, {hi:+.2f}]  S の予測 {pS:+.2f}（区間内 {lo <= pS <= hi}）  κmax の予測 {pM:+.2f}")
print(f"RMSE: S {math.sqrt(sum(e * e for e in errS) / 4):.3f}  κmax {math.sqrt(sum(e * e for e in errM) / 4):.3f}")
