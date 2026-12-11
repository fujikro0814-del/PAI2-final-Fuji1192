"""推論ごとにガイダンスの設定を切り替える規則の合図（0 か 1）を、推論の開始の時点で分かる量だけから決める（numpy だけの関数）。

規則：合図が 1 の推論は ZEROSb5（遅延区間のみ）、0 の推論は E10b5（範囲 10・指数減衰・β=5）。物の寸法は使わない。
記録への当てはめ（sw0_libero.py など）と、推論ごとに設定を替える実行が使う。

signals の入力（推論 j の開始の時点）
  open_now      ：グリッパの指令が開か（最後に実行した行動のグリッパの次元 ≤ 0。まだ行動がなければ開）
  remainder     ：前チャンクの未実行部分のグリッパの次元（後処理の後のチャンクの、次に実行されるステップから最後まで。RTC に渡す未実行部分と同じ添字）
  window        ：未実行部分の先頭から見るステップの数（LIBERO は推論遅延 d ＋ 推論の間隔 s ＝ 10。別の操作課題の当てはめでは 16）
  closed_run    ：閉じる指令が続いたステップの数（最後に実行した行動から遡って数える）
  aperture      ：開度（指 2 本の関節位置の差の絶対値。別の操作課題では指の開き幅）
  g_thr         ：把持の成立とみなす開度の閾値（比べる対象に入らない記録から calibrate で決める）
出力
  sigma1 ＝ 開く指令の間 1
  N      ＝ 開く指令の間で、未実行部分の先頭 window ステップに閉じる指令（＞ 0）がある
  P      ＝ 開く指令の間で、未実行部分のどこかに閉じる指令がある
  H      ＝ 把持が成立していない（成立 ＝ 閉じる指令が 1.0 s 以上続き、かつ開度 ＞ g_thr）。1.0 s は LIBERO（20 Hz）で 20 ステップ、
           別の操作課題（10 Hz）で 10 ステップ（closed_run_min）。
  未実行部分が window より短いときは、あるステップだけで決める。前チャンクがない最初の推論には合図を出さない（呼ばない）。"""
from __future__ import annotations

import numpy as np

SIGNALS = ("sigma1", "N", "P", "H")
CLOSED_RUN_MIN = 20                                       # LIBERO（20 Hz）の 1.0 s。別の操作課題（10 Hz）では 10 を渡す


def signals(open_now: bool, remainder, window: int, closed_run: int, aperture: float, g_thr: float,
            closed_run_min: int = CLOSED_RUN_MIN) -> dict:
    rem = np.asarray(remainder, float).reshape(-1)
    close_ahead = rem > 0
    established = closed_run >= closed_run_min and aperture > g_thr
    return {"sigma1": bool(open_now),
            "N": bool(open_now and close_ahead[:window].any()),
            "P": bool(open_now and close_ahead.any()),
            "H": bool(not established)}


def level_of(sig: dict, name: str) -> str:
    """規則：合図 name が 1 なら ZEROSb5、0 なら E10b5。"""
    return "ZEROSb5" if sig[name] else "E10b5"


def calibrate(aperture, label) -> dict:
    """把持の成立の閾値：label（真＝物を把持している）を開度 ＞ g で分ける g のうち、Youden の J（感度 ＋ 特異度 − 1）が最大のもの。
    候補は観測した開度の値の中点。同点なら小さい g。AUC（順位の比べ）も返す。"""
    x = np.asarray(aperture, float)
    y = np.asarray(label, bool)
    if y.all() or not y.any():
        raise ValueError("label が片方だけ")
    u = np.unique(x)
    cand = (u[1:] + u[:-1]) / 2 if len(u) > 1 else u
    best = None
    for g in cand:
        pred = x > g
        sens = float((pred & y).sum() / y.sum())
        spec = float((~pred & ~y).sum() / (~y).sum())
        j = sens + spec - 1
        if best is None or j > best["J"] + 1e-15:
            best = {"g_thr": float(g), "J": j, "sens": sens, "spec": spec}
    # AUC：同じ値は平均順位
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x))
    i = 0
    while i < len(xs):
        k = i
        while k + 1 < len(xs) and xs[k + 1] == xs[i]:
            k += 1
        ranks[order[i:k + 1]] = (i + k) / 2 + 1
        i = k + 1
    n1, n0 = int(y.sum()), int((~y).sum())
    auc = float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return {**best, "auc": auc, "n_pos": n1, "n_neg": n0}


def selftest() -> bool:
    ok = True
    s = signals(True, [0, 0, 1, 1], 2, 0, 0.0, 0.01)
    ok &= s == {"sigma1": True, "N": False, "P": True, "H": True}
    s = signals(True, [0, 1], 10, 0, 0.0, 0.01)
    ok &= s["N"] and s["P"]
    s = signals(False, [1, 1, 1], 2, 25, 0.03, 0.01)
    ok &= s == {"sigma1": False, "N": False, "P": False, "H": False}
    s = signals(False, [1], 2, 19, 0.03, 0.01)
    ok &= s["H"] and not signals(False, [1], 2, 10, 0.03, 0.01, closed_run_min=10)["H"]
    s = signals(False, [1], 2, 30, 0.005, 0.01)
    ok &= s["H"]
    ok &= level_of({"N": True}, "N") == "ZEROSb5" and level_of({"N": False}, "N") == "E10b5"
    c = calibrate([0.0, 0.001, 0.002, 0.03, 0.04, 0.05], [False, False, False, True, True, True])
    ok &= 0.002 < c["g_thr"] < 0.03 and abs(c["J"] - 1.0) < 1e-12 and abs(c["auc"] - 1.0) < 1e-12
    c = calibrate([0.0, 0.0, 1.0, 1.0], [False, True, False, True])
    ok &= abs(c["auc"] - 0.5) < 1e-12
    return bool(ok)


if __name__ == "__main__":
    print("SELFTEST", "OK" if selftest() else "FAILED")
