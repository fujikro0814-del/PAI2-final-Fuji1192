"""survey_libero_failures.py の記録から、把持の試み・失敗の類型・掴み直し・回復・運搬中の開放を数える（CPU だけで動く）。

定義（20 Hz、1 ステップ 0.05 s。物体の寸法は使わない）：
- 把持の試み：行動のグリッパの次元が開（≤ 0）から閉（> 0）に変わったステップ c（閉じ始め。最初のステップが閉なら 0）
- 試みの型（閉じ始めの 1.0 s 後の接触で決める）：
    握った・目標      左右の指先の当て板が両方とも目標の物体に触れている
    握った・別の物    両方とも目標でない物体に触れている
    空・目標に触れた  片方だけが目標に触れている
    空                どちらも触れていない
  閉じ始めから 3.0 s 以内に、指が触れた目標の物体が 2 cm 以上上がれば、型は「掴めた」とする
- 試みの結果：掴めた／握ったまま止まった（型が握った・目標）／短い閉じ（ほかの型で、閉じが 0.5 s 未満の跳ね）／掴み損ね（それ以外）
- 試行の最初の失敗：結果が掴み損ねか握ったまま止まったの最初の試み。型が空なら、閉じ始めの直後の手先と目標の水平距離が
  5 cm 未満かどうかで「空・目標の近く」と「空・目標から離れて」に分ける。掴み直し：最初の失敗の後の閉じ始め。
  自力の回復：最初の失敗があって、最後に成功した試行
- 運搬中の開放：目標を 5 cm 以上持ち上げて指が触れている間に、行動が開になった（その後 2 s 以内に成功した＝置き先で放したものは除く）。
  その後 1 s で目標が 2 cm 以上下がれば落下
目標近傍の空把持・目標から離れた空把持は、型が空か空・目標に触れたの掴み損ねを同じ 5 cm で分けたもの、把持後停止は
握ったまま止まったもの（分けるのは解析のスクリプト）。目標の物体はゴールの述語 on・in の第 1 引数で、on・in のない課題
（引き出し・コンロなど）は把持の集計から外す。

  python libero/analyze_libero_survey.py <survey_libero_failures.py の出力フォルダ>
出力（同じフォルダ）：analysis.txt（スイートごと・全体の集計）、attempts.csv（試みごと）、trials_summary.csv（試行ごと）"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DT = 0.05
W_TYPE = 20      # 型を決める時点（閉じ始めから 1.0 s 後）
W_LIFT = 60      # 持ち上げを探す長さ（3.0 s）
LIFT = 0.02
CARRY = 0.05
W_DROP = 20


def attempts_of(rec: dict, a: dict) -> list:
    names = rec["objects"]
    tgt = [names.index(n) for n in rec["goal_targets"] if n in names]
    g = a["action"][:, -1] > 0
    T = len(a["eef"])
    pl, pr, pos = a["pad_l"], a["pad_r"], a["obj_pos"]
    out = []
    onsets = [i for i in range(len(g)) if g[i] and (i == 0 or not g[i - 1])]
    eef = a["eef"]
    for c in onsets:
        off = next((j for j in range(c + 1, len(g)) if not g[j]), len(g))
        dur = (off - c) * DT
        k = min(c + 1 + W_TYPE, T - 1)              # 行動 c の後の状態は記録の c + 1
        both = pl[k] & pr[k]
        one = pl[k] ^ pr[k]
        held_t = [i for i in tgt if both[i]]
        held_o = [i for i in range(len(names)) if both[i] and i not in tgt]
        k2 = min(c + 1 + W_LIFT, T - 1)
        rise = {i: float((pos[c + 1:k2 + 1, i, 2] - pos[c + 1, i, 2]).max(initial=0)) for i in range(len(names))}
        lifted_t = [i for i in tgt if rise[i] >= LIFT and (pl[c + 1:k2 + 1, i].any() or pr[c + 1:k2 + 1, i].any())]
        if lifted_t:                                # 持ち上がったら掴めた（片方の指だけで縁を掴んだ場合も）
            kind, obj = "掴めた", lifted_t[0]
        elif held_t:
            kind, obj = "握った・目標", held_t[0]
        elif held_o:
            kind, obj = "握った・別の物", held_o[0]
        elif any(one[i] for i in tgt):
            kind, obj = "空・目標に触れた", next(i for i in tgt if one[i])
        else:
            kind, obj = "空", None
        # 型が握った・目標の試みで、閉じたまま 10 s 以内に遅れて持ち上げたか
        k3 = min(c + 1 + 200, T - 1, off)
        lifted_late = bool(obj is not None and kind == "握った・目標"
                           and (pos[c + 1:k3 + 1, obj, 2] - pos[c + 1, obj, 2]).max(initial=0) >= LIFT)
        d_xy = min((float(np.hypot(*(eef[c + 1, :2] - pos[c + 1, i, :2]))) for i in tgt), default=None)
        if kind == "掴めた":
            result = "掴めた"
        elif kind == "握った・目標":
            result = "握ったまま止まった"
        elif dur < 0.5:
            result = "短い閉じ（跳ね）"
        else:
            result = "掴み損ね"
        out.append({"c": c, "t_s": round(c * DT, 2), "dur_s": round(dur, 2), "kind": kind,
                    "obj": None if obj is None else names[obj], "lifted_late": lifted_late,
                    "d_xy_target_m": None if d_xy is None else round(d_xy, 3), "result": result})
    return out


def carry_opens(rec: dict, a: dict) -> list:
    names = rec["objects"]
    tgt = [names.index(n) for n in rec["goal_targets"] if n in names]
    g = a["action"][:, -1] > 0
    pos = a["obj_pos"]
    out = []
    for i in tgt:
        base = pos[0, i, 2]
        for s in range(1, len(g)):
            near_goal = bool(rec["success"] and rec["n_steps"] - s <= 2 * W_DROP)   # 置き先で放した（2 s 以内に成功）
            if (g[s - 1] and not g[s] and not near_goal and pos[s, i, 2] - base >= CARRY
                    and (a["pad_l"][s, i] or a["pad_r"][s, i])):
                fall = pos[s, i, 2] - pos[min(s + 1 + W_DROP, len(pos) - 1), i, 2]
                later = a["pad_l"][s + 1 + W_DROP:, i] & a["pad_r"][s + 1 + W_DROP:, i]
                out.append({"step": s, "obj": names[i], "height_m": round(float(pos[s, i, 2] - base), 3),
                            "dropped": bool(fall >= LIFT), "regrasped_later": bool(later.any())})
    return out


def main(folder: str) -> int:
    d = Path(folder)
    recs = [json.loads(line) for line in (d / "trials.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows, att_rows = [], []
    for rec in recs:
        a = dict(np.load(d / rec["record"]))
        pick = bool(rec["goal_targets"])
        at = attempts_of(rec, a) if pick else []
        op = carry_opens(rec, a) if pick else []
        FAIL = ("掴み損ね", "握ったまま止まった")
        first_fail = next((x for x in at if x["result"] in FAIL), None)
        if first_fail is not None and first_fail["kind"] == "空":
            first_fail = dict(first_fail, kind="空・目標の近く（水平 5 cm 以内）"
                              if (first_fail["d_xy_target_m"] or 1) < 0.05 else "空・目標から離れて")
        n_fail = sum(x["result"] in FAIL for x in at)
        n_spike = sum(x["result"] == "短い閉じ（跳ね）" for x in at)
        after_fail = [x for x in at if first_fail is not None and x["c"] > first_fail["c"]]
        rows.append({"suite": rec["suite"], "task_id": rec["task_id"], "trial": rec["trial"], "pick": pick,
                     "success": rec["success"], "n_steps": rec["n_steps"], "max_steps": rec["max_steps"],
                     "n_attempts": len(at), "n_failed_attempts": n_fail, "n_spikes": n_spike,
                     "held_stall_lifted_late": bool(first_fail is not None and first_fail["lifted_late"]),
                     "carry_open_regrasped": sum(x["regrasped_later"] for x in op),
                     "first_fail_kind": None if first_fail is None else first_fail["kind"],
                     "first_fail_result": None if first_fail is None else first_fail["result"],
                     "first_fail_t_s": None if first_fail is None else first_fail["t_s"],
                     "regrasped": bool(after_fail), "self_recovered": bool(first_fail is not None and rec["success"]),
                     "carry_opens": len(op), "carry_drops": sum(x["dropped"] for x in op)})
        for x in at:
            att_rows.append({"suite": rec["suite"], "task_id": rec["task_id"], "trial": rec["trial"], **x})
    with open(d / "trials_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(d / "attempts.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(att_rows[0]) if att_rows else ["suite"], lineterminator="\n")
        w.writeheader()
        w.writerows(att_rows)
    L = []
    by = defaultdict(list)
    for r in rows:
        by[r["suite"]].append(r)
    by["全体"] = rows
    for s, rs in by.items():
        pk = [r for r in rs if r["pick"]]
        ff = [r for r in pk if r["first_fail_kind"]]
        L.append(f"== {s}: 試行 {len(rs)}（掴んで運ぶ課題 {len(pk)}）、成功 {sum(r['success'] for r in rs)}/{len(rs)}")
        if not pk:
            continue
        L.append(f"  掴めなかった試みのある試行 {len(ff)}/{len(pk)}、そのうち自力で回復（最後に成功）{sum(r['self_recovered'] for r in ff)}、"
                 f"掴み直した {sum(r['regrasped'] for r in ff)}")
        c = Counter((r["first_fail_kind"], r["first_fail_result"]) for r in ff)
        for (k, res), n in c.most_common():
            sub = [r for r in ff if r["first_fail_kind"] == k and r["first_fail_result"] == res]
            L.append(f"    最初の失敗 {k}／{res}: {n}（自力の回復 {sum(r['self_recovered'] for r in sub)}）")
        hs = [r for r in ff if r["first_fail_result"] == "握ったまま止まった"]
        if hs:
            L.append(f"    （握ったまま止まった {len(hs)} のうち、閉じたまま 10 s 以内に遅れて持ち上げた {sum(r['held_stall_lifted_late'] for r in hs)}）")
        L.append(f"  短い閉じ（0.5 s 未満の跳ね）{sum(r['n_spikes'] for r in pk)} 回、それのあった試行 {sum(r['n_spikes'] > 0 for r in pk)}")
        L.append(f"  運搬中の開放 {sum(r['carry_opens'] for r in pk)} 回（1 s で 2 cm 以上下がった {sum(r['carry_drops'] for r in pk)}、"
                 f"後で同じ物を掴み直した {sum(r['carry_open_regrasped'] for r in pk)}）、それのあった試行 {sum(r['carry_opens'] > 0 for r in pk)}")
        L.append(f"  失敗した試行のうち、掴みの試みが 0 回 {sum((not r['success']) and r['n_attempts'] == 0 for r in pk)}、"
                 f"失敗の試みなしに時間切れ {sum((not r['success']) and r['n_attempts'] > 0 and not r['first_fail_kind'] for r in pk)}")
    (d / "analysis.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
