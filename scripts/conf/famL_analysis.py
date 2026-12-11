"""LIBERO の基準ロールアウトと分岐ロールアウトの記録から、失敗の類型の表と試行の対を作り、成否を比べる。

ほかのスクリプトが使う関数：試行の計画（make_plan）、json の読み込み（read_json）、Wilson の区間（wilson）、
基準ロールアウトの記録だけから作る失敗の類型の表（types_table・summarize_types）、分岐点ごとの対（collect_pairs・collect_bo）。
類型は EMPTY（空把持。値は「非把持型」）、HELD（把持後停止。値は「把持停滞型」）、OTHER_OBJ（別の物体を握った）、
PRIOR_DROP（失敗した把持の試みより前に運搬中の落下があった試行）など。分岐点は B1＝グリッパが閉じ始めた後の最初の推論、
BD＝閉じる指令を出したチャンクの推論、BO＝運搬中の落下につながった開放の指令を出したチャンクの推論。

単体では outputs/libero/<exp> の front（基準ロールアウト）と <設定>_B1・_BD・_BO（分岐ロールアウト）を読み、ガイダンスなし（基準ロールアウト）と
設定（分岐ロールアウト）の成否を McNemar の正確検定で比べる（L1：B1 の空把持の組、L2a：B1 の把持後停止の組、L2b：BO の組。
L2a・L2b は L1 が支持のときだけ Holm 法で判定）。成功率の Wilson の区間、差の Newcombe の区間、初期状態 30〜49 を足すかの判定
（成否を見ない）も求め、同じフォルダの famL_analysis.json・.txt に書く。
--exp famL は d=4・s=6・E44b5、--exp famL_sec は推論遅延と推論の間隔を秒で別の操作課題にそろえた d=8・s=12・E88b5。

  python scripts\\conf\\famL_analysis.py --exp famL --types-only --quiet   類型の表だけを famL_types.json・.txt に書く（成否は出さない）
  python scripts\\conf\\famL_analysis.py --exp famL
  python scripts\\conf\\famL_analysis.py --selftest   偽データで計算を確かめる"""
import argparse
import hashlib
import json
import pathlib
import shutil
import sys
from collections import Counter, defaultdict

import numpy as np
import scipy
from scipy.stats import binomtest

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[2]
LIB_OUT = ROOT / "outputs" / "libero"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "libero"))
import main_analysis as MA  # noqa: E402  McNemar の正確検定・Newcombe の区間・Holm 法・並べ替えの検定
import analyze_libero_survey as AN  # noqa: E402  把持の試み・運搬中の開放の判定
import run_libero_baseline as RB  # noqa: E402  スイートの名前と番号の範囲の読み方

EXPS = {"famL": {"role": "主", "d": 4, "s": 6, "level": "E44b5"},
        "famL_sec": {"role": "副", "d": 8, "s": 12, "level": "E88b5"}}
TASKS = "0-9"
INIT_BASE, INIT_EXT = "0-29", "0-49"
EMPTY, HELD, OTHER_OBJ, OTHER = "非把持型", "把持停滞型", "別の物を握った", "その他"
NOFAIL, NONPICK = "失敗なし", "掴んで運ぶ課題でない"
PRIOR_DROP = "落下が先"      # 最初に失敗した把持の試みの閉じ始め c より前に運搬中の落下があった試行（BO の対象）。空把持・把持後停止の組に入れない
CATS = (EMPTY, HELD, OTHER_OBJ, OTHER, PRIOR_DROP, NOFAIL, NONPICK)
FAIL_CATS = (EMPTY, HELD, OTHER_OBJ, OTHER)
FAIL_RESULTS = ("掴み損ね", "握ったまま止まった")
L1_MIN_RECOV, L2A_MIN_DISC, L2B_MIN_PAIRS = 10, 8, 20
ALPHA_L1, ALPHA_L2 = 0.05, 0.05
OUTCOME_KEYS = ("success", "n_steps", "wall_s", "front_success")      # --types-only で読み込んだ直後に捨てる


# ------------------------------------------------------------------ 失敗の類型と分岐点（基準ロールアウトの記録だけから）

def type_of(ff):
    """最初に失敗した把持の試み（failure）から失敗の類型（EMPTY・HELD・OTHER_OBJ・OTHER）を返す。失敗がなければ None。"""
    if ff is None:
        return None
    kind, result = ff.get("kind"), ff.get("result")
    if result == "掴み損ね" and kind in ("空", "空・目標に触れた"):
        return EMPTY
    if result == "握ったまま止まった":
        return HELD
    if result == "掴み損ね" and kind == "握った・別の物":
        return OTHER_OBJ
    return OTHER


def empty_sub(ff):
    """空把持の細分（目標に触れた／目標の近く〔水平 5 cm 以内〕／目標から離れて）を返す。"""
    if ff["kind"] == "空・目標に触れた":
        return "空・目標に触れた"
    return "空・目標の近く（水平 5 cm 以内）" if (ff.get("d_xy_target_m") or 1) < 0.05 else "空・目標から離れて"


def first_failure(meta, arrs):
    """最初に失敗した把持の試み（結果が「掴み損ね」か「握ったまま止まった」）を返す。branch_libero.first_failure と同じ。"""
    return next((x for x in AN.attempts_of(meta, arrs) if x["result"] in FAIL_RESULTS), None)


def branch_points(log_inf, exec_chunk, c):
    """分岐点 B1（閉じ始め c より後の観測で始めた最初の推論）と BD（第 c ステップの行動を出したチャンクの推論）の番号を返す。
    branch_libero.branch_points と同じ。"""
    b1 = next((e["i"] for e in log_inf if e["k_obs"] > c), None)
    bd = int(exec_chunk[c][0])
    return {"B1": b1, "BD": bd if bd >= 0 else None}


def first_carry_drop(meta, arrs, ff):
    """運搬中に開いて物体が落ちた最初の開放を返す（失敗した把持の試みがあれば、その始まり c より前のものだけ）。
    branch_libero.first_carry_drop と同じ。meta に基準ロールアウトの success・n_steps が要る（置き先で放した開放を除くのに使う）。"""
    ops = [x for x in AN.carry_opens(meta, arrs) if x["dropped"]]
    if not ops:
        return None
    op = min(ops, key=lambda x: x["step"])
    if ff is not None and int(ff["c"]) <= op["step"]:
        return None
    return op


def bo_point(exec_chunk, cd):
    """分岐点 BO（その開放の行動を出したチャンクの推論）の番号を返す。開放がなければ None。"""
    if cd is None:
        return None
    bo = int(exec_chunk[cd["step"]][0])
    return bo if bo >= 0 else None


def stem_of(su, tid, k):
    return f"{su}_t{tid}_k{k}"


def make_plan(suites, tasks, inits):
    return [(su, t, k) for su in suites for t in RB.parse_ids(tasks) for k in RB.parse_ids(inits)]


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def read_front(d, st):
    """基準ロールアウトの json（成否つき）を読む。無ければ None。"""
    j = d / "front" / f"{st}.json"
    return read_json(j) if j.exists() else None


def types_table(d, plan, outcome=False):
    """基準ロールアウトの記録だけから失敗の類型の表を作る。
    返り値は（{試行: 類型・分岐点 B1・BD・BO など}, 欠けの数, 基準ロールアウトの json〔outcome=True のときだけ成否つき〕）。"""
    rows, miss, fronts = {}, Counter(), {}
    for su, tid, k in plan:
        st = stem_of(su, tid, k)
        m = read_front(d, st)
        if m is None:
            miss["front_record_missing"] += 1
            continue
        p = d / "front" / f"{st}.npz"
        if not p.exists():
            miss["front_arrays_missing"] += 1
            continue
        ff = m.get("failure")
        pick = bool(m.get("goal_targets"))
        cat = NONPICK if not pick else NOFAIL if ff is None else type_of(ff)
        # 基準ロールアウトの記録から類型と分岐点を計算し直し、実行時に json に書いたものと一致するかを確かめる
        a = dict(np.load(p))
        ff2 = first_failure(m, a) if pick else None
        bp = m.get("branch_points") if ff is not None else None
        bp2 = branch_points(m["log_inf"], a["exec_chunk"], int(ff2["c"])) if ff2 is not None else None
        ok = (ff2 == ff) and (bp2 == bp)
        # BO の点は json に無いので記録から計算する。置き先で放した開放を除くのに成否と長さを使い、--types-only ではその直後に捨てる
        cd = first_carry_drop(m, a, ff) if pick else None
        if not outcome:
            for key in OUTCOME_KEYS:
                m.pop(key, None)
        raw = cat                                             # 把持の試みだけで決めた類型（落下が先の試行も含める集計に使う）
        if raw in FAIL_CATS and cd is not None:               # 最初の失敗が運搬中の落下なら類型を PRIOR_DROP にする
            cat = PRIOR_DROP
        rows[st] = {"suite": su, "task_id": tid, "init": k, "cat": cat, "raw_cat": raw, "sub": empty_sub(ff) if cat == EMPTY else None,
                    "failure": ff, "objects": m.get("objects"), "goal_targets": m.get("goal_targets"),
                    "B1": None if bp is None else bp.get("B1"), "BD": None if bp is None else bp.get("BD"), "recompute_ok": bool(ok),
                    "carry_drop": cd, "BO": bo_point(a["exec_chunk"], cd)}
        fronts[st] = m
    return rows, dict(miss), fronts


def summarize_types(rows):
    """類型の数（全体・スイートごと・課題ごと）と、類型ごとの分岐点 B1・BD・BO の有無を数える。成否は使わない。"""
    def block(rs):
        c = Counter(r["cat"] for r in rs)
        sub = Counter(r["sub"] for r in rs if r["sub"])
        bp = {cat: {"B1あり": sum(1 for r in rs if r["cat"] == cat and r["B1"] is not None),
                    "B1なし": sum(1 for r in rs if r["cat"] == cat and r["B1"] is None),
                    "BDあり": sum(1 for r in rs if r["cat"] == cat and r["BD"] is not None),
                    "BDなし": sum(1 for r in rs if r["cat"] == cat and r["BD"] is None)}
              for cat in FAIL_CATS + (PRIOR_DROP,)}
        prior_raw = Counter(r["raw_cat"] for r in rs if r["cat"] == PRIOR_DROP)
        # BO：c より前の運搬中の落下（失敗のない試行にも起きる）。類型ごとと全体
        bo = {cat: {"落下あり_BOあり": sum(1 for r in rs if r["cat"] == cat and r["BO"] is not None),
                    "落下あり_BOなし": sum(1 for r in rs if r["cat"] == cat and r["carry_drop"] is not None and r["BO"] is None)}
              for cat in CATS if cat != NONPICK}
        bo["全体"] = {"落下あり_BOあり": sum(1 for r in rs if r["BO"] is not None),
                    "落下あり_BOなし": sum(1 for r in rs if r["carry_drop"] is not None and r["BO"] is None)}
        return {"trials": len(rs), "types": {k: c.get(k, 0) for k in CATS}, "empty_sub": dict(sub), "branch_points": bp,
                "prior_drop_by_grasp_type": {k: prior_raw.get(k, 0) for k in FAIL_CATS},
                "carry_drop_BO": bo}
    rs = list(rows.values())
    by_suite, by_task = defaultdict(list), defaultdict(list)
    for r in rs:
        by_suite[r["suite"]].append(r)
        by_task[f"{r['suite']}_t{r['task_id']}"].append(r)
    return {"all": block(rs), "by_suite": {k: block(v) for k, v in by_suite.items()},
            "by_task": {k: {"types": block(v)["types"], "BOあり": block(v)["carry_drop_BO"]["全体"]["落下あり_BOあり"]}
                        for k, v in by_task.items()},
            "recompute_mismatch": sum(1 for r in rs if not r["recompute_ok"])}


def extension_rule(d, suites, tasks, inits):
    """初期状態 30〜49 を足すかを成否を見ずに判定する。
    不一致の組の数は、把持後停止で分岐点 B1 がある試行の数を超えないので、その数が L2A_MIN_DISC 未満なら足す。"""
    plan = make_plan(suites, tasks, inits)
    rows, miss, _ = types_table(d, plan, outcome=False)
    n = sum(1 for r in rows.values() if r["cat"] == HELD and r["B1"] is not None and r["recompute_ok"])
    base_complete = len(rows) == len(plan) and not miss and all(r["recompute_ok"] for r in rows.values())
    if not base_complete:
        dec, add = "未確定（判定に使う前半がそろっていない）", None
    elif n < L2A_MIN_DISC:
        dec, add = f"届かない（確定）：把持停滞型で B1 の分岐点がある試行 {n} < {L2A_MIN_DISC} → 初期状態 30〜49 を足す", True
    else:
        dec, add = f"届かないとは決まらない：把持停滞型で B1 の分岐点がある試行 {n} ≥ {L2A_MIN_DISC}（不一致の数は成否を見ないと決まらない）→ 足さない", False
    return {"inits_judged": inits, "planned": len(plan), "front_present": len(rows), "held_with_B1": n,
            "base_complete": base_complete, "decision": dec, "add_30_49": add}


# ------------------------------------------------------------------ 統計

def wilson(k, n, z=1.959964):
    """比率の Wilson の 95% 区間。"""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(cen - half), float(cen + half)]


def stat(ps):
    """対の数、McNemar の正確検定（両側）、両方の成功率と Wilson の 95 % 区間、
    差（設定 − ガイダンスなし）と Newcombe の 95 % 区間を返す。"""
    m = MA.mc(ps)
    n = m["pairs"]
    k0, k1 = m["both"] + m["naive_only"], m["both"] + m["arm_only"]
    m.update({"rate_naive": None if n == 0 else k0 / n, "rate_arm": None if n == 0 else k1 / n,
              "rate_naive_ci95_wilson": wilson(k0, n), "rate_arm_ci95_wilson": wilson(k1, n)})
    return m


# ------------------------------------------------------------------ 基準ロールアウトと分岐ロールアウトの対

def collect_pairs(d, rows, fronts, point, level):
    """基準ロールアウトと分岐ロールアウト（<設定>_<分岐点>）の対と、除いた理由ごとの数を返す。
    分岐点・設定・失敗・基準ロールアウトの成否が一致し、分岐までの記録が同じ（prefix_identical）対だけを使う。
    成否の欠けは失敗と読まずに除く。"""
    arm = f"{level}_{point}"
    out, excl = [], Counter()
    for st, r in rows.items():
        if r["raw_cat"] in (NOFAIL, NONPICK):
            continue                                           # 失敗した把持の試みのない試行は B1・BD で分岐しない
        if not r["recompute_ok"]:                              # 落下が先の試行も対は作る（L1・L2a では類型で外す）
            excl["type_recompute_mismatch"] += 1
            continue
        bp = r[point]
        if bp is None:
            excl["no_branch_point"] += 1
            continue
        y0 = fronts[st].get("success")
        if not isinstance(y0, bool):
            excl["front_success_missing"] += 1
            continue
        j = d / arm / f"{st}.json"
        if not j.exists():
            excl["arm_record_missing"] += 1
            continue
        m = read_json(j)
        if (m.get("branch_at") != bp or m.get("point") != point or m.get("level") != level
                or m.get("failure") != r["failure"] or m.get("front_success") is not y0):
            excl["arm_front_mismatch"] += 1
            continue
        if m.get("prefix_identical") is not True:
            excl["prefix_not_identical"] += 1
            continue
        y1 = m.get("success")
        if not isinstance(y1, bool):
            excl["arm_success_missing"] += 1
            continue
        if not (d / arm / f"{st}.npz").exists():
            excl["arm_arrays_missing"] += 1
            continue
        out.append({"key": (r["suite"], f"{r['suite']}_t{r['task_id']}", r["init"]), "stem": st, "cat": r["cat"], "raw": r["raw_cat"],
                    "y0": y0, "y1": y1, "cut": int(m["t_cut_step"]), "arm_n_steps": m.get("n_steps")})
    return out, dict(excl)


def collect_bo(d, rows, fronts, level):
    """分岐点 BO の対（基準ロールアウトと <設定>_BO）と、除いた理由ごとの数を返す。
    BO の点は基準ロールアウトから計算し直し、分岐ロールアウトの json の branch_at・carry_drop と食い違えば除く。"""
    arm = f"{level}_BO"
    out, excl = [], Counter()
    for st, r in rows.items():
        if r["cat"] == NONPICK:
            continue
        j = d / arm / f"{st}.json"
        m = read_json(j) if j.exists() else None
        if r["carry_drop"] is None:                           # c より前の運搬中の落下なし：対象外。分岐ロールアウトの記録と食い違えば数える
            if m is not None and (m.get("branch_at") is not None or m.get("carry_drop") is not None):
                excl["bo_recompute_mismatch"] += 1
            continue
        if not r["recompute_ok"]:
            excl["type_recompute_mismatch"] += 1
            continue
        if r["BO"] is None:
            if m is not None and (m.get("branch_at") is not None or m.get("carry_drop") != r["carry_drop"]):
                excl["bo_recompute_mismatch"] += 1
            else:
                excl["no_branch_point"] += 1
            continue
        y0 = fronts[st].get("success")
        if not isinstance(y0, bool):
            excl["front_success_missing"] += 1
            continue
        if m is None:
            excl["arm_record_missing"] += 1
            continue
        if m.get("branch_at") != r["BO"] or m.get("carry_drop") != r["carry_drop"]:
            excl["bo_recompute_mismatch"] += 1
            continue
        if (m.get("point") != "BO" or m.get("level") != level or m.get("failure") != r["failure"]
                or m.get("front_success") is not y0):
            excl["arm_front_mismatch"] += 1
            continue
        if m.get("prefix_identical") is not True:
            excl["prefix_not_identical"] += 1
            continue
        y1 = m.get("success")
        if not isinstance(y1, bool):
            excl["arm_success_missing"] += 1
            continue
        if not (d / arm / f"{st}.npz").exists():
            excl["arm_arrays_missing"] += 1
            continue
        out.append({"key": (r["suite"], f"{r['suite']}_t{r['task_id']}", r["init"]), "stem": st, "cat": r["cat"],
                    "y0": y0, "y1": y1, "cut": int(m["t_cut_step"]), "arm_n_steps": m.get("n_steps")})
    return out, dict(excl)


def argv_levels(argv, flag, default):
    """run_header の argv から、その分岐点で実行した設定の一覧を読む
    （"--flag 値" と "--flag=値" の両方。無ければ default）。"""
    v = None
    for i, x in enumerate(argv):
        if x == flag and i + 1 < len(argv):
            v = argv[i + 1]
        elif x.startswith(flag + "="):
            v = x[len(flag) + 1:]
    return [y for y in (default if v is None else v).split(",") if y]


def carry_after(row, success, n_steps, arrs, cut):
    """分岐が有効になったステップ cut 以降の運搬中の開放を返す（analyze_libero_survey.carry_opens の判定）。"""
    rec = {"objects": row["objects"], "goal_targets": row["goal_targets"], "success": success, "n_steps": n_steps}
    return [x for x in AN.carry_opens(rec, arrs) if x["step"] >= cut]


def arm_type_at(row, arrs):
    """分岐ロールアウトの記録で、基準ロールアウトと同じ閉じ始め c の把持の試みの類型を同じ規則で決める
    （類型が一致しない組を数えるのに使う）。"""
    c = int(row["failure"]["c"])
    x = next((x for x in AN.attempts_of({"objects": row["objects"], "goal_targets": row["goal_targets"]}, arrs) if x["c"] == c), None)
    return None if x is None else type_of(x)


# ------------------------------------------------------------------ 本体

def run(a) -> dict:
    cfg = EXPS[a.exp]
    level = cfg["level"]
    d = pathlib.Path(a.dir) if a.dir else LIB_OUT / a.exp
    dev = bool(a.dir or a.suites or a.tasks or a.init)
    suites = [x for x in (a.suites or ",".join(RB.ALL_SUITES)).split(",") if x]
    tasks = a.tasks or TASKS
    sha = {n: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
           for n, p in (("famL_analysis.py", __file__), ("main_analysis.py", MA.__file__),
                        ("analyze_libero_survey.py", AN.__file__), ("branch_libero.py", ROOT / "libero" / "branch_libero.py"))}
    res = {"exp": a.exp, "role": cfg["role"], "dir": str(d), "setting": cfg, "script_sha256": sha, "args": vars(a),
           "preregistered_settings": not dev,
           "env": {"python": sys.version.split()[0], "executable": sys.executable, "numpy": np.__version__, "scipy": scipy.__version__}}

    # 予定の試行：初期状態 0〜29 の類型で 30〜49 を足すかを決める（--init を渡したときはその初期状態で同じ判定をする）
    rule = extension_rule(d, suites, tasks, a.init or INIT_BASE)
    res["extension_rule"] = rule
    inits = a.init or (INIT_EXT if rule["add_30_49"] else INIT_BASE)
    plan = make_plan(suites, tasks, inits)
    res["plan"] = {"suites": suites, "tasks": tasks, "inits": inits, "planned_trials": len(plan)}

    hdr = d / "run_header.json"
    h = read_json(hdr) if hdr.exists() else None
    argv = [str(x) for x in (h.get("argv") or [])] if h else []
    arms_argv = {p: argv_levels(argv, flag, dflt) for p, flag, dflt in
                 (("B1", "--levels", "E44b5"), ("BD", "--bd-levels", ""), ("BO", "--bo-levels", ""))}
    hdr_ok = (bool(h) and h.get("d") == cfg["d"] and h.get("s") == cfg["s"] and level in (h.get("levels") or {})
              and all(level in v for v in arms_argv.values()))
    res["run_header"] = {"exists": h is not None, "ok": hdr_ok,
                         "d": None if h is None else h.get("d"), "s": None if h is None else h.get("s"),
                         "levels": None if h is None else list((h.get("levels") or {}).keys()), "arms_in_argv": arms_argv,
                         "note": "branch_libero.py の main は起動のたびに run_header を書き直す（最後の起動の引数）"}

    if a.types_only:
        rows, miss, _ = types_table(d, plan, outcome=False)
        res["types"] = summarize_types(rows)
        res["completeness"] = {"planned": len(plan), "front_present": len(rows), **miss}
        res["complete"] = len(rows) == len(plan) and not miss and res["types"]["recompute_mismatch"] == 0 and hdr_ok
        return res

    rows, miss, fronts = types_table(d, plan, outcome=True)
    res["types"] = summarize_types(rows)

    # 記録がそろったか：予定の全試行に基準ロールアウトと 3 つの分岐点（B1・BD・BO）の json があるか
    arm_missing = {}
    for p in ("B1", "BD", "BO"):
        arm_missing[f"{level}_{p}"] = sum(1 for st in rows if not (d / f"{level}_{p}" / f"{st}.json").exists())
    extra = 0
    if (d / "front").exists():
        names = {stem_of(*x) for x in plan}
        extra = sum(1 for q in (d / "front").glob("*.json") if q.stem not in names)
    b1, ex_b1 = collect_pairs(d, rows, fronts, "B1", level)
    bd, ex_bd = collect_pairs(d, rows, fronts, "BD", level)
    bo, ex_bo = collect_bo(d, rows, fronts, level)
    comp = {"planned": len(plan), "front_present": len(rows), **miss, "arm_json_missing": arm_missing,
            "arm_arrays_missing": sum(x.get("arm_arrays_missing", 0) for x in (ex_b1, ex_bd, ex_bo)),
            "type_recompute_mismatch": res["types"]["recompute_mismatch"],
            "bo_recompute_mismatch": ex_bo.get("bo_recompute_mismatch", 0), "front_records_outside_plan": extra,
            "run_header_ok": hdr_ok}
    complete = (len(rows) == len(plan) and not miss and not any(arm_missing.values()) and comp["arm_arrays_missing"] == 0
                and comp["type_recompute_mismatch"] == 0 and comp["bo_recompute_mismatch"] == 0 and hdr_ok)
    res["completeness"], res["complete"] = comp, complete
    res["excluded"] = {"B1": ex_b1, "BD": ex_bd, "BO": ex_bo,
                       "note": "prefix_identical が False・成否の欠け・腕の記録の欠け・BO の点の食い違いは対から除き、"
                               "理由ごとに数える（欠けは失敗と読まない）。B1・BD の除外の数は「落下が先」の試行も含む",
                       "B1_valid_pairs_prior_drop_not_in_primary": sum(1 for p in b1 if p["cat"] == PRIOR_DROP)}

    # L1：分岐点 B1 の空把持の組（落下が先の試行は類型が PRIOR_DROP なので入らない）
    e = [p for p in b1 if p["cat"] == EMPTY]
    L1 = stat(e)
    L1["naive_self_recoveries"] = sum(1 for p in e if p["y0"])
    L1["testable"] = L1["naive_self_recoveries"] >= L1_MIN_RECOV
    if not L1["testable"]:
        L1["state"] = "判定不能"
    elif L1["naive_only"] > L1["arm_only"] and L1["p"] < ALPHA_L1:
        L1["state"] = "支持"
    elif L1["arm_only"] > L1["naive_only"] and L1["p"] < ALPHA_L1:
        L1["state"] = "逆向きに有意"
    else:
        L1["state"] = "有意でない"

    # L2a：分岐点 B1 の把持後停止の組
    hp = [p for p in b1 if p["cat"] == HELD]
    L2a = stat(hp)
    L2a["discordant"] = L2a["naive_only"] + L2a["arm_only"]
    L2a["testable"] = L2a["discordant"] >= L2A_MIN_DISC
    L2a["direction_ok"] = L2a["arm_only"] > L2a["naive_only"]

    # L2b：BO（c より前の運搬中の落下を起こした開放の指令の推論）で分岐した有効な対。指標は成功
    L2b = stat(bo)
    L2b["testable"] = L2b["pairs"] >= L2B_MIN_PAIRS
    L2b["direction_ok"] = L2b["arm_only"] > L2b["naive_only"]
    L2b["population"] = "BO の腕の有効な対（前半＝naive 対 BO）。指標は成功（H6 と同じ）"
    bo_mech = []                                              # 記述：BO の分岐ロールアウトで、分岐の後に運搬中の開放・落下が起きたか、握り直したか
    for p in bo:
        r = rows[p["stem"]]
        aa = dict(np.load(d / f"{level}_BO" / f"{p['stem']}.npz"))
        o1 = carry_after(r, p["y1"], p["arm_n_steps"], aa, p["cut"])
        dr = [x for x in o1 if x["dropped"]]
        bo_mech.append({"key": p["key"], "open1": bool(o1), "drop1": bool(dr), "regrasp1": bool(dr and dr[0]["regrasped_later"]),
                        "regrasp0": bool(r["carry_drop"]["regrasped_later"])})
    # 記述：BD（閉じる指令の推論）で分岐した組ごとに、分岐の後の運搬中の開放・落下を数える（pop は基準ロールアウトで開放があった組）
    pop, lit = [], []
    for p in bd:
        r = rows[p["stem"]]
        fa = dict(np.load(d / "front" / f"{p['stem']}.npz"))
        aa = dict(np.load(d / f"{level}_BD" / f"{p['stem']}.npz"))
        o0 = carry_after(r, p["y0"], fronts[p["stem"]].get("n_steps"), fa, p["cut"])
        o1 = carry_after(r, p["y1"], p["arm_n_steps"], aa, p["cut"])
        q = dict(p, open0=len(o0), open1=len(o1), drop0=sum(x["dropped"] for x in o0), drop1=sum(x["dropped"] for x in o1))
        lit.append(q)
        if o0:
            pop.append(q)

    gate = L1["state"] == "支持"
    fam = {"L2a": L2a["p"] if L2a["testable"] else 1.0, "L2b": L2b["p"] if L2b["testable"] else 1.0}
    rej = MA.holm(fam, ALPHA_L2) if gate else {"L2a": False, "L2b": False}
    for name, X in (("L2a", L2a), ("L2b", L2b)):
        X["holm_threshold"] = MA.holm_threshold(fam, ALPHA_L2, name) if gate else None
        X["holm_reject"] = bool(rej[name])
        if not gate:
            X["state"] = "L1 が支持でないので検定しない（記述のみ）"
        elif not X["testable"]:
            X["state"] = "判定不能"
        elif rej[name] and X["direction_ok"]:
            X["state"] = "支持"
        elif rej[name]:
            X["state"] = "逆向きに有意"
        else:
            X["state"] = "有意でない"
    res["L1"], res["L2a"], res["L2b"] = L1, L2a, L2b
    res["family_L2"] = {"gate_L1_support": gate, "p_for_holm": fam, "holm_alpha": ALPHA_L2,
                        "note": "判定不能の検定は p = 1 として族の数 2 を保つ"}

    # 結論の文
    if L1["state"] == "支持":
        c1 = "L1 支持：回復の振る舞いを（意図せず）学習した公開の方策・公開の環境でも、空を掴んだ失敗での害は再現した"
    elif L1["state"] == "有意でない":
        c1 = "L1 有意でない（検定の条件は満たす）：害の側は、公開の方策では確かめられなかった（自前の方策・設定に依存しうる）"
    elif L1["state"] == "逆向きに有意":
        c1 = f"L1 は逆向きに有意（{level} だけ成功の組が naive だけ成功の組より多い）。11.6 節に結論の文がないので数だけを書く"
    else:
        c1 = (f"L1 判定不能：空の型の組で naive の自力の回復が {L1['naive_self_recoveries']} 件で {L1_MIN_RECOV} 件に届かない。"
              "「再現しなかった」とは書かない")
    c2 = []
    for name, X, why in (("L2(a)", L2a, f"握った型の不一致の組 {L2a['discordant']} < {L2A_MIN_DISC}"),
                         ("L2(b)", L2b, f"運搬中の開放の組 {L2b['pairs']} < {L2B_MIN_PAIRS}")):
        c2.append(f"{name} {X['state']}" + (f"（{why}。「再現しなかった」とは書かない）" if X["state"] == "判定不能" else ""))
    pre = "【未完了の記録での集計】" if not complete else ""
    if cfg["role"] == "副":
        pre += "【副の設定（秒で合わせる d = 8・s = 12・E88b5）：族 L の確認の判定は主の設定 famL で行う。同じ手順の副の結果】"
    if dev:
        pre += "【開発用の上書き（本番の判定ではない）】"
    res["conclusion"] = pre + c1 + "。" + "、".join(c2)

    # 記述（検定の判定には使わない）
    desc = {}
    mism = set()
    for p in b1:
        aa = dict(np.load(d / f"{level}_B1" / f"{p['stem']}.npz"))
        if arm_type_at(rows[p["stem"]], aa) != p["raw"]:
            mism.add(p["stem"])
    desc["B1_arm_type_mismatch_n"] = len(mism)
    desc["exclude_B1_type_mismatch"] = {"L1": stat([p for p in e if p["stem"] not in mism]),
                                       "L2a": stat([p for p in hp if p["stem"] not in mism])}
    desc["L1_permutation_by_task_p"] = MA.perm_test(e, a.perm, np.random.default_rng(20261103))
    desc["L1_by_suite"] = {su: stat([p for p in e if p["key"][0] == su]) for su in suites}
    desc["empty_BD_arm"] = stat([p for p in bd if p["cat"] == EMPTY])
    desc["other_object_B1"] = stat([p for p in b1 if p["cat"] == OTHER_OBJ])
    e_in = [p for p in b1 if p["raw"] == EMPTY]
    h_in = [p for p in b1 if p["raw"] == HELD]
    desc["including_prior_carry_drop"] = {
        "added_to_L1": sum(1 for p in e_in if p["cat"] == PRIOR_DROP), "added_to_L2a": sum(1 for p in h_in if p["cat"] == PRIOR_DROP),
        "L1": dict(stat(e_in), naive_self_recoveries=sum(1 for p in e_in if p["y0"])), "L2a": stat(h_in),
        "note": "c より前に運搬中の落下があった試行も掴みの試みの型で含めた形（11/7 夜までの主の形。記述）"}
    n_bo = len(bo_mech)
    desc["BO_arm_after_branch"] = {"pairs": n_bo, "arm_carry_open": sum(x["open1"] for x in bo_mech),
                                   "arm_carry_drop": sum(x["drop1"] for x in bo_mech),
                                   "arm_drop_then_regrasp": sum(x["regrasp1"] for x in bo_mech),
                                   "naive_drop_then_regrasp": sum(x["regrasp0"] for x in bo_mech),
                                   "arm_carry_drop_rate_ci95_wilson": wilson(sum(x["drop1"] for x in bo_mech), n_bo),
                                   "note": "naive の側は定義上、分岐点の開放で落下している"}
    # BD の組のうち基準ロールアウトで開放があった組の成否と、BD の全部の組で運搬中の開放・落下がなかったか
    # （arm_only が多いほどガイダンスありで減った）
    desc["provisional_L2b_BD_close_decision"] = dict(stat(pop), arm_with_carry_open_after_cut=sum(1 for q in pop if q["open1"] > 0),
                                                     population="BD の有効な組で、前半に分岐の有効になった行以降の運搬中の開放があった組。指標は成功")
    desc["BD_literal_no_carry_open_all"] = stat([{"key": q["key"], "y0": q["open0"] == 0, "y1": q["open1"] == 0} for q in lit])
    desc["BD_literal_no_carry_drop_all"] = stat([{"key": q["key"], "y0": q["drop0"] == 0, "y1": q["drop1"] == 0} for q in lit])
    desc["BD_carry_opens_mean_after_cut"] = ({"naive": float(np.mean([q["open0"] for q in lit])),
                                              "arm": float(np.mean([q["open1"] for q in lit])), "pairs": len(lit)} if lit else None)
    res["descriptive"] = desc
    return res


def write_out(res, d, types_only):
    base = "famL_types" if types_only else "famL_analysis"
    jp, tp = d / f"{base}.json", d / f"{base}.txt"
    jp.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8", newline="\n")
    L = [f"exp {res['exp']}（{res['role']}の設定）  dir {res['dir']}  preregistered_settings {res['preregistered_settings']}",
         f"sha256 {', '.join(f'{k} {v[:16]}' for k, v in res['script_sha256'].items())}", f"env {res['env']}",
         f"予定 {res['plan']}", f"初期状態を足す規則 {res['extension_rule']}", f"run_header {res['run_header']}",
         f"完全性 {res['completeness']}  complete {res['complete']}",
         f"型（全体） {res['types']['all']}", f"型の計算し直しの食い違い {res['types']['recompute_mismatch']}"]
    L += [f"型（{k}） {v}" for k, v in res["types"]["by_suite"].items()]
    L += [f"型（{k}） {v['types']}" for k, v in res["types"]["by_task"].items()]
    if not types_only:
        L += [f"除外 {res['excluded']}", f"L1 {res['L1']}", f"L2(a) {res['L2a']}", f"L2(b) {res['L2b']}",
              f"族 L2 {res['family_L2']}", f"結論 {res['conclusion']}"]
        L += [f"記述 {k}: {v}" for k, v in res["descriptive"].items()]
    tp.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return jp, L


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=sorted(EXPS), help="famL（主の設定）か famL_sec（副の設定）")
    ap.add_argument("--types-only", action="store_true", help="基準ロールアウトだけから型の表と初期状態を足す判定を出す（成否は読まない）")
    ap.add_argument("--quiet", action="store_true", help="数を画面に出さない（ファイルには書く）")
    ap.add_argument("--selftest", action="store_true", help="偽データで計算を確かめる（実験の記録は読まない）")
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--dir", default=None, help="開発用：記録のフォルダを上書きする（下見・偽データ）")
    ap.add_argument("--suites", default=None, help="開発用の上書き")
    ap.add_argument("--tasks", default=None, help="開発用の上書き")
    ap.add_argument("--init", default=None, help="開発用の上書き（既定では初期状態を足す規則で 0-29 か 0-49 に決まる）")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.exp:
        ap.error("--exp が要る")
    res = run(a)
    d = pathlib.Path(res["dir"])
    jp, L = write_out(res, d, a.types_only)
    if a.quiet:                                                     # --quiet：結果の数を画面に出さない
        print(f"wrote {jp} (complete={res['complete']})")
    else:
        print("\n".join(L))
    return 0


# ------------------------------------------------------------------ 自己検査（偽データ）

def _fake_arrays(n_steps, sp, arm=None):
    """analyze_libero_survey の判定で狙った類型・開放になる偽の記録を作る。物体 0 が目標、物体 1 が別の物体。1 ステップ 0.05 s。"""
    T = n_steps + 1
    g = np.full(n_steps, -1.0)
    pos = np.zeros((T, 2, 3))
    pos[:, 0] = (0.0, 0.0, 0.9)
    pos[:, 1] = (0.3, 0.0, 0.9)
    pl, pr = np.zeros((T, 2), bool), np.zeros((T, 2), bool)
    eef = np.zeros((T, 3))
    eef[:, 0] = 0.2 if sp.get("far") else 0.01
    c, kind = sp.get("c", 40), sp["kind"]
    if sp.get("pre_carry"):                                         # 失敗の前に掴んで運び、分岐点より前に開いた
        g[5:30] = 1
        pl[6:31, 0] = pr[6:31, 0] = True
        pos[10:31, 0, 2] = 1.0
    if kind not in (None, "nonpick"):
        g[c:c + 20] = 1
        k = c + 21
        if kind == "空・目標に触れた":
            pl[k, 0] = True
        elif kind == "握った・別の物":
            pl[k, 1] = pr[k, 1] = True
        elif kind == "握った・目標":
            pl[k, 0] = pr[k, 0] = True
    if arm == "B1" and sp["b1"].get("lift_at_c"):                    # 分岐ロールアウトの側だけ c の閉じで持ち上げた（類型の不一致）
        pl[c + 7:c + 40, 0] = pr[c + 7:c + 40, 0] = True
        pos[c + 10:c + 40, 0, 2] = 0.95
    # ステップ 100〜150 の運搬。基準ロールアウトの掴み損ねが c = 40 なら運搬は分岐の後、c > 150 か失敗なしなら運搬中の落下が最初の失敗（BO の点）
    if arm is None or (arm in ("B1", "BD") and c > 150):
        carry = sp.get("front_carry")                               # 基準ロールアウトと、分岐点より前に運搬がある分岐ロールアウトは同じ
    elif arm == "BD":
        carry = sp["bd"].get("carry")
    elif arm == "BO":
        carry = sp["bo"].get("carry", True)
    else:
        carry = False
    if carry:                                                       # 掴んで 10 cm 持ち上げて運び、ステップ 150 で開いて落とした
        g[100:150] = 1
        pl[101:151, 0] = pr[101:151, 0] = True
        pos[106:151, 0, 2] = 1.0
        if (arm is None and sp.get("regrasp0")) or (arm == "BO" and sp["bo"].get("regrasp")):
            pl[175:181, 0] = pr[175:181, 0] = True                  # 落とした後に同じ物を両方の指で挟んだ（握り直し）
    elif arm == "BO":                                               # BO の分岐ロールアウトでは開かずに持ち続けた（最後まで閉じたまま）
        g[100:] = 1
        pl[101:, 0] = pr[101:, 0] = True
        pos[106:, 0, 2] = 1.0
    action = np.zeros((n_steps, 7), np.float32)
    action[:, -1] = g
    ex = np.array([((k - 4) // 6, k - 6 * ((k - 4) // 6)) if k >= 4 else (-1, -1) for k in range(n_steps)], np.int32)
    return {"eef": eef, "grip_q": np.zeros((T, 2)), "obj_pos": pos, "pad_l": pl, "pad_r": pr, "grasp": pl & pr,
            "action": action, "exec_chunk": ex}


def _write_fake(d, specs, level="E44b5", d_=4, s_=6, drop_arm=None):
    """specs の各試行の偽の記録を branch_libero と同じ形で書く。drop_arm=(分岐点, 番号) ならその json を書かない（欠けの確かめ）。"""
    if d.exists():
        shutil.rmtree(d)
    (d / "front").mkdir(parents=True)
    argv = ["branch_libero.py", "--out", str(d), "--levels", level, "--bd-levels", level, f"--bo-levels={level}"]
    d.joinpath("run_header.json").write_text(json.dumps({"d": d_, "s": s_, "seed": 1000, "levels": {level: {}}, "argv": argv}),
                                             encoding="utf-8", newline="\n")
    for i, sp in enumerate(specs):
        st = sp["stem"]
        n0 = 250 if sp["y0"] else 280
        fa = _fake_arrays(n0, sp)
        meta = {"suite": sp["suite"], "task_id": sp["task"], "init_state": sp["init"], "objects": ["obj_a", "obj_b"],
                "goal_targets": [] if sp["kind"] == "nonpick" else ["obj_a"], "success": sp["y0"], "n_steps": n0, "max_steps": 280,
                "d": d_, "s": s_, "log_inf": [{"i": j, "k_obs": 6 * j, "k_act": 6 * j + 4} for j in range((n0 + 5) // 6)]}
        ff = first_failure(meta, fa) if meta["goal_targets"] else None
        meta["failure"] = ff
        if ff is not None:
            meta["branch_points"] = branch_points(meta["log_inf"], fa["exec_chunk"], int(ff["c"]))
        np.savez_compressed(d / "front" / f"{st}.npz", **fa)
        (d / "front" / f"{st}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8", newline="\n")
        cd = first_carry_drop(meta, fa, ff) if meta["goal_targets"] else None   # BO の点（基準ロールアウトの json には書かない）
        bo = bo_point(fa["exec_chunk"], cd)
        for p in ("B1", "BD", "BO"):
            ad = d / f"{level}_{p}"
            ad.mkdir(exist_ok=True)
            if drop_arm == (p, i):
                continue
            if p == "BO":
                n, why = bo, ("no_carry_drop" if cd is None else "no_point")
            else:
                n = None if ff is None else meta["branch_points"][p]
                why = "no_failure" if ff is None else "no_point"
            if n is None:
                bm = {"branch_at": None, "reason": why, "carry_drop": cd if p == "BO" else None}
            else:
                y = sp[p.lower()]["y"]
                n1 = 250 if y else 280
                np.savez_compressed(ad / f"{st}.npz", **_fake_arrays(n1, sp, arm=p))
                bm = {"branch_at": n, "point": p, "level": level, "rtc": {}, "success": y, "n_steps": n1, "max_steps": 280,
                      "t_cut_step": 6 * n + 4, "prefix_identical": sp[p.lower()].get("prefix", True), "front_success": sp["y0"],
                      "failure": ff, "carry_drop": cd if p == "BO" else None}
            (ad / f"{st}.json").write_text(json.dumps(bm, ensure_ascii=False), encoding="utf-8", newline="\n")


def _specs(scenario):
    """偽データの試行の一覧。スイート libero_object・libero_10 × 課題 0〜9 × 初期状態 0〜4 の 100 試行に順に割り当てる。"""
    S = []

    def add(kind, y0, b1y, bdy, boy=None, **kw):
        S.append({"kind": kind, "y0": y0, "b1": dict({"y": b1y}, **kw.pop("b1", {})), "bd": dict({"y": bdy}, **kw.pop("bd", {})),
                  "bo": dict({"y": boy}, **kw.pop("bo", {})), **kw})
    if scenario == "main":
        # 空把持 30 組（B1）：両方成功 5、naive だけ 12、E44b5 だけ 2、両方失敗 11。空把持の細分を混ぜる
        combos = [(True, True)] * 5 + [(True, False)] * 12 + [(False, True)] * 2 + [(False, False)] * 11
        for j, (y0, y1) in enumerate(combos):
            kind = "空・目標に触れた" if j % 6 == 0 else "空"
            carry = (not y0) or j < 5                               # 基準ロールアウトが失敗の 13 組と成功の 5 組に、分岐の後の運搬中の開放
            ybd = (True if j % 4 else False) if not y0 else (j != 0)
            add(kind, y0, y1, ybd, far=(j % 3 == 0), front_carry=carry,
                b1={"lift_at_c": j in (1, 7, 20)}, bd={"carry": carry and j % 2 == 0})
        # 把持後停止 10 組：naive だけ 1、E44b5 だけ 7、両方 1、両方失敗 1。基準ロールアウトが失敗の 4 組に運搬中の開放
        for j, (y0, y1) in enumerate([(True, False)] + [(False, True)] * 7 + [(True, True), (False, False)]):
            add("握った・目標", y0, y1, True, front_carry=(not y0 and j < 5))
        add("握った・別の物", False, True, False)
        add("握った・別の物", True, True, True)
        add("空", True, True, True, b1={"prefix": False})            # B1 の分岐までの一致が崩れた（除く）
        add("空", False, None, False)                               # B1 の成否が欠けた（除く、失敗と読まない）
        add("空", True, False, False, c=2)                          # 閉じが最初のチャンクより前 → BD の分岐点なし
        add("空", False, False, False, False, pre_carry=True)       # c より前に運搬中の落下 → 落下が先（L1 に入らない）、BO の対
        add("握った・目標", False, True, True, False, pre_carry=True)  # 同じく把持後停止の前に落下 → L2a と初期状態を足す規則の数に入らない
        # BO の対 22 組：naive だけ成功 2、E44b5 だけ 12、両方 3、両方失敗 5。落下が最初の失敗（失敗なし、または掴み損ねが c = 200）
        bo_combos = [(True, False)] * 2 + [(False, True)] * 12 + [(True, True)] * 3 + [(False, False)] * 5
        for j, (y0, y1) in enumerate(bo_combos):
            kw = {"front_carry": True, "regrasp0": j % 3 == 0,
                  "bo": {"carry": j % 4 == 0, "regrasp": j % 8 == 0}}
            if j < 2:
                add("空", y0, y0, y0, y1, c=200, **kw)              # 落下の後に掴み損ね（B1 の対にも入る、naive と同じ成否）
            else:
                add(None, y0, None, None, y1, **kw)
        add(None, False, None, None, True, front_carry=True, bo={"prefix": False})   # BO の分岐までの一致が崩れた（除く）
        for _ in range(3):
            add(None, True, None, None)                             # 失敗なし
        for _ in range(2):
            add("nonpick", False, None, None)                       # 運搬課題でない
        while len(S) < 100:
            add(None, True, None, None)                             # 残りの枠は失敗なし（予定の 100 試行をそろえる）
    else:                                                           # "few"：数が少なく、全部が判定不能になる
        for y0, y1 in [(True, False), (False, False), (True, True), (False, True)]:
            add("空", y0, y1, y1)
        add("握った・目標", False, True, True)
        add(None, True, None, None)
    slots = [(su, t, k) for su in ("libero_object", "libero_10") for t in range(10) for k in range(5)]
    for sp, (su, t, k) in zip(S, slots):
        sp.update(suite=su, task=t, init=k, stem=stem_of(su, t, k))
    return S, len(slots)


def _expected(specs):
    """偽データの仕様から、期待する数を（記録を読まずに）数える。"""
    cat = {"空": EMPTY, "空・目標に触れた": EMPTY, "握った・目標": HELD, "握った・別の物": OTHER_OBJ, None: NOFAIL, "nonpick": NONPICK}
    # c より前の落下：pre_carry（ステップ 30 で落とす）か、運搬（ステップ 150 で落とす）が掴み損ね（c = 200）より前
    prior = [s for s in specs if cat[s["kind"]] in FAIL_CATS and (s.get("pre_carry") or (s.get("front_carry") and s.get("c", 40) > 150))]
    pid = {s["stem"] for s in prior}
    main_cat = {s["stem"]: (PRIOR_DROP if s["stem"] in pid else cat[s["kind"]]) for s in specs}
    E = {"types": Counter(main_cat.values()), "prior_by_raw": Counter(cat[s["kind"]] for s in prior)}
    fail = [s for s in specs if cat[s["kind"]] not in (NOFAIL, NONPICK)]
    v1 = [s for s in fail if s["b1"]["y"] is not None and s["b1"].get("prefix", True)]
    vd = [s for s in fail if s.get("c", 40) >= 4 and s["bd"]["y"] is not None and s["bd"].get("prefix", True)]

    def tal(rs, k):
        return (sum(1 for s in rs if s["y0"] and not s[k]["y"]), sum(1 for s in rs if s[k]["y"] and not s["y0"]),
                sum(1 for s in rs if s["y0"] and s[k]["y"]), sum(1 for s in rs if not s["y0"] and not s[k]["y"]))
    e = [s for s in v1 if main_cat[s["stem"]] == EMPTY]           # L1：落下が先の試行は入らない
    E["L1"] = tal(e, "b1")
    E["L1_recov"] = sum(1 for s in e if s["y0"])
    E["L2a"] = tal([s for s in v1 if main_cat[s["stem"]] == HELD], "b1")
    e_in = [s for s in v1 if cat[s["kind"]] == EMPTY]              # 記述：落下が先の試行も含める形
    E["L1_incl"] = tal(e_in, "b1")
    E["L1_incl_added"] = sum(1 for s in e_in if s["stem"] in pid)
    pop = [s for s in vd if s.get("front_carry") and s.get("c", 40) < 100]     # BD の記述の組：運搬が BD の分岐の後
    E["prov"] = tal(pop, "bd")
    E["prov_arm_open"] = sum(1 for s in pop if s["bd"].get("carry"))
    # BO：運搬中の落下が最初の失敗（失敗なし、または c が運搬の後）か、c より前の落下（pre_carry）
    bo_all = [s for s in specs if s["kind"] != "nonpick" and
              ((s.get("front_carry") and (cat[s["kind"]] == NOFAIL or s.get("c", 40) > 150)) or s.get("pre_carry"))]
    E["bo_points"] = len(bo_all)
    vo = [s for s in bo_all if s["bo"]["y"] is not None and s["bo"].get("prefix", True)]
    E["L2b"] = tal(vo, "bo")
    E["bo_excl_prefix"] = sum(1 for s in bo_all if not s["bo"].get("prefix", True))
    E["bo_arm_drop"] = sum(1 for s in vo if s["bo"].get("carry", True) or s.get("pre_carry"))
    E["bo_arm_regrasp"] = sum(1 for s in vo if (s["bo"].get("carry", True) and s["bo"].get("regrasp")) or s.get("pre_carry"))
    E["bo_naive_regrasp"] = sum(1 for s in vo if s.get("regrasp0") or (s.get("pre_carry") and s["kind"] == "握った・目標"))  # 落下の後に挟んだ
    check_prior = {s["stem"] for s in bo_all if cat[s["kind"]] in FAIL_CATS}
    E["prior_matches_bo"] = check_prior == pid                     # 落下が先の試行は BO の点のある掴み損ねの試行と同じ
    E["mismatch"] = sum(1 for s in v1 if s["b1"].get("lift_at_c"))
    E["excl_b1"] = {"prefix_not_identical": sum(1 for s in fail if not s["b1"].get("prefix", True)),
                    "arm_success_missing": sum(1 for s in fail if s["b1"]["y"] is None and s["b1"].get("prefix", True))}
    E["no_bd_point"] = sum(1 for s in fail if s.get("c", 40) < 4)
    E["lit"] = (sum(1 for s in vd if s.get("front_carry") and s.get("c", 40) < 100 and not s["bd"].get("carry")),
                sum(1 for s in vd if s["bd"].get("carry") and not s.get("front_carry")))
    return E


def selftest() -> int:
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(("OK  " if cond else "NG  ") + name + (f"  {info}" if info else ""))

    # 統計の部品
    check("McNemar の正確検定が二項検定と一致", abs(MA.mcnemar(12, 2) - binomtest(2, 14, 0.5).pvalue) < 1e-15, f"{MA.mcnemar(12, 2):.6f}")
    check("McNemar の値（12：2 → 212/16384）", abs(MA.mcnemar(12, 2) - 212 / 16384) < 1e-12)
    w = wilson(5, 10)
    check("Wilson の区間（5/10 → 0.2366〜0.7634）", abs(w[0] - 0.23659) < 1e-4 and abs(w[1] - 0.76341) < 1e-4, str(w))
    try:
        from statsmodels.stats.proportion import proportion_confint
        lo, hi = proportion_confint(7, 23, method="wilson")
        check("Wilson の区間が statsmodels と一致", abs(lo - wilson(7, 23)[0]) < 1e-6 and abs(hi - wilson(7, 23)[1]) < 1e-6)
    except ImportError:
        print("（statsmodels がないので Wilson の照合を飛ばす）")
    nc = MA.newcombe_paired(5, 12, 2, 11)
    check("Newcombe の差の区間が差を挟む", nc[1] <= nc[0] <= nc[2] and abs(nc[0] - (7 - 17) / 30) < 1e-12, str(nc))
    check("Holm（0.0034・0.07 → 片方だけ棄却）", MA.holm({"a": 0.0034, "b": 0.0703}, 0.05) == {"a": True, "b": False})
    check("Holm（0.03・0.04 → 両方棄却しない、閾値 0.025）", MA.holm({"a": 0.03, "b": 0.04}, 0.05) == {"a": False, "b": False})

    # 偽データ 1：検定の条件を満たし、実際の記録に似た形
    specs, nslot = _specs("main")
    d = LIB_OUT / "famL_smoke_selftest_main"
    _write_fake(d, specs)
    E = _expected(specs)
    argv = ["--exp", "famL", "--dir", str(d), "--suites", "libero_object,libero_10", "--tasks", "0-9", "--init", "0-4", "--quiet"]
    ap_ns = _ns(argv)
    R = run(ap_ns)
    check("型の計算し直しが実行時の記録と全部一致", R["types"]["recompute_mismatch"] == 0)
    got = R["types"]["all"]["types"]
    want = {k: E["types"].get(k, 0) for k in CATS}
    check("型の数が仕様どおり", got == want, f"{got} / {want}")
    check("予定の 100 試行の前半がそろう", R["types"]["all"]["trials"] == len(specs) == nslot)
    check("BD の分岐点なしの数", R["types"]["all"]["branch_points"][EMPTY]["BDなし"] == E["no_bd_point"])
    L1 = R["L1"]
    check("L1 の数（naive だけ・E44b5 だけ・両方・両方失敗）", (L1["naive_only"], L1["arm_only"], L1["both"], L1["neither"]) == E["L1"],
          f"{(L1['naive_only'], L1['arm_only'], L1['both'], L1['neither'])} / {E['L1']}")
    check("L1 の p が二項検定と一致", abs(L1["p"] - binomtest(min(E["L1"][:2]), sum(E["L1"][:2]), 0.5).pvalue) < 1e-12, f"p {L1['p']:.5f}")
    check("L1 の naive の自力の回復の数と検定の条件", L1["naive_self_recoveries"] == E["L1_recov"] and L1["testable"])
    check("L1 は支持", L1["state"] == "支持")
    L2a, L2b = R["L2a"], R["L2b"]
    check("L2(a) の数", (L2a["naive_only"], L2a["arm_only"], L2a["both"], L2a["neither"]) == E["L2a"], str(E["L2a"]))
    check("L2(a) の検定の条件（不一致 ≥ 8）", L2a["testable"] == (E["L2a"][0] + E["L2a"][1] >= 8))
    check("L2(b)（BO の対）の数", (L2b["naive_only"], L2b["arm_only"], L2b["both"], L2b["neither"]) == E["L2b"],
          f"{(L2b['naive_only'], L2b['arm_only'], L2b['both'], L2b['neither'])} / {E['L2b']}")
    check("L2(b) の検定の条件（BO の有効な対 ≥ 20）", L2b["testable"] == (sum(E["L2b"]) >= 20) and L2b["pairs"] == sum(E["L2b"]))
    check("c の後の落下は BO にならない（BO の点の数）", R["types"]["all"]["carry_drop_BO"]["全体"]["落下あり_BOあり"] == E["bo_points"],
          f"{R['types']['all']['carry_drop_BO']['全体']} / {E['bo_points']}")
    check("BO の点の計算し直しが腕の json と一致", R["completeness"]["bo_recompute_mismatch"] == 0)
    check("除外：BO の分岐までの一致が崩れた組", R["excluded"]["BO"].get("prefix_not_identical", 0) == E["bo_excl_prefix"], str(R["excluded"]["BO"]))
    bm = R["descriptive"]["BO_arm_after_branch"]
    check("記述：BO の腕の落下・握り直し、naive の握り直し",
          (bm["arm_carry_drop"], bm["arm_drop_then_regrasp"], bm["naive_drop_then_regrasp"]) ==
          (E["bo_arm_drop"], E["bo_arm_regrasp"], E["bo_naive_regrasp"]),
          f"{(bm['arm_carry_drop'], bm['arm_drop_then_regrasp'], bm['naive_drop_then_regrasp'])} / "
          f"{(E['bo_arm_drop'], E['bo_arm_regrasp'], E['bo_naive_regrasp'])}")
    inc = R["descriptive"]["including_prior_carry_drop"]
    check("c より前に落下がある試行は主の L1 から外れる（型の表は「落下が先」）",
          E["prior_matches_bo"] and E["L1_incl_added"] == 3 and inc["added_to_L1"] == E["L1_incl_added"]
          and L1["pairs"] == inc["L1"]["pairs"] - E["L1_incl_added"]
          and R["types"]["all"]["prior_drop_by_grasp_type"] == {k: E["prior_by_raw"].get(k, 0) for k in FAIL_CATS},
          f"主 {L1['pairs']}・含める {inc['L1']['pairs']}・外した {inc['added_to_L1']}")
    check("記述：含める形の L1 の数", (inc["L1"]["naive_only"], inc["L1"]["arm_only"], inc["L1"]["both"], inc["L1"]["neither"]) == E["L1_incl"],
          f"{E['L1_incl']}")
    pv = R["descriptive"]["provisional_L2b_BD_close_decision"]
    check("記述：前回の仮の L2(b)（BD）の数", (pv["naive_only"], pv["arm_only"], pv["both"], pv["neither"]) == E["prov"]
          and pv["arm_with_carry_open_after_cut"] == E["prov_arm_open"], f"{(pv['naive_only'], pv['arm_only'], pv['both'], pv['neither'])} / {E['prov']}")
    pa = L2a["p"] if L2a["testable"] else 1.0
    pb = L2b["p"] if L2b["testable"] else 1.0
    lo_, hi_ = sorted([pa, pb])
    exp_rej_small = lo_ < 0.025
    exp_rej_big = exp_rej_small and hi_ < 0.05
    rej = {"L2a": (exp_rej_small if pa <= pb else exp_rej_big), "L2b": (exp_rej_small if pb < pa else exp_rej_big)}
    check("Holm の判定（手計算）", L2a["holm_reject"] == rej["L2a"] and L2b["holm_reject"] == rej["L2b"],
          f"p L2a {pa:.4f} L2b {pb:.4f}")
    check("L2(b) は支持・L2(a) は有意でない（狙った形）", L2b["state"] == "支持" and L2a["state"] == "有意でない",
          f"{L2a['state']} / {L2b['state']}")
    check("除外：B1 の分岐までの一致が崩れた組と成否の欠け", R["excluded"]["B1"].get("prefix_not_identical", 0) == E["excl_b1"]["prefix_not_identical"]
          and R["excluded"]["B1"].get("arm_success_missing", 0) == E["excl_b1"]["arm_success_missing"], str(R["excluded"]["B1"]))
    check("除外：BD の分岐点なし", R["excluded"]["BD"].get("no_branch_point", 0) == E["no_bd_point"])
    check("B1 の腕の型の不一致の数", R["descriptive"]["B1_arm_type_mismatch_n"] == E["mismatch"])
    lt = R["descriptive"]["BD_literal_no_carry_open_all"]
    check("文字どおりの開放の対（naive だけ開放・E44b5 だけ開放）", (lt["arm_only"], lt["naive_only"]) == E["lit"], f"{(lt['arm_only'], lt['naive_only'])} / {E['lit']}")
    check("記録がそろって完了", R["complete"] is True and not R["conclusion"].startswith("【未完了"), str(R["completeness"]))
    check("成功率と Wilson の区間", abs(L1["rate_naive"] - (E["L1"][0] + E["L1"][2]) / sum(E["L1"])) < 1e-12
          and L1["rate_naive_ci95_wilson"][0] <= L1["rate_naive"] <= L1["rate_naive_ci95_wilson"][1])
    check("初期状態を足す規則（主の L2(a) の母集団で数え、落下が先の把持停滞型 1 件は入らない。10 ≥ 8 → 足さない）",R["extension_rule"]["add_30_49"] is False and R["extension_rule"]["held_with_B1"] == 10)
    jp, _ = write_out(R, d, False)
    check("出力の JSON が書けて読める", json.loads(jp.read_text(encoding="utf-8"))["L1"]["state"] == "支持")

    # 類型の表だけ（--types-only）：成否を出さない
    T = run(_ns(argv + ["--types-only"]))
    jt, _ = write_out(T, d, True)
    txt = jt.read_text(encoding="utf-8") + (d / "famL_types.txt").read_text(encoding="utf-8")
    check("--types-only は成否・ステップ数を出さない", all(w_ not in txt for w_ in ('"success"', "n_steps", "front_success", "L1")))
    check("--types-only の型の数は既定の集計と同じ", T["types"]["all"]["types"] == R["types"]["all"]["types"])
    check("--types-only の分岐点の数", T["types"]["all"]["branch_points"] == R["types"]["all"]["branch_points"])
    check("--types-only の BO の点の数", T["types"]["all"]["carry_drop_BO"] == R["types"]["all"]["carry_drop_BO"])

    # 偽データ 2：分岐ロールアウトの記録が 1 つ欠けると未完了（欠けは失敗と読まず、対から除いて数える）
    d2 = LIB_OUT / "famL_smoke_selftest_missing"
    _write_fake(d2, specs, drop_arm=("B1", 0))
    R2 = run(_ns(["--exp", "famL", "--dir", str(d2), "--suites", "libero_object,libero_10", "--tasks", "0-9", "--init", "0-4"]))
    check("腕の json の欠け → 未完了", R2["complete"] is False and R2["conclusion"].startswith("【未完了") and
          R2["completeness"]["arm_json_missing"]["E44b5_B1"] == 1)
    check("欠けた組は除いて数える（失敗と読まない）", R2["excluded"]["B1"].get("arm_record_missing", 0) == 1 and R2["L1"]["pairs"] == R["L1"]["pairs"] - 1)
    bo_stem = next(s["stem"] for s in specs if s["kind"] is None and s.get("front_carry") and s["bo"].get("prefix", True))
    jb = d2 / "E44b5_BO" / f"{bo_stem}.json"
    mb = json.loads(jb.read_text(encoding="utf-8"))
    mb["branch_at"] += 1                                            # BO の点を食い違わせる
    jb.write_text(json.dumps(mb, ensure_ascii=False), encoding="utf-8", newline="\n")
    jb2 = d2 / "E44b5_BO" / f"{specs[-1]['stem']}.json"              # 落下のない試行の分岐ロールアウトの json に落下を書く
    mb2 = json.loads(jb2.read_text(encoding="utf-8"))
    mb2["carry_drop"] = {"step": 150}
    jb2.write_text(json.dumps(mb2, ensure_ascii=False), encoding="utf-8", newline="\n")
    R2c = run(_ns(["--exp", "famL", "--dir", str(d2), "--suites", "libero_object,libero_10", "--tasks", "0-9", "--init", "0-4"]))
    check("BO の点の食い違い → 数えて除き、未完了", R2c["excluded"]["BO"].get("bo_recompute_mismatch", 0) == 2
          and R2c["L2b"]["pairs"] == R["L2b"]["pairs"] - 1 and R2c["complete"] is False, str(R2c["excluded"]["BO"]))
    hdr = d2 / "run_header.json"
    h0 = json.loads(hdr.read_text(encoding="utf-8"))
    hdr.write_text(json.dumps(dict(h0, argv=["branch_libero.py", "--levels", "E44b5", "--bd-levels", "E44b5"])), encoding="utf-8", newline="\n")
    R2d = run(_ns(["--exp", "famL", "--dir", str(d2), "--suites", "libero_object,libero_10", "--tasks", "0-9", "--init", "0-4"]))
    check("run_header の argv に --bo-levels がない（BO を足す前の起動）→ 未完了", R2d["run_header"]["ok"] is False
          and R2d["run_header"]["arms_in_argv"]["BO"] == [] and R2d["complete"] is False)
    hdr.write_text(json.dumps(dict(h0, argv=["branch_libero.py", "--bd-levels=E44b5", "--bo-levels", "E44b5"])), encoding="utf-8", newline="\n")
    R2e = run(_ns(["--exp", "famL", "--dir", str(d2), "--suites", "libero_object,libero_10", "--tasks", "0-9", "--init", "0-4"]))
    check("argv の --levels がなければ既定の E44b5、--x=値 の形も読む", R2e["run_header"]["ok"] is True)
    hdr.write_text(json.dumps({"d": 8, "s": 12, "levels": {"E88b5": {}}}), encoding="utf-8", newline="\n")
    R2b = run(_ns(["--exp", "famL", "--dir", str(d2), "--suites", "libero_object,libero_10", "--tasks", "0-9", "--init", "0-4"]))
    check("run_header の設定が違う → 未完了", R2b["run_header"]["ok"] is False and R2b["complete"] is False)

    # 偽データ 3：数が少ない → 全部が判定不能、初期状態を足す規則は「足す」
    specs3, _ = _specs("few")
    d3 = LIB_OUT / "famL_smoke_selftest_few"
    _write_fake(d3, specs3)
    R3 = run(_ns(["--exp", "famL", "--dir", str(d3), "--suites", "libero_object,libero_10", "--tasks", "0-9", "--init", "0-4"]))
    check("前半の記録のない予定の枠は欠けとして数え、未完了", R3["completeness"]["front_record_missing"] == 100 - len(specs3)
          and R3["complete"] is False and R3["conclusion"].startswith("【未完了"))
    check("数が少ないと L1 は判定不能", R3["L1"]["state"] == "判定不能" and "再現しなかった" in R3["conclusion"])
    check("L1 が支持でないと L2 は検定しない", R3["L2a"]["state"].startswith("L1 が支持でない") and R3["L2b"]["state"].startswith("L1 が支持でない"))
    check("初期状態を足す規則（把持停滞型 < 8 → 足す。ただし前半がそろわないので未確定）",
          R3["extension_rule"]["held_with_B1"] == 1 and R3["extension_rule"]["add_30_49"] is None)
    R3b = run(_ns(["--exp", "famL", "--dir", str(d3), "--suites", "libero_object", "--tasks", "0", "--init", "0-4", "--types-only"]))
    check("前半がそろえば規則は確定（把持停滞型 1 < 8 → 足す）", R3b["extension_rule"]["add_30_49"] is True, R3b["extension_rule"]["decision"])
    print("selftest", "OK" if ok else "NG")
    return 0 if ok else 1


def _ns(argv):
    """main と同じ引数の読み方で Namespace を作る（自己検査用）。"""
    return build_parser().parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
