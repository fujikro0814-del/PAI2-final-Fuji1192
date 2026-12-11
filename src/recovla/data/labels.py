"""学習データの変換（data/convert.py）が、記録の 1 エピソードから作る入力の値（物の向きの入力・置く位置の入力の正解）。

どちらも変換の側（記録を読んで学習データを作る側）だけで使い、実行系は使わない。

- place_label: 置く位置の入力の正解。手本の目標の立方体が手本の終わりに止まった (x, y)（シミュレータの真値から後で付ける正解）。
  実行系は上位層が渡す値を使い、この値は使わない
- yaw_cue_frame: 手に対する物の向きの入力の 1 フレーム。記録の手首の生の画像・手先の四元数・指の開き幅（どれも
  実行系が測る値と同じ）から、実行系と同じ部品（runtime.cue.YawCue）で計算する。真値は使わない"""
import numpy as np


def yaw_cue_frame(ytr, raw_wrist: np.ndarray, meta: dict, data: dict, i: int) -> np.ndarray:
    """生のフレーム i の物の向きの入力。手のヨーは記録の手先の四元数、開き幅は記録の指の 2 本の和（どちらも状態と同じ値）。"""
    from recovla.runtime.motion import quat_yaw
    return ytr.update(raw_wrist, meta["target"], quat_yaw(data["ee_quat"][i]), float(np.sum(data["fingers"][i])))


def place_label(meta: dict, data: dict) -> np.ndarray:
    """置く位置の入力の正解（vla_state.PLACE_NAMES）: 目標の立方体が手本の終わりに止まった (x, y)。箱に入っていなければ止める。"""
    from recovla.data.convert import episode_label
    i = ["red", "green", "blue"].index(meta["target"])
    if not bool(data["cube_in_box"][-1, i]):
        raise ValueError(f"episode {episode_label(meta)}: target not in the box at the end (no place label)")
    return np.asarray(data["cube_pos"][-1, i, :2], np.float32)
