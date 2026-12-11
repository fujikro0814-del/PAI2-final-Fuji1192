"""手先のヨーのスクリプトの部品: 手の向きを物の向きに合わせるために回す量を決める純関数。

生成のスクリプト（expert/script.py の Expert._yaw_plan）が使う。周期・利得などの値は configs/conf_v1.yaml の expert.yaw。
指は手の y 軸の向きに閉じる。物の「挟む向き」と手の向きを合わせる:
  - 立方体: 側面の法線のどれか（物の x 軸か y 軸）。手の x 軸を物の x 軸に 90° の周期で合わせる（period_deg: 90）
  - 細長い直方体（長い辺が物の x 軸）: 短い辺を挟む＝手の y 軸を物の y 軸に。手の x 軸を物の x 軸に 180° の周期で合わせる
どちらも「物のヨーと手のヨーの差を、形の対称の周期で [−周期/2, 周期/2) に折る」。7 軸目の可動域の端（±2.8973 rad）に
近づく向きなら、周期だけずらした別の向きを選ぶ（手を世界の z まわりに +ψ 回すと 7 軸目はおよそ −ψ 動く）。
ヨー＝手（または物）の x 軸の水平の向き（runtime.motion.quat_yaw）。"""
import numpy as np

from recovla.runtime.motion import quat_yaw, wrap

Q7_LIMIT = 2.8973                          # 7 軸目の可動域（assets/mjcf/panda/panda.xml）
Q7_MARGIN = 0.35                           # 端からこれだけは離す [rad]


def fold(diff: float, period: float) -> float:
    """角の差を [−period/2, period/2) に折る。"""
    return float((diff + 0.5 * period) % period - 0.5 * period)


def grasp_offset(obj_yaw: float, hand_yaw: float, period: float, q7: float = None,
                 q7_limit: float = Q7_LIMIT, margin: float = Q7_MARGIN) -> float:
    """手のヨーを物に合わせるために回す量 [rad]。q7（今の 7 軸目）があれば、回した後の 7 軸目の予測（q7 − 回す量）が
    端から margin 以上離れる候補のうち、回す量の小さいものを選ぶ。どれも離れないなら、端からいちばん遠いもの。"""
    d = fold(wrap(obj_yaw - hand_yaw), period)
    if q7 is None:
        return d
    cands = sorted((d + k * period for k in (-1, 0, 1)), key=abs)
    room = [q7_limit - abs(q7 - c) for c in cands]
    ok = [c for c, r in zip(cands, room) if r >= margin]
    if ok:
        return float(ok[0])
    return float(cands[int(np.argmax(room))])


def object_yaw(quat) -> float:
    """物のヨー（物の x 軸の水平の向き）。"""
    return quat_yaw(quat)


def rate_to(goal: float, cmd: float, gain: float, rate_max: float) -> float:
    """比例の角速度（上限つき）。"""
    return float(np.clip(gain * (goal - cmd), -rate_max, rate_max))
