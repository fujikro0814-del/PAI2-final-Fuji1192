"""色の判定と、目標位置の入力・手に対する物の向きの入力を作る、numpy だけの部品。

学習の変換（recovla.perception.color が再び公開する）と実行系が同じ関数を使う。違うのは較正の値だけで、
変換は描画に使った本当のカメラ、実行系は SetupInfo の外部パラメータ（実行系が持つ値）と机の面を使う。
実行系がシミュレーションの真値に触れないように、runtime の中に置く。

画素の分類: 色 c の画素 = そのチャンネルが min_value 以上、かつ ほかの 2 チャンネルの大きい方より min_margin 以上大きい。
"""
import dataclasses

import numpy as np

CHANNEL = {"red": 0, "green": 1, "blue": 2}


@dataclasses.dataclass(frozen=True)
class Calibration:
    pos: np.ndarray          # (3,) カメラの位置（世界）
    rot: np.ndarray          # (3, 3) 列: カメラの x（右）・y（上）・z（後ろ向き）
    f: float                 # 焦点距離 [画素]
    width: int
    height: int

    def to_json(self) -> dict:
        return {"pos": [float(v) for v in self.pos], "rot": [[float(v) for v in r] for r in self.rot],
                "f": float(self.f), "width": self.width, "height": self.height}


@dataclasses.dataclass(frozen=True)
class Thresholds:
    min_value: int           # その色のチャンネルの下限（0〜255）
    min_margin: int          # ほかの 2 チャンネルの大きい方との差の下限
    min_pixels: int          # これ以上の画素があれば「見えている」

    @classmethod
    def from_dict(cls, c: dict) -> "Thresholds":
        if c is None:
            raise ValueError("planner.color_detect is not set (学習データのシードの画像から決めた閾値を configs の planner.color_detect に書く)")
        return cls(int(c["min_value"]), int(c["min_margin"]), int(c["min_pixels"]))

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


def calibration_from_setup(cam) -> Calibration:
    """SetupInfo の CameraSetup（俯瞰、方策の RGB の切り出し）から較正の値を作る。"""
    I = cam.rgb_crop
    return Calibration(np.array(cam.extrinsic.t, float), np.array(cam.extrinsic.R, float), float(I.fy), I.width, I.height)


def pixel_to_plane(calib: Calibration, u: float, v: float, z: float) -> np.ndarray:
    """画素 (u, v)（生の画像）を通る光線と、高さ z の水平面の交点 (x, y)。"""
    d_cam = np.array([(u - calib.width / 2.0) / calib.f, -(v - calib.height / 2.0) / calib.f, -1.0])
    d = calib.rot @ d_cam
    if abs(d[2]) < 1e-12:
        raise ValueError("ray parallel to the plane")
    t = (z - calib.pos[2]) / d[2]
    p = calib.pos + t * d
    return p[:2].copy()


def color_mask(img: np.ndarray, color: str, thr: Thresholds) -> np.ndarray:
    """(H, W, 3) uint8 → (H, W) bool。"""
    a = np.asarray(img).astype(np.int16)
    ch = CHANNEL[color]
    others = np.max(np.delete(a, ch, axis=2), axis=2)
    return (a[:, :, ch] >= thr.min_value) & (a[:, :, ch] - others >= thr.min_margin)


def detect(img: np.ndarray, color: str, thr: Thresholds) -> dict:
    """画素の数と重心（画素の中心の座標、生の画像）。"""
    m = color_mask(img, color, thr)
    n = int(m.sum())
    if n == 0:
        return {"pixels": 0, "u": None, "v": None, "visible": False}
    rows, cols = np.nonzero(m)
    return {"pixels": n, "u": float(cols.mean() + 0.5), "v": float(rows.mean() + 0.5),
            "visible": n >= thr.min_pixels}


class TargetCue:
    """目標位置の入力。推論（またはデータの 1 フレーム）ごとに update する。見えないときは最後に見えた値を保つ。
    plane_z: 立方体の中心の高さ（机の面＋一辺の半分）。fallback: 一度も見えていないときの (x, y)（作業域の中心）。"""

    def __init__(self, calib: Calibration, thr: Thresholds, plane_z: float, fallback):
        self.calib = calib
        self.thr = thr
        self.plane_z = float(plane_z)
        self.fallback = np.asarray(fallback, float)
        self.reset()

    def reset(self) -> None:
        self.last = None
        self.color = None

    def update(self, raw_overhead: np.ndarray, color: str) -> np.ndarray:
        """→ (3,) [x, y, 見えているか（1 / 0）] float32。色が変わったら（指示の切り替え）最後の値を捨てる。"""
        if color not in CHANNEL:
            raise ValueError(f"color {color!r} not in {tuple(CHANNEL)}")
        if color != self.color:
            self.last, self.color = None, color
        det = detect(raw_overhead, color, self.thr)
        if det["visible"]:
            self.last = pixel_to_plane(self.calib, det["u"], det["v"], self.plane_z)
            return np.array([self.last[0], self.last[1], 1.0], dtype=np.float32)
        xy = self.last if self.last is not None else self.fallback
        return np.array([xy[0], xy[1], 0.0], dtype=np.float32)


def mask_angle(mask: np.ndarray, step_deg: float = 0.5) -> float:
    """色の領域の向き [rad]、[0, π/2)。画素の座標（右が x、上が y）で 0〜90° を step_deg 刻みで回し、外接長方形の面積が
    最小になる角（立方体の上面の辺の向き）。物の寸法は使わない。"""
    r, c = np.nonzero(mask)
    p = np.stack([c, -r], axis=1).astype(float)
    p -= p.mean(axis=0)
    a = np.radians(np.arange(0.0, 90.0, step_deg))
    u = p @ np.stack([np.cos(a), np.sin(a)])                   # (n, 角) 辺の向きへの射影
    v = p @ np.stack([-np.sin(a), np.cos(a)])                  # それと直交する向き
    return float(a[int(np.argmin(np.ptp(u, axis=0) * np.ptp(v, axis=0)))])


def fold(d: float, period: float) -> float:
    """角を [−period/2, period/2) に折る。"""
    return float((d + 0.5 * period) % period - 0.5 * period)


class YawCue:
    """手に対する物の向きの入力（ヨーありの層で足した状態の入力）。手首カメラの生の画像の指示色の領域の向き（mask_angle）を、
    手のヨー（測った関節角の順運動学）で世界の向きに直して保ち、毎回「物の向き − 今の手の向き」を出す。
    手首カメラは手に固定で、物の上では真下を向くので、画像の中の向き＝手に対する物の向き（取り付けの向き sign・ずれ offset は定数）。
    測るのは 3 つが揃ったときだけ: 画素が min_pixels 以上、領域が画像の縁に触れていない（物が全部写っている）、
    指が開いている（測った開き幅が open_m [m] 以上。閉じかけの指で領域が欠けるのを避ける。物の大きさではなく手の開き）。
    出力 (3,) float32: [sin kΔ, cos kΔ, いま測れたか 1 / 0]。Δ は手に対する物の向き [rad]、k = 2π / 周期
    （立方体は周期 90° で k = 4。0° と 90° が同じ値になり、±45° で値が飛ばない）。
    一度も測れていなければ [0, 0, 0]（単位円の外＝向きを知らない）。シミュレータの真値は使わない。"""

    def __init__(self, thr: Thresholds, period: float, open_m: float, sign: float = 1.0, offset: float = 0.0):
        self.thr = thr
        self.period = float(period)
        self.k = 2.0 * np.pi / self.period
        self.open_m = float(open_m)
        self.sign = float(sign)
        self.offset = float(offset)
        self.reset()

    def reset(self) -> None:
        self.yaw_world = None                    # 最後に測った物の向き（世界）[rad]
        self.color = None

    def measure(self, raw_wrist: np.ndarray, color: str, width: float):
        """→ 手に対する物の向き [rad]（[−周期/2, 周期/2)）か、測れないとき None。"""
        if width < self.open_m:
            return None
        m = color_mask(raw_wrist, color, self.thr)
        if int(m.sum()) < self.thr.min_pixels:
            return None
        if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
            return None
        return fold(self.sign * mask_angle(m) + self.offset, self.period)

    def update(self, raw_wrist: np.ndarray, color: str, hand_yaw: float, width: float) -> np.ndarray:
        if color not in CHANNEL:
            raise ValueError(f"color {color!r} not in {tuple(CHANNEL)}")
        if color != self.color:
            self.yaw_world, self.color = None, color
        rel = self.measure(raw_wrist, color, width)
        if rel is not None:
            self.yaw_world = float(hand_yaw) + rel
        if self.yaw_world is None:
            return np.zeros(3, dtype=np.float32)
        d = fold(self.yaw_world - float(hand_yaw), self.period)
        return np.array([np.sin(self.k * d), np.cos(self.k * d), 1.0 if rel is not None else 0.0], dtype=np.float32)

    def to_json(self) -> dict:
        return {"thresholds": self.thr.to_json(), "period_deg": float(np.degrees(self.period)), "open_m": self.open_m,
                "sign": self.sign, "offset_deg": float(np.degrees(self.offset))}


def color_of_instruction(task: str) -> str:
    """指示文（convert.instruction の書式）から色を取り出す。LLM の手順の色と同じもの。"""
    words = [w for w in str(task).replace(",", " ").split() if w in CHANNEL]
    if len(set(words)) != 1:
        raise ValueError(f"instruction {task!r}: expected exactly one color word")
    return words[0]
