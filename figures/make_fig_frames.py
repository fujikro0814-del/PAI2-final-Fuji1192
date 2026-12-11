"""説明資料の図：同じ初期状態で、ガイダンスなしと重複区間全体の映像を時刻ごとに並べる。
映像は、フルロールアウトの記録の行動を LIBERO で再生して描画したもの（video/replay_render.py、記録と完全に一致）。

  python figures/make_fig_frames.py   -> figures/fig_frames.png
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CLIPS = HERE.parent / "video" / "clips"
OUT = HERE / "fig_frames.png"
STEM = "pi05_libero_object_t9_k3"
ROWS = [("naive", "ガイダンスなし"), ("E44b5", "重複区間全体")]
TIMES = [2.6, 3.0, 4.6, 5.6]                     # 秒（20 Hz のフレーム番号 = 秒 × 20）
CROP = (60, 150, 580, 560)                        # 640 × 640 の画像から切り出す範囲（左, 上, 右, 下）
TW = 330                                           # 1 枚の幅（ピクセル）
FONT = r"C:\Windows\Fonts\YuGothM.ttc"
FONT_B = r"C:\Windows\Fonts\YuGothB.ttc"


def main() -> None:
    f = ImageFont.truetype(FONT, 22)
    fb = ImageFont.truetype(FONT_B, 22)
    th = int(TW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0]))
    left, top, gap = 200, 40, 8
    W = left + len(TIMES) * (TW + gap)
    H = top + len(ROWS) * (th + gap)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for c, t in enumerate(TIMES):
        d.text((left + c * (TW + gap) + TW // 2, 8), f"{t:.1f} 秒", font=f, fill="black", anchor="mt")
    for r, (lv, name) in enumerate(ROWS):
        fr = np.load(CLIPS / f"{STEM}_{lv}_agent640.npz")["frames"]
        y = top + r * (th + gap)
        d.text((8, y + th // 2), name, font=fb, fill="black", anchor="lm")
        for c, t in enumerate(TIMES):
            k = min(int(round(t * 20)), len(fr) - 1)
            im = Image.fromarray(fr[k]).crop(CROP).resize((TW, th), Image.LANCZOS)
            img.paste(im, (left + c * (TW + gap), y))
    img.save(OUT)
    print(OUT, img.size)


if __name__ == "__main__":
    main()
