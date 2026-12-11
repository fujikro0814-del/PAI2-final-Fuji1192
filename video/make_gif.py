"""README の冒頭の GIF：同じ初期状態で、ガイダンスなしと重複区間全体を左右に並べる（記録の行動を LIBERO で再生した映像）。

  python video/make_gif.py docs/figures/compare.gif
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLIPS = Path(__file__).resolve().parent / "clips"
STEM = "pi05_libero_object_t9_k3"
SIDES = [("naive", "ガイダンスなし"), ("E44b5", "重複区間全体（RTC の原論文の設定）")]
CROP = (0, 80, 640, 560)
PW, PH = 400, 300
T0, T1, STEP = 1.6, 6.4, 0.1                    # 映像の秒（実時間、10 fps）
FONT = r"C:\Windows\Fonts\BIZ-UDGothicB.ttc"
BLUE, RED, INK = (0, 87, 217), (200, 16, 16), (17, 17, 17)
EVENTS = {"naive": [(2.6, 3.2, "ジュースを掴んだ", BLUE), (3.2, 5.7, "かごへ運ぶ", BLUE), (5.7, 99, "かごに入った", BLUE)],
          "E44b5": [(2.4, 3.0, "掴み損ねた", RED), (3.0, 99, "置いたまま持ち上げた", RED)]}


def main() -> None:
    out = Path(sys.argv[1])
    f = ImageFont.truetype(FONT, 18)
    clips = {lv: np.load(CLIPS / f"{STEM}_{lv}_agent640.npz")["frames"] for lv, _ in SIDES}
    frames = []
    for t in np.arange(T0, T1 + 1e-9, STEP):
        im = Image.new("RGB", (2 * PW + 16, PH + 64), "white")
        d = ImageDraw.Draw(im)
        for k, (lv, name) in enumerate(SIDES):
            x = k * (PW + 16)
            fr = clips[lv][min(int(round(t * 20)), len(clips[lv]) - 1)]
            im.paste(Image.fromarray(fr).crop(CROP).resize((PW, PH), Image.LANCZOS), (x, 28))
            d.text((x, 4), name, font=f, fill=INK)
            for a, b, s, col in EVENTS[lv]:
                if a <= t < b:
                    d.text((x, PH + 36), s, font=f, fill=col)
            d.text((x + PW - 8, 34), f"{t:.1f} 秒", font=f, fill="white", anchor="ra")
        frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    print(out, len(frames), "frames", f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
