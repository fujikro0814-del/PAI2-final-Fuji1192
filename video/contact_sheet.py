"""再生の映像（frames の npz）から、一定の間隔のコマを並べた確認用の画像を作る。

  python contact_sheet.py <映像>.npz <出力>.png [--every 20] [--cols 8] [--w 200]
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--w", type=int, default=200)
    ap.add_argument("--t0", type=int, default=0)
    ap.add_argument("--t1", type=int, default=10**9)
    a = ap.parse_args()
    fr = np.load(a.npz)["frames"]
    idx = list(range(a.t0, min(len(fr), a.t1), a.every))
    rows = (len(idx) + a.cols - 1) // a.cols
    sheet = Image.new("RGB", (a.cols * a.w, rows * (a.w + 16)), "white")
    d = ImageDraw.Draw(sheet)
    for n, i in enumerate(idx):
        im = Image.fromarray(fr[i]).resize((a.w, a.w))
        x, y = (n % a.cols) * a.w, (n // a.cols) * (a.w + 16)
        sheet.paste(im, (x, y + 16))
        d.text((x + 4, y + 2), f"{i / 20:.2f} s (step {i})", fill="black")
    sheet.save(a.out)
    print(a.out, len(fr), "frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
