"""応用2 の最終課題の動画（1920×1080・30 fps・H.264、読み上げつき）を組み立てる。

    python video/make_video.py build    # video/動画_PAI応用2最終課題_Fuji1192.mp4
    python video/make_video.py check    # 長さ（1〜3 分）・倍速（2 倍まで）・読み上げのはみ出し
    python video/make_video.py stills --times 0,5,10

場面の並び・長さ・読み上げは video_spec.yaml（図の道はリポジトリの根から）。見た目：白地に黒の文字、左揃えの見出しと下の線、
意味のある色だけ（青＝うまくいった・選んだ設定、赤＝失敗・下がった）、倍速は右上の黒地の札、BIZ UD ゴシック。
映像は、フルロールアウトの記録の行動を LIBERO で再生して描画したもの（replay_render.py が video/clips に書く npz、20 Hz）。
読み上げは VOICEVOX（ずんだもん、手元のエンジン 127.0.0.1:50021）。文ごとに video/_voice に取っておく。
"""
import argparse
import hashlib
import io
import json
import pathlib
import re
import sys
import urllib.parse
import urllib.request
import wave

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE                                          # 動画の作業場所（clips・_voice・出力）
REPO = HERE.parent                                   # 図の道の基準
SPEC = HERE / "video_spec.yaml"
CLIPS = ROOT / "clips"
VOICE_DIR = ROOT / "_voice"
W, H, FPS = 1920, 1080, 30
M = 64                                               # 左右の余白
PAPER, INK, SUB = (255, 255, 255), (17, 17, 17), (70, 70, 70)
BLUE, RED, TRACK, BAR0 = (0, 87, 217), (200, 16, 16), (232, 232, 232), (130, 130, 130)
FONT_R = r"C:\Windows\Fonts\BIZ-UDGothicR.ttc"
FONT_B = r"C:\Windows\Fonts\BIZ-UDGothicB.ttc"
MAX_SPEED = 2.0                                      # 課題の決まり：倍速は 2 倍まで
VOICE_URL = "http://127.0.0.1:50021"
SPEAKER, SPEED, SR = 3, 1.1, 24000                   # ずんだもん ノーマル、少し速め
# 読み違える語の読みとアクセント（VOICEVOX の利用者辞書に、合成の前に登録する）。(表記, 読み, アクセントの位置)
USER_WORDS = [("原論文", "ゲンロンブン", 3), ("追従度", "ツイジュウド", 3)]
_DICT_READY = False
TEXTS = []                                           # 画面に出した文字と読み上げ（check で語を調べる）
_FONTS = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in _FONTS:
        _FONTS[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _FONTS[k]


def text(d, xy, s, size=32, fill=INK, bold=False, anchor="la", maxw=W - 2 * M):
    """文字を書く。幅が maxw を超えるときは収まるまで字を小さくする。"""
    TEXTS.append(s)
    while size > 14 and d.textlength(s, font=font(size, bold)) > maxw:
        size -= 1
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


def header(d, title, speed=None):
    """上の見出し（左揃えの黒い太字と下の線）と、右上の倍速の札（黒地に白）。"""
    text(d, (M, 40), title, 50, INK, True, maxw=W - 2 * M - 260)
    d.rectangle((M, 122, W - M, 125), fill=INK)
    if speed:
        s = f"{speed:.1f} 倍速" if abs(speed - 1) > 0.05 else "実時間"
        tw = d.textlength(s, font=font(34, True))
        d.rectangle((W - M - tw - 40, 34, W - M, 100), fill=INK)
        text(d, (W - M - 20, 46), s, 34, PAPER, True, "ra")


def foot(d, s):
    if s:
        text(d, (M, H - 58), s, 26, SUB)


def frame(d, x, y, w, h, col):
    d.rectangle((x - 8, y - 8, x + w + 7, y + h + 7), outline=col, width=8)


def n_frames(sc) -> int:
    return int(round(float(sc["dur_s"]) * FPS))


# ------------------------------------------------------------------ 読み上げ
def ensure_user_dict() -> None:
    """USER_WORDS を VOICEVOX の利用者辞書に登録する（同じ表記があれば、読みとアクセントをそろえる）。"""
    global _DICT_READY
    if _DICT_READY:
        return
    have = {v["surface"]: (k, v) for k, v in json.load(urllib.request.urlopen(f"{VOICE_URL}/user_dict")).items()}
    for surface, pron, acc in USER_WORDS:
        q = urllib.parse.urlencode({"surface": surface, "pronunciation": pron, "accent_type": acc,
                                    "word_type": "COMMON_NOUN", "priority": 8})
        if surface not in have:
            urllib.request.urlopen(urllib.request.Request(f"{VOICE_URL}/user_dict_word?{q}", method="POST"))
        else:
            uid, v = have[surface]
            if v["pronunciation"] != pron or int(v["accent_type"]) != acc:
                urllib.request.urlopen(urllib.request.Request(f"{VOICE_URL}/user_dict_word/{uid}?{q}", method="PUT"))
    _DICT_READY = True


def tts(s: str):
    """文 1 つを読み上げた音（float32、SR Hz）。同じ文・声・速さ・辞書なら取っておいたものを使う。"""
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    p = VOICE_DIR / (hashlib.sha1(f"{SPEAKER}|{SPEED}|{USER_WORDS}|{s}".encode("utf-8")).hexdigest()[:16] + ".wav")
    if not p.is_file():
        ensure_user_dict()
        q = urllib.parse.urlencode({"text": s, "speaker": SPEAKER})
        aq = json.load(urllib.request.urlopen(urllib.request.Request(f"{VOICE_URL}/audio_query?{q}", method="POST")))
        aq["speedScale"], aq["outputSamplingRate"], aq["outputStereo"] = SPEED, SR, False
        req = urllib.request.Request(f"{VOICE_URL}/synthesis?speaker={SPEAKER}", data=json.dumps(aq).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        p.write_bytes(urllib.request.urlopen(req).read())
    with wave.open(io.BytesIO(p.read_bytes())) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def voice_track(order):
    """場面ごとの読み上げ（voice: [{t: 場面の中の秒, text}]）を 1 本の音にする。はみ出し・重なりは problems に。"""
    total = sum(float(sc["dur_s"]) for sc in order)
    track = np.zeros(int(round(total * SR)) + SR, np.float32)
    problems, t0, ends = [], 0.0, []
    for sc in order:
        end_prev = 0.0
        for ln in sc.get("voice") or []:
            a = tts(ln["text"])
            t, dur = float(ln["t"]), len(a) / SR
            if t < end_prev + 0.2:
                problems.append(f"場面 {sc['id']} の読み上げが重なる（{t:.1f} s、前の文は {end_prev:.1f} s まで）")
            if t + dur > float(sc["dur_s"]) - 0.3 + 1e-6:
                problems.append(f"場面 {sc['id']} の読み上げ「{ln['text'][:12]}…」が {t + dur:.1f} s まで（場面は {sc['dur_s']} s）")
            i = int(round((t0 + t) * SR))
            track[i:i + len(a)] += a
            end_prev = t + dur
            ends.append((sc["id"], ln["text"][:16], round(t, 2), round(t + dur, 2)))
            TEXTS.append(ln["text"])
        t0 += float(sc["dur_s"])
    return np.clip(track, -1, 1), problems, ends


# ------------------------------------------------------------------ 映像
class Clip:
    """再生の映像（replay_render.py の npz、20 Hz）。時刻 t（秒）のフレームを返す。終わりの後は最後のフレーム。"""

    def __init__(self, name):
        self.frames = np.load(CLIPS / f"{name}.npz")["frames"]
        meta = json.loads((CLIPS / f"{name}.json").read_text(encoding="utf-8"))
        if not meta.get("identical"):
            raise SystemExit(f"{name} は記録と同じ経過ではないので使わない")
        self.success = bool(meta["replay_success"])
        self.dur = (len(self.frames) - 1) / 20.0

    def at(self, t):
        return self.frames[min(max(0, int(round(t * 20))), len(self.frames) - 1)]


def seg_time(segs, j):
    """区間ごとの倍速で、動画のフレーム j → (映像の時刻, その区間の倍速)。"""
    tv = j / FPS
    for sg in segs:
        d = (float(sg["t1"]) - float(sg["t0"])) / float(sg["speed"])
        if tv < d or sg is segs[-1]:
            return float(sg["t0"]) + min(tv, d) * float(sg["speed"]), float(sg["speed"])
        tv -= d
    return float(segs[-1]["t1"]), float(segs[-1]["speed"])


def seg_dur(segs) -> float:
    return sum((float(s["t1"]) - float(s["t0"])) / float(s["speed"]) for s in segs)


def events_at(evs, t):
    for e in evs or []:
        if float(e["t0"]) <= t < float(e["t1"]):
            return e
    return None


def compare(sc):
    """同じ初期状態の 2 本を左右に並べる。上に設定の名前、下に経過の一言。成功で終わったら青の枠、失敗で終わったら赤の枠。"""
    clips = [Clip(c) for c in sc["clips"]]
    segs = sc["segments"]
    hold = float(sc.get("hold_s", 0.0))              # 区間の後に最後のフレームで止める秒数
    if abs(seg_dur(segs) + hold - float(sc["dur_s"])) > 0.05:
        raise SystemExit(f"場面 {sc['id']} の区間の合計 {seg_dur(segs) + hold:.2f} s が dur_s {sc['dur_s']} と違う")
    if max(float(s["speed"]) for s in segs) > MAX_SPEED + 1e-9:
        raise SystemExit(f"場面 {sc['id']} の倍速が 2 倍を超える")
    x0, y0, x1, y1 = sc.get("crop", [0, 80, 640, 560])
    pw, ph = 880, 660
    xs = (M, W - M - pw)
    py = 214

    def f(j):
        t, sp = seg_time(segs, j)
        if j / FPS > seg_dur(segs) + 1e-6:              # 止めている間は倍速の札を出さない
            sp = None
        im = Image.new("RGB", (W, H), PAPER)
        for k, c in enumerate(clips):
            im.paste(Image.fromarray(c.at(t)[y0:y1, x0:x1]).resize((pw, ph), Image.LANCZOS), (xs[k], py))
        d = ImageDraw.Draw(im)
        header(d, sc["headline"], sp)
        for k, c in enumerate(clips):
            col = sc.get("label_colors", [INK, INK])[k]
            col = {"blue": BLUE, "red": RED}.get(col, INK)
            text(d, (xs[k], 146), sc["labels"][k], 36, col, True, maxw=pw)
            if t >= c.dur - 1e-6:
                frame(d, xs[k], py, pw, ph, BLUE if c.success else RED)
            e = events_at(sc.get("events", [[], []])[k], t)
            if e:
                ecol = {"ok": BLUE, "ng": RED}.get(e.get("kind"), INK)
                text(d, (xs[k], py + ph + 24), e["text"], 40, ecol, True, maxw=pw)
            text(d, (xs[k] + pw - 12, py + 12), f"{t:4.1f} 秒", 28, PAPER, True, "ra")
        foot(d, sc.get("foot"))
        return im
    return n_frames(sc), f


def fit(img, bw, bh):
    r = min(bw / img.width, bh / img.height)
    return img.resize((int(img.width * r), int(img.height * r)), Image.LANCZOS)


def image(sc):
    """図を見出しの下に大きく（左揃え）。crop: 元の画像の割合 [左, 上, 右, 下]。lines: 図の右か下に添える短い文。"""
    path = pathlib.Path(sc["path"])
    img = Image.open(path if path.is_absolute() else REPO / path).convert("RGB")
    if sc.get("crop"):
        a, b, c, e = sc["crop"]
        img = img.crop((int(a * img.width), int(b * img.height), int(c * img.width), int(e * img.height)))
    side = sc.get("side_w", 0)
    below = int(sc.get("below_h", 0))                 # 図の下に文を置く高さ（side_w がないとき）
    box_w = W - 2 * M - (side + 40 if side else 0)
    box_h = H - 170 - 110 - below
    pic = fit(img, box_w, box_h)

    def f(j):
        t = j / FPS
        im = Image.new("RGB", (W, H), PAPER)
        py = 160 + ((box_h - pic.height) // 2 if not below else 10)
        im.paste(pic, (M, py))
        d = ImageDraw.Draw(im)
        header(d, sc["headline"])
        if side or below:
            x = W - M - side if side else M
            y = 190 if side else py + pic.height + 30
            for ln in sc.get("lines", []):
                if t >= float(ln.get("t", 0)):
                    col = {"blue": BLUE, "red": RED, "sub": SUB}.get(ln.get("color"), INK)
                    for k, s in enumerate(str(ln["text"]).split("\n")):
                        text(d, (x, y + k * (ln.get("size", 40) + 14)), s, ln.get("size", 40), col, ln.get("bold", True),
                             maxw=side or W - 2 * M)
                    y += (ln.get("size", 40) + 14) * (str(ln["text"]).count("\n") + 1) + int(ln.get("gap", 26))
        foot(d, sc.get("foot"))
        return im
    return n_frames(sc), f


def drops(sc):
    """ガイダンスなしとの成功率の差（ポイント）を、方策ごとに横棒で（下がった量を右へ）。"""
    groups = sc["groups"]
    vmax = float(sc.get("vmax", 10.0))

    def f(j):
        t = j / FPS
        im = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(im)
        header(d, sc["headline"])
        text(d, (M, 150), sc.get("sub", ""), 32, SUB)
        gw = (W - 2 * M - 80) // len(groups)
        for g, grp in enumerate(groups):
            x = M + g * (gw + 80)
            text(d, (x, 214), grp["name"], 44, INK, True, maxw=gw)
            for r, row in enumerate(grp["rows"]):
                y = 300 + r * 150
                col = {"blue": BLUE, "red": RED}.get(row.get("color"), BAR0)
                text(d, (x, y), row["name"], 34, INK if col == BAR0 else col, True, maxw=gw)
                bw = gw - 320                                  # 棒の右に数の文字が収まるように
                by = y + 50
                d.rectangle((x, by, x + bw, by + 54), fill=TRACK)
                v = max(0.0, -float(row["value"]))
                grow = min(1.0, max(0.0, (t - float(sc.get("grow_t0", 0.5))) / 1.2))
                d.rectangle((x, by, x + int(bw * v / vmax * grow), by + 54), fill=col)
                if grow >= 1.0:
                    text(d, (x + int(bw * v / vmax) + 16, by + 2), f"{float(row['value']):+.1f} ポイント".replace("+", "＋").replace("-", "−"),
                         42, INK if col == BAR0 else col, True)
        foot(d, sc.get("foot"))
        return im
    return n_frames(sc), f


def lines_card(sc):
    """短い文を上から順に出す（左揃え）。lines: [{t, text, size, color, bold}]。"""
    def f(j):
        t = j / FPS
        im = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(im)
        if sc.get("headline"):
            header(d, sc["headline"])
        y = int(sc.get("y0", 190))
        for ln in sc["lines"]:
            size = int(ln.get("size", 44))
            if t >= float(ln.get("t", 0)):
                col = {"blue": BLUE, "red": RED, "sub": SUB}.get(ln.get("color"), INK)
                text(d, (M + int(ln.get("indent", 0)), y), ln["text"], size, col, ln.get("bold", False))
            y += size + int(ln.get("gap", 30))
        foot(d, sc.get("foot"))
        return im
    return n_frames(sc), f


KINDS = {"compare": compare, "image": image, "drops": drops, "lines": lines_card}


def load_spec():
    return yaml.safe_load(SPEC.read_text(encoding="utf-8"))


def cmd_build(a) -> None:
    import av
    spec = load_spec()
    order = spec["scenes"]
    scs = [KINDS[sc["kind"]](sc) for sc in order]
    track, problems, _ = voice_track(order)
    if problems:
        raise SystemExit("読み上げの時間が合わない:\n" + "\n".join(problems))
    total = sum(n for n, _ in scs)
    out = ROOT / spec["out_name"]
    tmp = ROOT / "_build.mp4"
    box = av.open(str(tmp), mode="w")
    st = box.add_stream("libx264", rate=FPS)
    st.width, st.height, st.pix_fmt = W, H, "yuv420p"
    st.options = {"crf": "22", "preset": "medium", "threads": "4"}   # 画質は前回（応用1）の動画と同じ
    au = box.add_stream("aac", rate=SR)
    au.layout = "mono"
    FS = 1024
    apos = 0

    def push_audio(upto):
        nonlocal apos
        while apos + FS <= upto:
            fr = av.AudioFrame.from_ndarray(track[apos:apos + FS].reshape(1, -1), format="fltp", layout="mono")
            fr.sample_rate, fr.pts = SR, apos
            for p in au.encode(fr):
                box.mux(p)
            apos += FS

    t, k = 0.0, 0
    for (n, f), s in zip(scs, order):
        print(f"{int(t // 60)}:{t % 60:04.1f}  {s['id']}", flush=True)
        for j in range(n):
            for p in st.encode(av.VideoFrame.from_image(f(j))):
                box.mux(p)
            k += 1
            push_audio(int(k * SR / FPS))
        t += n / FPS
    push_audio(int(total * SR / FPS))
    for p in st.encode():
        box.mux(p)
    for p in au.encode():
        box.mux(p)
    box.close()
    out.write_bytes(tmp.read_bytes())
    tmp.unlink()
    (ROOT / "_texts.json").write_text(json.dumps({"seconds": total / FPS, "texts": sorted(set(TEXTS))}, ensure_ascii=False, indent=1),
                                      encoding="utf-8", newline="\n")
    print(out, f"{total / FPS:.1f} s", f"{out.stat().st_size / 1e6:.1f} MB")


def cmd_check(a) -> None:
    info = json.loads((ROOT / "_texts.json").read_text(encoding="utf-8"))
    pats = [r"[A-Z]+\d+L?b\d+", r"ZEROS"]             # 画面と読み上げに設定の記号を出さない
    problems = [f"設定の記号 {m.group(0)!r}: {s[:30]}" for p in pats for s in info["texts"] for m in re.finditer(p, s)]
    if not 60 <= info["seconds"] <= 180:
        problems.append(f"長さ {info['seconds']:.0f} s（1〜3 分の外）")
    order = load_spec()["scenes"]
    _, vp, ends = voice_track(order)
    problems += vp
    want = sum(float(sc["dur_s"]) for sc in order)
    if abs(info["seconds"] - want) > 0.5:
        problems.append(f"長さ {info['seconds']:.1f} s が場面の表の合計 {want:.1f} s と違う")
    t0, starts = 0.0, []
    for sc in order:
        starts.append(f"{int(t0 // 60)}:{int(t0 % 60):02d} {sc['id']}")
        t0 += float(sc["dur_s"])
    print(json.dumps({"seconds": round(info["seconds"], 1), "scene_starts": starts, "problems": problems}, ensure_ascii=False, indent=1))
    raise SystemExit(1 if problems else 0)


def cmd_voice(a) -> None:
    """読み上げの長さだけを出す（場面の長さを決めるため）。"""
    order = load_spec()["scenes"]
    _, problems, ends = voice_track(order)
    for e in ends:
        print(e)
    print("\n".join(problems) or "はみ出しなし")


def cmd_stills(a) -> None:
    import av
    spec = load_spec()
    out = ROOT / "_stills"
    out.mkdir(exist_ok=True)
    want = sorted(float(x) for x in a.times.split(","))
    c = av.open(str(ROOT / spec["out_name"]))
    k = 0
    for i, fr in enumerate(c.decode(video=0)):
        while k < len(want) and i >= int(round(want[k] * FPS)):
            p = out / f"still_{want[k]:05.1f}s.png"
            fr.to_image().save(p)
            print(p)
            k += 1
        if k >= len(want):
            break
    c.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("check")
    sub.add_parser("voice")
    p = sub.add_parser("stills")
    p.add_argument("--times", default="0,5,10,15,20,25")
    a = ap.parse_args(argv)
    {"build": cmd_build, "check": cmd_check, "voice": cmd_voice, "stills": cmd_stills}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
