"""読み上げの各文を VOICEVOX がどう読むか（audio_query の kana）を表示する。読み違いの点検用。

  python check_kana.py [video_spec.yaml]
"""
import json
import pathlib
import sys
import urllib.parse
import urllib.request

import yaml

SPEC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).with_name("video_spec.yaml")
URL, SPEAKER = "http://127.0.0.1:50021", 3

spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
for sc in spec["scenes"]:
    for ln in sc.get("voice") or []:
        q = urllib.parse.urlencode({"text": ln["text"], "speaker": SPEAKER})
        aq = json.load(urllib.request.urlopen(urllib.request.Request(f"{URL}/audio_query?{q}", method="POST")))
        print(f"[{sc['id']}] {ln['text']}\n    {aq['kana']}")
