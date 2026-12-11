"""場面の表から、各場面の始まりの時刻（分:秒）を出す。説明資料の見出しの（動画 m:ss〜）を合わせるため。"""
import pathlib

import yaml

spec = yaml.safe_load(pathlib.Path(__file__).with_name("video_spec.yaml").read_text(encoding="utf-8"))
t = 0.0
for sc in spec["scenes"]:
    r = int(round(t))
    print(f"{sc['id']:8s} {int(t // 60)}:{t % 60:04.1f}  （四捨五入 {r // 60}:{r % 60:02d}）")
    t += float(sc["dur_s"])
print(f"合計 {t:.1f} 秒")
