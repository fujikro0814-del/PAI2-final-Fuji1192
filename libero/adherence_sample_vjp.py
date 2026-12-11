"""adherence_sample.py と同じ測定を、RTC の原論文のヤコビアン（ベクトル・ヤコビアン積、VJP）でガイダンスを計算して行う。

adherence_sample.py をそのまま使い、RTC を入れる関数 branch_libero.set_rtc だけを実行の中で差し替える。元の set_rtc で
LeRobot の RTC の設定を入れた後、rtc_guided.install(jacobian="vjp", mask_padding=True, comp_schedule=...) でガイダンスの処理を替える。
  - jacobian="vjp"：x_t（生成の途中のチャンク）に勾配を付けてから方策を呼び、J^T e（e は重みを掛けた前チャンクとのずれ）を
    ネットワークを逆にたどって求める（原論文と同じ。LeRobot 0.6.1 の実装は J = I にあたる）。
  - mask_padding=True：詰め物の次元（本物の 7 次元より後ろ）のずれを 0 にする。VJP では詰め物のずれがネットワークを通って
    本物の次元に漏れるため。J = I ではもともと漏れないので、マスクなしの adherence_sample.py の結果と比べてよい。
ガイダンスなしのチャンク u は前チャンクを渡さないので、差し替えた処理でもガイダンスがかからない
（adherence_sample.py の u と同じになるはず）。
使い方は adherence_sample.py と同じ（--mode open だけを使う）。<out>/vjp_header.json に差し替えの中身を書く。
解析は scripts/conf/v1_vjp_analysis.py。

  python libero/adherence_sample_vjp.py --mode open --src outputs/libero/s8_sv_3000 --out outputs/libero/m1vjp_open_sv_3000
      --stems-json outputs/libero/m1_stems.json --conds E10b5,... --every 3"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import branch_libero as BL  # noqa: E402
import adherence_sample as AS  # noqa: E402

_spec = importlib.util.spec_from_file_location("rtc_guided_v1", BL.RTC_GUIDED)
RG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RG)
_orig_set_rtc = BL.set_rtc
INSTALLED: dict = {}


def set_rtc_vjp(policy, level):
    """元の set_rtc で設定を入れてから、ガイダンスの処理を VJP（詰め物の次元のマスク付き）に替える。level が None なら元の set_rtc だけ。"""
    out = _orig_set_rtc(policy, level)
    if level is None:
        return out
    info = RG.install(policy, jacobian="vjp", mask_padding=True, comp_schedule=level.get("comp"))
    INSTALLED.setdefault(json.dumps(level, sort_keys=True), info)
    return {**dict(level), "guidance": info}


def main() -> int:
    BL.set_rtc = set_rtc_vjp        # adherence_sample.gen は呼ぶたびに BL.set_rtc を引くので、ここで差し替えれば効く
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    hdr = {"script": "libero/adherence_sample_vjp.py", "wraps": "libero/adherence_sample.py", "argv": sys.argv,
           "jacobian": "vjp", "mask_padding": True, "rtc_guided": str(BL.RTC_GUIDED),
           "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "vjp_header.json").write_text(json.dumps(hdr, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    rc = AS.main()
    hdr["installed"] = INSTALLED
    hdr["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out / "vjp_header.json").write_text(json.dumps(hdr, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
