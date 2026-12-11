"""Windows の省電力の抑制（EcoQoS）を、このプロセス（か子のプロセス）だけ切る。

窓を隠して切り離して起動した python は、Windows に裏の仕事とみなされて省電力の抑制がかかり、推論が約 2 倍遅くなる
（測った例: 前面 0.237 s、切り離し 0.463 s、切り離しで抑制を切ると 0.254 s）。
シミュレーションの時刻は推論遅延の分布から決まるので結果は変わらず、変わるのは実行の時間と、測った推論時間の分布だけ。

    from recovla.common import power
    power.disable_throttling()          # 自分のプロセス（provenance.check が最初に呼ぶ）
    power.disable_throttling(proc)      # subprocess.Popen で起こした子（学習）
    power.state()                       # 記録に書く辞書"""
import sys

PROCESS_POWER_THROTTLING = 4               # PROCESS_INFORMATION_CLASS の ProcessPowerThrottling
EXECUTION_SPEED = 0x1                      # 省電力のコアへ回す・周波数を下げる抑制
IGNORE_TIMER_RESOLUTION = 0x4              # タイマーの分解能を粗くする抑制
_STATE = {"requested": False, "ok": None, "error": None}


def disable_throttling(proc=None) -> bool:
    """抑制を切る（ControlMask で 2 つを指定し、StateMask を 0 ＝ 抑制しない）。proc を渡すとその子に。Windows 以外は何もしない。"""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE            # 64 ビットのハンドル（指定しないと切れて失敗する）
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    handle = k32.GetCurrentProcess() if proc is None else int(proc._handle)
    st = State(1, EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION, 0)
    ok = bool(k32.SetProcessInformation(handle, PROCESS_POWER_THROTTLING, ctypes.byref(st), ctypes.sizeof(st)))
    if proc is None:
        _STATE.update(requested=True, ok=ok, error=None if ok else ctypes.get_last_error())
    return ok


def state() -> dict:
    """このプロセスで抑制を切ったか（provenance.record に入る）。"""
    return dict(_STATE)
