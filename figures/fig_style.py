"""図の色と字体を決める（灰色の濃淡と強調の 1 色）。
選ばれた設定（範囲 10）だけを ACCENT（青）で描き、ほかは灰色の濃淡で描く。
白黒で印刷しても濃淡と線の形で読み分けられるようにする。図を描くスクリプト（make_fig_timeline.py など）が読み込む。"""
import matplotlib.pyplot as plt

ACCENT = "#0057d9"       # 強調の 1 色（選ばれた設定）。説明資料と動画の青と同じ値
ACCENT_TINT = "#e3ecfa"  # 強調の色の淡い面（実行区間の帯など）
INK = "#4d4d4d"          # ふつうの点と線
FAINT = "#b3b3b3"        # 外した設定などの目立たせない点
BAND = "#f1f1f1"         # 背景の帯（境界の比の上限を満たす範囲、推論遅延の区間）
AXIS = "#c3c2b7"         # 0 の線などの補助線
TEXT = "#222222"         # 文字
MUTED = "#6b6b6b"        # 目立たせない文字


def apply(lang: str, size: float = 8.5) -> None:
    """図の字体・大きさ・線と文字の色を設定する。日本語は游ゴシック、英語は DejaVu Sans（図の中の文字は本文より小さいゴシック体にそろえる）。"""
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"] if lang == "ja" else ["DejaVu Sans"]
    plt.rcParams["font.size"] = size
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = INK
    plt.rcParams["axes.labelcolor"] = TEXT
    plt.rcParams["xtick.color"] = INK
    plt.rcParams["ytick.color"] = INK
    plt.rcParams["text.color"] = TEXT
