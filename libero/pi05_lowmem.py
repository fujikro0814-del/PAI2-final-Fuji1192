"""lerobot の PI05Policy（π0.5）を、ホストのメモリを少なく使って読み込む。

PI05Policy.from_pretrained は CPU の上に float32 でモデルを作ってそのメモリを持ったまま、7.5 GB の model.safetensors 全体を
ホストのメモリに一度に読む。Windows では GPU に写した分もコミットに数えるので、コミットの上限が小さい（約 48〜51 GB の）計算機では
OS エラー 1455 で読み込みに失敗し、lerobot は乱数の重みのモデルをそのまま返す
（ログに "Returning model without loading pretrained weights" と出るだけ）。
ここでは同じモデルを次の手順で作る。
  1. 既定の dtype を bfloat16 にして、方策の device の上にモデルを直接作る。paligemma_with_expert の中の dtype はモデル自身の
     to_bfloat16_for_selected_params が決め、それ以外は float32 に戻す（lerobot の読み込みと同じ dtype になる）
  2. model.safetensors を開き、テンソルを 1 つずつ device に写す（キーの直し方と "model." の接頭辞は
     PI05Policy._fix_pytorch_state_dict_keys と同じ）
  3. モデルのキーが欠けるか、ファイルのキーが余れば止める
使い方：lerobot の make_policy() の前に patch() を呼ぶ。make_policy は π0.5 をこの関数で読み込む
（run_libero_baseline.py などの --pi05-lowmem）。"""
from __future__ import annotations

from pathlib import Path


def _load(cls, pretrained_name_or_path, *, config=None, strict: bool = True, **kwargs):
    import torch
    from safetensors import safe_open

    from lerobot.configs.policies import PreTrainedConfig

    path = Path(pretrained_name_or_path)
    if config is None:
        config = PreTrainedConfig.from_pretrained(pretrained_name_or_path=str(path))
    dev = torch.device(config.device)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with dev:
            model = cls(config, **kwargs)
    finally:
        torch.set_default_dtype(old)
    # lerobot の読み込みは全体を float32 で作り、paligemma_with_expert だけを変換する（その中の各テンソルの dtype は
    # to_bfloat16_for_selected_params が明示的に決める）。それ以外の浮動小数のパラメータ・バッファを float32 に戻す。
    keep = "model.paligemma_with_expert."
    for n, p in list(model.named_parameters()) + list(model.named_buffers()):
        if not n.startswith(keep) and p.is_floating_point() and p.dtype != torch.float32:
            p.data = p.data.float()

    target = model.state_dict()                      # パラメータ・バッファと記憶域を共有するテンソル（ここに写せばモデルに入る）
    filled, unused = set(), []
    with torch.no_grad(), safe_open(str(path / "model.safetensors"), framework="pt", device=str(dev)) as f:
        for k in f.keys():
            t = f.get_tensor(k)
            for nk, v in model._fix_pytorch_state_dict_keys({k: t}, model.config).items():
                nk = nk if nk.startswith("model.") else f"model.{nk}"
                if nk not in target:
                    unused.append(nk)
                    continue
                if tuple(target[nk].shape) != tuple(v.shape):
                    raise RuntimeError(f"shape mismatch for {nk}: model {tuple(target[nk].shape)} file {tuple(v.shape)}")
                target[nk].copy_(v)                    # モデルの dtype のまま写す（load_state_dict と同じ）
                filled.add(nk)
            del t
    missing = [k for k in target if k not in filled]
    if strict and (missing or unused):
        raise RuntimeError(f"pi05 low-memory load: missing {len(missing)} {missing[:5]}, unused {len(unused)} {unused[:5]}")
    print(f"pi05 low-memory load: {len(filled)} tensors copied, missing {len(missing)}, unused {len(unused)}", flush=True)
    model.eval()
    return model


def patch() -> None:
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    PI05Policy.from_pretrained = classmethod(_load)
