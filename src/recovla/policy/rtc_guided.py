"""RTC のガイダンスの計算を選べる RTCProcessor（LeRobot 0.6.1 の RTCProcessor の子クラス）。

RTC（Black ら 2025）は、生成の各ステップで最終のチャンクの推定 Â¹ を前チャンクの未実行部分 Y に近づける補正 J^⊤e
（J = ∂Â¹/∂x_t、e = W⊙(Y − Â¹)）を速度に足す。LeRobot 0.6.1 は速度 v を求めた後に x_t に勾配を付けるので、
v が定数になり J = I になる（modeling_rtc.py 213・214 行）。

- jacobian="identity": LeRobot と同じ J = I。ほかの指定がなければ、LeRobot の denoise_step とビット単位で同じ出力になる。
- jacobian="vjp": RTC の原論文どおり、x_t に勾配を付けてから方策を呼び、J^⊤e をネットワークを逆にたどって求める
  （原論文の Kinetix の実験コードの jax.vjp と同じ）。
- mask_padding=True: 本物の行動の次元より後ろ（SmolVLA が 32 次元まで 0 で詰めた次元）のずれを 0 にする。
  J = I では詰め物のずれは詰め物の次元にしか届かないが、vjp ではネットワークを通って本物の次元に漏れるので、vjp では必ず入れる。
- guide_dims="arm" / "gripper": 前チャンクに寄せる次元を、並進・回転（dx…drz の 0〜5）だけ、またはグリッパ（6）だけにする。
  ほかの次元のずれは 0（詰め物の次元も 0 になるので mask_padding を含む）。"all" は全次元。
- comp_schedule: 成分ごとに重みの形（schedule）を替える。例 {"arm": "ZEROS"} は並進・回転（0〜5）の重みを推論遅延の区間だけにし、
  グリッパ（6）と詰め物の次元は設定の schedule（EXP など）のままにする。重みは (1, H, A) になる。
  H44b5 は {"arm": "ZEROS"}、R44b5 は {"gripper": "ZEROS"} を使う。

時間の向きと符号は LeRobot のまま（time は 1 → 0、x1 = x_t − time·v、結果は v − w·補正）。中身は LeRobot の denoise_step を写し、
上の点だけを変えた（注釈の「N 行」は LeRobot 0.6.1 の modeling_rtc.py の行）。
"""
import copy

import torch
from torch import Tensor

from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc.modeling_rtc import RTCProcessor

JACOBIANS = ("identity", "vjp")
GUIDE_DIMS = {"all": None, "arm": tuple(range(6)), "gripper": (6,)}   # 行動 [dx, dy, dz, drx, dry, drz, gripper] の添字
COMP_GROUPS = {"arm": tuple(range(6)), "gripper": (6,)}              # comp_schedule の成分の名前 → 添字


class GuidedRTCProcessor(RTCProcessor):
    def __init__(self, rtc_config, jacobian: str = "identity", mask_padding: bool = False, guide_dims: str = "all",
                 real_dim: int = None, comp_schedule: dict = None):
        if jacobian not in JACOBIANS:
            raise ValueError(f"jacobian は {JACOBIANS} のどれか: {jacobian!r}")
        if guide_dims not in GUIDE_DIMS:
            raise ValueError(f"guide_dims は {tuple(GUIDE_DIMS)} のどれか: {guide_dims!r}")
        comp_schedule = dict(comp_schedule or {})
        for g, sch in comp_schedule.items():
            if g not in COMP_GROUPS:
                raise ValueError(f"comp_schedule の成分は {tuple(COMP_GROUPS)} のどれか: {g!r}")
            if str(sch).upper() not in RTCAttentionSchedule.__members__:
                raise ValueError(f"comp_schedule の形は {tuple(RTCAttentionSchedule.__members__)} のどれか: {sch!r}")
        super().__init__(rtc_config)
        self.jacobian = jacobian
        self.mask_padding = bool(mask_padding)
        self.guide_dims = guide_dims
        self.comp_schedule = {g: str(s).upper() for g, s in comp_schedule.items()}
        # 本物の行動の次元。実行系は前チャンクを詰め物込みの 32 次元（方策の生の出力）で渡すので、前チャンクの次元からは
        # 本物の次元が分からない。None なら前チャンクの次元を使う（単体の試験の形）
        self.real_dim = None if real_dim is None else int(real_dim)

    def describe(self) -> dict:
        """記録に書く設定（辞書）を返す。"""
        out = {"jacobian": self.jacobian, "mask_padding": self.mask_padding}
        if self.mask_padding:
            out["real_dim"] = self.real_dim
        if self.guide_dims != "all":
            out["guide_dims"] = self.guide_dims
        if self.comp_schedule:
            out["comp_schedule"] = dict(self.comp_schedule)
        return out

    def _schedule_weights(self, schedule: str, start, end, total) -> Tensor:
        """設定の schedule を一時的に替えて get_prefix_weights を求める（LeRobot の式をそのまま使う）。"""
        saved = self.rtc_config
        cfg = copy.copy(saved)
        cfg.prefix_attention_schedule = RTCAttentionSchedule[schedule]
        self.rtc_config = cfg
        try:
            return self.get_prefix_weights(start, end, total)
        finally:
            self.rtc_config = saved

    def step_weights(self, inference_delay, execution_horizon, action_chunk_size, action_dim, real_dim) -> Tensor:
        """ステップごと（と成分ごと）の重みを返す。comp_schedule がなければ LeRobot と同じ (1, H, 1)、あれば (1, H, A)。"""
        base = self.get_prefix_weights(inference_delay, execution_horizon, action_chunk_size)
        if not self.comp_schedule:
            return base.unsqueeze(0).unsqueeze(-1)
        w = base.unsqueeze(-1).repeat(1, action_dim)          # 詰め物の次元と、指定のない成分は設定の schedule のまま
        for g, sch in self.comp_schedule.items():
            idx = list(COMP_GROUPS[g])
            if max(idx) >= real_dim:
                raise ValueError(f"comp_schedule の {g!r} は行動の次元 {real_dim} の外を指す")
            w[:, idx] = self._schedule_weights(sch, inference_delay, execution_horizon, action_chunk_size).unsqueeze(-1)
        return w.unsqueeze(0)

    def denoise_step(self, x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial,
                     execution_horizon=None) -> Tensor:
        tau = 1 - time                                        # LeRobot の time（1 → 0）を原論文の τ（0 → 1）へ（165 行）

        if prev_chunk_left_over is None:                      # 前チャンクのない最初の推論はガイダンスしない（167〜170 行）
            return original_denoise_step_partial(x_t)

        x_t = x_t.clone().detach()

        squeezed = False
        if len(x_t.shape) < 3:
            x_t = x_t.unsqueeze(0)
            squeezed = True
        if len(prev_chunk_left_over.shape) < 3:
            prev_chunk_left_over = prev_chunk_left_over.unsqueeze(0)

        if execution_horizon is None:
            execution_horizon = self.rtc_config.execution_horizon
        if execution_horizon > prev_chunk_left_over.shape[1]:
            execution_horizon = prev_chunk_left_over.shape[1]

        batch_size, action_chunk_size, action_dim = x_t.shape
        real_dim = self.real_dim or prev_chunk_left_over.shape[2]   # 本物の次元（マスク・次元の選択に使う）

        if prev_chunk_left_over.shape[1] < action_chunk_size or prev_chunk_left_over.shape[2] < action_dim:
            padded = torch.zeros(batch_size, action_chunk_size, action_dim).to(x_t.device)
            padded[:, : prev_chunk_left_over.shape[1], : prev_chunk_left_over.shape[2]] = prev_chunk_left_over
            prev_chunk_left_over = padded

        assert prev_chunk_left_over.shape == x_t.shape, "The padded previous chunk must be the same size as the input tensor"

        weights = self.step_weights(inference_delay, execution_horizon, action_chunk_size, action_dim, real_dim).to(x_t.device)

        with torch.enable_grad():
            if self.jacobian == "vjp":
                x_t.requires_grad_(True)                      # 先に勾配を付けてから方策を呼ぶ → v が x_t につながる（原論文どおり）
                v_t = original_denoise_step_partial(x_t)
            else:
                v_t = original_denoise_step_partial(x_t)      # LeRobot と同じ順（v は定数になり J = I）
                x_t.requires_grad_(True)

            x1_t = x_t - time * v_t  # noqa: N806
            err = (prev_chunk_left_over - x1_t) * weights
            if self.mask_padding and real_dim < action_dim:
                dim_mask = torch.zeros(action_dim, device=x_t.device, dtype=err.dtype)
                dim_mask[:real_dim] = 1
                err = err * dim_mask                          # 詰め物の次元のずれを 0 に
            keep = GUIDE_DIMS[self.guide_dims]
            if keep is not None:
                if max(keep) >= real_dim:
                    raise ValueError(f"guide_dims {self.guide_dims!r} は行動の次元 {real_dim} の外を指す")
                dim_mask = torch.zeros(action_dim, device=x_t.device, dtype=err.dtype)
                dim_mask[list(keep)] = 1
                err = err * dim_mask                          # 選んだ次元だけ前チャンクに寄せる
            grad_outputs = err.clone().detach()
            correction = torch.autograd.grad(x1_t, x_t, grad_outputs, retain_graph=False)[0]

        max_guidance_weight = torch.as_tensor(self.rtc_config.max_guidance_weight)   # ガイダンス係数 min(β, c_τ)（221〜227 行と同じ）
        tau_tensor = torch.as_tensor(tau)
        squared_one_minus_tau = (1 - tau_tensor) ** 2
        inv_r2 = (squared_one_minus_tau + tau_tensor**2) / (squared_one_minus_tau)
        c = torch.nan_to_num((1 - tau_tensor) / tau_tensor, posinf=max_guidance_weight)
        guidance_weight = torch.nan_to_num(c * inv_r2, posinf=max_guidance_weight)
        guidance_weight = torch.minimum(guidance_weight, max_guidance_weight)

        result = v_t - guidance_weight * correction

        if self.jacobian == "vjp":                            # 返す値に計算のグラフを残さない
            result, x1_t, err, correction = result.detach(), x1_t.detach(), err.detach(), correction.detach()

        if squeezed:
            result = result.squeeze(0)
            correction = correction.squeeze(0)
            x1_t = x1_t.squeeze(0)
            err = err.squeeze(0)

        self.track(time=time, x1_t=x1_t, correction=correction, err=err, weights=weights,
                   guidance_weight=guidance_weight, inference_delay=inference_delay,
                   execution_horizon=execution_horizon)
        return result


def real_action_dim(policy_base) -> int:
    """方策の本物の行動の次元を返す（設定の出力の action の形。SmolVLA は max_action_dim まで 0 で詰めて生成する）。"""
    return int(policy_base.config.output_features["action"].shape[0])


def install(policy_base, jacobian: str = "identity", mask_padding: bool = False, guide_dims: str = "all",
            comp_schedule: dict = None) -> dict:
    """init_rtc_processor の後に呼び、方策とその中のモデルの RTC の処理を差し替える（SmolVLA は 2 か所に持つ）。
    identity・マスクなし・全次元・成分の形の指定なしなら差し替えない（LeRobot のまま）。マスクの本物の次元は方策の設定から取る。
    返り値は記録に書く設定。"""
    if jacobian == "identity" and not mask_padding and guide_dims == "all" and not comp_schedule:
        return {"jacobian": "identity", "mask_padding": False, "processor": "lerobot"}
    proc = GuidedRTCProcessor(policy_base.config.rtc_config, jacobian=jacobian, mask_padding=mask_padding,
                              guide_dims=guide_dims, real_dim=real_action_dim(policy_base), comp_schedule=comp_schedule)
    policy_base.rtc_processor = proc
    if getattr(policy_base, "model", None) is not None:
        policy_base.model.rtc_processor = proc
    return {**proc.describe(), "processor": "recovla.policy.rtc_guided"}
