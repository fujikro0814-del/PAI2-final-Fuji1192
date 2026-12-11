"""GuidedRTCProcessor（src/recovla/policy/rtc_guided.py）の試験。J = I と J あり（vjp）の補正、マスク、次元の選択、
成分ごとの重みの形を、小さな方策で確かめる。CPU・float64 で数秒。

    python -m pytest -q tests/test_rtc_guided.py -p no:cacheprovider

記号: x は生成の途中の行動チャンク (B, T, A)、Y は前チャンクの未実行部分、W はステップごとの重み、
time は LeRobot の時間（1 → 0）、τ = 1 − time。最終のチャンクの推定 Â = x − time·v。
ずれ e = W ⊙ (Y − Â)、D = ½ Σ W (Y − Â)²。RTC の補正は J^⊤e（J = ∂Â/∂x）で、−∇D と同じもの。
"""
import itertools

import pytest
import torch

from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from recovla.policy.rtc_guided import GuidedRTCProcessor

T, D_DELAY, END, TIME, BETA = 6, 2, 5, 0.6, 5.0


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(old)


def cfg(schedule="LINEAR", beta=BETA, horizon=END):
    return RTCConfig(enabled=True, prefix_attention_schedule=RTCAttentionSchedule[schedule],
                     max_guidance_weight=beta, execution_horizon=horizon)


class TinyPolicy(torch.nn.Module):
    """ステップをまたいで混ぜる小さな方策（時間にも依存する）。v(x) の形は x と同じ (B, T, A)。"""

    def __init__(self, t=T, a=1, hidden=16):
        super().__init__()
        self.t, self.a = t, a
        self.l1 = torch.nn.Linear(t * a, hidden)
        self.l2 = torch.nn.Linear(hidden, t * a)

    def forward(self, x, time):
        b = x.shape[0]
        h = torch.tanh(self.l1((x * (1 + time)).reshape(b, -1)))
        return self.l2(h).reshape(b, self.t, self.a)


def step(proc, v_fn, x, prev, d=D_DELAY, time=TIME, horizon=END):
    return proc.denoise_step(x, prev, d, time, v_fn, execution_horizon=horizon)


def weight(time, beta=BETA):
    """RTC の原論文のガイダンス係数 min(β, (1−τ)/(τ r_τ²)) を返す（τ = 1 − time。τ = 0 では β）。"""
    tau = 1 - time
    if tau == 0:
        return beta
    return min(beta, (tau ** 2 + (1 - tau) ** 2) / (tau * (1 - tau)))


def correction_of(result, v, time, beta=BETA):
    """result = v − w·補正 から補正を取り出す。"""
    return (v - result) / weight(time, beta)


def prefix_weights(schedule="LINEAR", d=D_DELAY, end=END, total=T):
    return RTCProcessor(cfg(schedule)).get_prefix_weights(d, end, total).reshape(1, -1, 1)


def big_d(x, v_fn, y, w, time=TIME):
    a_hat = x - time * v_fn(x)
    return 0.5 * (w * (y - a_hat) ** 2).sum()


def test_t1_vjp_matches_minus_grad_d():
    net = TinyPolicy()
    v_fn = lambda z: net(z, TIME)                             # noqa: E731
    x, y = torch.randn(1, T, 1), torch.randn(1, T, 1)
    proc = GuidedRTCProcessor(cfg(), jacobian="vjp")
    with torch.no_grad():
        corr = correction_of(step(proc, v_fn, x, y), v_fn(x), TIME)
    w, h = prefix_weights(), 1e-6
    num = torch.zeros_like(x)
    with torch.no_grad():
        for i in range(T):
            e = torch.zeros_like(x)
            e[0, i, 0] = h
            num[0, i, 0] = (big_d(x + e, v_fn, y, w) - big_d(x - e, v_fn, y, w)) / (2 * h)
    assert torch.allclose(corr, -num, atol=1e-7)
    assert corr.abs().max() > 1e-2                            # 自明な 0 でないこと


def test_t2_linear_policy_exact():
    m = 0.5 * torch.eye(T) + 0.3 * torch.randn(T, T)
    v_fn = lambda z: ((torch.eye(T) - m) @ z[0, :, 0]).reshape(1, T, 1) / TIME   # Â = M x    # noqa: E731
    x, y = torch.randn(1, T, 1), torch.randn(1, T, 1)
    proc = GuidedRTCProcessor(cfg(), jacobian="vjp")
    corr = correction_of(step(proc, v_fn, x, y), v_fn(x), TIME)
    e = prefix_weights()[0, :, 0] * (y[0, :, 0] - m @ x[0, :, 0])
    assert torch.allclose(corr[0, :, 0], m.T @ e, atol=1e-12)


def test_t3_identity_is_bit_identical_to_lerobot():
    cases = 0
    for sched, d, end, time in itertools.product(("ZEROS", "ONES", "LINEAR", "EXP"), (0, 2, 4), (2, 5, 6), (1.0, 0.6, 0.1)):
        for a_pol, a_prev, t_prev in ((1, 1, T), (1, 1, 4), (3, 1, T), (3, 2, 5)):
            torch.manual_seed(cases)
            net = TinyPolicy(a=a_pol)
            v_fn = lambda z, net=net, time=time: net(z, time)   # noqa: E731
            x, prev = torch.randn(1, T, a_pol), torch.randn(1, t_prev, a_prev)
            ref = RTCProcessor(cfg(sched, horizon=end)).denoise_step(x, prev, d, time, v_fn, execution_horizon=end)
            got = GuidedRTCProcessor(cfg(sched, horizon=end), jacobian="identity").denoise_step(
                x, prev, d, time, v_fn, execution_horizon=end)
            assert torch.equal(ref, got), (sched, d, end, time, a_pol, a_prev, t_prev)
            cases += 1
    assert cases == 4 * 3 * 3 * 3 * 4


def test_t4_constant_velocity_vjp_equals_identity():
    c = torch.randn(1, T, 1)
    v_fn = lambda z: c.expand_as(z) + 0 * z                   # x に依存しない速度    # noqa: E731
    x, y = torch.randn(1, T, 1), torch.randn(1, T, 1)
    a = step(GuidedRTCProcessor(cfg(), jacobian="identity"), v_fn, x, y)
    b = step(GuidedRTCProcessor(cfg(), jacobian="vjp"), v_fn, x, y)
    assert torch.allclose(a, b, atol=1e-12)


def test_t5_only_vjp_reaches_rows_with_zero_weight():
    net = TinyPolicy()
    v_fn = lambda z: net(z, TIME)                             # noqa: E731
    x, y = torch.randn(1, T, 1), torch.randn(1, T, 1)
    with torch.no_grad():
        v = v_fn(x)
    ci = correction_of(step(GuidedRTCProcessor(cfg(), jacobian="identity"), v_fn, x, y), v, TIME)
    cv = correction_of(step(GuidedRTCProcessor(cfg(), jacobian="vjp"), v_fn, x, y), v, TIME)
    assert torch.all(ci[0, END:] == 0)                        # J = I では W = 0 のステップに届かない
    assert cv[0, END:].abs().max() > 1e-3                     # J ありはネットワークを通って届く


def test_t6_padding_does_not_leak_with_mask():
    a_pol, time = 3, TIME
    mix = torch.randn(a_pol, a_pol)
    v_fn = lambda z: z @ mix                                  # 次元を混ぜる。Â = x (I − time·mix)    # noqa: E731
    x, prev = torch.randn(1, T, a_pol), torch.randn(1, T, 1)
    got = step(GuidedRTCProcessor(cfg(), jacobian="vjp", mask_padding=True), v_fn, x, prev, time=time)
    y = torch.zeros(1, T, a_pol)
    y[..., :1] = prev
    mask = torch.tensor([1.0, 0.0, 0.0])
    a_map = torch.eye(a_pol) - time * mix
    e = prefix_weights() * (y - x @ a_map) * mask
    want = v_fn(x) - weight(time) * (e @ a_map.T)
    assert torch.allclose(got, want, atol=1e-10)
    leak = step(GuidedRTCProcessor(cfg(), jacobian="vjp"), v_fn, x, prev, time=time)
    assert not torch.allclose(leak[..., :1], got[..., :1], atol=1e-6)   # マスクなしでは本物の次元に漏れる


def test_t6d_mask_uses_the_real_dim_when_prev_is_padded():
    """実行系は前チャンクを詰め物込み（方策の生の出力の全次元）で渡す。real_dim を渡せば、その後ろのずれを 0 にする。
    real_dim を渡さないと前チャンクの次元＝全次元とみなすので、マスクは何もしない。"""
    a_pol, time = 3, TIME
    mix = torch.randn(a_pol, a_pol)
    v_fn = lambda z: z @ mix                                  # noqa: E731
    x, prev_full = torch.randn(1, T, a_pol), torch.randn(1, T, a_pol)          # 詰め物の次元にも値がある前チャンク
    want = step(GuidedRTCProcessor(cfg(), jacobian="vjp", mask_padding=True), v_fn, x, prev_full[..., :1], time=time)
    got = step(GuidedRTCProcessor(cfg(), jacobian="vjp", mask_padding=True, real_dim=1), v_fn, x, prev_full, time=time)
    assert torch.allclose(got, want, atol=1e-12)              # 詰め物の値は効かない（0 で詰めた場合と同じ）
    old = step(GuidedRTCProcessor(cfg(), jacobian="vjp", mask_padding=True), v_fn, x, prev_full, time=time)
    assert not torch.allclose(old[..., :1], got[..., :1], atol=1e-6)            # real_dim を渡さないと詰め物のずれが漏れる


def test_t6c_mask_does_not_change_real_dims_with_identity():
    """J = I なら、生成の 1 ステップでは、マスクの有無で本物の次元の出力がビット単位で同じ（詰め物の次元だけが違う）。
    ただし詰め物の次元の途中の値は次のステップのネットワークに入るので、ステップを重ねると本物の次元に効きうる。
    J ありでは、マスクなしだと 1 ステップでも漏れる（test_t6_padding_does_not_leak_with_mask）。"""
    a_pol, time = 3, TIME
    mix = torch.randn(a_pol, a_pol)
    v_fn = lambda z: z @ mix                                  # 次元を混ぜる方策でも J = I では漏れない    # noqa: E731
    x, prev = torch.randn(1, T, a_pol), torch.randn(1, T, 1)
    plain = step(GuidedRTCProcessor(cfg(), jacobian="identity"), v_fn, x, prev, time=time)
    masked = step(GuidedRTCProcessor(cfg(), jacobian="identity", mask_padding=True), v_fn, x, prev, time=time)
    assert torch.equal(plain[..., :1], masked[..., :1])
    assert not torch.allclose(plain[..., 1:], masked[..., 1:])


@pytest.mark.parametrize("dims,keep", [("arm", [0, 1, 2, 3, 4, 5]), ("gripper", [6])])
def test_t6b_guide_dims_pull_only_the_chosen_dims(dims, keep):
    """guide_dims: J = I なら、選んだ次元の補正は全次元のときと同じで、ほかの次元（詰め物も）は 0。"""
    a_pol = 9                                                 # 本物 7 次元 + 詰め物 2
    v_fn = lambda z: 0.3 * z                                  # noqa: E731
    x, prev = torch.randn(1, T, a_pol), torch.randn(1, T, 7)
    with torch.no_grad():
        v = v_fn(x)
    full = correction_of(step(GuidedRTCProcessor(cfg(), jacobian="identity"), v_fn, x, prev), v, TIME)
    part = correction_of(step(GuidedRTCProcessor(cfg(), jacobian="identity", guide_dims=dims), v_fn, x, prev), v, TIME)
    other = [i for i in range(a_pol) if i not in keep]
    assert torch.allclose(part[..., keep], full[..., keep], atol=1e-12)
    assert torch.all(part[..., other] == 0) and full[..., keep].abs().max() > 1e-3
    assert GuidedRTCProcessor(cfg(), guide_dims=dims).describe()["guide_dims"] == dims
    with pytest.raises(ValueError):
        GuidedRTCProcessor(cfg(), guide_dims="wrist")
    with pytest.raises(ValueError):                           # 行動が 7 次元より少ないのに gripper（添字 6）を指す
        step(GuidedRTCProcessor(cfg(), guide_dims="gripper"), v_fn, x, prev[..., :3])


def test_t12_comp_schedule_all_same_is_bit_identical_to_lerobot():
    """comp_schedule: 本物の 7 成分を設定と同じ形にすると、その形の LeRobot の出力とビット単位で同じ（EXP・EXP、ZEROS・ZEROS）。
    詰め物の次元（本物 7 ＋ 2）は設定の形のままなので、設定と違う形を全成分に指定した場合（EXP の設定に全成分 ZEROS など）は、
    生成の 1 ステップでは本物の 7 次元だけがその形の LeRobot と同じになる。"""
    a_pol, a_prev = 9, 7
    cases = 0
    for base, comp, ref_sched in (("EXP", "EXP", "EXP"), ("ZEROS", "ZEROS", "ZEROS"), ("EXP", "ZEROS", None),
                                  ("ZEROS", "EXP", None)):
        for d, end, time in itertools.product((0, 2, 4), (2, 5, 6), (1.0, 0.6, 0.1)):
            torch.manual_seed(cases)
            net = TinyPolicy(a=a_pol)
            v_fn = lambda z, net=net, time=time: net(z, time)   # noqa: E731
            x, prev = torch.randn(1, T, a_pol), torch.randn(1, T, a_prev)
            got = GuidedRTCProcessor(cfg(base, horizon=end), comp_schedule={"arm": comp, "gripper": comp}).denoise_step(
                x, prev, d, time, v_fn, execution_horizon=end)
            if ref_sched is None:                             # 詰め物の次元は設定の形のまま: 本物の 7 次元だけ comp の形と同じ
                ref = RTCProcessor(cfg(comp, horizon=end)).denoise_step(x, prev, d, time, v_fn, execution_horizon=end)
                assert torch.equal(ref[..., :a_prev], got[..., :a_prev]), (base, comp, d, end, time)
                pad = RTCProcessor(cfg(base, horizon=end)).denoise_step(x, prev, d, time, v_fn, execution_horizon=end)
                assert torch.equal(pad[..., a_prev:], got[..., a_prev:]), (base, comp, d, end, time)
            else:
                ref = RTCProcessor(cfg(ref_sched, horizon=end)).denoise_step(x, prev, d, time, v_fn, execution_horizon=end)
                assert torch.equal(ref, got), (base, comp, d, end, time)
            cases += 1
    assert cases == 4 * 27


def test_t13_comp_schedule_mixes_the_two_shapes_per_component():
    """成分ごとに形を混ぜる（並進・回転は ZEROS・グリッパは EXP の H44b5 の形と、その逆の R44b5 の形）。
    J = I の生成の 1 ステップでは、各成分の出力がその形の LeRobot の出力と同じ。
    重みは (1, H, A) で、並進・回転の 6 列は ZEROS、グリッパの列と詰め物の列は設定の形。"""
    a_pol, a_prev, d, end = 9, 7, 2, 5
    net = TinyPolicy(a=a_pol)
    v_fn = lambda z: net(z, TIME)                             # noqa: E731
    x, prev = torch.randn(1, T, a_pol), torch.randn(1, T, a_prev)
    zer = RTCProcessor(cfg("ZEROS", horizon=end)).denoise_step(x, prev, d, TIME, v_fn, execution_horizon=end)
    exp = RTCProcessor(cfg("EXP", horizon=end)).denoise_step(x, prev, d, TIME, v_fn, execution_horizon=end)
    assert not torch.allclose(zer, exp)                       # 2 つの形で出力が違う場面であること
    h = GuidedRTCProcessor(cfg("EXP", horizon=end), comp_schedule={"arm": "ZEROS"})
    got = h.denoise_step(x, prev, d, TIME, v_fn, execution_horizon=end)
    assert torch.equal(got[..., :6], zer[..., :6]) and torch.equal(got[..., 6:], exp[..., 6:])
    w = h.step_weights(d, end, T, a_pol, a_prev)
    assert w.shape == (1, T, a_pol)
    assert torch.equal(w[0, :, 0], prefix_weights("ZEROS", d, end)[0, :, 0])
    assert torch.equal(w[0, :, 6], prefix_weights("EXP", d, end)[0, :, 0])
    assert torch.all(w[0, d:, :6] == 0) and w[0, d:end, 6].min() > 0   # 並進・回転は推論遅延の区間の後が 0、グリッパは残る
    r = GuidedRTCProcessor(cfg("EXP", horizon=end), comp_schedule={"gripper": "ZEROS"})
    got_r = r.denoise_step(x, prev, d, TIME, v_fn, execution_horizon=end)
    assert torch.equal(got_r[..., :6], exp[..., :6]) and torch.equal(got_r[..., 6:7], zer[..., 6:7])
    assert torch.equal(got_r[..., 7:], exp[..., 7:])
    assert h.describe()["comp_schedule"] == {"arm": "ZEROS"}


def test_t14_comp_schedule_rejects_bad_names():
    with pytest.raises(ValueError):
        GuidedRTCProcessor(cfg(), comp_schedule={"wrist": "ZEROS"})
    with pytest.raises(ValueError):
        GuidedRTCProcessor(cfg(), comp_schedule={"arm": "STEP"})
    v_fn = lambda z: 0.3 * z                                  # noqa: E731
    with pytest.raises(ValueError):                           # 行動が 7 次元より少ないのにグリッパ（添字 6）を指す
        step(GuidedRTCProcessor(cfg(), comp_schedule={"gripper": "ZEROS"}), v_fn, torch.randn(1, T, 3), torch.randn(1, T, 3))


@pytest.mark.parametrize("beta", [5.0, 10.0])
def test_t7_guidance_weight(beta):
    v_fn = lambda z: 0 * z                                    # v = 0 なら 結果 = −w·W·(Y − x)    # noqa: E731
    x, y = torch.zeros(1, T, 1), torch.ones(1, T, 1)
    for k in range(10, 0, -1):
        time = k / 10
        r = step(GuidedRTCProcessor(cfg(beta=beta), jacobian="identity"), v_fn, x, y, d=T, time=time, horizon=T)
        assert abs(-r[0, 0, 0].item() - weight(time, beta)) < 1e-12, time


def test_t8_correction_decreases_d():
    net = TinyPolicy()
    v_fn = lambda z: net(z, TIME)                             # noqa: E731
    x, y = torch.randn(1, T, 1), torch.randn(1, T, 1)
    with torch.no_grad():
        c = correction_of(step(GuidedRTCProcessor(cfg(), jacobian="vjp"), v_fn, x, y), v_fn(x), TIME)
        w, eps = prefix_weights(), 1e-3
        d0, d1 = big_d(x, v_fn, y, w), big_d(x + eps * c, v_fn, y, w)
    assert d1 < d0
    first_order = eps * (c ** 2).sum()
    assert abs((d0 - d1) - first_order) / first_order < 1e-2


def test_t9_no_graph_leaks():
    net = TinyPolicy()
    v_fn = lambda z: net(z, TIME)                             # noqa: E731
    r = step(GuidedRTCProcessor(cfg(), jacobian="vjp"), v_fn, torch.randn(1, T, 1), torch.randn(1, T, 1))
    assert not r.requires_grad
    assert all(p.grad is None for p in net.parameters())


def test_t10_batch_rows_are_independent():
    net = TinyPolicy()
    v_fn = lambda z: net(z, TIME)                             # noqa: E731
    x, y = torch.randn(2, T, 1), torch.randn(2, T, 1)
    proc = GuidedRTCProcessor(cfg(), jacobian="vjp")
    both = step(proc, v_fn, x, y)
    for b in range(2):
        one = step(proc, v_fn, x[b:b + 1], y[b:b + 1])
        assert torch.allclose(both[b:b + 1], one, atol=1e-12)


def test_t11_matches_the_original_formulation():
    """RTC の原論文の書き方（τ: 0 → 1、v_原論文 = −v_LeRobot、Â = x + (1 − τ) v_原論文、v' = v + w J^⊤e）で別に計算し、
    符号と時間の向きを照らし合わせる。"""
    net = TinyPolicy()
    time = TIME
    tau = 1 - time
    v_ler = lambda z: net(z, time)                            # noqa: E731
    v_orig = lambda z: -v_ler(z)                              # noqa: E731
    x, y = torch.randn(1, T, 1), torch.randn(1, T, 1)
    w_rows = prefix_weights()

    def a_hat(z):
        return z + (1 - tau) * v_orig(z)

    a1, vjp_fn = torch.func.vjp(a_hat, x)
    e = w_rows * (y - a1)
    guided_orig = v_orig(x) + weight(time) * vjp_fn(e)[0]
    got = step(GuidedRTCProcessor(cfg(), jacobian="vjp"), v_ler, x, y, time=time)
    assert torch.allclose(got, -guided_orig, atol=1e-12)
