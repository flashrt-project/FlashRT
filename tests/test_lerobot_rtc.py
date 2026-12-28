"""Real-time chunking on the native pipelines (:mod:`flash_rt.hosts.lerobot._rtc`), against LeRobot's own loop.

On the CPU, with a small flow in place of a model: a blend behind every step gives the chunk LeRobot's guided loop
gives, the rows a policy keeps stay the chunk's, and without a chunk before nothing is changed. What the bindings do
with it is checked in their own files, against the policies' own actions.
"""

import types

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot import _attach, _rtc  # noqa: E402

ROWS, WIDTH, STEPS = 20, 8, 10


def _velocity(x):
    weights = torch.randn(WIDTH, WIDTH, generator=torch.Generator().manual_seed(1)) * 0.5
    return torch.tanh(x.float() @ weights) + 0.3 * x


def _ours(noise, guidance):
    """A pipeline's loop with a blend behind each of its steps."""
    state = noise.clone()
    blend = _rtc.Blend(state, STEPS)
    blend.load(guidance, noise)
    for step in range(STEPS):
        state.add_(_velocity(state), alpha=-1.0 / STEPS)
        blend.step(step)
    return state


def _native(noise):
    state = noise.clone()
    for _ in range(STEPS):
        state.add_(_velocity(state), alpha=-1.0 / STEPS)
    return state


def _policy(training_max_delay=0, **rtc):
    processor = pytest.importorskip("lerobot.policies.rtc.modeling_rtc").RTCProcessor
    config = pytest.importorskip("lerobot.policies.rtc.configuration_rtc").RTCConfig(**rtc)
    return types.SimpleNamespace(
        config=types.SimpleNamespace(rtc_config=config, rtc_training_max_delay=training_max_delay),
        rtc_processor=processor(config, **({"trained_mode_supported": True} if training_max_delay else {})))


def _given(**given):
    return {**dict.fromkeys(_rtc.ARGUMENTS), **given}


@pytest.fixture
def draws():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(ROWS, WIDTH, generator=generator), torch.randn(1, 14, WIDTH - 1, generator=generator)


@pytest.mark.parametrize("schedule", ["ZEROS", "ONES", "LINEAR", "EXP"])
@pytest.mark.parametrize("delay, horizon", [(0, 10), (4, 10), (6, 30)])
def test_a_guided_chunk_is_the_one_lerobots_loop_gives(draws, schedule, delay, horizon):
    noise, before = draws
    schedules = pytest.importorskip("lerobot.configs").RTCAttentionSchedule
    policy = _policy(prefix_attention_schedule=schedules(schedule), execution_horizon=horizon, max_guidance_weight=5.0)
    x = noise[None].clone()
    for step in range(STEPS):
        time = 1.0 - step / STEPS
        velocity = policy.rtc_processor.denoise_step(
            x_t=x, prev_chunk_left_over=before, inference_delay=delay, time=time, execution_horizon=None,
            original_denoise_step_partial=_velocity)
        x = x - velocity / STEPS
    guidance, = _rtc.guided(policy, _given(prev_chunk_left_over=before, inference_delay=delay), rows=1, horizon=ROWS,
                            width=WIDTH, steps=STEPS)
    ours = _ours(noise, guidance)
    assert torch.allclose(ours, x[0], atol=1e-5)
    if delay or schedule != "ZEROS":                                    # else no row is held to the chunk before
        assert not torch.allclose(ours, _native(noise), atol=1e-2)


def test_without_a_chunk_before_or_with_rtc_off_there_is_no_guidance(draws):
    shape = dict(rows=1, horizon=ROWS, width=WIDTH, steps=STEPS)
    assert _rtc.guided(_policy(), _given(inference_delay=3), **shape) is None
    assert _rtc.guided(_policy(enabled=False), _given(prev_chunk_left_over=draws[1]), **shape) is None
    assert not _rtc.enabled(types.SimpleNamespace(config=types.SimpleNamespace(rtc_config=None)))


def test_the_bits_are_the_pipelines_where_nothing_is_kept_and_the_noises_where_all_is(draws):
    noise = draws[0]
    keep, pull = torch.ones(STEPS, ROWS), torch.zeros(STEPS, ROWS)
    assert torch.equal(_ours(noise, _rtc.Guidance(noise, keep, pull)), _native(noise))
    keep[:, :5] = 0.0
    out = _ours(noise, _rtc.Guidance(noise, keep, pull))
    assert torch.allclose(out[:5], noise[:5], atol=1e-6)
    assert torch.equal(_ours(noise.bfloat16(), _rtc.Guidance(noise, keep, pull))[:5], noise[:5].bfloat16())


def test_the_finished_rows_of_a_trained_policy_are_the_chunks_own(draws):
    pytest.importorskip("lerobot.policies.pi05.modeling_pi05")
    noise, before = draws
    policy = _policy(mode="trained", training_max_delay=6)
    guidance, = _rtc.trained(policy, _given(prev_chunk_left_over=before, inference_delay=4), noise[None], steps=STEPS)
    assert guidance.clean and guidance.fixed == 4
    assert torch.equal(guidance.chunk[:4, :WIDTH - 1], before[0, :4])
    start = torch.cat([guidance.chunk[:4], noise[4:]])
    out = _ours(start, guidance)
    guidance.settle(out)
    assert torch.equal(out[:4], start[:4])
    at_once = _given(prev_chunk_left_over=before, inference_delay=0)
    assert _rtc.trained(policy, at_once, noise[None], steps=STEPS) is None
    with pytest.raises(ValueError, match="exceeds"):
        _rtc.trained(policy, _given(prev_chunk_left_over=before, inference_delay=7), noise[None], steps=STEPS)


def test_the_finished_rows_have_the_styles_of_the_flows_end():
    table = torch.arange(3.0)[:, None, None].expand(3, 5, 2).clone()             # a step's rows all alike
    before, end = table.clone(), torch.full((3, 1, 2), 9.0)
    rows = _rtc.FinishedRows([(table, end)])
    for taken in (2, 4, 1, 0):
        rows.take(taken)
        assert torch.equal(table[:, :taken], end.expand(3, taken, 2))
        assert torch.equal(table[:, taken:], before[:, taken:])


def test_the_rows_of_groots_overlap_start_from_the_chunk_and_the_first_stay(draws):
    noise, before = draws
    options = dict(action_horizon=14, rtc_overlap_steps=6, rtc_frozen_steps=2, rtc_ramp_rate=6.0)
    chunk = torch.nn.functional.pad(before, (0, 1, 0, ROWS - 14))
    policy = types.SimpleNamespace(
        _prepare_n1_7_rtc_inputs=lambda inputs, **given: ({**inputs, "action": chunk}, options))
    guidance, = _rtc.overlapped(policy, _given(prev_chunk_left_over=before), None, noise[None], steps=STEPS)
    assert torch.equal(guidance.chunk[:6], chunk[0, 8:14]) and torch.equal(guidance.chunk[6:], noise[6:])
    keep = guidance.keep[0]
    assert guidance.fixed == 2 and keep[:2].tolist() == [0, 0] and (keep[6:] == 1).all()
    assert (keep[2:6].diff() > 0).all() and 0 < keep[2] and keep[5] < 1
    assert not guidance.pull.any()


def test_an_argument_that_is_not_real_time_chunkings_is_refused():
    assert _rtc.split({"inference_delay": 3, "other": None})["inference_delay"] == 3
    with pytest.raises(_attach.Unsupported, match="num_steps"):
        _rtc.split({"num_steps": 3})
