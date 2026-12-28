"""Real-time chunking (RTC): a chunk that continues the one the robot is still executing.

LeRobot does it while it denoises. In all of its forms a step of the flow becomes, per action row,

    x' = x + keep * (the step's own change of x) + pull * (the chunk before - x)

with ``keep`` and ``pull`` known before the call: they depend on the step, the row, the delay and the policy's
``rtc_config``, not on the values. :class:`Guidance` holds them for one observation and :class:`Blend` computes that
line behind a step of a native pipeline, which itself stays as it is: the bindings capture a second graph with a
:meth:`Blend.step` after each of the pipeline's steps, and a call without a chunk before it runs the native graph.

The three forms:

* *guided* (π0.5, π0, MolmoAct2): the coefficients are read from the policy's own ``RTCProcessor``;
* *trained* (π0.5 with ``rtc_config.mode="trained"``): the first rows are the chunk's own and stay (``keep = 0``), and
  the model takes them as finished actions, which is up to the binding (:attr:`Guidance.clean`);
* GR00T's overlap, which also starts from the chunk's rows: some stay, the next ones move at a part of the velocity.
"""

from __future__ import annotations

import dataclasses
import logging

import torch

from flash_rt.hosts.lerobot._attach import Unsupported

logger = logging.getLogger(__name__)

ARGUMENTS = ("inference_delay", "prev_chunk_left_over", "execution_horizon")


@dataclasses.dataclass(frozen=True)
class Guidance:
    """How the chunk before enters the denoising of one observation."""

    chunk: torch.Tensor         # [rows, width], fp32: the actions pulled to
    keep: torch.Tensor          # [steps, rows], fp32 on the host
    pull: torch.Tensor          # [steps, rows]
    fixed: int = 0              # the first rows that stay the chunk's own
    clean: bool = False         # whether the model takes those as finished actions (the trained form)

    def settle(self, actions: torch.Tensor) -> None:
        """The fixed rows of ``actions`` [rows, up to width] in the chunk's own precision."""
        actions[:self.fixed] = self.chunk[:self.fixed, :actions.shape[1]].to(actions)


def enabled(policy) -> bool:
    """Whether the policy continues chunks, as LeRobot decides it."""
    config = getattr(policy.config, "rtc_config", None)
    return config is not None and bool(config.enabled)


def split(kwargs: dict) -> dict:
    """The RTC arguments of ``predict_action_chunk``; any other that is set is refused."""
    other = sorted(name for name, value in kwargs.items() if value is not None and name not in ARGUMENTS)
    if other:
        raise Unsupported(f"predict_action_chunk arguments {other}")
    return {name: kwargs.get(name) for name in ARGUMENTS}


def _processor(policy):
    processor = policy.rtc_processor
    if processor is None:
        raise ValueError("RTC is enabled in the policy's config, but the policy has no RTCProcessor "
                         "(call policy.init_rtc_processor())")
    if processor.is_debug_enabled() and not getattr(policy, "_flashrt_rtc_debug_told", False):
        policy._flashrt_rtc_debug_told = True
        logger.warning("FlashRT: rtc_config.debug is set, but the denoising runs in one graph: the steps are not "
                       "recorded")
    return processor


def _padded(chunk, rows: int, horizon: int, width: int) -> torch.Tensor:
    """The chunk before as LeRobot pads it, [rows, horizon, width] in fp32."""
    chunk = chunk.detach().float()
    if chunk.ndim == 2:
        chunk = chunk[None]
    if chunk.ndim != 3 or chunk.shape[0] not in (1, rows) or chunk.shape[1] > horizon or chunk.shape[2] > width:
        raise ValueError(f"prev_chunk_left_over shaped {tuple(chunk.shape)}; the policy takes up to {horizon} rows of "
                         f"up to {width} values, one chunk for each of the {rows} observations")
    out = chunk.new_zeros(rows, horizon, width)
    out[:, :chunk.shape[1], :chunk.shape[2]] = chunk
    return out


# ── the guided form ───────────────────────────────────────────────────

_known: dict = {}
KNOWN_MAX = 256


def _coefficients(processor, *, delay: int, end: int, horizon: int, steps: int) -> tuple:
    """``(keep, pull)`` of ``processor`` for a chunk of ``horizon`` rows, each [steps, horizon].

    The processor makes the guided velocity ``a * v + b * (chunk - x)`` with ``a`` and ``b`` by row. Asked with
    ``x = 0`` and one column where only the chunk is 1 and one where only ``v`` is, it answers with ``b`` and ``a``. A
    second question, with a velocity that depends on ``x``, tells whether it still is that function."""
    config = dataclasses.replace(processor.rtc_config, debug=False)
    key = (type(processor), repr(config), delay, end, horizon, steps)
    if key in _known:
        return _known[key]
    ask = type(processor)(config).denoise_step
    zero, chunk = torch.zeros(1, horizon, 2), torch.zeros(1, horizon, 2)
    chunk[..., 0] = 1.0
    velocity = 1.0 - chunk
    generator = torch.Generator().manual_seed(0)
    x, other = (torch.randn(1, horizon, 4, generator=generator) for _ in range(2))
    keep, pull = torch.empty(steps, horizon), torch.empty(steps, horizon)
    for step in range(steps):
        given = {"inference_delay": delay, "time": 1.0 + step * (-1.0 / steps), "execution_horizon": end}
        answer = ask(x_t=zero, prev_chunk_left_over=chunk, original_denoise_step_partial=lambda _: velocity, **given)
        a, b = answer[0, :, 1], answer[0, :, 0]
        answer = ask(x_t=x, prev_chunk_left_over=other, original_denoise_step_partial=lambda x: 0.5 * x + 1.0, **given)
        expected = a[:, None] * (0.5 * x + 1.0) + b[:, None] * (other - x)
        if not torch.allclose(answer, expected, rtol=1e-4, atol=1e-4):
            raise Unsupported("this LeRobot version's RTCProcessor: its guidance is not the one the pipeline computes")
        keep[step], pull[step] = a, -b / steps
    if len(_known) >= KNOWN_MAX:
        _known.clear()
    _known[key] = keep, pull
    return keep, pull


def guided(policy, given: dict, *, rows: int, horizon: int, width: int, steps: int) -> "list | None":
    """The guidance of each of ``rows`` observations, or None where LeRobot computes the chunk without: RTC is off, or
    there is no chunk before. ``given``: :func:`split`'s."""
    before = given["prev_chunk_left_over"]
    if not enabled(policy):
        return None
    processor = _processor(policy)
    if before is None:
        return None
    end = given["execution_horizon"]
    end = min(processor.rtc_config.execution_horizon if end is None else int(end), before.shape[-2])
    keep, pull = _coefficients(processor, delay=int(given["inference_delay"] or 0), end=end, horizon=horizon,
                               steps=steps)
    return [Guidance(chunk, keep, pull) for chunk in _padded(before, rows, horizon, width)]


# ── π0.5's trained form ───────────────────────────────────────────────

def mode(policy) -> str:
    return _processor(policy).rtc_config.mode


def trained(policy, given: dict, noise: torch.Tensor, *, steps: int) -> "list | None":
    """The guidance of each observation of a policy trained on finished first actions, or None without any. ``noise``
    is [rows, horizon, width]; the checks and the padding are LeRobot's."""
    from lerobot.policies.pi05 import modeling_pi05

    prepare = getattr(modeling_pi05, "_prepare_trained_rtc_prefix", None)
    if prepare is None:
        raise Unsupported("rtc_config.mode='trained' with this LeRobot version")
    chunk, mask = prepare(noise, given["prev_chunk_left_over"], int(given["inference_delay"] or 0),
                          int(getattr(policy.config, "rtc_training_max_delay", 0)))
    if chunk is None:
        return None
    fixed = int(mask[0, :, 0].sum())
    keep, pull = torch.ones(steps, noise.shape[1]), torch.zeros(steps, noise.shape[1])
    keep[:, :fixed] = 0.0
    return [Guidance(row, keep, pull, fixed, clean=True) for row in chunk]


# ── GR00T's overlap ───────────────────────────────────────────────────

def overlapped(policy, given: dict, state: torch.Tensor, noise: torch.Tensor, *, steps: int) -> "list | None":
    """The guidance of each observation of a GR00T N1.7 policy, or None where LeRobot computes the chunk without (no
    chunk before, or a policy of relative actions). The policy itself picks the rows that overlap; they start from the
    chunk's values, and how fast each moves on from there is its ``keep``."""
    inputs, options = policy._prepare_n1_7_rtc_inputs(
        {"state": state}, inference_delay=given["inference_delay"], prev_chunk_left_over=given["prev_chunk_left_over"])
    if options is None:
        return None
    end, overlap, frozen = (options[name] for name in ("action_horizon", "rtc_overlap_steps", "rtc_frozen_steps"))
    chunk = noise.clone()
    chunk[:, :overlap] = inputs["action"][:, end - overlap:end].to(noise)
    ramp = 1 - torch.exp(-options["rtc_ramp_rate"] * torch.linspace(0.0, 1.0, overlap - frozen + 2))
    keep = torch.ones(steps, noise.shape[1])
    keep[:, :frozen] = 0.0
    keep[:, frozen:overlap] = (ramp / ramp[-1].clamp_min(1e-8))[1:-1]
    pull = torch.zeros_like(keep)
    return [Guidance(row, keep, pull, frozen) for row in chunk]


# ── on the device ─────────────────────────────────────────────────────

def view(address: int, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    """The device memory at ``address`` as a tensor; it stays its owner's."""
    kind = {torch.float32: "<f4", torch.float16: "<f2", torch.bfloat16: "<i2"}[dtype]
    owner = type("_DeviceMemory", (), {"__cuda_array_interface__": {
        "data": (int(address), False), "shape": tuple(shape), "typestr": kind, "version": 3}})()
    return torch.as_tensor(owner, device="cuda").view(dtype)


class Blend:
    """The guidance's part of the denoising loop over ``state`` [rows, width], the tensor a pipeline denoises in place.

    :meth:`load` takes a call's guidance and noise, on the stream the call's inputs are written on. :meth:`step` goes
    behind a step's update of ``state``, in the graph; it allocates nothing. A row with ``keep = 1`` and ``pull = 0``
    keeps the pipeline's bits, one with 0 and 0 those of the noise."""

    def __init__(self, state: torch.Tensor, steps: int):
        rows, width = state.shape
        make = {"device": state.device, "dtype": torch.float32}
        self.state, self.steps = state, steps
        self._chunk, self._before, self._now, self._change = (torch.zeros(rows, width, **make) for _ in range(4))
        self._less, self._pull = torch.zeros(steps, rows, 1, **make), torch.zeros(steps, rows, 1, **make)
        self._held = None

    def load(self, guidance: Guidance, noise: torch.Tensor) -> None:
        self._chunk.copy_(guidance.chunk)
        self._before.copy_(noise.to(self.state.dtype))
        if self._held is None or self._held[0] is not guidance.keep or self._held[1] is not guidance.pull:
            self._less.copy_((guidance.keep - 1.0)[..., None])
            self._pull.copy_(guidance.pull[..., None])
            self._held = guidance.keep, guidance.pull

    def step(self, step: int) -> None:
        # x' = now + (keep - 1) * (now - before) + pull * (chunk - before)
        self._now.copy_(self.state)
        torch.sub(self._now, self._before, out=self._change)
        self._now.addcmul_(self._change, self._less[step])
        torch.sub(self._chunk, self._before, out=self._change)
        self._now.addcmul_(self._change, self._pull[step])
        self.state.copy_(self._now)
        self._before.copy_(self.state)


class FinishedRows:
    """The adaptive norms' styles of an action expert, by row, where the first rows are finished actions: those see the
    flow's end instead of the step's time.

    ``tables``: pairs of what the pipeline reads, [..., rows, width] with a step's rows all alike, and the style at the
    flow's end, [..., 1, width]. The tables are the ones of every pass: :meth:`take` with 0 puts them back."""

    def __init__(self, tables: list):
        self._tables = [(table, table[..., -1:, :].clone(), finished) for table, finished in tables]
        self._rows = 0

    def take(self, rows: int) -> None:
        if rows == self._rows:
            return
        for table, of_step, finished in self._tables:
            table[..., :rows, :] = finished
            table[..., rows:max(rows, self._rows), :] = of_step
        self._rows = rows
