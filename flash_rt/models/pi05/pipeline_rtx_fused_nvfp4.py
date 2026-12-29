"""Pi0.5 from camera pictures to actions as one graph of fused NVFP4 kernels (RTX SM120).

The other RTX pipelines run a layer as a GEMM, then kernels that normalize,
rotate, activate, add and quantize the next operand. Here a layer of the vision
tower or the language model is five launches, each a product with what precedes
and follows it, and one of the action expert six, the attention being two:

    Q, K, V + rotary | attention | O + residual | FFN up + activation | FFN down + residual

Precision. Weights and operands of every product are NVFP4: 4-bit values with a
scale for 16 of them. A weight's scales are searched for the least squared
error. Attention takes scores on NVFP4 (vision, language) or INT8 (expert) and
mixes INT8 values. Residuals are FP16, those of the expert FP32. The token
table and the action decoder are BF16, the action encoder FP32; patches are
embedded exactly, with weights of 16 bits.

Norms. The kernel that writes a residual ``r`` quantizes ``r w`` (``w`` the
norm's weight, or ``1 + scale`` of an AdaLN) as the next operand and adds up the
row's sum of squares; ``1 / rms`` and the norm's bias or shift follow behind the
product, as constants worked out beforehand. Every reader of the vision tower's
residual is a LayerNorm, so the weights that write to it come without their mean
over the columns, and no row ever has a mean to take off.

Gains. An operand's scale is an 8-bit float up to 448. A power of two for every
operand (:func:`flash_rt.frontends.torch._pi05_fused_nvfp4_weights.measure`)
brings its largest value to between 256 and 512; what a block can hold is 2688.

The graph. The vision tower is two chains, one per picture, beside each other.
The first denoising step runs beside the language model: a layer of the expert
starts when that layer of the language model has its keys and values. The other
steps follow as a chain. Every edge is an early start: a kernel's blocks come
onto the device while the one in front still runs, and wait there.

The kernels are in ``csrc/kernels/pi05/sm120`` and built with
``-DFLASHRT_ENABLE_PI05_FUSED_NVFP4=ON``. They are made for one sample of two
224 x 224 views (512 image tokens), a prompt of 1 to 200 tokens and 10 actions;
for any other number of actions up to 64 the expert has a second set, whose
blocks take four tiles of 16 rows.
Which kernels take the language model's rows, and in how many blocks, depends on
the number of tokens (:class:`Layout`), so there is a graph per prompt length.
"""

from __future__ import annotations

import math

from flash_rt.runtime.kernel_graph import early

VIEWS, SIDE, IMAGE_TOKENS = 2, 224, 512
MAX_TOKENS = 200  # of a prompt
HORIZON, ACTION_VALUES = 10, 32
MAX_HORIZON = 64  # with the expert's kernels for more rows
V_WIDTH, V_HEADS, V_HEAD, V_FFN, V_LAYERS = 1152, 16, 72, 4352, 27  # V_FFN: 4304 and 48 columns of zeros
L_WIDTH, L_FFN, A_WIDTH, A_FFN = 2048, 16384, 1024, 4096
HEADS, HEAD, LAYERS = 8, 256, 18  # of the language model and of the expert
EPS = 1e-6
LOG2E = math.log2(math.e)  # attention kernels take the softmax to base 2

TILE = 16  # rows
V_TILES, MAX_TILES = IMAGE_TOKENS // TILE, -(-(IMAGE_TOKENS + MAX_TOKENS) // TILE)
MAX_STEPS = -(-MAX_TILES // 2)  # of 32 keys
V_COUNTS = 8192  # bytes of a picture's counters
# Bytes of a layer's keys and values as the language model's attention reads them: 32 in a record, 64 at a time. A layer has room
# for the longest prompt, so that where a shorter one has none, there are zeros or those of another prompt: whole records, which
# weigh nothing. (With layers closer together there would be anything, and what weighs nothing times NaN is NaN.)
RECORD_STRIDE = 12928
LAYER_RECORDS = -(-MAX_TILES // 4) * 2 * RECORD_STRIDE
EXPERT_OPERAND = 4 * 49152  # bytes: up to four copies of an operand of the expert, apart so that its many readers share them out

# What a call brings: the pictures, the token ids and the noise, each at a multiple of 256 bytes
PICTURE_BYTES, TOKEN_BYTES, NOISE_BYTES = SIDE * SIDE * 3, MAX_TOKENS * 4, HORIZON * ACTION_VALUES * 4
INPUTS = (*[PICTURE_BYTES] * VIEWS, TOKEN_BYTES, NOISE_BYTES)
_OFFSETS = [sum(-(-size // 256) * 256 for size in INPUTS[:i]) for i in range(len(INPUTS) + 1)]
TOKENS_AT, NOISE_AT, INPUT_BYTES = _OFFSETS[VIEWS:]


def inputs(horizon: int = HORIZON) -> tuple:
    """:data:`INPUTS` with the noise of ``horizon`` actions; it comes last, so the offsets are the same."""
    return (*INPUTS[:-1], horizon * ACTION_VALUES * 4)


# ── Kernels ──────────────────────────────────────────────────────────────

INPUT_UNIT, WEIGHT_UNIT = 1152, 2304  # bytes: codes and scales of 128 of K, of a tile of rows and of 32 columns


def _ring(front, stages, tiles, groups, extra):
    """Shared memory of a block that takes ``tiles`` of rows and ``groups`` of
    32 columns, with ``stages`` of 128 of K on their way at a time."""
    return front + stages * (tiles * INPUT_UNIT + groups * WEIGHT_UNIT) + extra


_UP = {17: 34, 14: 42, 16: 48}  # tiles a block takes in a pass: the most there may be
_DOWN = ((11, 3, 7), (12, 3, 7), (11, 4, 5), (12, 4, 5))  # tiles a block takes, blocks for all rows, blocks K is divided among
_OUTPUT = (4, 5)

# {name: (grid, threads per block, bytes of shared memory a launch provides
# beyond the kernel's own)}. Grid None: Layout.grids has it. The vision layers'
# grids are a picture's. For the expert, whose kernels declare their own shared
# memory, the bytes only set how many blocks share a multiprocessor.
KERNELS = {
    "copy": ((-(-INPUT_BYTES // 4096), 1, 1), 256, 0),
    "actions_to_host": ((1, 1, 1), 256, 0),
    "vision_pictures": ((84, 1, 1), 256, 0),
    "vision_patches": ((144, 1, 1), 256, 44168),
    "vision_qkv": ((72, 1, 1), 192, _ring(64, 4, 8, 3, 256)),
    "vision_attention": ((64, 1, 1), 128, 62720),
    "vision_attention_output": ((72, 1, 1), 128, _ring(128, 8, 4, 2, 520)),
    "vision_ffn_up": ((68, 1, 1), 256, _ring(64, 4, 8, 4, 256)),
    "vision_ffn_down": ((72, 1, 1), 256, _ring(64, 4, 8, 4, 264)),
    "vision_end": ((128, 1, 1), 128, _ring(128, 6, 8, 2, 1288)),
    "prefix_words": (None, 256, 136),
    "prefix_qkv_6x4": (None, 256, _ring(128, 5, 6, 4, 192)),
    "prefix_qkv_4x2": (None, 128, _ring(128, 5, 4, 2, 128)),
    "prefix_attention": (None, 128, 82304),
    **{f"prefix_attention_output_{t}x4": (None, 256, _ring(128, 5, t, 4, 128 * t + 8)) for t in _OUTPUT},
    **{f"prefix_ffn_up_{t}": ((170, 1, 1), 256, _ring(64, 3, t, 6, 32 * most)) for t, most in _UP.items()},
    "prefix_ffn_up_units": (None, 256, 71808),
    **{f"prefix_ffn_down_{t}x{bands}": ((8 * bands * parts, 1, 1), 256, _ring(64, 3, t, 8, -(-t // parts) * 128 + 8))
       for t, bands, parts in _DOWN},
    "prefix_keys_values": (None, 256, 1024),
    "expert_start": ((1, 1, 1), 256, 0),
    "expert_encode": ((2, HORIZON, 1), 128, 0),
    "expert_qkv": ((80, 1, 1), 128, 91136),
    "expert_attention_weights": (None, 128, 29584),
    **{f"expert_attention_values_{steps}": ((8, HEADS, 1), 128, 50320 - (steps - 17) * 400) for steps in range(17, 24)},
    "expert_attention_output": ((32, 1, 1), 256, 0),
    "expert_ffn_up": ((64, 1, 1), 256, 84992),
    "expert_ffn_down": ((64, 1, 1), 256, 62976),
    "expert_ffn_down_last": ((64, 1, 1), 256, 62976),
    "expert_decode": ((4, 1, 1), 256, 0),
}

def _rows_block(k, tiles, sums=0):
    """Shared memory of a block with ``tiles`` x 16 rows of an operand; ``sums``: bytes of theirs, where they are apart."""
    return tiles * (k // 256) * 2304 + sums + 32 + tiles * 128


# The expert for another number of actions than HORIZON
EXPERT_ROWS = {
    "expert_rows_encode": ((2, 16, 1), 128, 0),
    "expert_rows_qkv": ((80, 1, 1), 128, _rows_block(A_WIDTH, 4, 64 * 160)),
    "expert_rows_attention_weights": (None, 128, 0),
    **{f"expert_rows_attention_values_{steps}": ((8, HEADS, 2), 128, 0) for steps in range(17, 24)},
    "expert_rows_attention_output": ((32, 1, 2), 256, _rows_block(L_WIDTH, 2, 4 * 32 * 160)),
    "expert_rows_ffn_up": ((64, 1, 2), 256, _rows_block(A_WIDTH, 2, 32 * 544)),
    "expert_rows_ffn_down": ((32, 1, 2), 512, _rows_block(A_FFN, 2)),
    "expert_rows_ffn_down_last": ((32, 1, 2), 512, _rows_block(A_FFN, 2)),
    "expert_rows_decode": (None, 256, 0),
    "expert_rows_to_host": ((1, 1, 1), 256, 0),
}

BUILD = "a flash_rt_kernels built with -DGPU_ARCH=120 -DFLASHRT_ENABLE_PI05_FUSED_NVFP4=ON"


def load_kernels(horizon: int = HORIZON) -> dict:
    """{name: Kernel} of every kernel a call with ``horizon`` actions has, in the current CUDA context."""
    if horizon == HORIZON:
        return _load_kernels(KERNELS)
    shared = {name: shape for name, shape in KERNELS.items() if not name.startswith("expert_")}
    return _load_kernels({**shared, **EXPERT_ROWS})


def _load_kernels(table) -> dict:
    """An uncompressed policy can still run on a library without the optional Lite kernels."""
    import flash_rt.flash_rt_kernels as fvk
    from flash_rt.runtime.kernel_launch import load_kernel
    registered = fvk.pi05_fused_nvfp4_kernels() if hasattr(fvk, "pi05_fused_nvfp4_kernels") else {}
    missing = sorted(table.keys() - registered.keys())
    if missing:
        raise RuntimeError(f"the fused NVFP4 Pi0.5 pipeline needs {BUILD}; this one has no {', '.join(missing)}")
    return {name: load_kernel(name, *registered[name], handle=fvk.pi05_fused_nvfp4_kernel_handle, grid=grid or (1, 1, 1),
                              block=block, shared_bytes=shared) for name, (grid, block, shared) in table.items()}


# ── Prompts ──────────────────────────────────────────────────────────────

class Layout:
    """The language model's rows for a prompt of ``tokens`` tokens: which
    kernels take them and in how many blocks. And the expert's, ``horizon``."""

    image_tiles = V_TILES
    layer_records = LAYER_RECORDS
    prefix_steps = MAX_STEPS

    def __init__(self, tokens: int, horizon: int = HORIZON):
        if not 1 <= tokens <= MAX_TOKENS:
            raise ValueError(f"the fused NVFP4 Pi0.5 pipeline takes prompts of 1 to {MAX_TOKENS} tokens, got {tokens}")
        if not 1 <= horizon <= MAX_HORIZON:
            raise ValueError(f"the fused NVFP4 Pi0.5 pipeline computes 1 to {MAX_HORIZON} actions, got {horizon}")
        self.horizon, self.expert = horizon, "expert" if horizon == HORIZON else "expert_rows"
        self.rows = IMAGE_TOKENS + tokens
        self.tiles = tiles = -(-self.rows // TILE)
        self.steps = steps = -(-self.rows // 32)
        self.up_tiles = next(t for t, most in _UP.items() if most >= tiles)
        down = next(t for t in _DOWN if t[0] * t[1] >= tiles)
        output = next(t for t in _OUTPUT if 16 * -(-tiles // t) <= 170)
        self.up, self.down = f"prefix_ffn_up_{self.up_tiles}", f"prefix_ffn_down_{down[0]}x{down[1]}"
        self.output, self.values = f"prefix_attention_output_{output}x4", f"{self.expert}_attention_values_{steps}"
        self.passes = -(-tiles // self.up_tiles)
        self.lone_units = max(0, 4 * tiles - 170)  # of the FFN's columns, that no block of `up` is left for
        self.grids = {
            "prefix_words": (16 * (tiles - V_TILES), 1, 1), "prefix_qkv_6x4": (20 * -(-tiles // 6), 1, 1),
            "prefix_qkv_4x2": (8 * -(-tiles // 4), 1, 1), "prefix_attention": (HEADS * -(-tiles // 2), 1, 1),
            self.output: (16 * -(-tiles // output), 1, 1), "prefix_ffn_up_units": (self.lone_units, 1, 1),
            "prefix_keys_values": (steps, 1, 1), "expert_attention_weights": ((steps + 2) // 2, HEADS, 1),
            "expert_rows_attention_weights": ((steps + 3) // 2, HEADS, 2),
            "expert_rows_decode": (4, 1, -(-horizon // TILE))}

    def up_plan(self) -> list:
        """What the 170 blocks of the FFN's first product take, five words each.

        Its 1024 groups of 32 columns are 170 strips of six and four groups
        over. For every pass: strip | first tile << 12 | tiles << 20. Blocks
        side by side take the same strip at the same time, each other rows, so
        that they read a weight together. The last word is a unit of the
        groups left over: tile | group << 12, or 0xffffffff."""
        passes, tiles, blocks = self.passes, self.tiles, 170
        bands = [tiles // passes + (i < tiles % passes) for i in range(passes)]
        first = [sum(bands[:i]) for i in range(passes)]
        over = [tile | group << 12 for group in range(6 * blocks, 2 * L_FFN // 32) for tile in range(tiles)]
        teams, words = blocks // passes, []
        for block in range(blocks):
            for i in range(passes):
                if block < teams * passes:
                    strip, band = block // passes + i * teams, (block + i) % passes
                else:  # strips left over: all rows of its own
                    strip, band = block, i
                words.append(strip | first[band] << 12 | bands[band] << 20)
            words += [0] * (4 - passes) + [over[block] if block < len(over) else 0xffffffff]
        return words


# ── Buffers ──────────────────────────────────────────────────────────────

def _operand(tiles, k):
    return tiles * (k // 128) * INPUT_UNIT


_T = MAX_TILES
# Bytes of every buffer, for the longest prompt. Sums of squares are 64-bit
# integers, a row's twice over; the kernels clear them, but the very first call
# has to find zeros in all buffers.
BUFFERS = {
    "inputs": INPUT_BYTES,
    "v_patches": V_TILES * 21 * 512, "v_residual": IMAGE_TOKENS * V_WIDTH * 2, "v_operand": _operand(V_TILES, V_WIDTH),
    "v_hidden": _operand(V_TILES, V_FFN), "v_queries": V_TILES * V_HEADS // 2 * 1344, "v_records": VIEWS * V_HEADS // 2 * 58880,
    "v_parts": 4 * V_TILES * V_WIDTH // 16 * 256, "v_counts": VIEWS * V_COUNTS,
    "v_attention_squares": V_TILES * 128, "v_ffn_squares": V_TILES * 128,
    "l_residual": _T * TILE * L_WIDTH * 2, "l_operand": _operand(_T, L_WIDTH), "l_hidden": _operand(_T, L_FFN),
    "l_queries": _operand(_T, L_WIDTH), "l_records": LAYERS * LAYER_RECORDS, "l_counts": 1024,
    "l_parts": max(parts * min(t * bands, _T) for t, bands, parts in _DOWN) * L_WIDTH // 32 * 512,
    "l_attention_squares": (_T + 8) * 128, "l_ffn_squares": (_T + 8) * 128,
    "a_keys": LAYERS * MAX_STEPS * 32 * HEAD, "a_values": LAYERS * MAX_STEPS * 32 * HEAD,
    "a_key_scale": LAYERS * MAX_STEPS * 32 * 4, "a_value_scale": LAYERS * MAX_STEPS * 32 * 4,
    "a_x": NOISE_BYTES, "a_residual": TILE * A_WIDTH * 4, "a_query": HEADS * 2880, "a_own_key": 4608, "a_own_value": 32 * HEAD,
    "a_weights": HEADS * ((MAX_STEPS + 1) * 320 + 80 * ((MAX_STEPS + 4) // 4 * 4)),
    "a_qkv_operand": EXPERT_OPERAND, "a_output_operand": EXPERT_OPERAND, "a_up_operand": EXPERT_OPERAND,
    "a_down_operand": EXPERT_OPERAND, "a_decode_operand": TILE * A_WIDTH * 2,
    "a_attention_stats": TILE * 128, "a_ffn_stats": TILE * 128, "a_end_stats": TILE * 128,
}


_ROWS_OPERAND = 2 * 40960  # bytes: two copies of an operand with K = 1024, of 4 x 4 units of 2304 bytes each
_ROWS_BUFFERS = {
    "a_residual": MAX_HORIZON * A_WIDTH * 4, "a_query": HEADS * 4 * 4608, "a_own_key": 18432, "a_own_value": 32 * 4 * HEAD,
    "a_weights": HEADS * 4 * ((MAX_STEPS + 4) * 512 + 16 * 2 * ((MAX_STEPS + 5) // 4 * 4) * 4),
    "a_qkv_operand": _ROWS_OPERAND, "a_up_operand": _ROWS_OPERAND, "a_output_operand": 4 * 8 * 2304,
    "a_down_operand": 4 * 16 * 2304, "a_decode_operand": MAX_HORIZON * A_WIDTH * 2,
    "a_attention_stats": MAX_HORIZON * 128, "a_ffn_stats": MAX_HORIZON * 128, "a_end_stats": MAX_HORIZON * 128,
}


def buffers(horizon: int = HORIZON) -> dict:
    """:data:`BUFFERS` for a call with ``horizon`` actions."""
    if horizon == HORIZON:
        return dict(BUFFERS)
    # The kernels take the rows behind the last action too, from the zeros there.
    return {**BUFFERS, **_ROWS_BUFFERS, "inputs": NOISE_AT + MAX_HORIZON * ACTION_VALUES * 4,
            "a_x": MAX_HORIZON * ACTION_VALUES * 4}


FIXED_PATHS = ("069", "0479", "035789", "0123456789")


def denoise_grid(num_steps: int | None, schedule: str) -> tuple:
    """Return (time, signed Euler increment) pairs, fixed for the lifetime of the graph.

    Reference paths visit selected points of the ten-step grid.
    Integer ticks keep the time embeddings identical to the corresponding
    ten-step evaluations and make the final interval end at zero.
    """
    if schedule == "adaptive":
        if num_steps is not None:
            raise ValueError("omit num_steps with the adaptive schedule")
        # The switch addresses a subset of these precomputed time embeddings.
        return denoise_grid(10, "uniform")
    if schedule in FIXED_PATHS:
        if num_steps not in (None, len(schedule)):
            raise ValueError(f"denoise_schedule={schedule!r} requires num_steps={len(schedule)} or omitted, got {num_steps}")
        ticks = (*map(int, schedule), 10)
        return tuple((1.0 - i / 10, (i - j) / 10) for i, j in zip(ticks, ticks[1:]))
    if schedule != "uniform":
        raise ValueError(f"denoise_schedule must be 'uniform', 'adaptive' or one of {FIXED_PATHS}, got {schedule!r}")
    steps = 10 if num_steps is None else int(num_steps)
    if steps < 1:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    return tuple((1.0 - i / steps, -1.0 / steps) for i in range(steps))


# ── The graph ────────────────────────────────────────────────────────────

def policy(graph, kernels: dict, b: dict, w: dict, prompt: dict, layout: Layout, *, host: dict, adaptive=None, state=False) -> None:
    """Add a whole call to ``graph``.

    Args:
        graph: :class:`flash_rt.runtime.kernel_graph.KernelGraph` or
            ``StreamLaunches``.
        kernels: :func:`load_kernels`.
        b: {name: address} of :data:`BUFFERS`.
        w: weights and constants, by part of the model and by the launch that
            takes them (``Weights.arguments``).
        prompt: addresses of what depends on the length alone: ``plan``,
            ``turns``, ``rope`` (``prompt_tables``).
        layout: the rows.
        adaptive: optional GPU routing helper. Requires a KernelGraph.
        state: whether the prompt includes state, for the adaptive schedule.
        host: addresses of ``inputs``, ``actions`` and ``done`` in page-locked
            memory.
    """

    _policy(graph, kernels, b, w, prompt, layout, host, adaptive, state,
            _project_vision, _attention_of_language, _rest_of_language_layer)


def _policy(graph, kernels, b, w, prompt, layout, host, adaptive, state, project, attention, rest):
    """Shared schedule. A compact prefix changes only the three builders and the KV strides."""
    def add(name, after, *, grid=None, **arguments):
        after = after if isinstance(after, list) else [after]
        return graph.add(kernels[name], after=[early(node) for node in after if node is not None],
                         grid=grid or layout.grids.get(name), **arguments)

    if layout.horizon == HORIZON:
        at = add("copy", None, count=INPUT_BYTES // 16, input=host["inputs"], output=b["inputs"])
    else:
        at = _copy(add, None, NOISE_AT + _noise_bytes(layout), host["inputs"], b["inputs"])
    main = _ends_of_vision(add, b, w, prompt, layout, at, project)
    expert = None
    for i in range(LAYERS):
        main = attention(add, b, w["language"][i], prompt, layout, i, main)
        # The first step's layer beside the rest of this one
        expert = add("prefix_keys_values", [expert, main], records=b["l_records"] + i * layout.layer_records,
                     layer_bytes=layout.layer_records, gains=w["key_gains"] + 4 * i, **_prefix(b, i, layout.prefix_steps))
        if i == 0:
            expert = _start_step(add, b, w["expert"], layout, 0, _start(add, b, layout, expert))
        expert = _expert_layer(add, b, w["expert"], prompt, layout, 0, i, expert)
        if i < LAYERS - 1:
            main = rest(add, b, w["language"], prompt, layout, i, main)
    action = w["expert"]
    if adaptive is not None:
        first = _end_step(add, b, action, layout, 0, expert, dt=-1.0)
        adaptive.finish(graph, kernels, b, action, prompt, layout, host, first, state=state)
        return
    expert = _remaining_steps(add, b, action, prompt, layout, expert)
    add("actions_to_host" if layout.horizon == HORIZON else "expert_rows_to_host", expert,
        count=_noise_bytes(layout) // 16, input=b["a_x"], output=host["actions"], done=host["done"])


def _noise_bytes(layout):
    return layout.horizon * ACTION_VALUES * 4


def _copy(add, at, size, source, to):
    return add("copy", at, grid=(-(-size // 4096), 1, 1), count=size // 16, input=source, output=to)


def _start(add, b, layout, at):
    """The noise as what the first step starts from."""
    noise = b["inputs"] + NOISE_AT
    if layout.horizon == HORIZON:
        return add("expert_start", at, noise=noise, x=b["a_x"])
    return _copy(add, at, _noise_bytes(layout), noise, b["a_x"])


def _remaining_steps(add, b, action, prompt, layout, at):
    """Decode the first evaluation and run the remaining steps on the same prefix."""
    at = _end_step(add, b, action, layout, 0, at)
    for step in range(1, len(action["steps"])):
        at = _start_step(add, b, action, layout, step, at)
        for i in range(LAYERS):
            at = _expert_layer(add, b, action, prompt, layout, step, i, at)
        at = _end_step(add, b, action, layout, step, at)
    return at


def _ends_of_vision(add, b, w, prompt, layout, at, project):
    """From the pictures and the words to the language model's first operand;
    returns the nodes it waits for."""
    front = add("vision_pictures", at, pictures=b["inputs"], output=b["v_patches"], tiles=V_TILES,
                clear_sums_of=b["v_attention_squares"], clear_prefix_sums=b["l_attention_squares"], prefix_tiles=layout.tiles)
    at = add("vision_patches", front, **w["patches"], input=b["v_patches"], residual=b["v_residual"], output=b["v_operand"],
             squares=b["v_attention_squares"], all_tiles=V_TILES)
    end = project(add, b, w, prompt, layout, at)
    words = add("prefix_words", front, **w["words"], tokens=b["inputs"] + TOKENS_AT, residual=b["l_residual"],
                output=b["l_operand"], squares=b["l_attention_squares"], first_tile=layout.image_tiles, all_tiles=layout.tiles,
                rows=layout.rows)
    return [end, words]


def _project_vision(add, b, w, prompt, layout, at):
    towers = [_tower(add, b, w["vision"], view, at) for view in range(VIEWS)]
    return add("vision_end", towers, **w["vision_end"], input=b["v_operand"], input_squares=b["v_attention_squares"], eps=EPS,
               residual=b["l_residual"], output=b["l_operand"], squares=b["l_attention_squares"], tiles=V_TILES,
               all_tiles=V_TILES, output_tiles=layout.tiles)


def _tower(add, b, layers, view, at, observe=None):
    tiles = V_TILES // VIEWS
    rows = dict(first_tile=view * tiles, all_tiles=V_TILES)
    counts = b["v_counts"] + view * V_COUNTS
    for i, w in enumerate(layers):
        # An optional observer can read the residual beside QKV. Attention clears its squares.
        read = observe(view, i, at, rows) if observe is not None else None
        at = add("vision_qkv", at, **w["qkv"], **rows, tiles=tiles, input=b["v_operand"], eps=EPS,
                 input_squares=b["v_attention_squares"], queries=b["v_queries"], records=b["v_records"],
                 clear_sums_of=b["v_ffn_squares"])
        at = add("vision_attention", [at, read] if read is not None else at, **w["attention"], **rows, tiles=tiles,
                 queries=b["v_queries"], records=b["v_records"],
                 output=b["v_hidden"], clear_sums_of=b["v_attention_squares"])
        at = add("vision_attention_output", at, **w["output"], **rows, tiles=tiles, input=b["v_hidden"],
                 residual=b["v_residual"], output=b["v_operand"], squares=b["v_ffn_squares"])
        at = add("vision_ffn_up", at, **w["up"], **rows, tiles=tiles, input=b["v_operand"], input_squares=b["v_ffn_squares"],
                 eps=EPS, output=b["v_hidden"], clear_counts=counts)
        at = add("vision_ffn_down", at, **w["down"], **rows, input=b["v_hidden"], parts=b["v_parts"], counts=counts,
                 residual=b["v_residual"], output=b["v_operand"], squares=b["v_attention_squares"])
    return at


def _attention_of_language(add, b, w, prompt, layout, i, at):
    """Up to where the layer has its keys and values; the last layer is no more than that."""
    last = i == LAYERS - 1
    records = b["l_records"] + i * LAYER_RECORDS
    at = add("prefix_qkv_4x2" if last else "prefix_qkv_6x4", at, **w["qkv"], input=b["l_operand"],
             input_squares=b["l_attention_squares"], eps=EPS, turns=prompt["turns"], queries=b["l_queries"], records=records,
             clear_sums_of=b["l_ffn_squares"], first_strip=L_WIDTH // 64 if last else 0, all_tiles=layout.tiles)
    if last:
        return at
    return add("prefix_attention", at, **w["attention"], queries=b["l_queries"], records=records, output=b["l_hidden"],
               clear_sums_of=b["l_attention_squares"], rows=layout.rows)


def _rest_of_language_layer(add, b, layers, prompt, layout, i, at):
    w, tiles = layers[i], layout.tiles
    at = add(layout.output, at, **w["output"], input=b["l_hidden"], residual=b["l_residual"], output=b["l_operand"],
             squares=b["l_ffn_squares"], all_tiles=tiles)
    up = dict(w["up"], input=b["l_operand"], input_squares=b["l_ffn_squares"], eps=EPS, output=b["l_hidden"], all_tiles=tiles)
    following = layers[i + 1].get("up", {"weight": 0})["weight"]  # fetched ahead by the blocks that are through
    nodes = [add(layout.up, at, **up, plan=prompt["plan"], passes=layout.passes, next_weight=following,
                 clear_counts=b["l_counts"])]
    if layout.lone_units:
        nodes.append(add("prefix_ffn_up_units", at, **up, first_unit=170))
    return add(layout.down, nodes, **w["down"], input=b["l_hidden"], parts=b["l_parts"], counts=b["l_counts"],
               residual=b["l_residual"], output=b["l_operand"], squares=b["l_attention_squares"], all_tiles=tiles)


def _prefix(b, i, steps=MAX_STEPS):
    """A layer's keys and values for the expert."""
    rows = steps * 32
    return {"keys": b["a_keys"] + i * rows * HEAD, "key_scale": b["a_key_scale"] + i * rows * 4,
            "values": b["a_values"] + i * rows * HEAD, "value_scale": b["a_value_scale"] + i * rows * 4}


def _rows(layout):
    """For the kernels that ask how many rows are actions."""
    return {} if layout.horizon == HORIZON else {"rows": layout.horizon}


def _start_step(add, b, w, layout, step, at):
    return add(f"{layout.expert}_encode", at, **w["encode"], x=b["a_x"], residual=b["a_residual"],
               output_scale=w["steps"][step]["layers"][0]["scale"], output=b["a_qkv_operand"],
               output_stats=b["a_attention_stats"], clear_stats=b["a_end_stats"])


def _expert_layer(add, b, w, prompt, layout, step, i, at):
    styles = w["steps"][step]
    weights, style, prefix = w["layers"][i], styles["layers"][i], _prefix(b, i, layout.prefix_steps)
    last, expert = i == LAYERS - 1, layout.expert
    at = add(f"{expert}_qkv", at, **weights["qkv"], **style["qkv"], input=b["a_qkv_operand"],
             input_stats=b["a_attention_stats"], eps=EPS, rope=prompt["rope"], query=b["a_query"], key=b["a_own_key"],
             value=b["a_own_value"])
    at = add(f"{expert}_attention_weights", at, **_rows(layout), prefix=layout.rows, key=prefix["keys"], key_scale=prefix["key_scale"],
             value_scale=prefix["value_scale"], own_key=b["a_own_key"], query=b["a_query"], scale=LOG2E / math.sqrt(HEAD),
             weights=b["a_weights"])
    at = add(layout.values, at, value=prefix["values"], own_value=b["a_own_value"], weights=b["a_weights"],
             output=b["a_output_operand"])
    at = add(f"{expert}_attention_output", at, **weights["output"], **style["output"], input=b["a_output_operand"],
             residual=b["a_residual"], output=b["a_up_operand"], output_stats=b["a_ffn_stats"],
             clear_stats=b["a_attention_stats"])
    at = add(f"{expert}_ffn_up", at, **weights["up"], **style["up"], input=b["a_up_operand"], input_stats=b["a_ffn_stats"],
             eps=EPS, output=b["a_down_operand"])
    return add(f"{expert}_ffn_down_last" if last else f"{expert}_ffn_down", at, **weights["down"], **style["down"],
               input=b["a_down_operand"], residual=b["a_residual"],
               output_scale=styles["scale"] if last else styles["layers"][i + 1]["scale"],
               output=b["a_decode_operand" if last else "a_qkv_operand"],
               output_stats=b["a_end_stats" if last else "a_attention_stats"], clear_stats=b["a_ffn_stats"])


def _end_step(add, b, w, layout, step, at, *, dt=None):
    return add(f"{layout.expert}_decode", at, **_rows(layout), weight=w["decode"], bias=w["steps"][step]["bias"], input=b["a_decode_operand"],
               input_stats=b["a_end_stats"], eps=EPS, x=b["a_x"], dt=w["steps"][step]["dt"] if dt is None else dt)
