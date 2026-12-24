"""GR00T N1.7 from camera pictures to actions as one graph of fused kernels (RTX SM120).

The other RTX pipelines run a layer as eight to twenty launches: a GEMM, then
kernels that add its bias, normalize, rotate, activate and quantize the next
operand. At these row counts (512 patches, up to 160 tokens, 41 action rows)
such a layer is bound by its hand-overs. Here a kernel holds a product with
what precedes and follows it:

    vision, 24 layers     norm + QKV + rotary | attention | O + residual | norm + FFN up + GELU | FFN down + residual
    language, 16 layers   the same five; the FFN's gate and up are one product with SiLU(gate) x up behind it
    VL self-attention, 4  the same five
    action, 4 x 32        self-attention layers the same five; cross-attention layers four (Q projection + attention)

Precision. The backbone runs on INT8: weights with one scale per output,
operands with one scale per row and 64 (or 32) columns, measured by the kernel
that writes the operand, so nothing is calibrated. Residuals are FP16 / BF16
as in the other pipelines, attention is BF16. The action transformer and its
cross-attention keys and values run on NVFP4, its encoders and decoder on BF16.

Norms. A norm needs its row's mean and deviation before the first column can be
normalized. Here it is applied behind the product: the kernel that writes the
residual ``r`` quantizes ``r w`` (``w`` the norm's weight, or ``1 + scale`` of
an AdaLN) and adds up the row's sum and sum of squares, and

    W ((r - mean) / dev * w + t) + b = (W (r w)) / dev - mean / dev * (W w) + (W t + b)

where ``W w`` and ``W t + b`` are constants of the layer (``norm_c1`` /
``norm_c2``). The row statistics are 64-bit integers, so no order enters them.

The graph. The main line is a chain with early starts. The vision tower is two
of them, one per picture, beside each other. Beside the main line run the state
encoder and the first step's action encoder, the token embedding, the three
DeepStack mergers (from the layer they tap to the language layer that adds
them) and the cross-attention keys and values: the image's while the first two
action layers run, the text's a layer at a time, a few action layers ahead.

Weights. Outside the tower a launch waits for weights rather than for the
tensor cores. So a part of them is brought into the L2 cache while the device
memory has little to do: in the language model and the VL self-attention by
small launches beside the attention and the FFN's first product, which nothing
waits for (``fetch_weights``; the last one is for the image layers' keys and
values), in the action layers by the layer's first launch.

In the tower a block does not wait for the whole launch in front of it. Every
output tile has a word in device memory that says it is written, and a block
sends for each part of its operand as soon as the tiles in it are
(``tiles_ready_in`` / ``tiles_ready_out``).

The kernels are in ``csrc/kernels/groot_n17/sm120``, on the templates of
``csrc/kernels/fused_sm120``, and built with
``-DFLASHRT_ENABLE_GROOT_N17_FUSED=ON``. They are made for one sample of two
256 x 256 views (128 image tokens), up to 32 text tokens and 40 actions
(:func:`check_shapes`).
"""

from __future__ import annotations

import math

from flash_rt.runtime.kernel_graph import early
from flash_rt.runtime.kernel_launch import Tensor

VIEWS, SIDE = 2, 256  # camera pictures: two, 256 x 256 RGB
PATCHES, PATCH_VALUES = 512, 1536  # of both views; values a patch has (its 768 twice)
VIEW_PATCHES = PATCHES // VIEWS
V_WIDTH, V_HEADS, V_HEAD, V_FFN, V_LAYERS = 1024, 16, 64, 4096, 24
TAPS = (5, 11, 17)  # vision layers a DeepStack merger reads
IMAGE_TOKENS, MERGED = PATCHES // 4, 4 * V_WIDTH
L_WIDTH, L_HEADS, L_KV_HEADS, L_HEAD, L_FFN, L_LAYERS = 2048, 16, 8, 128, 6144, 16
S_HEADS, S_HEAD, S_FFN, S_LAYERS = 32, 64, 8192, 4  # VL self-attention, as wide as the language model
TOKENS = 160  # rows the language kernels are laid out for
MAX_TEXT = 32
A_WIDTH, A_FFN, A_LAYERS, A_HEAD = 1536, 6144, 32, 48
HORIZON, ACTION_VALUES = 40, 132
ACTION_ROWS = HORIZON + 1  # the state's row, then the actions'
CROSS_BLOCKS = A_LAYERS // 4  # that attend to text, and as many to the image
CROSS_VALUES = CROSS_BLOCKS * 2 * A_WIDTH  # keys and values of those, side by side

EPS_VISION, EPS_LANGUAGE, EPS_SELF, EPS_ACTION = 1e-6, 1e-6, 1e-5, 1e-5
LOG2E = 1.4426950408889634  # attention kernels take the softmax to base 2
ACTION_QUERY_SCALE = 0.20823508501052856  # A_HEAD ** -0.5 * LOG2E in fp32

STATS_STRIDE = 128  # bytes per row of a norm's statistics (a cache line each)
STATS_SLOTS = 4  # norms of the backbone take turns ...
ACTION_STATS_SLOTS = 5  # ... and those of a step (65: a multiple)
ACTION_NORMS = 2 * A_LAYERS + 1  # per step: before attention and FFN, and the output norm
HEAD_SUMS_ROW = (L_HEADS + L_KV_HEADS) * 8  # bytes: a 64-bit sum per query and per key head
TILE_WORDS = 512  # bytes: the words of a launch of the vision tower, up to 128 tiles
TAP_PIECES = 4  # launches a DeepStack merger's product is divided into: small ones beside the main line
TEXT_KV_AHEAD = 3  # action layers between a text layer's keys and values and the layer that reads them

# Bytes of the FFN's weights that are fetched ahead: of every 2048 in the language model and in the VL self-attention, of
# every 2304 of its first product's in the action layers that attend to the backbone and in those that attend to themselves
L_FETCHED, S_FETCHED, A_FETCHED_CROSS, A_FETCHED_SELF = 512, 1024, 1728, 576

# Rows of 2048 bytes, of the 12288 that the weight of the image layers' keys and values has, that are fetched ahead
IMAGE_KV_FETCHED = 4352

ACTION_ROWS_PADDED = 48  # action operands are laid out for whole tiles of 16 rows
OPERAND_COPIES = 3  # of an A_WIDTH-wide operand; its many reading blocks share them out
OPERAND_BYTES = ACTION_ROWS_PADDED * A_WIDTH * 9 // 16  # one copy: codes and scales
OPERAND_SCALES = ACTION_ROWS_PADDED * A_WIDTH // 2  # where a copy's scales begin when they lie apart

PICTURE_BYTES = VIEWS * SIDE * SIDE * 3
STATE_BYTES, ACTION_BYTES = ACTION_VALUES * 2, HORIZON * ACTION_VALUES * 2


# ── Kernels ──────────────────────────────────────────────────────────────

def _tensor(element_bytes, width, rows, pitch, box, exchanged=True):
    """Boxes 64 or 128 bytes wide lie in shared memory with their 16-byte
    pieces exchanged by the row's number, unless ``exchanged`` is False."""
    row = box[0] * element_bytes
    return Tensor(element_bytes, width, rows, pitch, box, row if exchanged and row in (64, 128) else 0)


def _codes(width, rows, box, exchanged=True):
    return _tensor(1, width, rows, width, box, exchanged)                      # INT8


def _scales(rows, blocks, box):
    return _tensor(4, rows, blocks, 4 * rows, box, False)                      # fp32 [block of columns][row]


def _halves(width, rows, box, pitch=None):
    return _tensor(4, width // 2, rows, 2 * (pitch or width), box)             # 16-bit values, copied in pairs


def _product(rows, k, n, box_rows, box_columns, *, stage=128, scale_columns=64, parts=1):
    """The operand, its scales and the weight of an INT8 product whose blocks
    take ``box_rows`` rows, ``box_columns`` outputs and ``stage`` of K at a time."""
    return {"input": _codes(k, rows, (stage, box_rows)),
            "input_scale": _scales(rows, k // scale_columns, (box_rows, stage // scale_columns)),
            "weight": _codes(k, n, (stage, box_columns))}


def _wide(tensors):
    """The same tensors in the boxes of a launch's other blocks, whose tiles are wider."""
    return {f"wide_{name}": tensor for name, tensor in tensors.items()}


_V, _T = PATCHES, TOKENS
_v_residual, _t_residual = _halves(V_WIDTH, _V, (32, 64)), _halves(L_WIDTH, _T, (32, 32))
# Queries and keys lie [row][column], values [column][row].
_v_qkv = {**_product(_V, V_WIDTH, 3 * V_WIDTH, 64, 128), "output": _codes(2 * V_WIDTH, _V, (128, 64)),
          "values": _codes(_V, V_WIDTH, (64, 128))}
_v_heads = {"query": _codes(2 * V_WIDTH, _V, (64, 64)), "key": _codes(2 * V_WIDTH, _V, (64, 64)),
            "value": _codes(_V, V_WIDTH, (64, 64))}
_ffn_down_t = {"residual": _t_residual, "output": _codes(L_WIDTH, _T, (64, 32))}

# Launch shape of every kernel: grid, threads per block, the shared memory
# (bytes) a launch provides beyond the kernel's own, the form of its tensors.
# For the action kernels, which declare their own, those bytes only set how
# many blocks share a multiprocessor. The vision layers' and the last merger's
# grids are a picture's.
KERNELS = {
    "clear_tile_words": ((4, 1, 1), 256, 0, {}),
    "copy": ((1, 1, 1), 256, 0, {}),                                 # grid: by the bytes to copy
    "pixels": ((128, 1, 1), 256, 0, {}),
    "pixel_values": ((384, 1, 1), 256, 0, {}),
    "check_token_ids": ((1, 1, 1), 256, 0, {}),
    "state_to_bf16": ((1, 1, 1), 256, 0, {}),
    "vit_patch_embed": ((16, 8, 1), 160, 79872, {
        **_product(_V, PATCH_VALUES, V_WIDTH, 64, 64), "position": _v_residual, "residual": _v_residual,
        "output": _codes(V_WIDTH, _V, (64, 64))}),
    "vit_qkv_first": ((24, 4, 1), 288, 79872, _v_qkv),
    "vit_qkv": ((24, 4, 1), 288, 79872, _v_qkv),
    "vit_attention": ((4, 16, 1), 160, 78848, {**_v_heads, "output": _codes(V_WIDTH, _V, (64, 64))}),
    "vit_attention_output": ((16, 4, 1), 160, 79872, {
        **_product(_V, V_WIDTH, V_WIDTH, 64, 64), "residual": _v_residual, "output": _codes(V_WIDTH, _V, (64, 64))}),
    "vit_ffn_up": ((22, 4, 1), 416, 73728, {
        **_product(_V, V_WIDTH, V_FFN, 64, 192, stage=64), "output": _codes(V_FFN, _V, (192, 64))}),
    "vit_ffn_down": ((8, 4, 2), 288, 88064, {
        **_product(_V, V_FFN, V_WIDTH, 64, 128), "residual": _halves(V_WIDTH, _V, (32, 32)),
        "output": _codes(V_WIDTH, _V, (128, 32))}),
    "tap_norm": ((16, 1, 1), 1024, 0, {}),
    "tap_fc1": ((8, 1, 1), 544, 70656, {
        **_product(IMAGE_TOKENS, MERGED, MERGED, 128, 128), "output": _codes(MERGED, IMAGE_TOKENS, (128, 128))}),
    "tap_fc2": ((8, 1, 1), 288, 78848, {
        **_product(IMAGE_TOKENS, MERGED, L_WIDTH, 128, 64), "output": _halves(L_WIDTH, _T, (32, 64))}),
    "merger_norm": ((64, 1, 1), 256, 0, {}),
    "merger_fc1": ((64, 1, 1), 288, 54272, {
        **_product(IMAGE_TOKENS, MERGED, MERGED, 64, 64), "output": _codes(MERGED, IMAGE_TOKENS, (64, 64))}),
    "merger_fc2": ((64, 1, 1), 160, 54272, {
        **_product(IMAGE_TOKENS, MERGED, L_WIDTH, 64, 32), "output": _halves(L_WIDTH, _T, (16, 64))}),
    "fetch_weights": ((8, 1, 1), 256, 0, {}),
    "llm_first_norm": ((80, 1, 1), 256, 0, {}),
    "llm_qkv": ((64, 2, 1), 352, 79872, {
        **_product(_T, L_WIDTH, 2 * L_WIDTH, 80, 64), "output": _halves(2 * L_WIDTH, _T, (32, 80))}),
    "llm_attention": ((10, 16, 1), 128, 90112, {
        "keys_values": _codes(4 * L_WIDTH, _T, (128, 32)), "query": _codes(4 * L_WIDTH, _T, (128, 16)),
        "output": _codes(L_WIDTH, _T, (128, 16), exchanged=False)}),
    "llm_attention_output": ((32, 5, 1), 160, 59392, {**_product(_T, L_WIDTH, L_WIDTH, 32, 64), **_ffn_down_t}),
    "llm_ffn_up": ((160, 1, 1), 416, 68608, {
        **_product(_T, L_WIDTH, 2 * L_FFN, 96, 128), "output": _codes(L_FFN, _T, (64, 96)),
        **_wide(_product(_T, L_WIDTH, 2 * L_FFN, 64, 192)), "wide_output": _codes(L_FFN, _T, (96, 64))}),
    "llm_ffn_down": ((32, 1, 5), 288, 101376, {
        **_product(_T, L_FFN, L_WIDTH, 160, 64, scale_columns=32), **_ffn_down_t}),
    "llm_ffn_down_deepstack": ((32, 1, 5), 288, 73728, {
        **_product(_T, L_FFN, L_WIDTH, 160, 64, scale_columns=32), **_ffn_down_t, "injected": _t_residual}),
    "vlsa_first_norm": ((80, 1, 1), 256, 0, {}),
    "vlsa_qkv": ((64, 2, 1), 160, 72704, {
        **_product(_T, L_WIDTH, 3 * L_WIDTH, 80, 96), "output": _halves(3 * L_WIDTH, _T, (48, 80))}),
    "vlsa_attention": ((5, 32, 1), 64, 48128, {
        "keys_values": _codes(6 * L_WIDTH, _T, (128, 32)), "query": _codes(6 * L_WIDTH, _T, (128, 32)),
        "output": _codes(L_WIDTH, _T, (64, 32))}),
    "vlsa_ffn_up": ((64, 2, 1), 352, 86016, {
        **_product(_T, L_WIDTH, S_FFN, 80, 128), "output": _codes(S_FFN, _T, (128, 80))}),
    "vlsa_ffn_down": ((32, 1, 5), 288, 67584, {**_product(_T, S_FFN, L_WIDTH, 160, 64), **_ffn_down_t}),
    "vlsa_ffn_down_last": ((32, 1, 5), 288, 67584, {
        **_product(_T, S_FFN, L_WIDTH, 160, 64), "residual": _t_residual}),
    "cross_text_rows": ((2, 1, 1), 256, 0, {}),                      # grid: 2 per row
    "cross_text_kv": ((32, 1, 1), 256, 0, {}),                       # of a layer
    "cross_image_rows": ((256, 1, 1), 256, 0, {}),
    "dit_cross_attention_kv64": ((32, 1, 3), 128, 36864, {}),
    "dit_cross_attention_kv128": ((32, 1, 3), 128, 0, {}),
    "dit_self_qkv": ((72, 1, 1), 128, 7808, {}),
    "dit_self_attention": ((32, 1, 3), 128, 16384, {}),
    "dit_attention_output": ((16, 1, 3), 128, 0, {}),
    "dit_ffn_up": ((64, 1, 1), 256, 0, {}),
    "dit_ffn_down": ((32, 1, 3), 256, 0, {}),
    "dit_ffn_down_last": ((32, 1, 3), 256, 0, {}),
    "action_decode_in": ((32, 1, 3), 256, 0, {}),
    "action_decode_out": ((5, 1, 3), 256, 0, {}),
    "action_encode_in": ((24, 1, 3), 256, 0, {}),
    "action_encode_out": ((48, 1, 3), 256, 0, {}),
    "actions_to_host": ((1, 1, 1), 256, 0, {}),
    "actions_to_fp32": ((6, 1, 1), 256, 0, {}),
}
BUILD = "a flash_rt_kernels built with -DGPU_ARCH=120 -DFLASHRT_ENABLE_GROOT_N17_FUSED=ON"


def load_kernels() -> dict:
    """{name: kernel} of :data:`KERNELS`, in the current CUDA context."""
    from flash_rt import flash_rt_kernels as fvk
    from flash_rt.runtime.kernel_launch import load_kernel
    registered = fvk.groot_n17_fused_kernels() if hasattr(fvk, "groot_n17_fused_kernels") else {}
    missing = KERNELS.keys() - registered.keys()
    if missing:
        raise RuntimeError(f"the fused GR00T N1.7 pipeline needs {BUILD}; this one has no {', '.join(sorted(missing))}")
    return {name: load_kernel(name, *registered[name], handle=fvk.groot_n17_fused_kernel_handle, grid=grid, block=block,
                              shared_bytes=shared, tensors=tensors)
            for name, (grid, block, shared, tensors) in KERNELS.items()}


def check_shapes(*, views=None, image_tokens=None, text_tokens=None, horizon=None) -> None:
    """Refuse what the kernels are not made for, before anything is launched."""
    if views is not None and [tuple(v) for v in views] != [(1, 16, 16)] * VIEWS:
        raise ValueError(f"the fused GR00T N1.7 pipeline takes {VIEWS} views of {SIDE} x {SIDE} pixels "
                         f"(grid_thw (1, 16, 16) each), got grid_thw {[tuple(v) for v in views]}")
    if image_tokens is not None and image_tokens != IMAGE_TOKENS:
        raise ValueError(f"the fused GR00T N1.7 pipeline takes {IMAGE_TOKENS} image tokens, got {image_tokens}")
    if text_tokens is not None and not 0 < text_tokens <= MAX_TEXT:
        raise ValueError(f"the fused GR00T N1.7 pipeline takes prompts of 1 to {MAX_TEXT} text tokens, "
                         f"got {text_tokens}")
    if horizon is not None and horizon != HORIZON:
        raise ValueError(f"the fused GR00T N1.7 pipeline is made for {HORIZON} actions, got {horizon}")


def pixel_taps() -> list:
    """What the ``pixels`` kernel resizes with, per output index: the first of
    two source indices, and the second one's weight (of 2048) in the upper half
    word. Source: the centre 243 of 256 pixels; the policy's evaluation
    transform (95% crop, then OpenCV's INTER_AREA back to 256)."""
    crop = 243
    first = (SIDE - crop) // 2
    taps = []
    for i in range(SIDE):
        at = i * crop // SIDE
        weight = i + 1 - (at + 1) * (SIDE / crop)
        weight = 0.0 if weight <= 0 or at >= crop - 1 else weight - math.floor(weight)
        taps.append((first + min(at, crop - 1)) | round(weight * 2048) << 16)
    return taps


# ── The backbone ─────────────────────────────────────────────────────────

def _slot(base: int, norm: int, rows: int, slots: int = STATS_SLOTS) -> int:
    """Where a norm's row statistics lie. Norms take turns; who writes one
    norm's also clears those of the norm after the next one."""
    return base + norm % slots * rows * STATS_STRIDE


def vision_tower(g, k: dict, b: dict, w: dict, dims: dict, start, after: list) -> tuple:
    """24 layers on the operand the patch embedding (node ``start``) left:
    a chain of launches per picture, side by side. ``after``: nodes both begin
    behind. Returns (the chains' last nodes, those of the three DeepStack
    mergers)."""
    ends, norms = [None] * VIEWS, [[] for _ in TAPS]

    def chain(view, last):
        first = view * VIEW_PATCHES   # the picture's rows of every buffer
        codes = [at + first * width for at, width in zip(b["v_codes"], (V_WIDTH, V_WIDTH, V_WIDTH, V_FFN))]
        scales = [at + first * 4 for at in b["v_scales"]]
        residual, end_stats = b["v_residual"] + first * V_WIDTH * 2, b["v_end_stats"] + first * STATS_STRIDE
        parts = {"partials": b["v_partials"][view], "partial_flags": b["v_partial_flags"][view]}

        def stats(norm):
            return _slot(b["v_stats"], norm, PATCHES) + first * STATS_STRIDE

        def tiles(launch):
            return b["v_tile_words"] + (launch * VIEWS + view) * TILE_WORDS

        held = []
        for li, layer in enumerate(w["vit"]):
            launch, norm, final = 5 * li, 2 * li, li == V_LAYERS - 1
            # two in turn: a block may be a layer ahead of another
            qkv = b["v_qkv"][li % 2] + first * 2 * V_WIDTH
            values, qkv_scale = b["v_values"][li % 2] + first, b["v_qkv_scales"][li % 2] + first // 16 * 4
            normed = {"input_stats": stats(norm), "eps": EPS_VISION, "rope": w["vit_rope"], "output": qkv,
                      "values": values, "output_scale": qkv_scale, "tiles_ready_out": tiles(launch),
                      "input": codes[0], "input_scale": scales[0], **layer["qkv"]}
            if li == 0:
                last = g.add(k["vit_qkv_first"], after=[last, *after], **normed)
            else:
                last = g.add(k["vit_qkv"], after=[early(last)], tiles_ready_in=tiles(launch - 1), **normed)
            yield
            last = g.add(k["vit_attention"], after=[early(last)], query=qkv, key=qkv, value=values,
                         input_scale=qkv_scale, query_scale=V_HEAD ** -0.5 * LOG2E, rows=PATCHES,
                         output=codes[1], output_scale=scales[1], tiles_ready_in=tiles(launch),
                         tiles_ready_out=tiles(launch + 1))
            yield
            # The residual a merger reads is written again here: behind that merger's first kernel.
            last = g.add(k["vit_attention_output"], after=[early(last), *held], input=codes[1], input_scale=scales[1],
                         residual=residual, output=codes[2], output_scale=scales[2], output_stats=stats(norm + 1),
                         clear_stats=stats(norm + 3), next_norm_weight=layer["norm2"], tiles_ready_in=tiles(launch + 1),
                         tiles_ready_out=tiles(launch + 2), **layer["o"])
            yield
            last = g.add(k["vit_ffn_up"], after=[early(last)], input=codes[2], input_scale=scales[2], output=codes[3],
                         output_scale=scales[3], input_stats=stats(norm + 1), eps=EPS_VISION,
                         tiles_ready_in=tiles(launch + 2), tiles_ready_out=tiles(launch + 3), **layer["ffn_up"])
            yield
            last = g.add(k["vit_ffn_down"], after=[early(last)], input=codes[3], input_scale=scales[3],
                         residual=residual, output=codes[0], output_scale=scales[0],
                         output_stats=end_stats if final else stats(norm + 2),    # behind the last only these are used
                         clear_stats=stats(norm + 2) if final else stats(norm + 4),
                         next_norm_weight=w["vit"][(li + 1) % V_LAYERS]["norm1"], tiles_ready_in=tiles(launch + 3),
                         tiles_ready_out=tiles(launch + 4), **parts, **layer["ffn_down"])
            held = []
            if li in TAPS:
                t = TAPS.index(li)
                own, row = b["mergers"][t], first // 4
                held = [g.add(k["tap_norm"], after=[early(last)], residual=residual, input_stats=stats(norm + 2),
                              eps=EPS_VISION, output=own["codes"][0] + row * MERGED,
                              output_scale=own["scales"][0] + row * 4, **w["mergers"][t]["norm"])]
                norms[t] += held
            ends[view] = last
            yield

    # The first picture's chain starts with the patch embedding, the second's behind it.
    for _ in zip(*[chain(view, start if view else early(start)) for view in range(VIEWS)]):
        pass
    return ends, [_tap(g, k, b, w, dims, t, norms[t]) for t in range(len(TAPS))]


def _tap(g, k, b, w, dims, t, last: list):
    """fc1 + GELU and fc2 of a DeepStack merger into the image rows of what a
    language layer adds, behind the nodes ``last`` of its norm. They run beside
    the main line, so they are launches of a few blocks, one after the other."""
    m, own = w["mergers"][t], b["mergers"][t]
    for name, outputs, bytes_, output in (("fc1", MERGED, 1, own["codes"][1]), ("fc2", L_WIDTH, 2, b["injected"][t])):
        for piece in range(TAP_PIECES):
            first = piece * outputs // TAP_PIECES
            weight, output_at = m[name], output + first * bytes_
            part = {"weight": weight["weight"] + first * MERGED, "weight_scale": weight["weight_scale"] + first * 4,
                    "bias": weight["bias"] + first * 4}
            if name == "fc1":
                last = [g.add(k["tap_fc1"], after=last, input=own["codes"][0], input_scale=own["scales"][0],
                              output=output_at, output_scale=own["scales"][1] + first // 64 * IMAGE_TOKENS * 4, **part)]
            else:
                last = [g.add(k["tap_fc2"], after=last, input=own["codes"][1], input_scale=own["scales"][1],
                              output=(output_at, dims["tokens"]), row0=dims["image_runs"][0],
                              row1=dims["image_runs"][1], **part)]
    return last[0]


def _merger(g, k, b, w, dims, ends) -> list:
    """2 x 2 patches of the last vision residual -> a row of the language
    model: norm, fc1 + GELU, fc2 into the image rows of its input. Each
    picture's behind its own chain (``ends``); returns the last node of both."""
    m, own, rows = w["mergers"][len(TAPS)], b["mergers"][len(TAPS)], IMAGE_TOKENS // VIEWS

    def codes(i, view):
        return own["codes"][i] + view * rows * MERGED

    def scales(i, view):
        return own["scales"][i] + view * rows * 4

    last = [g.add(k["merger_norm"], after=[early(end)], residual=b["v_residual"] + view * VIEW_PATCHES * V_WIDTH * 2,
                  input_stats=b["v_end_stats"] + view * VIEW_PATCHES * STATS_STRIDE, eps=EPS_VISION,
                  output=codes(0, view), output_scale=scales(0, view), **m["norm"]) for view, end in enumerate(ends)]
    last = [g.add(k["merger_fc1"], after=[early(node)], input=codes(0, view), input_scale=scales(0, view),
                  output=codes(1, view), output_scale=scales(1, view), **m["fc1"]) for view, node in enumerate(last)]
    return [g.add(k["merger_fc2"], after=[early(node)], input=codes(1, view), input_scale=scales(1, view),
                  output=(b["t_residual"], dims["tokens"]), row0=run, row1=run, **m["fc2"])
            for view, (node, run) in enumerate(zip(last, dims["image_runs"]))]


def _fetch(g, k, after, *, whole=0, whole_rows=0, part=0, part_rows=0, part_bytes=0):
    """Weights of the launches to come, fetched beside the next launch behind
    ``after``. It is added to the graph in front of that one: behind it, it
    would wait until all of that launch's blocks are in, and the next with it."""
    g.add(k["fetch_weights"], after=[early(after)], whole=whole, whole_rows=whole_rows, part=part, part_rows=part_rows,
          part_bytes=part_bytes)


def language_model(g, k: dict, b: dict, w: dict, dims: dict, start, taps):
    """16 layers on the token rows, behind the nodes ``start``; the first three
    add a DeepStack merger's rows (nodes ``taps``). Leaves the last residual's row statistics."""
    codes, scales, qkv, tokens = b["t_codes"], b["t_scales"], b["t_qkv"], dims["tokens"]
    residual = (b["t_residual"], tokens)

    def stats(norm):
        return _slot(b["t_stats"], norm, TOKENS)

    def head_sums(layer):
        return b["head_sums"] + layer % 2 * TOKENS * HEAD_SUMS_ROW

    last = g.add(k["llm_first_norm"], after=[early(node) for node in start], rows=tokens, input=b["t_residual"],
                 next_norm_weight=w["llm"][0]["norm1"], output=codes[0], output_scale=scales[0],
                 output_stats=stats(0), clear_stats=stats(2), clear_end_stats=b["t_end_stats"])
    for li, layer in enumerate(w["llm"]):
        norm, final = 2 * li, li == L_LAYERS - 1
        last = g.add(k["llm_qkv"], after=[early(last)], input=codes[0], input_scale=scales[0], input_stats=stats(norm),
                     eps=EPS_LANGUAGE, rope=dims["t_rope"], output=qkv, head_sums=head_sums(li),
                     clear_head_sums=head_sums(li + 1), **layer["qkv"])
        _fetch(g, k, last, whole=layer["o"]["weight"], whole_rows=L_WIDTH,
               part=layer["ffn_up"]["weight"], part_rows=2 * L_FFN, part_bytes=L_FETCHED)
        last = g.add(k["llm_attention"], after=[early(last)], keys_values=qkv, query=qkv, rows=tokens,
                     head_sums=head_sums(li), eps=EPS_LANGUAGE, query_scale=L_HEAD ** -0.5 * LOG2E,
                     output=codes[1], output_scale=scales[1])
        last = g.add(k["llm_attention_output"], after=[early(last)], input=codes[1], input_scale=scales[1],
                     residual=residual, output=codes[2], output_scale=scales[2], output_stats=stats(norm + 1),
                     clear_stats=stats(norm + 3), next_norm_weight=layer["norm2"], **layer["o"])
        _fetch(g, k, last, part=layer["ffn_down"]["weight"], part_rows=L_FFN, part_bytes=L_FETCHED)
        tensors = {"input": codes[2], "input_scale": scales[2], "output": codes[3], "weight": layer["ffn_up"]["weight"]}
        last = g.add(k["llm_ffn_up"], after=[early(last)], **tensors, **_wide(tensors), input_stats=stats(norm + 1),
                     eps=EPS_LANGUAGE, output_scale=scales[3], weight_scale=layer["ffn_up"]["weight_scale"])
        down = dict(input=codes[3], input_scale=scales[3], residual=residual, output=codes[0], output_scale=scales[0],
                    output_stats=b["t_end_stats"] if final else stats(norm + 2),
                    clear_stats=stats(norm + 2) if final else stats(norm + 4),
                    next_norm_weight=w["llm"][(li + 1) % L_LAYERS]["norm1"], partials=b["t_partials"],
                    partial_flags=b["t_partial_flags"], **layer["ffn_down"])
        if li < len(taps):
            last = g.add(k["llm_ffn_down_deepstack"], after=[early(last), taps[li]],
                         injected=(b["injected"][li], tokens), **down)
        else:
            last = g.add(k["llm_ffn_down"], after=[early(last)], **down)
    return last


def vl_self_attention(g, k: dict, b: dict, w: dict, dims: dict, start):
    """LayerNorm of the language model's output, then four layers; their
    residual (``features``) is the backbone's output."""
    codes, scales, qkv, tokens = b["t_codes"], b["t_scales"], b["t_qkv"], dims["tokens"]
    residual, layers = (b["features"], tokens), w["vlsa"]
    parts = {"partials": b["t_partials"], "partial_flags": b["t_partial_flags"]}

    def stats(norm):
        return _slot(b["s_stats"], norm, TOKENS)

    last = g.add(k["vlsa_first_norm"], after=[early(start)], rows=tokens, input=b["t_residual"],
                 input_stats=b["t_end_stats"], eps=EPS_SELF, residual=b["features"],
                 next_norm_weight=layers[0]["norm1"], output=codes[0], output_scale=scales[0], output_stats=stats(0),
                 clear_stats=stats(2), **w["vlln"])
    for li, layer in enumerate(layers):
        norm = 2 * li
        last = g.add(k["vlsa_qkv"], after=[early(last)], input=codes[0], input_scale=scales[0],
                     input_stats=stats(norm), eps=EPS_SELF, output=qkv, **layer["qkv"])
        _fetch(g, k, last, whole=layer["o"]["weight"], whole_rows=L_WIDTH,
               part=layer["ffn_up"]["weight"], part_rows=S_FFN, part_bytes=S_FETCHED)
        if li == S_LAYERS - 1:
            _fetch(g, k, last, whole=w["image_kv_weight"], whole_rows=IMAGE_KV_FETCHED)
        last = g.add(k["vlsa_attention"], after=[early(last)], keys_values=qkv, query=qkv, rows=tokens,
                     query_scale=S_HEAD ** -0.5 * LOG2E, output=codes[1], output_scale=scales[1])
        last = g.add(k["llm_attention_output"], after=[early(last)], input=codes[1], input_scale=scales[1],
                     residual=residual, output=codes[2], output_scale=scales[2], output_stats=stats(norm + 1),
                     clear_stats=stats(norm + 3), next_norm_weight=layer["norm2"], **layer["o"])
        last = g.add(k["vlsa_ffn_up"], after=[early(last)], input=codes[2], input_scale=scales[2],
                     input_stats=stats(norm + 1), eps=EPS_SELF, output=codes[3], output_scale=scales[3],
                     **layer["ffn_up"])
        down = dict(input=codes[3], input_scale=scales[3], residual=residual, **parts, **layer["ffn_down"])
        if li < S_LAYERS - 1:
            last = g.add(k["vlsa_ffn_down"], after=[early(last)], output=codes[0], output_scale=scales[0],
                         output_stats=stats(norm + 2), clear_stats=stats(norm + 4),
                         next_norm_weight=layers[li + 1]["norm1"], **down)
        else:
            last = g.add(k["vlsa_ffn_down_last"], after=[early(last)], **down)
    return last


def backbone(g, k: dict, b: dict, w: dict, dims: dict, *, embed_tokens, stream: int, pictures: "int | None" = None,
             frame: bool = False):
    """Pictures and token ids -> the backbone's features. ``pictures``: where
    two uint8 [256, 256, 3] pictures lie in page-locked host memory. ``frame``:
    the caller's pixel values (``pixel_values``, fp32) and token ids
    (``token_ids_in``) lie on the device. Neither: the ``patches`` of the call
    before. Without ``frame``, ``token_ids`` have been checked."""
    cleared = g.add(k["clear_tile_words"], words=b["v_tile_words"], count=5 * V_LAYERS * VIEWS * TILE_WORDS // 128)
    after, ids = [], []
    if frame:
        ids = [g.add(k["check_token_ids"], count=dims["tokens"], vocabulary=dims["vocabulary"],
                     placeholder=dims["placeholder"], row0=dims["image_runs"][0], row1=dims["image_runs"][1],
                     input=b["token_ids_in"], output=b["token_ids"], refused=b["refused"])]
        after = [early(g.add(k["pixel_values"], input=b["pixel_values"], output=b["patches"]))]
    if pictures is not None:
        last = copy_from_host(g, k, pictures, b["pictures"], PICTURE_BYTES)
        last = g.add(k["pixels"], after=[early(last)], pictures=b["pictures"], taps=w["pixel_taps"],
                     output=b["patches"])
        after = [early(last)]
    last = g.add(k["vit_patch_embed"], after=after, input=b["patches"], input_scale=w["patch_scales"],
                 position=w["position"], next_norm_weight=w["vit"][0]["norm1"], residual=b["v_residual"],
                 output=b["v_codes"][0], output_scale=b["v_scales"][0], output_stats=_slot(b["v_stats"], 0, PATCHES),
                 clear_stats=_slot(b["v_stats"], 2, PATCHES), clear_end_stats=b["v_end_stats"], **w["patch_embed"])
    text = g.add_captured(embed_tokens, stream=stream, after=ids)    # every row; the merger writes over the image's
    ends, taps = vision_tower(g, k, b, w, dims, last, [cleared, text])
    last = _merger(g, k, b, w, dims, ends)
    last = language_model(g, k, b, w, dims, last, taps)
    return vl_self_attention(g, k, b, w, dims, last)


# ── The action head ──────────────────────────────────────────────────────

def copy_from_host(g, k: dict, source: int, target: int, size: int):
    """``size`` bytes, rounded up to 16, from page-locked host memory."""
    count, kernel = -(-size // 16), k["copy"]
    return g.add(kernel, grid=(-(-count // kernel.block), 1, 1), count=count, input=source, output=target)


def _text_keys_values(g, k: dict, b: dict, w: dict, block: int, after: list):
    """Those of the ``block``-th cross layer that attends to text."""
    m, first = w["text_kv"], block * 2 * A_WIDTH
    return g.add(k["cross_text_kv"], after=after, input=b["text_operand"], input_sf=b["text_operand_sf"],
                 input_gs=w["text_gs"], out_features=CROSS_VALUES, scale=1.0, output=b["text_kv"] + first * 2,
                 weight=m["weight"] + first * L_WIDTH // 2, weight_sf=m["weight_sf"] + first * L_WIDTH // 16,
                 weight_gs=m["weight_gs"], bias=m["bias"] + first * 2)


def cross_keys_values(g, k: dict, b: dict, w: dict, dims: dict, features, *, image_product, stream: int) -> tuple:
    """Keys and values of the cross layers from the features (node
    ``features``): (the node of the first text layer's, that of the image
    layers'). :func:`action_step` adds the other text layers'."""
    rows = {"input": b["features"]}
    last = g.add(k["cross_text_rows"], after=[features], grid=(2 * dims["text_tokens"], 1, 1), rows=dims["text_tokens"],
                 row_index=dims["text_rows"], input_gs=w["text_gs"], output=b["text_operand"],
                 output_sf=b["text_operand_sf"], **rows)
    text = _text_keys_values(g, k, b, w, 0, [early(last)])
    last = g.add(k["cross_image_rows"], after=[features], rows=IMAGE_TOKENS, row_index=dims["image_rows"],
                 input_gs=w["image_gs"], output=b["image_operand"], output_sf=b["image_operand_sf"], **rows)
    return text, g.add_captured(image_product, stream=stream, after=[last])


def action_step(g, k: dict, b: dict, w: dict, dims: dict, *, step: int, after: tuple, text_kv=None, image_kv=None):
    """One denoising step: action encoder, 32 layers, decoder and the Euler
    step on ``actions`` in place.

    ``after``: for the first step (the node that wrote the actions, the one
    that wrote the encoded state), either None if it is not in the graph; for
    the others the last node of the step before. ``text_kv`` / ``image_kv``:
    for the first step the nodes of :func:`cross_keys_values`. It waits for
    them, and launches the other text layers' keys and values.
    """
    first = step * ACTION_NORMS
    one, residual, operand = b["one"], b["a_residual"], b["a_operand"]
    scales_apart = {"input": operand, "input_sf": operand + OPERAND_SCALES}

    def stats(norm):
        return _slot(b["a_stats"], norm, ACTION_ROWS, ACTION_STATS_SLOTS)

    def writes(norm):
        return {"output_stats": stats(norm), "clear_stats": stats(norm + 2)}

    def normed(norm, constants, row=0):
        return {"input_stats": stats(norm) + row * STATS_STRIDE, "eps": EPS_ACTION, **constants}

    def site(entry):
        return {"weight": entry["weight"], "weight_sf": entry["weight_sf"], "weight_gs": entry["weight_gs"],
                "input_gs": one}

    scale = w["scale_msa"][step]
    if step == 0:
        noise, state = after
        behind, state = [noise] if noise is not None else [], [state] if state is not None else []
    else:
        behind, state = [early(after)], []
    last = g.add(k["action_encode_in"], after=behind, rows=HORIZON, input=b["actions"], weight=w["encode_in"],
                 bias=w["encode_in_bias"][step], output=b["encoder_hidden"])
    last = g.add(k["action_encode_out"], after=[early(last), *state], rows=HORIZON, input=b["encoder_hidden"],
                 weight=w["encode_out"], bias=w["encode_out_bias"], state=b["state_features"], residual=residual,
                 output_scale=scale[0], output=operand, output_sf=operand + OPERAND_SCALES, **writes(first))
    text_kv = {0: text_kv}
    for li in range(A_LAYERS):
        before_attention, before_ffn = first + 2 * li, first + 2 * li + 1
        constants = w["attention_norm"][step][li]
        if li % 2 == 0:
            block, on_image = li // 2, li % 4 == 2
            rows = IMAGE_TOKENS if on_image else dims["text_tokens"]
            kv = b["image_kv" if on_image else "text_kv"] + block // 2 * 2 * A_WIDTH * 2
            wait = [n for n in (text_kv.get(li), image_kv if li == 2 else None) if n is not None]
            last = g.add(k["dit_cross_attention_kv64" if rows <= 64 else "dit_cross_attention_kv128"],
                         after=[early(last), *wait], rows=ACTION_ROWS, key=kv, value=kv + A_WIDTH * 2, kv_rows=rows,
                         kv_stride=CROSS_VALUES, query_scale=ACTION_QUERY_SCALE, output=b["a_attention"],
                         ffn_weight=w["ff_up"][li]["weight"], ffn_bytes=A_FETCHED_CROSS,
                         **scales_apart, **site(w["q"][block]), **normed(before_attention, constants))
        else:
            last = g.add(k["dit_self_qkv"], after=[early(last)], out_features=3 * A_WIDTH,
                         query_scale=ACTION_QUERY_SCALE, output=b["a_qkv"],
                         ffn_weight=w["ff_up"][li]["weight"], ffn_bytes=A_FETCHED_SELF,
                         **scales_apart, **site(w["qkv"][li // 2]), **normed(before_attention, constants))
            last = g.add(k["dit_self_attention"], after=[early(last)], rows=ACTION_ROWS, input=b["a_qkv"],
                         output=b["a_attention"])
        ahead = li + TEXT_KV_AHEAD
        if step == 0 and ahead % 4 == 0 and ahead < A_LAYERS:
            text_kv[ahead] = _text_keys_values(g, k, b, w, ahead // 4, [last])
        last = g.add(k["dit_attention_output"], after=[early(last)], input=b["a_attention"],
                     bias=w["o"][li]["bias"], residual=residual, output_scale=b["zeros"], output=operand,
                     **site(w["o"][li]), **writes(before_ffn))
        last = g.add(k["dit_ffn_up"], after=[early(last)], input=operand, output=b["a_ffn"],
                     **site(w["ff_up"][li]), **normed(before_ffn, w["ffn_norm"][li]))
        down = dict(after=[early(last)], input=b["a_ffn"], bias=w["ff_down"][li]["bias"],
                    residual=residual, **site(w["ff_down"][li]), **writes(before_ffn + 1))
        if li < A_LAYERS - 1:
            last = g.add(k["dit_ffn_down"], output_scale=scale[li + 1], output=operand,
                         output_sf=operand + OPERAND_SCALES, **down)
        else:
            last = g.add(k["dit_ffn_down_last"], **down)
    last = g.add(k["action_decode_in"], after=[early(last)], rows=HORIZON, input=residual + 2 * A_WIDTH,
                 weight=w["decode_in"][step], output=b["decoder_hidden"],
                 **normed(first + 2 * A_LAYERS, w["decode_in_norm"][step], row=1))
    return g.add(k["action_decode_out"], after=[early(last)], rows=HORIZON, input=b["decoder_hidden"],
                 weight=w["decode_out"], bias=w["decode_out_bias"], actions=b["actions"], dt=1.0 / dims["steps"])


# ── The whole call ───────────────────────────────────────────────────────

def policy(g, k: dict, b: dict, w: dict, dims: dict, captured: dict, *, stream: int, host: "dict | None" = None,
           frame: bool = False):
    """Observation to actions.

    Args:
        g: a :class:`~flash_rt.runtime.kernel_graph.KernelGraph` (or
            ``StreamLaunches``).
        k: :func:`load_kernels`.
        b, w: addresses of the buffers and weights
            (``frontends/torch/_groot_n17_fused_weights.py``).
        dims: ``tokens``, ``text_tokens``, ``image_runs`` (first rows of the
            two runs of 64 image tokens), ``steps``; addresses of what the
            prompt's layout fixes: ``t_rope``, ``text_rows``, ``image_rows``;
            ``vocabulary`` and ``placeholder``, the id at the image positions.
        captured: launches of ``flash_rt_kernels``, ``f(stream)`` each:
            ``embed_tokens``, ``encode_state``, ``image_kv``.
        host: addresses in page-locked host memory: ``pictures``, ``state``,
            ``noise`` (both BF16), ``actions`` and ``done`` (a 32-bit word set
            to 1 behind them, 2 if the token ids had been refused). None: the
            state (``state_in``, fp32) and the noise (in ``actions``, BF16) are
            on the device and the actions stay there (``actions_out``, fp32;
            NaN if the token ids had been refused).
        frame: without ``host``: see :func:`backbone`.
    """
    last = backbone(g, k, b, w, dims, embed_tokens=captured["embed_tokens"], stream=stream,
                    pictures=host["pictures"] if host else None, frame=frame)
    text_kv, image_kv = cross_keys_values(g, k, b, w, dims, last, image_product=captured["image_kv"], stream=stream)
    if host:
        state = copy_from_host(g, k, host["state"], b["state"], STATE_BYTES)
        noise = copy_from_host(g, k, host["noise"], b["actions"], ACTION_BYTES)
    else:
        state = g.add(k["state_to_bf16"], count=ACTION_VALUES, input=b["state_in"], output=b["state"])
        noise = None
    state = g.add_captured(captured["encode_state"], stream=stream, after=[state])
    last = action_step(g, k, b, w, dims, step=0, after=(noise, state), text_kv=text_kv, image_kv=image_kv)
    for step in range(1, dims["steps"]):
        last = action_step(g, k, b, w, dims, step=step, after=last)
    if host:
        return g.add(k["actions_to_host"], after=[last], count=ACTION_BYTES // 16, input=b["actions"],
                     output=host["actions"], refused=b["refused"], done=host["done"])
    return g.add(k["actions_to_fp32"], after=[last], count=HORIZON * ACTION_VALUES // 4, input=b["actions"],
                 refused=b["refused"], output=b["actions_out"])
