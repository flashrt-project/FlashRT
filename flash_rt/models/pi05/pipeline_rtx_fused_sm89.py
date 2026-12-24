"""Pi0.5 from camera pictures to actions as one graph of fused kernels (RTX SM89).

The other RTX pipelines run a layer as a series of launches: a GEMM, then kernels that normalize, rotate, activate and
quantize the next operand. Here a kernel holds a product with what precedes and follows it:

    vision, 27 layers     norm + QKV | attention | O + residual | norm + FFN up + GELU | FFN down + residual
    language, 18 layers   norm + QKV + rotary | attention | O + residual | norm + gate, up + GELU(gate) x up |
                          FFN down + residual; of the last layer only the keys and values
    action, 18 layers     all layers of all denoising steps in one launch, whose blocks stay and hand each other
                          their results through device memory

Precision. Vision and language run on INT8: weights with one scale per output, operands with one scale per row and 64
(in front of the language model's FFN 256) columns, measured by the kernel that writes the operand, so nothing is
calibrated; queries, keys and values one for 16 rows. The residuals are FP16. The action expert's weights are INT4: every 32 inputs of an output share a whole
number 1 .. 17, an output one FP32 scale; the products multiply INT8 (code times number). Its residual is FP32.

Norms are applied behind the products, from row statistics that the kernel which writes the residual adds up, as
:mod:`flash_rt.models.groot_n17.pipeline_rtx_fused` explains.

Weights are read from device memory at about the rate the products consume them. The vision kernels send for the
weights of a launch two places further on, the action expert's spare blocks for those its layers will read.

The kernels are in ``csrc/kernels/pi05/sm89`` (and ``copy``, ``actions_to_host`` in ``csrc/kernels/groot_n17/sm89``),
built with ``-DFLASHRT_ENABLE_FUSED_SM89=ON``. They are made for one sample of two 224 x 224 pictures, prompts of up to
64 tokens and 10 actions (:func:`check_shapes`).
"""

from __future__ import annotations

import math

VIEWS, SIDE, PATCH = 2, 224, 14
PATCHES = VIEWS * (SIDE // PATCH) ** 2                                  # of both pictures: the prefix's first rows
PICTURE_BYTES = VIEWS * SIDE * SIDE * 3
V_WIDTH, V_HEADS, V_HEAD, V_FFN, V_LAYERS = 1152, 16, 72, 4304, 27
V_FFN_COLUMNS = 4352                                                    # the FFN's, filled up to whole tiles
L_WIDTH, L_HEADS, L_HEAD, L_FFN, L_LAYERS = 2048, 8, 256, 16384, 18     # one head of keys and values
A_WIDTH, A_FFN, A_LAYERS = 1024, 4096, 18                               # heads as the language model's
HORIZON, ACTION_VALUES = 10, 32
ACTION_BYTES = HORIZON * ACTION_VALUES * 4                              # fp32
MAX_TEXT = 64
EPS_VISION, EPS_LANGUAGE = 1e-6, 1e-6
LOG2E = math.log2(math.e)
STATS_STRIDE = 128                                                      # bytes of a row's statistics
V_STATS_SLOTS, L_STATS_SLOTS = 5, 4                                     # norms whose statistics lie side by side
V_PARTIALS, L_PARTIALS = 4, 4                                           # blocks with sums of the same outputs, at most
SCALE_CELLS = 48                                                        # scales of a head's keys (16 share one)

# Of pi05_sm89_action.cuh: bytes the action expert works in, those of a layer's weights, a layer's constants (fp32)
ACTION_MEMORY, ACTION_LAYER_BYTES, ACTION_CONSTANTS = 888448, 9191424, 25600
# How far ahead of their use the action expert's weights are sent for, in lines of 128 bytes (the L2 cache has 72 MB),
# and how often a block sends (cycles)
SEND_WINDOW, SEND_PERIOD = 60000, 760
VISION_AHEAD = 2                                                        # products

# Launch shape of every kernel: grid, threads per block, bytes of shared memory
KERNELS = {
    "copy": ((1, 1, 1), 256, 0),                                        # grid: by the bytes to copy
    "actions_to_host": ((1, 1, 1), 256, 0),
    "vision_patches": ((128, 1, 1), 256, 0),
    "vision_patch_embed": ((128, 1, 1), 128, 46080),
    "vision_qkv": ((128, 1, 1), 384, 75520),
    "vision_attention": ((128, 1, 1), 128, 44288),
    "vision_attention_output": ((128, 1, 1), 128, 46080),
    "vision_ffn_up": ((128, 1, 1), 256, 71424),
    "vision_ffn_down": ((128, 1, 1), 256, 82816),
    "vision_project": ((128, 1, 1), 256, 51840),
    "prefix_in": ((128, 1, 1), 256, 4864),
    "language_attention_9": ((11, 8, 1), 384, 98560),                   # grid: by the rows
    "action_prepare": ((8, 1, 1), 32, 0),
    "action_steps": ((128, 1, 1), 384, 99456),
    # The language model's products, on three tiles of 176 rows or four of 144
    "language_qkv_11": ((120, 1, 1), 256, 78208),                       # grid: a third of it for keys and values alone
    "language_attention_output_11": ((128, 1, 1), 256, 65408),
    "language_ffn_up_11": ((128, 1, 1), 256, 92288),
    "language_ffn_down_11": ((128, 1, 1), 256, 81792),
    "language_qkv_9": ((160, 1, 1), 256, 67072),
    "language_attention_output_9": ((128, 1, 1), 256, 56576),
    "language_ffn_up_9": ((128, 1, 1), 256, 81536),
    "language_ffn_down_9": ((128, 1, 1), 256, 72960),
}
BUILD = "a flash_rt_kernels built with -DGPU_ARCH=89 -DFLASHRT_ENABLE_FUSED_SM89=ON"


def load_kernels() -> dict:
    """{name: kernel} of :data:`KERNELS`, in the current CUDA context."""
    from flash_rt import flash_rt_kernels as fvk
    from flash_rt.runtime.kernel_launch import load_kernel
    registered = fvk.fused_sm89_kernels() if hasattr(fvk, "fused_sm89_kernels") else {}
    missing = KERNELS.keys() - registered.keys()
    if missing:
        raise RuntimeError(f"the fused Pi0.5 pipeline needs {BUILD}; this one has no {', '.join(sorted(missing))}")
    return {name: load_kernel(name, *registered[name], handle=fvk.fused_sm89_kernel_handle, grid=grid, block=block,
                              shared_bytes=shared)
            for name, (grid, block, shared) in KERNELS.items()}


def check_shapes(*, views=None, text_tokens=None, horizon=None) -> None:
    """Refuse what the kernels are not made for, before anything is launched."""
    if views is not None and views != VIEWS:
        raise ValueError(f"the fused Pi0.5 pipeline takes {VIEWS} pictures, got {views}")
    if text_tokens is not None and not 0 < text_tokens <= MAX_TEXT:
        raise ValueError(f"the fused Pi0.5 pipeline takes prompts of 1 to {MAX_TEXT} tokens, got {text_tokens}")
    if horizon is not None and horizon != HORIZON:
        raise ValueError(f"the fused Pi0.5 pipeline is made for {HORIZON} actions, got {horizon}")


def language_tiles(text_tokens: int) -> tuple:
    """(cells of 16 rows in a tile of the language model's products, tiles) for a prompt."""
    return (11, 3) if PATCHES + text_tokens <= 3 * 11 * 16 else (9, 4)


def _tag(use: int) -> int:
    """What the ``use``-th launch of a graph that leaves results in a buffer marks them with, for those that wait for
    them: another one than the launch before it, also when that was the last one of the call before."""
    return 2 if use == 0 else (use + 1) % 2


def copy_from_host(g, k: dict, source: int, target: int, size: int, after=()):
    """``size`` bytes, rounded up to 16, from page-locked host memory."""
    count, kernel = -(-size // 16), k["copy"]
    return g.add(kernel, after=after, grid=(-(-count // kernel.block), 1, 1), count=count, input=source, output=target)


def vision_tower(g, k: dict, b: dict, w: dict, *, output: int, after=()):
    """Pictures (``pictures``, uint8 on the device) -> the prefix's image rows, FP16 at ``output``."""
    products = [layer[name] for layer in w["layers"] for name in ("qkv", "o", "up", "down")] + [w["project"]]
    products = iter([(p, products[i + VISION_AHEAD] if i + VISION_AHEAD < len(products) else None)
                     for i, p in enumerate(products)])

    def stats(norm):                         # who writes one norm's statistics clears those of the one after the next
        return b["v_stats"] + norm % V_STATS_SLOTS * PATCHES * STATS_STRIDE

    def product():                           # the next one, and the weights to send for
        this, then = next(products)
        arguments = {name: value for name, value in this.items() if name != "lines"}
        return dict(arguments, ahead=then["weight"] if then else 0, ahead_lines=then["lines"] if then else 0)

    def reads(name):
        return {"input": b[f"v_{name}"], "input_scale": b[f"v_{name}_scales"]}

    def writes(name):
        return {"output": b[f"v_{name}"], "output_scale": b[f"v_{name}_scales"]}

    layers = w["layers"]
    last = g.add(k["vision_patches"], after=after, pictures=b["pictures"], output=b["patches"])
    last = g.add(k["vision_patch_embed"], after=[last], input=b["patches"], **w["patch_embed"],
                 ahead=layers[0]["qkv"]["weight"], ahead_lines=layers[0]["qkv"]["lines"], residual=b["v_residual"],
                 next_norm_weight=layers[0]["norm1"], **writes("normed1"), tails=b["v_tails_o"], tag=_tag(0),
                 output_stats=stats(0), clear_stats=stats(2))
    for i, layer in enumerate(layers):
        last = g.add(k["vision_qkv"], after=[last], **reads("normed1"), **product(), input_stats=stats(2 * i),
                     eps=EPS_VISION, output=b["v_query_key"], values=b["v_values"], scales=b["v_attention_scales"])
        last = g.add(k["vision_attention"], after=[last], query_key=b["v_query_key"], value=b["v_values"],
                     scales=b["v_attention_scales"], query_scale=LOG2E / math.sqrt(V_HEAD), **writes("attended"),
                     tails=b["v_tails_attention"], tag=_tag(i))
        last = g.add(k["vision_attention_output"], after=[last], **reads("attended"), **product(),
                     residual=b["v_residual"], next_norm_weight=layer["norm2"], **writes("normed2"),
                     tails=b["v_tails_o"], tag=_tag(i + 1), output_stats=stats(2 * i + 1), clear_stats=stats(2 * i + 3))
        last = g.add(k["vision_ffn_up"], after=[last], **reads("normed2"), **product(), input_stats=stats(2 * i + 1),
                     eps=EPS_VISION, **writes("hidden"), tails=b["v_tails_up"], tag=_tag(i))
        last = g.add(k["vision_ffn_down"], after=[last], **reads("hidden"), **product(), residual=b["v_residual"],
                     next_norm_weight=layers[i + 1]["norm1"] if i + 1 < len(layers) else w["end_norm"],
                     **writes("normed1"), partials=b["v_partials"], tails=b["v_tails_down"], tag=_tag(i),
                     output_stats=stats(2 * i + 2), clear_stats=stats(2 * i + 4))
    return g.add(k["vision_project"], after=[last], **reads("normed1"), **product(), input_stats=stats(2 * len(layers)),
                 eps=EPS_VISION, output=output)


def language_model(g, k: dict, b: dict, w: list, *, text_tokens: int, rope: int, after=()):
    """The prefix (``prefix``, FP16) -> every layer's keys and values. ``b``: a :func:`language_tiles` layout's."""
    cells, tiles = language_tiles(text_tokens)
    rows = tiles * cells * 16                                           # with those that fill up the last tile
    qkv, o, up, down = (k[f"language_{name}_{cells}"] for name in ("qkv", "attention_output", "ffn_up", "ffn_down"))

    def stats(norm):
        return b["l_stats"] + norm % L_STATS_SLOTS * rows * STATS_STRIDE

    last = g.add(k["prefix_in"], after=after, cells=tiles * cells, rows=b["prefix"], residual=b["l_residual"],
                 next_norm_weight=w[0]["norm1"], output=b["l_normed1"], output_scale=b["l_normed1_scales"],
                 next_row_cells=cells, output_stats=stats(0), clear_stats=stats(2), clear_more=stats(1))
    for i, layer in enumerate(w):
        end = i == len(w) - 1                                # its queries, and what they lead to, nobody reads
        heads = {"query": b["l_query"], "key": b["key"] + i * b["key_bytes"],
                 "value": b["value"] + i * b["value_bytes"], "query_scale": b["l_query_scales"],
                 "key_scale": b["key_scale"] + i * 4 * SCALE_CELLS * 4,
                 "value_scale": b["value_scale"] + i * 4 * SCALE_CELLS * 4}
        last = g.add(qkv, after=[last], grid=((8 if end else 40) * tiles, 1, 1), row_tiles=tiles,
                     first_tile=32 if end else 0, input=b["l_normed1"], input_scale=b["l_normed1_scales"],
                     input_stats=stats(2 * i), eps=EPS_LANGUAGE, rope=rope, **layer["qkv"], **heads)
        if end:
            return last
        last = g.add(k["language_attention_9"], after=[last], grid=(tiles * cells // 3, L_HEADS, 1), rows=rows,
                     key_rows=PATCHES + text_tokens, **heads, output_weight=layer["o_weight"], output=b["l_attended"],
                     output_scale=b["l_attended_scales"], next_row_cells=cells)
        last = g.add(o, after=[last], row_tiles=tiles, input=b["l_attended"], input_scale=b["l_attended_scales"],
                     **layer["o"], partials=b["l_partials_o"], tag=_tag(i), residual=b["l_residual"],
                     next_norm_weight=layer["norm2"], output=b["l_normed2"], output_scale=b["l_normed2_scales"],
                     output_stats=stats(2 * i + 1), clear_stats=stats(2 * i + 3))
        last = g.add(up, after=[last], row_tiles=tiles, input=b["l_normed2"], input_scale=b["l_normed2_scales"],
                     **layer["up"], input_stats=stats(2 * i + 1), eps=EPS_LANGUAGE, output=b["l_hidden"],
                     output_scale=b["l_hidden_scales"])
        last = g.add(down, after=[last], row_tiles=tiles, input=b["l_hidden"], input_scale=b["l_hidden_scales"],
                     **layer["down"], partials=b["l_partials_down"], tag=_tag(i), residual=b["l_residual"],
                     next_norm_weight=w[i + 1]["norm1"], output=b["l_normed1"], output_scale=b["l_normed1_scales"],
                     next_row_cells=cells, output_stats=stats(2 * i + 2), clear_stats=stats(2 * i + 4))
    return last


def action_expert(g, k: dict, b: dict, w: dict, *, text_tokens: int, rope: int, steps: int, after=(), prepare_after=()):
    """Keys, values and ``noise`` -> ``actions`` (fp32), all denoising steps."""
    cells, tiles = language_tiles(text_tokens)
    ready = g.add(k["action_prepare"], after=prepare_after, memory=b["action_memory"])
    return g.add(k["action_steps"], after=[ready, *after], **w, rope=rope, key=b["key"], value=b["value"],
                 key_scale=b["key_scale"], value_scale=b["value_scale"], key_bytes=b["key_bytes"],
                 value_bytes=b["value_bytes"], key_rows=tiles * cells * 16, rows=PATCHES + text_tokens,
                 noise=b["noise"], actions=b["actions"], memory=b["action_memory"], steps=steps,
                 window=SEND_WINDOW, period=SEND_PERIOD)


def policy(g, k: dict, b: dict, w: dict, *, text_tokens: int, steps: int, host: "dict | None" = None):
    """Pictures and noise to actions, for prompts of ``text_tokens`` tokens whose rows lie behind the pictures' in
    ``prefix``. ``host``: where ``pictures``, ``noise``, ``actions`` (fp32) and the word ``done`` lie in page-locked
    host memory; without it pictures and noise are on the device, and so are the actions."""
    pictures, noise = [], []
    if host:
        pictures = [copy_from_host(g, k, host["pictures"], b["pictures"], PICTURE_BYTES)]
        noise = [copy_from_host(g, k, host["noise"], b["noise"], ACTION_BYTES)]
    last = vision_tower(g, k, b, w["vision"], output=b["prefix"], after=pictures)
    last = language_model(g, k, b, w["language"], text_tokens=text_tokens, rope=w["rope"], after=[last])
    last = action_expert(g, k, b, w["action"], text_tokens=text_tokens, rope=w["rope"], steps=steps,
                         after=[last, *noise], prepare_after=noise)
    if host:
        last = g.add(k["actions_to_host"], after=[last], count=ACTION_BYTES // 16, output=host["actions"],
                     input=b["actions"], refused=b["refused"], done=host["done"])
    return last
