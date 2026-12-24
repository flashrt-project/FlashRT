"""GR00T N1.7 from camera pictures to actions as one graph of fused kernels (RTX SM89).

The layers are cut into the same launches as in :mod:`pipeline_rtx_fused` (SM120),
which explains the fusion, the norms applied behind their products and the
precisions: INT8 products with block-scaled operands in the backbone. What
differs follows from the device. There are no early starts, so a launch begins
when the one before it has ended, and what overlaps does so as nodes beside each
other: the two pictures' chains through the vision tower, each on half of the
multiprocessors, and the four mergers.

The kernels are in ``csrc/kernels/groot_n17/sm89``, built with ``-DFLASHRT_ENABLE_FUSED_SM89=ON``.
"""

from __future__ import annotations

from flash_rt.models.groot_n17.pipeline_rtx_fused import (
    A_FFN, A_LAYERS, A_WIDTH, ACTION_ROWS, ACTION_VALUES, CROSS_VALUES, EPS_LANGUAGE, EPS_SELF, EPS_VISION, HORIZON,
    IMAGE_TOKENS, L_FFN, L_HEAD, L_HEADS, L_KV_HEADS, L_LAYERS, L_WIDTH, LOG2E, MAX_TEXT, MERGED, PATCH_VALUES,
    PATCHES, PICTURE_BYTES, S_FFN, S_HEAD, S_LAYERS, SIDE, STATS_SLOTS, STATS_STRIDE, TAPS, TOKENS, V_FFN, V_HEAD,
    V_LAYERS, V_WIDTH, VIEWS)

VIEW_PATCHES = PATCHES // VIEWS
HEAD_SUMS = (L_HEADS + L_KV_HEADS) * TOKENS * 8  # bytes of a layer's
# The action head's products: how many inputs of an output share an FP32 scale, by layer (attending to the backbone, to
# itself) and product (queries or queries, keys and values; attention output; FFN up; FFN down)
A_PARTS = ((192, 192, 768, 768), (768, 192, 768, 768))
# Of groot_n17_sm89_action.cu: lines of 128 bytes its layers' weights take; bytes a step works in
WEIGHT_LINES, ACTION_MEMORY = 28495872 // 128 * (A_LAYERS // 2), 4138240
# How far the weights are sent for ahead of their use, in lines (the L2 cache has 72 MB): by the INT8 products, by the
# action head; how often a block of the latter does (cycles)
SENT_AHEAD, ACTION_AHEAD, SEND_PERIOD = 6 * 7812, 24 * 7812, 390
ACTION_BYTES = HORIZON * ACTION_VALUES * 4                              # fp32

# Launch shape of every kernel: grid, threads per block, bytes of shared memory. The vision layers' and `tap_norm`'s are
# a picture's.
KERNELS = {
    "copy": ((1, 1, 1), 256, 0),                                        # grid: by the bytes to copy
    "actions_to_host": ((1, 1, 1), 256, 0),
    "actions_out": ((6, 1, 1), 256, 0),
    "pixels": ((128, 1, 1), 256, 0),
    "pixel_values": ((384, 1, 1), 256, 0),
    "check_token_ids": ((1, 1, 1), 256, 0),
    "embed_tokens": ((TOKENS, 1, 1), 256, 0),
    "vit_patch_embed": ((16, 8, 1), 288, 60288),
    "vit_qkv": ((16, 4, 1), 416, 69504),
    "vit_attention": ((4, 16, 1), 128, 38144),
    "vit_attention_output": ((16, 4, 1), 288, 60288),
    "vit_ffn_up": ((32, 2, 1), 544, 70272),
    "vit_ffn_down": ((16, 2, 2), 288, 86912),
    "tap_norm": ((64, 1, 1), 512, 0),
    "merger_norm": ((64, 1, 1), 512, 0),
    "merger_fc1": ((32, 1, 1), 288, 70272),
    "merger_fc2": ((32, 1, 1), 288, 78720),
    "llm_first_norm": ((160, 1, 1), 256, 0),
    "llm_qkv": ((64, 2, 1), 352, 77824),
    "llm_attention": ((10, 16, 1), 128, 87296),
    "llm_attention_output": ((32, 1, 4), 352, 67200),
    "llm_ffn_up": ((64, 2, 1), 288, 64256),
    "llm_ffn_down": ((32, 1, 4), 352, 69760),
    "llm_ffn_down_deepstack": ((32, 1, 4), 352, 74880),
    "vlsa_first_norm": ((160, 1, 1), 256, 0),
    "vlsa_qkv": ((64, 2, 1), 160, 71424),
    "vlsa_attention": ((5, 32, 1), 64, 45056),
    "vlsa_ffn_up": ((64, 2, 1), 352, 57088),
    "vlsa_ffn_down": ((32, 1, 4), 352, 67200),
    "vlsa_ffn_down_last": ((32, 1, 4), 352, 67200),
    "cross_rows": ((MAX_TEXT, 1, 1), 256, 0),                           # grid: by the rows
    "cross_text_kv": ((256, 1, 1), 160, 67712),
    "cross_image_kv": ((256, 1, 1), 288, 91008),
    "state_encode_in": ((16, 1, 1), 256, 9216),
    "state_encode_out": ((48, 1, 1), 256, 37632),
    "action_encode_in": ((24, 1, 3), 256, 9216),
    "action_encode_out": ((24, 1, 3), 512, 66816),
    "action_step": ((128, 1, 1), 384, 100144),
    "action_decode_in": ((32, 1, 3), 256, 54016),
    "action_decode_out": ((5, 1, 3), 256, 37632),
}
BUILD = "a flash_rt_kernels built with -DGPU_ARCH=89 -DFLASHRT_ENABLE_FUSED_SM89=ON"


def load_kernels() -> dict:
    """{name: kernel} of :data:`KERNELS`, in the current CUDA context."""
    from flash_rt import flash_rt_kernels as fvk
    from flash_rt.runtime.kernel_launch import load_kernel
    registered = fvk.fused_sm89_kernels() if hasattr(fvk, "fused_sm89_kernels") else {}
    missing = KERNELS.keys() - registered.keys()
    if missing:
        raise RuntimeError(f"the fused GR00T N1.7 pipeline needs {BUILD}; this one has no {', '.join(sorted(missing))}")
    return {name: load_kernel(name, *registered[name], handle=fvk.fused_sm89_kernel_handle, grid=grid, block=block,
                              shared_bytes=shared)
            for name, (grid, block, shared) in KERNELS.items()}


# In which order the INT8 products read their weights: columns of a tile, inputs of a stage, blocks that share out the
# inputs
WEIGHT_ORDER = {
    "patch_embed": (64, 128, 1),
    "vit": {"qkv": (192, 64, 1), "o": (64, 128, 1), "ffn_up": (128, 64, 1), "ffn_down": (64, 128, 2)},
    "fc1": (128, 64, 1), "fc2": (64, 128, 1), "kv": (96, 128, 1),
    "llm": {"qkv": (64, 128, 1), "o": (64, 64, 4), "ffn_up": (192, 64, 1), "ffn_down": (64, 64, 4)},
    "vlsa": {"qkv": (96, 128, 1), "o": (64, 64, 4), "ffn_up": (128, 64, 1), "ffn_down": (64, 64, 4)},
}


class _Turns:
    """The tag of the partial sums of a buffer's launches: 1, 0, 1, .. A graph has an even number of them, so that the
    first one of the next call finds the other tag."""

    def __init__(self, address: int):
        self.address, self.launches = address, 0

    def next(self) -> dict:
        self.launches += 1
        return {"partials": self.address, "bit": self.launches % 2}


def _slot(base: int, norm: int, rows: int) -> int:
    """Where a norm's row statistics lie. Norms take turns; who writes one norm's also clears those of the norm after
    the next one."""
    return base + norm % STATS_SLOTS * rows * STATS_STRIDE


def vision_tower(g, k: dict, b: dict, w: dict, start: list) -> tuple:
    """24 layers on the operand the patch embedding (nodes ``start``) left: a chain of launches per picture, side by
    side. Returns (the chains' last nodes, those of the three DeepStack mergers' norms)."""
    ends, norms = [None] * VIEWS, [[] for _ in TAPS]

    def chain(view, last):
        first = view * VIEW_PATCHES   # the picture's rows of every buffer
        codes = [at + first * width for at, width in zip(b["v_codes"], (V_WIDTH, V_WIDTH, V_WIDTH, V_FFN))]
        scales = [at + first * 4 for at in b["v_scales"]]
        residual, end_stats = b["v_residual"] + first * V_WIDTH * 2, b["v_end_stats"] + first * STATS_STRIDE
        qkv, qkv_scale = b["v_qkv"] + first * 2 * V_WIDTH, b["v_qkv_scales"] + first // 16 * 4
        values = b["v_values"] + first
        partials, held = _Turns(b["v_partials"][view]), []
        once = {} if view == 0 else {"ahead_lines": 0}      # the pictures' launches read the same weights

        def stats(norm):
            return _slot(b["v_stats"], norm, PATCHES) + first * STATS_STRIDE

        for li, layer in enumerate(w["vit"]):
            norm, final = 2 * li, li == V_LAYERS - 1
            last = [g.add(k["vit_qkv"], after=last, input=codes[0], input_scale=scales[0], input_stats=stats(norm),
                          eps=EPS_VISION, rope=w["vit_rope"], output=qkv, values=values, output_scale=qkv_scale,
                          **(layer["qkv"] | once))]
            yield
            last = [g.add(k["vit_attention"], after=last, query=qkv, key=qkv, value=values, input_scale=qkv_scale,
                          query_scale=V_HEAD ** -0.5 * LOG2E, output=codes[1], output_scale=scales[1])]
            yield
            # The residual a merger reads is written again here: behind that merger's norm.
            last = [g.add(k["vit_attention_output"], after=last + held, input=codes[1], input_scale=scales[1],
                          residual=residual, output=codes[2], output_scale=scales[2], output_stats=stats(norm + 1),
                          clear_stats=stats(norm + 3), next_norm_weight=layer["norm2"], **(layer["o"] | once))]
            yield
            last = [g.add(k["vit_ffn_up"], after=last, input=codes[2], input_scale=scales[2], output=codes[3],
                          output_scale=scales[3], input_stats=stats(norm + 1), eps=EPS_VISION,
                          **(layer["ffn_up"] | once))]
            yield
            last = [g.add(k["vit_ffn_down"], after=last, input=codes[3], input_scale=scales[3], residual=residual,
                          output=codes[0], output_scale=scales[0],
                          output_stats=end_stats if final else stats(norm + 2),    # behind the last only these are used
                          clear_stats=stats(norm + 2) if final else stats(norm + 4),
                          next_norm_weight=w["vit"][(li + 1) % V_LAYERS]["norm1"], **partials.next(),
                          **(layer["ffn_down"] | once))]
            held = []
            if li in TAPS:
                t, row = TAPS.index(li), first // 4
                own = b["mergers"][t]
                held = [g.add(k["tap_norm"], after=last, residual=residual, input_stats=stats(norm + 2), eps=EPS_VISION,
                              output=own["codes"][0] + row * MERGED, output_scale=own["scales"][0] + row * 4,
                              **w["mergers"][t]["norm"])]
                norms[t] += held
            ends[view] = last
            yield

    for _ in zip(*[chain(view, list(start)) for view in range(VIEWS)]):
        pass
    return ends, norms


def mergers(g, k: dict, b: dict, w: dict, dims: dict, ends: list, norms: list, after: list) -> list:
    """2 x 2 patches -> rows of the language model, of the three DeepStack mergers and the one behind the last layer:
    norm, fc1 + GELU, fc2 into the image rows of what a language layer adds, and of the model's input (behind ``after``,
    which write all of its rows). Returns the last nodes, in that order."""
    last, own = [], b["mergers"][len(TAPS)]
    for view, end in enumerate(ends):
        first = view * VIEW_PATCHES
        last.append(g.add(k["merger_norm"], after=end, residual=b["v_residual"] + first * V_WIDTH * 2,
                          input_stats=b["v_end_stats"] + first * STATS_STRIDE, eps=EPS_VISION,
                          output=own["codes"][0] + first // 4 * MERGED, output_scale=own["scales"][0] + first // 4 * 4,
                          **w["mergers"][len(TAPS)]["norm"]))
    # The four side by side have a block for every multiprocessor.
    fc1 = [g.add(k["merger_fc1"], after=last + [n for of in norms for n in of], input=own["codes"][0],
                 input_scale=own["scales"][0], output=own["codes"][1], output_scale=own["scales"][1], **m["fc1"])
           for own, m in zip(b["mergers"], w["mergers"])]
    row0, row1 = dims["image_runs"]
    outputs = [*b["injected"], b["t_residual"]]
    return [g.add(k["merger_fc2"], after=fc1 + (after if output == b["t_residual"] else []), input=own["codes"][1],
                  input_scale=own["scales"][1], output=output, row0=row0, row1=row1, **m["fc2"])
            for own, m, output in zip(b["mergers"], w["mergers"], outputs)]


def language_model(g, k: dict, b: dict, w: dict, dims: dict, merged: list, partials: _Turns):
    """16 layers on the token rows; the first three add a DeepStack merger's rows. ``merged``: the mergers' nodes."""
    codes, scales, qkv, tokens = b["t_codes"], b["t_scales"], b["t_qkv"], dims["tokens"]
    residual = b["t_residual"]

    def stats(norm):
        return _slot(b["t_stats"], norm, TOKENS)

    def head_sums(layer):
        return b["head_sums"] + layer % 2 * HEAD_SUMS

    last = g.add(k["llm_first_norm"], after=merged, rows=tokens, input=residual, next_norm_weight=w["llm"][0]["norm1"],
                 output=codes[0], output_scale=scales[0], output_stats=stats(0), clear_stats=stats(2),
                 clear_end_stats=b["t_end_stats"])
    for li, layer in enumerate(w["llm"]):
        norm, final = 2 * li, li == L_LAYERS - 1
        last = g.add(k["llm_qkv"], after=[last], input=codes[0], input_scale=scales[0], input_stats=stats(norm),
                     eps=EPS_LANGUAGE, rope=dims["t_rope"], output=qkv, head_sums=head_sums(li),
                     clear_head_sums=head_sums(li + 1), **layer["qkv"])
        last = g.add(k["llm_attention"], after=[last], qkv=qkv, rows=tokens, head_sums=head_sums(li), eps=EPS_LANGUAGE,
                     query_scale=L_HEAD ** -0.5 * LOG2E, output=codes[1], output_scale=scales[1])
        last = g.add(k["llm_attention_output"], after=[last], input=codes[1], input_scale=scales[1], residual=residual,
                     rows=tokens, output=codes[2], output_scale=scales[2], output_stats=stats(norm + 1),
                     clear_stats=stats(norm + 3), next_norm_weight=layer["norm2"], **partials.next(), **layer["o"])
        last = g.add(k["llm_ffn_up"], after=[last], input=codes[2], input_scale=scales[2], input_stats=stats(norm + 1),
                     eps=EPS_LANGUAGE, output=codes[3], output_scale=scales[3], **layer["ffn_up"])
        injected = {"injected": b["injected"][li]} if li < len(TAPS) else {}
        last = g.add(k["llm_ffn_down_deepstack" if injected else "llm_ffn_down"], after=[last], input=codes[3],
                     input_scale=scales[3], residual=residual, rows=tokens, output=codes[0], output_scale=scales[0],
                     output_stats=b["t_end_stats"] if final else stats(norm + 2),
                     clear_stats=stats(norm + 2) if final else stats(norm + 4),
                     next_norm_weight=w["llm"][(li + 1) % L_LAYERS]["norm1"], **injected, **partials.next(),
                     **layer["ffn_down"])
    return last


def vl_self_attention(g, k: dict, b: dict, w: dict, dims: dict, start, partials: _Turns):
    """LayerNorm of the language model's output, then four layers; their residual (``features``) is the backbone's
    output."""
    codes, scales, qkv, tokens = b["t_codes"], b["t_scales"], b["t_qkv"], dims["tokens"]
    residual, layers = b["features"], w["vlsa"]

    def stats(norm):
        return _slot(b["s_stats"], norm, TOKENS)

    last = g.add(k["vlsa_first_norm"], after=[start], rows=tokens, input=b["t_residual"], input_stats=b["t_end_stats"],
                 eps=EPS_SELF, residual=residual, next_norm_weight=layers[0]["norm1"], output=codes[0],
                 output_scale=scales[0], output_stats=stats(0), clear_stats=stats(2), **w["vlln"])
    for li, layer in enumerate(layers):
        norm = 2 * li
        last = g.add(k["vlsa_qkv"], after=[last], input=codes[0], input_scale=scales[0], input_stats=stats(norm),
                     eps=EPS_SELF, output=qkv, **layer["qkv"])
        last = g.add(k["vlsa_attention"], after=[last], qkv=qkv, rows=tokens, query_scale=S_HEAD ** -0.5 * LOG2E,
                     output=codes[1], output_scale=scales[1])
        last = g.add(k["llm_attention_output"], after=[last], input=codes[1], input_scale=scales[1], residual=residual,
                     rows=tokens, output=codes[2], output_scale=scales[2], output_stats=stats(norm + 1),
                     clear_stats=stats(norm + 3), next_norm_weight=layer["norm2"], **partials.next(), **layer["o"])
        last = g.add(k["vlsa_ffn_up"], after=[last], input=codes[2], input_scale=scales[2], input_stats=stats(norm + 1),
                     eps=EPS_SELF, output=codes[3], output_scale=scales[3], **layer["ffn_up"])
        down = dict(after=[last], input=codes[3], input_scale=scales[3], residual=residual, rows=tokens,
                    **partials.next(), **layer["ffn_down"])
        if li < S_LAYERS - 1:
            last = g.add(k["vlsa_ffn_down"], output=codes[0], output_scale=scales[0], output_stats=stats(norm + 2),
                         clear_stats=stats(norm + 4), next_norm_weight=layers[li + 1]["norm1"], **down)
        else:
            last = g.add(k["vlsa_ffn_down_last"], **down)
    return last


def backbone(g, k: dict, b: dict, w: dict, dims: dict, *, pictures: "int | None" = None, frame: bool = False):
    """Pictures and token ids -> the backbone's features. ``pictures``: where two uint8 [256, 256, 3] pictures lie in
    page-locked host memory. ``frame``: the caller's pixel values (``pixel_values``, fp32) and token ids
    (``token_ids_in``) lie on the device. Neither: the ``patches`` of the call before. Without ``frame``, ``token_ids``
    have been checked."""
    after, ids = [], []
    if frame:
        ids = [g.add(k["check_token_ids"], count=dims["tokens"], vocabulary=dims["vocabulary"],
                     placeholder=dims["placeholder"], row0=dims["image_runs"][0], row1=dims["image_runs"][1],
                     input=b["token_ids_in"], output=b["token_ids"], refused=b["refused"])]
        after = [g.add(k["pixel_values"], input=b["pixel_values"], output=b["patches"])]
    if pictures is not None:
        last = copy_from_host(g, k, pictures, b["pictures"], PICTURE_BYTES)
        after = [g.add(k["pixels"], after=[last], pictures=b["pictures"], taps=w["pixel_taps"], output=b["patches"])]
    last = g.add(k["vit_patch_embed"], after=after, input=b["patches"], input_scale=w["patch_scales"],
                 position=w["position"], next_norm_weight=w["vit"][0]["norm1"], residual=b["v_residual"],
                 output=b["v_codes"][0], output_scale=b["v_scales"][0], output_stats=_slot(b["v_stats"], 0, PATCHES),
                 clear_stats=_slot(b["v_stats"], 2, PATCHES), clear_end_stats=b["v_end_stats"], **w["patch_embed"])
    text = g.add(k["embed_tokens"], after=ids, rows=dims["tokens"], width=L_WIDTH, ids=b["token_ids"],
                 table=w["embed_tokens"], output=b["t_residual"])     # every row; the merger writes over the image's
    ends, norms = vision_tower(g, k, b, w, [last])
    merged = mergers(g, k, b, w, dims, ends, norms, [text])
    partials = _Turns(b["t_partials"])
    return vl_self_attention(g, k, b, w, dims, language_model(g, k, b, w, dims, merged, partials), partials)


def copy_from_host(g, k: dict, source: int, target: int, size: int, after=()):
    """``size`` bytes, rounded up to 16, from page-locked host memory."""
    count, kernel = -(-size // 16), k["copy"]
    return g.add(kernel, after=after, grid=(-(-count // kernel.block), 1, 1), count=count, input=source, output=target)


# ── The action head ──────────────────────────────────────────────────────

def encode_state(g, k: dict, b: dict, w: dict, after=()):
    """The normalized state (``state``, fp32) -> row 0 of the action head's sequence."""
    last = g.add(k["state_encode_in"], after=after, weight=w["state_in"], state=b["state"], bias=w["state_in_bias"],
                 output=b["state_hidden"])
    return g.add(k["state_encode_out"], after=[last], weight=w["state_out"], input=b["state_hidden"],
                 bias=w["state_out_bias"], output=b["state_features"])


def cross_keys_values(g, k: dict, b: dict, w: dict, dims: dict, features) -> list:
    """Keys and values of the cross layers from the features (node ``features``)."""
    last = []
    for kind, rows, all_rows in (("text", dims["text_tokens"], MAX_TEXT), ("image", IMAGE_TOKENS, IMAGE_TOKENS)):
        codes, scales = b[f"{kind}_codes"], b[f"{kind}_scales"]
        node = g.add(k["cross_rows"], after=[features], grid=(all_rows, 1, 1), rows=rows, all_rows=all_rows,
                     row_index=dims[f"{kind}_rows"], input=b["features"], output=codes, output_scale=scales)
        last.append(g.add(k[f"cross_{kind}_kv"], after=[node], input=codes, input_scale=scales, output=b[f"{kind}_kv"],
                          **w[f"{kind}_kv"]))
    return last


def action_step(g, k: dict, b: dict, w: dict, dims: dict, *, step: int, after):
    """One denoising step: action encoder, 32 layers in one launch, decoder and the Euler step on ``actions`` (fp32)
    in place. ``after``: the nodes that wrote the actions and, for the first step, the encoded state and the cross
    layers' keys and values."""
    first, behind = step * WEIGHT_LINES, (step + 1) * WEIGHT_LINES
    last = g.add(k["action_encode_in"], after=after, weight=w["encode_in"], actions=b["actions"],
                 bias=w["encode_in_bias"][step], output=b["encoder_hidden"], memory=b["action_memory"], first=first)
    last = g.add(k["action_encode_out"], after=[last], weight=w["encode_out"], input=b["encoder_hidden"],
                 bias=w["encode_out_bias"], state=b["state_features"], next_norm_weight=w["first_norm"][step],
                 memory=b["action_memory"])
    # A step also sends for the first weights of the next one.
    last = g.add(k["action_step"], after=[last], weight=w["layers"], constants=w["constants"][step], text=b["text_kv"],
                 text_rows=dims["text_tokens"], image=b["image_kv"], image_rows=IMAGE_TOKENS, memory=b["action_memory"],
                 first=first, sent=first + (ACTION_AHEAD if step else SENT_AHEAD),
                 send=behind + (ACTION_AHEAD if step < dims["steps"] - 1 else 0), window=ACTION_AHEAD,
                 period=SEND_PERIOD)
    last = g.add(k["action_decode_in"], after=[last], weight=w["decode_in"][step], output=b["decoder_hidden"],
                 memory=b["action_memory"], **w["decode_in_norm"][step])
    return g.add(k["action_decode_out"], after=[last], weight=w["decode_out"], input=b["decoder_hidden"],
                 bias=w["decode_out_bias"], actions=b["actions"], dt=1.0 / dims["steps"])


def policy(g, k: dict, b: dict, w: dict, dims: dict, *, host: "dict | None" = None, frame: bool = False):
    """Observation to actions: :func:`backbone`, then ``dims["steps"]`` denoising steps on the noise in ``actions``.
    ``host``: where ``pictures``, ``state``, ``noise`` (fp32), ``actions`` and the word ``done`` lie in page-locked
    host memory; without it state and noise are on the device, and so are the actions (``actions_out``, fp32: NaN when
    the token ids had been refused)."""
    state, noise = (), []
    if host:
        state = [copy_from_host(g, k, host["state"], b["state"], ACTION_VALUES * 4)]
        noise = [copy_from_host(g, k, host["noise"], b["actions"], ACTION_BYTES)]
    features = backbone(g, k, b, w, dims, pictures=host["pictures"] if host else None, frame=frame)
    after = [encode_state(g, k, b, w, state), *noise, *cross_keys_values(g, k, b, w, dims, features)]
    for step in range(dims["steps"]):
        after = [action_step(g, k, b, w, dims, step=step, after=after)]
    if host:
        return g.add(k["actions_to_host"], after=after, count=ACTION_BYTES // 16, output=host["actions"],
                     input=b["actions"], refused=b["refused"], done=host["done"])
    return g.add(k["actions_out"], after=after, count=ACTION_BYTES // 16, input=b["actions"], refused=b["refused"],
                 output=b["actions_out"])
