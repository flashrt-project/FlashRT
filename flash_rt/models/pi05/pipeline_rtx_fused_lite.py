"""Opt-in Pi0.5 Lite for the fused SM120 pipeline.

Both 27-layer towers process every patch. Scores measured at the input of
vision layer 24 select 96 + 160 packed rows before the multimodal projection.
The selected image rows and all words occupy a dense prefix, with their
original rotary positions. The action expert is the single-term fused one.
The two intermediate stages isolate row selection and the first 16 FFNs.
"""

from __future__ import annotations

from typing import NamedTuple

from . import pipeline_rtx_fused_nvfp4 as P

KEEP = (96, 160)
SCORE_LAYER = 24
STAGES = {
    "rows": (P.L_FFN,) * 17,
    "body": (16128,) * 16 + (P.L_FFN,),
    "a": (16128,) * 16 + (3072,),
}
STRIP, STAGE, BLOCKS = 96, 128, 170
BANDS, PARTS = 3, 7
IMAGE_TILES = sum(KEEP) // P.TILE
MAX_TILES = IMAGE_TILES + -(-P.MAX_TOKENS // P.TILE)
MAX_STEPS = -(-MAX_TILES // 2)
# Keep whole 64-key records at a fixed stride across prompt changes. A short
# prompt may read a masked final record left by a longer one, never pieces of
# two records. The expert's INT8 keys and values have no such padding.
LAYER_RECORDS = -(-MAX_TILES // 4) * 2 * P.RECORD_STRIDE
_UP = range(4, 13)

EXTRA_KERNELS = {
    "lite_row_scores_1152": ((P.V_TILES // P.VIEWS, 1, 1), 256, 512),
    "lite_row_choice": ((1, 1, 1), 256, 2048),
    "lite_row_turns": (None, 256, 0),
    "lite_operand_move": ((IMAGE_TILES, 1, 1), 256, 0),
    "lite_vision_end": ((32 * (IMAGE_TILES // 4), 1, 1), 128, P._ring(128, 6, 4, 2, 776)),
    **{f"lite_qkv_{t}x{g}": (None, 64 * g, P._ring(128, 5, t, g, 32 * t)) for t in (2, 4) for g in (4, 2)},
    "lite_attention": (None, 128, 82304),
    **{f"lite_attention_output_{t}x4": (None, 256, P._ring(128, 5, t, 4, 128 * t + 8)) for t in (3, 4)},
    **{f"lite_ffn_up_{t}": (None, 256, P._ring(64, 3, t, 6, 32 * 48)) for t in _UP},
    **{f"lite_ffn_down_{t}x{BANDS}": ((8 * BANDS * PARTS, 1, 1), 256,
                                       P._ring(64, 3, t, 8, -(-t // PARTS) * 128 + 8)) for t in range(6, 11)},
    **{f"expert_attention_values_{n}": ((8, P.HEADS, 1), 128, 50320 - (n - 17) * 400)
       for n in range(IMAGE_TILES // 2 + 1, MAX_STEPS + 1)},
}
KERNELS = {**P.KERNELS, **EXTRA_KERNELS}

# Same vision and single-term expert workspaces. Keep the base norm buffers:
# GateUp may fetch the norms of 48 tiles even on a shorter prefix.
BUFFERS = {
    **P.BUFFERS,
    "v_scores": P.IMAGE_TOKENS * 4,
    "v_kept": MAX_TILES * P.TILE * 4,
    "v_moved_operand": P._operand(IMAGE_TILES, P.V_WIDTH),
    "v_moved_squares": IMAGE_TILES * 128,
    "l_turns": MAX_TILES * P.TILE * P.HEAD * 2,
    "l_records": P.LAYERS * LAYER_RECORDS,
    "l_residual": MAX_TILES * P.TILE * P.L_WIDTH * 2,
    "l_operand": P._operand(MAX_TILES, P.L_WIDTH),
    "l_queries": P._operand(MAX_TILES, P.L_WIDTH),
    "l_hidden": P._operand(MAX_TILES, P.L_FFN),
    "l_parts": PARTS * MAX_TILES * (P.L_WIDTH // 32) * 512,
    "a_keys": P.LAYERS * MAX_STEPS * 32 * P.HEAD,
    "a_values": P.LAYERS * MAX_STEPS * 32 * P.HEAD,
    "a_key_scale": P.LAYERS * MAX_STEPS * 32 * 4,
    "a_value_scale": P.LAYERS * MAX_STEPS * 32 * 4,
    "a_weights": P.HEADS * ((MAX_STEPS + 1) * 320 + 80 * ((MAX_STEPS + 4) // 4 * 4)),
}

denoise_grid = P.denoise_grid


def load_kernels() -> dict:
    return P._load_kernels(KERNELS)


class Ffn(NamedTuple):
    """A compact Gate/Up and Down pair for one of the two reduced widths."""

    channels: int
    tiles: int

    @property
    def up(self) -> tuple:
        """(tiles per block, row bands, passes). Minimize issued tiles, then block duration."""
        strips = self.channels // STRIP
        options = []
        for t in _UP:
            bands = -(-self.tiles // t)
            passes = -(-(strips * bands) // BLOCKS)
            if passes <= 4:
                options.append((bands * t, passes * t, -t, bands, passes))
        _, _, neg_t, bands, passes = min(options)
        return -neg_t, bands, passes

    @property
    def blocks(self) -> int:
        _, bands, passes = self.up
        return -(-(self.channels // STRIP * bands) // passes)

    @property
    def down(self) -> tuple:
        return -(-self.tiles // BANDS), BANDS

    def plan(self) -> list:
        """Five words per CTA, compatible with the fused GateUpSource reader.

        Consecutive blocks share a weight strip. The fifth word marks that
        all 96-channel strips are complete and no tail needs a separate unit.
        """
        bands, blocks = self.up[1], self.blocks
        size, extra = divmod(self.tiles, bands)
        words = [0] * (5 * blocks)
        for cell in range(self.channels // STRIP * bands):
            strip, band = divmod(cell, bands)
            first = band * size + min(band, extra)
            count = size + (band < extra)
            p, block = divmod(cell, blocks)
            words[5 * block + p] = strip | first << 12 | count << 20
        words[4::5] = [0xffffffff] * blocks
        return words


class Layout(P.Layout):
    """Full positions for RoPE, compact row counts and launch grids for all layers."""

    image_tiles = IMAGE_TILES
    layer_records = LAYER_RECORDS

    def __init__(self, tokens: int, stage: str = "a", *, qkv_tiles: int = 4):
        if stage not in STAGES:
            raise ValueError(f"expected Lite stage 'rows', 'body' or 'a', got {stage!r}")
        super().__init__(tokens)
        self.tokens, self.stage, self.channels = tokens, stage, STAGES[stage]
        self.full_rows, self.full_tiles = self.rows, self.tiles
        self.rows = sum(KEEP) + tokens
        self.tiles = tiles = -(-self.rows // P.TILE)
        self.steps = self.prefix_steps = -(-self.rows // 32)
        self.values = f"expert_attention_values_{self.steps}"

        # Only the full-width ablations use P.Layout.up_plan, including
        # its four 32-column units left over after the 170 Gate/Up strips.
        self.up_tiles, self.up = 17, "prefix_ffn_up_17"
        self.passes, self.lone_units = -(-tiles // self.up_tiles), 0
        self.ffn = tuple(None if c == P.L_FFN else Ffn(c, tiles) for c in self.channels)
        self.down = f"lite_ffn_down_{-(-tiles // BANDS)}x{BANDS}"

        # On 5090 the four-tile kernels won at every tested text length
        # (1..200), including odd tile counts. Keep the smaller geometry
        # available for numerical checks and tuning on other devices.
        if type(qkv_tiles) is not int or qkv_tiles not in (2, 4):
            raise ValueError("expected 2 or 4 QKV row tiles")
        q = qkv_tiles
        o = min((4, 3), key=lambda t: t * -(-tiles // t))
        self.qkv, self.kv = f"lite_qkv_{q}x4", f"lite_qkv_{q}x2"
        self.output = f"lite_attention_output_{o}x4"
        self.grids = {
            "lite_row_turns": (tiles, 1, 1),
            "prefix_words": (16 * (tiles - IMAGE_TILES), 1, 1),
            self.qkv: (20 * -(-tiles // q), 1, 1),
            self.kv: (8 * -(-tiles // q), 1, 1),
            "lite_attention": (P.HEADS * -(-tiles // 2), 1, 1),
            self.output: (16 * -(-tiles // o), 1, 1),
            "prefix_keys_values": (self.steps, 1, 1),
            "expert_attention_weights": ((self.steps + 2) // 2, P.HEADS, 1),
        }


def policy(graph, kernels: dict, b: dict, w: dict, prompt: dict, layout: Layout, *, host: dict, adaptive=None, state=False) -> None:
    """Build the fused schedule with the Lite prefix. The optional switch reuses its first expert evaluation."""
    P._policy(graph, kernels, b, w, prompt, layout, host, adaptive, state,
              _project_vision, _attention_of_language, _rest_of_language_layer)


def _project_vision(add, b, w, prompt, layout, at):
    scores = []

    def observe(view, i, previous, rows):
        if i != SCORE_LAYER:
            return None
        score = add("lite_row_scores_1152", previous, residual=b["v_residual"], squares=b["v_attention_squares"],
                    direction=w["rows"]["directions"][view], eps=P.EPS, scores=b["v_scores"], **rows)
        scores.append(score)
        return score

    towers = [P._tower(add, b, w["vision"], view, at, observe) for view in range(P.VIEWS)]
    choice = add("lite_row_choice", scores, scores=b["v_scores"], kept=b["v_kept"], keep_first=KEEP[0], keep_second=KEEP[1],
                 bias=w["rows"]["bias"], words=layout.tokens)
    # QKV reads its rotation table before its PDL wait. operand_move waits
    # for row_turns before releasing vision_end, so those reads are safe.
    turned = add("lite_row_turns", choice, kept=b["v_kept"], turns=prompt["turns"], output=b["l_turns"],
                 all_tiles=layout.full_tiles, output_tiles=layout.tiles)
    moved = add("lite_operand_move", [*towers, turned], kept=b["v_kept"], operand=b["v_operand"],
                squares=b["v_attention_squares"], operand_out=b["v_moved_operand"], squares_out=b["v_moved_squares"],
                stages=P.V_WIDTH // STAGE, all_tiles=P.V_TILES, output_tiles=IMAGE_TILES)
    return add("lite_vision_end", moved, **w["vision_end"], input=b["v_moved_operand"], input_squares=b["v_moved_squares"],
               eps=P.EPS, residual=b["l_residual"], output=b["l_operand"], squares=b["l_attention_squares"],
               tiles=IMAGE_TILES, all_tiles=IMAGE_TILES, output_tiles=layout.tiles)


def _attention_of_language(add, b, w, prompt, layout, i, at):
    last = i == P.LAYERS - 1
    records = b["l_records"] + i * layout.layer_records
    at = add(layout.kv if last else layout.qkv, at, **w["qkv"], input=b["l_operand"], input_squares=b["l_attention_squares"],
             eps=P.EPS, turns=b["l_turns"], queries=b["l_queries"], records=records, clear_sums_of=b["l_ffn_squares"],
             first_strip=P.L_WIDTH // 64 if last else 0, all_tiles=layout.tiles, first_tile=0)
    if last:
        return at
    return add("lite_attention", at, **w["attention"], queries=b["l_queries"], records=records, output=b["l_hidden"],
               clear_sums_of=b["l_attention_squares"], rows=layout.rows, first_tile=0, first_key=0,
               leave=-(-layout.tiles // 4) - 2)


def _rest_of_language_layer(add, b, layers, prompt, layout, i, at):
    w, tiles, shape, channels = layers[i], layout.tiles, layout.ffn[i], layout.channels[i]
    at = add(layout.output, at, **w["output"], input=b["l_hidden"], residual=b["l_residual"], output=b["l_operand"],
             squares=b["l_ffn_squares"], all_tiles=tiles, first_tile=0, behind=0)
    up = dict(w["up"], input=b["l_operand"], input_squares=b["l_ffn_squares"], eps=P.EPS, output=b["l_hidden"],
              all_tiles=tiles, clear_counts=b["l_counts"])
    if shape is None:
        # The full-width ablation may prefetch only a full-width successor.
        following = i + 1 < len(layout.channels) and layout.channels[i + 1] == P.L_FFN
        at = add(layout.up, at, **up, plan=prompt["plan"], passes=layout.passes,
                 next_weight=layers[i + 1]["up"]["weight"] if following else 0)
    else:
        t, _, passes = shape.up
        at = add(f"lite_ffn_up_{t}", at, grid=(shape.blocks, 1, 1), **up, plan=prompt[f"plan_{i}"], passes=passes,
                 all_groups=2 * channels // 32)
    # The ordinary 11x3 Down could have an empty last band for short prompts,
    # even at full width. All ablations therefore use the same 3-band geometry.
    return add(layout.down, at, **w["down"], input=b["l_hidden"], parts=b["l_parts"], counts=b["l_counts"],
               residual=b["l_residual"], output=b["l_operand"], squares=b["l_attention_squares"], all_tiles=tiles,
               stages=channels // STAGE, first_tile=0)
