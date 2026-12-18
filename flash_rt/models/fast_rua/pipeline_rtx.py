"""SM120 target forward. Inputs, weights and workspaces are frontend-owned device pointers."""

from typing import Callable, NamedTuple

H, I, V = 5120, 17408, 248320
DEPTH, BLOCK = 64, 8
TAPS = (5, 19, 33, 47, 61)
STATE_BYTES = 48 * 128 * 128 * 4
CONV_BYTES = 10240 * 4 * 2
EPS = 1e-6


class FP8(NamedTuple):
    weight: int
    x_scale: int
    w_scale: int


class FP4(NamedTuple):
    packed: int
    sf: int
    alpha: float


class DenseBlock(NamedTuple):
    q: FP8
    k: FP8
    v: FP8
    out: FP8
    q_norm: int
    k_norm: int


class ConvBlock(NamedTuple):
    qkv: FP8
    z: FP8
    out: FP8
    ab: int
    conv: int
    norm: int
    neg_exp: int
    dt: int


class Layer(NamedTuple):
    norm: int
    attention: ConvBlock | DenseBlock
    post_norm: int
    gate_up: FP4
    down: FP4


class Weights(NamedTuple):
    embed: int
    layers: tuple[Layer, ...]
    norm: int
    head: FP4


class CausalAttention(NamedTuple):
    launch: Callable
    max_seq: int
    lse: int
    lse_accum: int
    o_accum: int
    num_sms: int

    def __call__(self, q, k, v, out, rows, length, stream):
        qs = (BLOCK * 6144, 6144, 256)
        ks = (self.max_seq * 1024, 1024, 256)
        self.launch(
            Q=q,
            K=k,
            V=v,
            O=out,
            softmax_lse=self.lse,
            softmax_lse_accum=self.lse_accum,
            o_accum=self.o_accum,
            batch=1,
            seqlen_q=rows,
            seqlen_k=length,
            num_heads_q=24,
            num_heads_kv=4,
            head_dim=256,
            q_strides=qs,
            k_strides=ks,
            v_strides=ks,
            o_strides=qs,
            softmax_scale=0.0625,
            num_sms=self.num_sms,
            stream=stream,
        )


class FastRuaPipeline:
    """Single-sequence target. Rows are causal, including within an eight-token verification."""

    def __init__(self, fvk, gemm, attention, weights, buffers, max_seq):
        self.fvk = fvk
        self.gemm = gemm
        self.attention = attention
        self.weights = weights
        self.b = buffers
        self.max_seq = max_seq

    def _fp8(self, x, w, y, m, n, k, stream):
        # Each projection has its own activation range. B is [N,K] row-major.
        a = self.b["fp8"]
        self.fvk.quantize_fp8_static(x, a, w.x_scale, m * k, stream)
        self.gemm.fp8_nt_dev(a, w.weight, y, m, n, k, w.x_scale, w.w_scale, stream)

    def _fp4(self, w, out, rows, n, k, stream):
        rc = self.fvk.fp4_w4a4_mma_sm120_warpsplit_mrows_bf16out(
            self.b["packed"], w.packed, out, rows, n, k, self.b["sf"], w.sf, w.alpha, 4, 4, stream
        )
        if rc:
            raise RuntimeError(f"Fast-RUA SM120 NVFP4 [{rows},{n},{k}] failed ({rc})")

    def _linear(self, w, rank, rows, verify, stream):
        fvk, b = self.fvk, self.b
        self._fp8(b["norm"], w.qkv, b["qkv"], rows, 10240, H, stream)
        self._fp8(b["norm"], w.z, b["z"], rows, 6144, H, stream)
        fvk.bf16_matmul_qwen36_ab96_bf16(b["norm"], w.ab, b["ab"], rows, stream)
        fvk.qwen36_gdn_gating_strided_bf16(
            b["ab"],
            b["ab"] + 48 * 2,
            w.neg_exp,
            w.dt,
            b["g"],
            b["beta"],
            rows,
            48,
            96,
            96,
            stream,
        )
        conv = b["conv"] + rank * CONV_BYTES
        state = b["state"] + rank * STATE_BYTES
        if verify:
            # Save only the first seven prefixes. The eighth remains live.
            src = conv
            for t in range(rows):
                dst = conv if t == rows - 1 else b["conv_steps"] + (48 * t + rank) * CONV_BYTES
                offset = t * 10240 * 2
                fvk.causal_conv1d_qwen36_update_inout_bf16(
                    b["qkv"] + offset,
                    w.conv,
                    0,
                    b["filtered"] + offset,
                    src,
                    dst,
                    1,
                    10240,
                    4,
                    True,
                    stream,
                )
                src = dst
        else:
            fvk.causal_conv1d_qwen36_update_chunk_bf16(
                b["qkv"], w.conv, 0, b["filtered"], conv, 1, rows, 10240, 4, True, stream
            )
        fvk.qwen36_lin_split_qkv_broadcast_bf16(b["filtered"], b["q"], b["k"], b["v"], rows, stream)
        for t in range(rows):
            off = t * 6144 * 2
            fvk.gated_deltanet_recurrent_qwen36_f32state_bf16io(
                b["q"] + off,
                b["k"] + off,
                b["v"] + off,
                b["g"] + t * 96,
                b["beta"] + t * 96,
                state,
                b["attn"] + off,
                1,
                48,
                128,
                128,
                True,
                stream,
            )
            if verify and t < rows - 1:
                fvk.gpu_copy(
                    b["state_steps"] + (48 * t + rank) * STATE_BYTES, state, STATE_BYTES, stream
                )
        fvk.rms_norm_gated_silu_qwen36_bf16(
            b["attn"], b["z"], w.norm, b["gated"], rows * 48, 128, EPS, stream
        )
        self._fp8(b["gated"], w.out, b["proj"], rows, H, 6144, stream)

    def _full(self, w, rank, pos, rows, stream):
        fvk, b = self.fvk, self.b
        self._fp8(b["norm"], w.q, b["qkv"], rows, 12288, H, stream)
        fvk.qwen36_split_q_gate_bf16(b["qkv"], b["q"], b["z"], rows, stream)
        self._fp8(b["norm"], w.k, b["k"], rows, 1024, H, stream)
        fvk.rms_norm(b["q"], w.q_norm, b["qn"], rows * 24, 256, EPS, stream)
        fvk.rms_norm(b["k"], w.k_norm, b["kn"], rows * 4, 256, EPS, stream)
        offset = rank * self.max_seq * 1024 * 2
        k, v = b["keys"] + offset, b["values"] + offset
        fvk.qwen36_partial_rope_qk_bf16(
            b["qn"],
            b["kn"],
            b["cos"] + pos * 128,
            b["sin"] + pos * 128,
            b["rot"],
            k + pos * 2048,
            rows,
            24,
            4,
            256,
            64,
            stream,
        )
        self._fp8(b["norm"], w.v, v + pos * 2048, rows, 1024, H, stream)
        self.attention(b["rot"], k, v, b["attn"], rows, pos + rows, stream)
        fvk.sigmoid_mul_qwen36_bf16(b["z"], b["attn"], b["gated"], rows * 6144, stream)
        self._fp8(b["gated"], w.out, b["proj"], rows, H, 6144, stream)

    def _mlp(self, w, rows, stream):
        b, fvk = self.b, self.fvk
        fvk.residual_add_rms_norm_to_nvfp4_swizzled_bf16(
            b["hidden"],
            b["proj"],
            b["mid"],
            w.post_norm,
            b["packed"],
            b["sf"],
            rows,
            H,
            EPS,
            stream,
        )
        self._fp4(w.gate_up, b["merged"], rows, 2 * I, H, stream)
        rc = fvk.silu_mul_merged_to_nvfp4_swizzled_bf16(
            b["merged"], b["packed"], b["sf"], rows, I, stream
        )
        if rc:
            raise RuntimeError(f"Fast-RUA SwiGLU [{rows},{I}] failed ({rc})")
        self._fp4(w.down, b["proj"], rows, H, I, stream)
        fvk.add_bf16_out(b["mid"], b["proj"], b["hidden"], rows * H, stream)

    def forward(self, pos, rows, *, verify, stream):
        if rows not in (1, BLOCK) or pos < 0 or pos + rows > self.max_seq:
            raise ValueError(f"Invalid Fast-RUA input at {pos} with {rows} rows")
        if verify and (rows != BLOCK or "state_steps" not in self.b):
            raise ValueError("Verification requires eight tokens and prefix storage")
        fvk, b, weights = self.fvk, self.b, self.weights
        fvk.qwen36_embedding_lookup_bf16(b["ids"], weights.embed, b["hidden"], rows, H, stream)
        tap = 0
        for idx, layer in enumerate(weights.layers):
            fvk.rms_norm(b["hidden"], layer.norm, b["norm"], rows, H, EPS, stream)
            if idx % 4 == 3:
                self._full(layer.attention, idx // 4, pos, rows, stream)
            else:
                self._linear(layer.attention, idx - idx // 4, rows, verify, stream)
            self._mlp(layer, rows, stream)
            if idx in TAPS:
                fvk.gpu_copy(b["taps"] + tap * BLOCK * H * 2, b["hidden"], rows * H * 2, stream)
                tap += 1
        fvk.rms_norm_to_nvfp4_swizzled_bf16(
            b["hidden"], weights.norm, b["packed"], b["sf"], rows, H, EPS, stream
        )
        self._fp4(weights.head, b["logits"], rows, V, H, stream)
        if verify:
            fvk.qwen36_spec_accept_greedy_bf16(
                b["logits"], b["ids"] + 8, b["next"], b["accepted"], rows, V, rows - 1, stream
            )
        else:
            fvk.qwen36_argmax_bf16(b["logits"], b["next"], rows, V, stream)

    def commit_verify(self, accepted, stream):
        """Keep the input token and the longest greedy match. Future KV lies beyond the cursor."""
        if type(accepted) is not int or not 0 <= accepted < BLOCK:
            raise ValueError("Invalid acceptance count")
        if accepted < BLOCK - 1:
            for name, size in (("conv", CONV_BYTES), ("state", STATE_BYTES)):
                stride = 48 * size
                self.fvk.gpu_copy(
                    self.b[name], self.b[name + "_steps"] + accepted * stride, stride, stream
                )
        return accepted + 1
