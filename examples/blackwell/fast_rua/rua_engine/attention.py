"""SM120 DFlash2 fixed-batch attention. Guarded by the exact installed kernel source."""

import hashlib
import inspect
from pathlib import Path

import torch
from vllm.v1.attention.ops import triton_unified_attention as mod
from vllm.v1.kv_cache_interface import KVQuantMode

assert (
    hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
    == "a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1"
)
native = mod.unified_attention
# Enable the existing 3D kernel for a verification batch of eight rows.
# Do not modify max_seqlen_q, causality, mask, offsets, scales, or the installed package.
scope = dict(vars(mod))
source = inspect.getsource(native)
assert source.count("or max_seqlen_q > 1\n") == 1
exec(
    compile(
        source.replace("or max_seqlen_q > 1\n", "or max_seqlen_q > 8\n"),
        "<isolated-verify8>",
        "exec",
    ),
    scope,
)
split = scope["unified_attention"]


def workspace(n, heads=24, dim=256):
    def scratch(*s):
        return torch.empty(s, dtype=torch.float32, device="cuda")

    return dict(
        num_par_softmax_segments=n,
        seq_threshold_3D=1,
        softmax_segm_output=scratch(8, heads, n, dim),
        softmax_segm_max=scratch(8, heads, n),
        softmax_segm_expsum=scratch(8, heads, n),
    )


def install(trace):
    import vllm.v1.attention.backends.triton_attn as backend

    # Keep the model's original BF16 queries. The KV cache stays FP8.
    impl = backend.TritonAttentionImpl
    init = impl.__init__

    def bf16q(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.supports_quant_query_input = False

    impl.__init__ = bf16q
    decision = {"torch.bfloat16": 16, "draft": 32}
    cache = {}
    seen = set()

    def select(*args, **kw):
        q = kw.get("q")
        if args or q is None or q.shape[0] != 8 or len(kw["seqused_k"]) != 1:
            return native(*args, **kw)
        k = kw["k"]
        sig = (
            str(q.dtype),
            tuple(q.shape),
            str(k.dtype),
            tuple(k.shape[1:]),
            int(kw["kv_quant_mode"]),
            str(kw["causal"]) if isinstance(kw["causal"], bool) else "tensor",
        )
        n = (
            decision.get(str(q.dtype), 0)
            if (
                tuple(q.shape) == (8, 24, 256)
                and tuple(k.shape[2:]) == (4, 256)
                and k.dtype == torch.float8_e4m3fn
                and kw["kv_quant_mode"] == KVQuantMode.FP8_PER_TENSOR
                and kw["causal"] is True
                and kw["max_seqlen_q"] == 8
                and kw.get("sinks") is None
                and not kw.get("use_td")
            )
            else 0
        )
        if (
            tuple(q.shape) == (8, 32, 128)
            and tuple(k.shape[2:]) == (8, 128)
            and k.dtype == torch.float8_e4m3fn
            and q.dtype == torch.bfloat16
            and kw["kv_quant_mode"] == KVQuantMode.FP8_PER_TENSOR
            and kw["causal"] is False
            and kw["max_seqlen_q"] == 8
            and kw.get("sinks") is None
            and not kw.get("use_td")
        ):
            n = decision.get("draft", 0)
        if sig not in seen:
            seen.add(sig)
            trace("launch_shape", sig=sig, segments=n)
        if not n:
            return native(**kw)
        ident = (n, q.shape[1], q.shape[2])
        if ident not in cache:
            cache[ident] = workspace(*ident)
        kw.update(cache[ident])
        return split(**kw)

    backend.unified_attention = select
