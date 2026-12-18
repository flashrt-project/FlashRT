"""Fast-RUA 27B text target. The frontend owns weights, recurrent state and graph lifetime."""

from __future__ import annotations

from flash_rt.frontends.torch._fast_rua_rtx_spec import inspect_checkpoint, upload
from flash_rt.models.fast_rua.pipeline_rtx import (
    BLOCK,
    TAPS,
    CausalAttention,
    FastRuaPipeline,
    H,
    I,
    V,
)


def _check_ids(ids):
    for token in ids:
        if type(token) is not int or not 0 <= token < V:
            raise ValueError("Token outside Fast-RUA vocabulary")
        if token in (248053, 248054, 248056, 248057):
            raise ValueError("Visual tokens require the Fast-RUA vision tower and M-RoPE")


class FastRuaTorchFrontendRtx:
    """Experimental target only. One device, one stream, one sequence per instance."""

    def __init__(self, checkpoint, *, max_seq=2048, enable_verify=False):
        import torch

        from flash_rt import flash_rt_kernels as fvk
        from flash_rt.hardware.rtx.attn_backend_qwen36 import RtxFlashAttnBackendQwen36

        if type(max_seq) is not int or not BLOCK <= max_seq <= 16384:
            raise ValueError("Fast-RUA max_seq must be in [8, 16384]")
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("Fast-RUA requires RTX SM120")
        shards, scales = inspect_checkpoint(checkpoint)
        self.torch = torch
        self.device = torch.cuda.current_device()
        self.stream = torch.cuda.current_stream()
        self.max_seq = max_seq
        self.enable_verify = enable_verify
        self._graph = None
        self._owners = []
        self._attn = RtxFlashAttnBackendQwen36(max_seq, max_q_seq=BLOCK)
        if not self._attn._use_fvk_fa2 or self._attn._fa2_fwd_causal is None:
            raise RuntimeError("Build FlashRT FA2 with BF16 hdim256 causal attention enabled")
        self._gemm = fvk.GemmRunner()
        self._load_weights(fvk, shards, scales)
        self.reset()

    def _load_weights(self, fvk, shards, scales):
        torch = self.torch
        weights = upload(shards, scales, fvk, self.stream.cuda_stream, self._owners)
        bf, u8 = torch.bfloat16, torch.uint8

        def alloc(*shape, dtype=bf):
            return torch.empty(shape, dtype=dtype, device="cuda")

        # Shared attention sites have identical head counts, widths and KV strides.
        a = self._attn
        b = dict(
            ids=alloc(BLOCK, dtype=torch.long),
            next=alloc(BLOCK, dtype=torch.long),
            accepted=alloc(1, dtype=torch.int32),
            logits=alloc(BLOCK, V),
            taps=alloc(len(TAPS), BLOCK, H),
            keys=a.K_cache,
            values=a.V_cache,
            rot=a.Q_buf,
            attn=a.O_buf,
            conv=alloc(48, 10240, 4),
            state=alloc(48, 48, 128, 128, dtype=torch.float32),
            packed=alloc(BLOCK, I // 2, dtype=u8),
            sf=alloc(fvk.nvfp4_sf_swizzled_bytes(BLOCK, I), dtype=u8),
            fp8=alloc(BLOCK, 6144, dtype=u8),
        )
        if self.enable_verify:
            for name in ("conv", "state"):
                b[name + "_steps"] = alloc(BLOCK - 1, *b[name].shape, dtype=b[name].dtype)
        for name, cols in dict(
            hidden=H,
            norm=H,
            mid=H,
            proj=H,
            qkv=12288,
            q=6144,
            k=6144,
            v=6144,
            qn=6144,
            kn=1024,
            z=6144,
            filtered=10240,
            ab=96,
            beta=48,
            g=48,
            gated=6144,
            merged=2 * I,
        ).items():
            b[name] = alloc(BLOCK, cols)
        freq = 1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2, device="cuda").float() / 64))
        phase = torch.arange(self.max_seq, device="cuda").float()[:, None] * freq[None, :]
        phase = torch.cat((phase, phase), dim=-1)
        b["cos"], b["sin"] = phase.cos().bfloat16(), phase.sin().bfloat16()
        self._buffers = b
        self._host = torch.empty(BLOCK, dtype=torch.long, device="cpu", pin_memory=True)
        self._pipeline = FastRuaPipeline(
            fvk,
            self._gemm,
            CausalAttention(
                a._fa2_fwd_causal,
                self.max_seq,
                a.lse_buf.data_ptr(),
                a.lse_accum.data_ptr(),
                a.o_accum.data_ptr(),
                a._num_sms,
            ),
            weights,
            {k: t.data_ptr() for k, t in b.items()},
            self.max_seq,
        )

    def _check_stream(self):
        if (
            self.torch.cuda.current_device() != self.device
            or self.torch.cuda.current_stream() != self.stream
        ):
            raise RuntimeError("Use the stream and device that own this Fast-RUA target")

    def reset(self):
        self._check_stream()
        self._buffers["conv"].zero_()
        self._buffers["state"].zero_()
        self.position = 0
        self._valid = True

    def _stage(self, ids, verify):
        self._check_stream()
        if not self._valid:
            raise RuntimeError("Reset the target after a failed forward")
        n = len(ids)
        if n not in (1, BLOCK) or self.position + n > self.max_seq:
            raise ValueError("Expected one or eight token IDs within remaining capacity")
        if verify and (not self.enable_verify or n != BLOCK):
            raise ValueError("Enable verification and supply one input plus seven drafts")
        for i, token in enumerate(ids):
            self._host[i] = token
        self._buffers["ids"][:n].copy_(self._host[:n], non_blocking=True)

    def capture(self, *, rows=1, verify=False):
        """Capture one fixed-shape graph at cursor zero. Warmup cannot advance a live session."""
        self._check_stream()
        if self.position or self.stream == self.torch.cuda.default_stream():
            raise RuntimeError("Capture on an empty sequence and a non-default stream")
        if rows not in (1, BLOCK):
            raise ValueError("Expected one or eight rows")
        self._stage([0] * rows, verify)
        self._graph = None
        try:
            self._pipeline.forward(0, rows, verify=verify, stream=self.stream.cuda_stream)
            self.stream.synchronize()
            self.reset()
            graph = self.torch.cuda.CUDAGraph()
            with self.torch.cuda.graph(graph, stream=self.stream):
                self._pipeline.forward(0, rows, verify=verify, stream=self.stream.cuda_stream)
            self._graph = (rows, verify, graph)
        finally:
            self.reset()

    def _run(self, ids, verify):
        self._stage(ids, verify)
        n = len(ids)
        self._valid = False
        if self.position == 0 and self._graph and self._graph[:2] == (n, verify):
            self._graph[2].replay()
        else:
            self._pipeline.forward(self.position, n, verify=verify, stream=self.stream.cuda_stream)
        if verify:
            accepted = self._buffers["accepted"].item()
            n = self._pipeline.commit_verify(accepted, self.stream.cuda_stream)
        next_token = self._buffers["next"][n - 1].item()
        self.position += n
        self._valid = True
        return n, next_token

    def predict(self, token_ids):
        """Append text tokens and return the next greedy token ID."""
        ids = tuple(token_ids)
        if not ids or self.position + len(ids) > self.max_seq:
            raise ValueError("Empty input or context limit exceeded")
        _check_ids(ids)
        offset = 0
        while offset < len(ids):
            n = BLOCK if len(ids) - offset >= BLOCK else 1
            _, token = self._run(ids[offset : offset + n], False)
            offset += n
        return token

    def verify(self, token, draft_ids):
        """Consume a pending token and seven supplied candidates. Return match count and bonus token."""
        ids = (token, *draft_ids)
        _check_ids(ids)
        count, bonus = self._run(ids, True)
        return count - 1, bonus
