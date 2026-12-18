"""Only changes page retention of the five DFlash2 draft layers.
Their Triton kernels still receive the 2048 causal-window configuration."""


def install(trace):
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

    spec = Attention.get_kv_cache_spec

    def retain(self, vllm_config):
        part = spec(self, vllm_config)
        if not isinstance(part, SlidingWindowSpec):
            return part
        assert part.sliding_window == 2048 and part.num_kv_heads == 8 and part.head_size == 128
        full = FullAttentionSpec(
            block_size=part.block_size,
            num_kv_heads=part.num_kv_heads,
            head_size=part.head_size,
            head_size_v=part.head_size_v,
            dtype=part.dtype,
            kv_quant_mode=part.kv_quant_mode,
            page_size_padded=part.page_size_padded,
            sliding_window=part.sliding_window,
        )
        assert full.page_size_bytes == part.page_size_bytes
        trace(
            "retain_draft",
            window=self.sliding_window,
            kernel=str(self.impl.sliding_window),
            bs=part.block_size,
        )
        return full

    Attention.get_kv_cache_spec = retain
    init = Scheduler.__init__

    def start(self, *a, **kw):
        init(self, *a, **kw)
        m = self.kv_cache_manager
        trace(
            "cache_mode",
            hash=self.hash_block_size,
            bs=self.block_size,
            partial=self.mamba_partial_cache_hit,
            prefill=self.mamba_has_prefill_checkpoint_blocks,
            shared=self.mamba_shared_prefix_checkpoint,
            managers=[type(k).__name__ for k in m.coordinator.single_type_managers],
        )

    Scheduler.__init__ = start
    gb = KVCacheManager.get_computed_blocks

    def lookup(self, request, *a, **kw):
        r = gb(self, request, *a, **kw)
        if (
            request.request_id.startswith("branch-")
            and getattr(self, "_prev", None) != request.request_id
        ):
            self._prev = request.request_id
            trace(
                "child_hit",
                salt=request.cache_salt,
                rid=request.request_id,
                n=r[1],
                skip=getattr(request, "skip_reading_prefix_cache", None),
            )
        return r

    KVCacheManager.get_computed_blocks = lookup

    schedule = Scheduler.schedule

    def sched(self, *a, **kw):
        for x in self.requests:
            if x.startswith("branch-") and getattr(self, "_probe", None) != x:
                self._probe = x
                trace(
                    "child_probe",
                    rid=x,
                    active=self.max_num_active_reqs,
                    run=len(self.running),
                    pause=self.num_waiting_for_streaming_input,
                )
        out = schedule(self, *a, **kw)
        for req in out.scheduled_new_reqs:
            r = self.requests.get(req.req_id)
            if r and req.req_id.startswith("branch-"):
                m = self.kv_cache_manager

                def groups(name):
                    return [
                        {b.block_id for b in g if not b.is_null} for g in m.get_blocks(name).blocks
                    ]

                peers = [
                    x
                    for x, v in self.requests.items()
                    if x.startswith("rt-") and v.cache_salt == r.cache_salt
                ]
                shared = [
                    [len(a & b) for a, b in zip(groups(x), groups(req.req_id))] for x in peers
                ]
                trace(
                    "child_pages",
                    salt=r.cache_salt,
                    rid=req.req_id,
                    peers=peers,
                    shared=shared,
                    n=req.num_computed_tokens,
                    length=r.num_prompt_tokens,
                )
            if r and req.req_id.startswith("rt-"):
                trace(
                    "scheduled",
                    rid=req.req_id,
                    salt=r.cache_salt,
                    n=req.num_computed_tokens,
                    prompt=r.num_prompt_tokens,
                    batch=out.num_scheduled_tokens.get(req.req_id),
                )
        return out

    Scheduler.schedule = sched
    # Preserve the first prompt and every new branch. On a resumed request the
    # exact running state is already held. Don't take a speculative partial-tail
    # checkpoint on each append. Physical boundaries, EAGLE margins, and cache
    # validation remain the responsibility of the original vLLM scheduler.
    resume = Scheduler._update_request_as_session

    def mark(self, session, change):
        ans = resume(self, session, change)
        self._live_append_id = session.request_id
        return ans

    Scheduler._update_request_as_session = mark
    base = Scheduler._mamba_block_aligned_split

    def split(self, request, num_new_tokens, *args, **kw):
        n = base(self, request, num_new_tokens, *args, **kw)
        if (
            n == num_new_tokens
            or not self.mamba_partial_cache_hit
            or getattr(self, "_live_append_id", None) != request.request_id
            or not (request.cache_salt or "").startswith("rua-")
        ):
            return n
        # Scheduler is single-threaded, one main stream. Only the pure boundary
        # calculation uses the alternate decision. No change to the KV layout.
        self.mamba_partial_cache_hit = False
        try:
            k = base(self, request, num_new_tokens, *args, **kw)
        finally:
            self.mamba_partial_cache_hit = True
        if k > n:
            trace(
                "joined",
                rid=request.request_id,
                salt=request.cache_salt,
                old=n,
                new=k,
                start=request.num_computed_tokens,
                end=request.num_prompt_tokens,
            )
        return k

    Scheduler._mamba_block_aligned_split = split
