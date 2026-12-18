"""Single-sequence cache branch lease. No mutation of active generations."""

import time


def install(root, trace):
    from vllm.v1.core.kv_cache_manager import KVCacheManager as M
    from vllm.v1.core.sched.scheduler import Scheduler

    finish = Scheduler.finish_requests
    lookup = M.get_computed_blocks
    alloc = M.allocate_slots
    drain = M.take_kv_cache_block_copies

    def ids(groups):
        return [[b.block_id for b in g if not b.is_null] for g in groups]

    def release(m, reason):
        p = getattr(m, "_lease", None)
        if p is None:
            return
        m._lease = None
        m.block_pool.free_blocks(p["flat"])
        trace("release", rid=p["rid"], reason=reason)

    def fork(s, r):
        m = s.kv_cache_manager
        release(m, "new")
        cap = min(r.num_prompt_tokens - 1, r.num_computed_tokens - r.num_in_flight_tokens)
        if cap <= 0:
            return
        groups, n, beyond = m.coordinator.find_longest_cache_hit(r.block_hashes, cap)
        if n <= 0:
            trace("no_checkpoint", rid=r.request_id, cap=cap)
            return
        flat = list({b.block_id: b for g in groups for b in g if not b.is_null}.values())
        h = s.hash_block_size
        assert n % h == 0
        m.block_pool.touch(flat)
        m._lease = dict(
            rid=r.request_id,
            salt=r.cache_salt,
            tokens=tuple(r._all_token_ids[:n]),
            old=tuple(r._all_token_ids[: r.num_prompt_tokens]),
            hashes=tuple(r.block_hashes[: n // h]),
            groups=groups,
            n=n,
            h=h,
            flat=flat,
            stamp=time.monotonic(),
        )
        trace(
            "fork",
            rid=r.request_id,
            salt=r.cache_salt,
            ids=ids(groups),
            n=n,
            cap=cap,
            h=h,
            groups=[type(g).__name__ for g in m.coordinator.single_type_managers],
        )

    def finished(s, request_ids, finished_status):
        if request_ids is not None and "ABORT" in str(
            getattr(finished_status, "name", finished_status)
        ):
            request_ids = (request_ids,) if isinstance(request_ids, str) else tuple(request_ids)
            for rid in request_ids:
                r = s.requests.get(rid)
                if r is None or not rid.startswith("rt-"):
                    continue
                marker = root / "work" / ("fork-" + rid[:35])
                if marker.exists():
                    marker.unlink()
                    fork(s, r)
        return finish(s, request_ids, finished_status)

    def match(m, request):
        res = lookup(m, request)
        blocks, n, bound = res
        p = getattr(m, "_lease", None)
        if not p:
            if request.request_id.startswith("rt-"):
                trace(
                    "lookup",
                    rid=request.request_id,
                    n=n,
                    prompt=request.num_prompt_tokens,
                    salt=request.cache_salt,
                )
            return res
        if (
            p["salt"] == request.cache_salt
            and p["n"] == n
            and n > 0
            and tuple(request._all_token_ids[:n]) == p["tokens"]
            and tuple(request.block_hashes[: n // p["h"]]) == p["hashes"]
            and ids(blocks.blocks) == ids(p["groups"])
            and all(
                tuple(x.block_id for x in a) == tuple(x.block_id for x in b)
                for a, b in zip(blocks.blocks, p["groups"])
            )
            and time.monotonic() - p["stamp"] < 10
        ):
            p["new"] = request.request_id
            common = next(
                (j for j, (a, b) in enumerate(zip(p["old"], request._all_token_ids)) if a != b),
                min(len(p["old"]), request.num_prompt_tokens),
            )
            trace(
                "rollback",
                common=common,
                repeat=common - n,
                rid=p["rid"],
                new=p["new"],
                n=n,
                prompt=request.num_prompt_tokens,
                age=time.monotonic() - p["stamp"],
                ids=ids(p["groups"]),
                salt=p["salt"],
            )
            return m.create_kv_cache_blocks(p["groups"]), n, bound
        trace("alternate", rid=p["rid"], n=n, expected=p["n"], new=request.request_id)
        release(m, "different")
        return res

    def allocate(m, request, *args, **kw):
        p = getattr(m, "_lease", None)
        if not p or request.request_id != p.get("new"):
            return alloc(m, request, *args, **kw)
        try:
            out = alloc(m, request, *args, **kw)
            trace(
                "attached",
                rid=p["rid"],
                new=request.request_id,
                ok=out is not None,
                refs=[b.ref_cnt for b in p["flat"]],
            )
            return out
        finally:
            release(m, "allocated")

    def copies(m):
        c, r = drain(m)
        if c:
            trace("copies", pairs=[[x.src_block_id, x.dst_block_id] for x in c])
        return c, r

    Scheduler.finish_requests = finished
    M.get_computed_blocks = match
    M.allocate_slots = allocate
    M.take_kv_cache_block_copies = copies
