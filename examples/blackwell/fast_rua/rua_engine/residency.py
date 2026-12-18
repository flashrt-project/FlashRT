"""Per-session branch lease for the isolated two-slot DFlash2 simulator.

Only acquire references to pages returned by the native hybrid lookup.  Never
feed a block ID back into the scheduler.  A fresh vLLM hash lookup, including
the Mamba checkpoint and EAGLE margin, is still mandatory for each child.
"""

import json
import time

PREFIX = "rua-"
MIN_PREFIX = 7600
LEASE_SECONDS = 7.0


def enabled(r):
    return (r.cache_salt or "").startswith(PREFIX)


def install(root, trace):
    from vllm.v1.core.kv_cache_manager import KVCacheManager as M
    from vllm.v1.core.sched.scheduler import Scheduler as S

    attach(S, M, root, trace)


def attach(S, M, root, trace):
    if getattr(M, "_residency_installed", False):
        return
    M._residency_installed = True
    dest = root / "work" / "residency.json"

    def drop(m, why):
        p = getattr(m, "_rua_pin", None)
        if p is None:
            return
        m._rua_pin = None
        m.block_pool.free_blocks(p["blocks"])
        trace(
            "residency_release",
            rid=p["rid"],
            salt=p["salt"],
            reason=why,
            pages=len(p["blocks"]),
            age_ms=round(1000 * (time.monotonic() - p["at"]), 3),
        )

    def observe(s, parent, force=False):
        """Publish on changes only, including the child completion boundary."""
        m = s.kv_cache_manager
        rid, salt = parent.request_id, parent.cache_salt
        pin = getattr(m, "_rua_pin", None)
        free = m.block_pool.get_num_free_blocks()
        marker = (rid, parent.num_prompt_tokens, free, bool(pin))
        if not force and getattr(m, "_rua_marker", None) == marker:
            return
        m._rua_marker = marker
        # All current templates share the first 8215+ tokens. Limit the
        # preflight to the stable text prefix. The request itself will be
        # matched independently, including salt and multi-modal metadata.
        limit = min(8192, parent.num_prompt_tokens - 1)
        n = 0
        if limit >= MIN_PREFIX:
            _, n, _ = m.coordinator.find_longest_cache_hit(parent.block_hashes, limit)
        refundable = 0
        child = None
        if pin and pin["salt"] == salt:
            refundable = sum(b.ref_cnt == 1 for b in pin["blocks"])
            child = pin["rid"]
        record = dict(
            salt=salt,
            parent=rid,
            prompt=parent.num_prompt_tokens,
            hit=n,
            free=free,
            refundable=refundable,
            previous=child,
            at=time.monotonic(),
        )
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(record))
        tmp.replace(dest)
        trace("residency_resident", **record)

    lookup = M.get_computed_blocks

    def match(m, request, *args, **kw):
        result = lookup(m, request, *args, **kw)
        if not (request.request_id.startswith("branch-") and enabled(request)):
            return result
        rid, salt = request.request_id, request.cache_salt
        if getattr(m, "_rua_seen", None) == rid:
            return result
        m._rua_seen = rid
        blocks, n, _ = result
        p = getattr(m, "_rua_pin", None)
        if p is not None:
            # Lookup finished before handoff. The engine is single-threaded.
            # The native allocator will acquire the matched references and
            # perform partial-page CoW with its own accounting.
            ids = {b.block_id for g in blocks.blocks for b in g if not b.is_null}
            trace(
                "residency_handoff",
                salt=salt,
                rid=rid,
                source=p["rid"],
                same_salt=p["salt"] == salt,
                hit=n,
                expected=p["n"],
                retained=sum(b.block_id in ids for b in p["blocks"]),
            )
            drop(m, "next_query")
            return result
        if n < MIN_PREFIX:
            trace("residency_miss", salt=salt, rid=rid, hit=n)
            return result
        # The parent owns its full attention pages. Add references only to
        # evictable checkpoint and tail pages which otherwise return to LRU
        # as soon as the child has copied its private partial state.
        pages = list(
            {
                b.block_id: b for g in blocks.blocks for b in g if not b.is_null and b.ref_cnt == 0
            }.values()
        )
        free = m.block_pool.get_num_free_blocks()
        if not pages or free - len(pages) < 90:
            trace("residency_unpinned", salt=salt, rid=rid, hit=n, pages=len(pages), free=free)
            return result
        # A hybrid hit includes attention pages and recurrent checkpoints.
        # Save page objects, never restore by numeric ID.
        managers = m.coordinator.single_type_managers
        recurrent = {
            b.block_id
            for mgr, group in zip(managers, blocks.blocks)
            if "Mamba" in type(mgr).__name__
            for b in group
            if not b.is_null
        }
        m.block_pool.touch(pages)
        m._rua_pin = dict(
            rid=rid, salt=salt, n=n, blocks=pages, recurrent=recurrent, at=time.monotonic()
        )
        trace(
            "residency_pin",
            salt=salt,
            rid=rid,
            hit=n,
            free=free,
            pages=len(pages),
            recurrent=sum(b.block_id in recurrent for b in pages),
            ids=[b.block_id for b in pages],
        )
        return result

    M.get_computed_blocks = match

    alloc = M.allocate_slots

    def allocate(m, request, *args, **kw):
        p = getattr(m, "_rua_pin", None)
        if p and request.request_id != p["rid"]:
            drop(m, "competing_request")
            p = None
        result = alloc(m, request, *args, **kw)
        if p and result is None:
            # No slots were committed on a failed capacity check. Give
            # capacity back to the native scheduler before any preemption.
            # Shed ordinary pages first. Never starve the active request to keep
            # a recurrent checkpoint. The allocator performs all native checks.
            keep = [b for b in p["blocks"] if b.block_id in p["recurrent"]]
            if 0 < len(keep) < len(p["blocks"]):
                shed = [b for b in p["blocks"] if b.block_id not in p["recurrent"]]
                p["blocks"] = keep
                m.block_pool.free_blocks(shed)
                trace("partial_release", rid=p["rid"], pages=len(shed), retained=len(keep))
                result = alloc(m, request, *args, **kw)
                if result is not None:
                    return result
            drop(m, "capacity")
            result = alloc(m, request, *args, **kw)
        return result

    M.allocate_slots = allocate

    schedule = S.schedule

    def tick(s, *args, **kw):
        m = s.kv_cache_manager
        pin = getattr(m, "_rua_pin", None)
        if pin and time.monotonic() - pin["at"] > LEASE_SECONDS:
            drop(m, "expired")
        out = schedule(s, *args, **kw)
        for rid, r in s.requests.items():
            if rid.startswith("rt-") and enabled(r):
                observe(s, r)
                break
        return out

    S.schedule = tick

    free_request = S._free_request

    def release(s, request, *args, **kw):
        k = enabled(request)
        if k and request.request_id.startswith("rt-"):
            drop(s.kv_cache_manager, "parent_done")
        result = free_request(s, request, *args, **kw)
        if k and request.request_id.startswith("branch-"):
            for rid, r in s.requests.items():
                if rid.startswith("rt-") and r.cache_salt == request.cache_salt:
                    observe(s, r, force=True)
                    break
        return result

    S._free_request = release

    resume = S._update_request_as_session

    def advance(s, session, change):
        if enabled(session):
            drop(s.kv_cache_manager, "parent_resume")
        return resume(s, session, change)

    S._update_request_as_session = advance
