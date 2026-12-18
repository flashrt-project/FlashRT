"""Project-scoped vLLM streaming-input adapter, one local simulator at a time."""

import asyncio
import dataclasses
import hashlib
import json
import os
import time
import traceback
import uuid
from pathlib import Path

root = Path(os.environ["RUA_RUN"])


def trace(kind, **kw):
    msg = dict(kind=kind, t=time.monotonic(), **kw)
    with (root / "logs/stream.jsonl").open("a") as f:
        print(json.dumps(msg), file=f)


def digest(ids):
    return hashlib.sha256(bytes(str(list(ids)), "ascii")).hexdigest()[:24]


def register():
    from vllm.v1.core.sched.scheduler import Scheduler

    if hasattr(Scheduler, "_rua_installed"):
        return
    Scheduler._rua_installed = True
    from . import retention

    retention.install(trace)
    from . import edges

    edges.activate()
    from . import attention, residency, rollback

    rollback.install(root, trace)
    residency.install(root, trace)
    attention.install(trace)
    finish = Scheduler.finish_requests

    def done(self, request_ids, finished_status):
        ids = finish(self, request_ids, finished_status)
        if "ABORT" in str(getattr(finished_status, "name", finished_status)):
            for item in ids or ():
                trace(
                    "core_cancel",
                    rid=item.request_id,
                    salt=item.cache_salt,
                    computed=item.num_computed_tokens,
                )
        return ids

    Scheduler.finish_requests = done
    old = Scheduler._update_request_as_session

    def update(self, session, change):
        if not (session.cache_salt or "").startswith("rua-"):
            return old(self, session, change)
        n = session.num_computed_tokens
        oldids = list(session._all_token_ids)
        # vLLM retains computed tokens, not necessarily the sampled end marker.
        # Restore every accepted but unmaterialized token before the tool observation.
        tail = oldids[n:]
        incoming = list(change.prompt_token_ids)
        mm = change.mm_features or []
        for feature in mm:
            p = feature.mm_position
            feature.mm_position = dataclasses.replace(p, offset=p.offset + len(tail))
        change.prompt_token_ids = tail + incoming
        block = self.kv_cache_manager.get_blocks(session.request_id)
        keys = [b.block_id for group in block.blocks for b in group if not b.is_null]
        result = old(self, session, change)
        newids = list(session._all_token_ids)
        match = newids == oldids + incoming and session.num_computed_tokens == n
        trace(
            "resume",
            salt=session.cache_salt,
            rid=session.request_id,
            kept=n,
            old=len(oldids),
            repair=tail[-10:],
            delta=len(incoming),
            blocks=len(keys),
            images=len(mm),
            all_images=len(session.mm_features or []),
            length=len(newids),
            digest=digest(newids),
            ok=match,
        )
        return result

    Scheduler._update_request_as_session = update
    trace("loaded", pid=os.getpid())


def media(x):
    return list(x.get("mm_hashes", {}).get("image", []))


def suffix(x, cut, skip):
    from vllm.inputs.engine import mm_input, tokens_input

    tok = list(x["prompt_token_ids"][cut:])
    assert tok
    m = media(x)[skip:]
    if not m:
        return tokens_input(tok, cache_salt=x["cache_salt"])
    pos = [
        dataclasses.replace(q, offset=q.offset - cut) for q in x["mm_placeholders"]["image"][skip:]
    ]
    assert all(q.offset >= 0 and q.offset + q.length <= len(tok) for q in pos)
    items = list(x["mm_kwargs"]["image"][skip:])
    assert len(m) == len(items) == len(pos)
    return mm_input(tok, {"image": items}, {"image": m}, {"image": pos}, cache_salt=x["cache_salt"])


class Session:
    def __init__(self, gen, sp, key, kw):
        self.key = key
        self.rid = "rt-" + uuid.uuid4().hex
        self.queue = asyncio.Queue()
        kw.pop("reasoning_ended", None)
        kw.pop("reasoning_parser_kwargs", None)
        self.source = gen(self.input_stream(), sp, self.rid, **kw)
        self.history = []
        self.raw = []
        self.last = []
        self.images = []
        self.finished = False

    async def input_stream(self):
        from vllm.engine.protocol import StreamingInput

        while True:
            item = await self.queue.get()
            if item is None:
                break
            yield StreamingInput(prompt=item[0], sampling_params=item[1])

    async def close(self):
        if self.finished:
            return
        self.finished = True
        await self.queue.put(None)
        try:
            async with asyncio.timeout(5):
                async for _ in self.source:
                    pass
        finally:
            await self.source.aclose()

    def split(self, x):
        ids = x["prompt_token_ids"]
        if ids[: len(self.history)] != self.history or media(x)[: len(self.images)] != self.images:
            return None, "window"
        if not self.last or self.last[-1] != 248046:
            return None, "no_end"
        try:
            cut = ids.index(248046, len(self.history)) + 1
        except ValueError:
            return None, "boundary"
        if cut >= len(ids):
            return None, "empty"
        if len(self.raw) + len(ids) - cut + 512 > 16384:
            return None, "length"
        return cut, "exact" if ids[len(self.history) : cut] == self.last else "raw"


class Bridge:
    def __init__(self, app):
        self.app = app
        self.current = None
        self.installed = False
        self.lock = asyncio.Lock()

    async def end(self, why):
        if self.current is not None:
            s = self.current
            self.current = None
            await s.close()
            trace("close", salt=s.key, rid=s.rid, reason=why)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/rua/end":
            key = dict(scope["headers"]).get(b"x-live-key", b"").decode()
            async with self.lock:
                if self.current and self.current.key == key:
                    await self.end("episode")
            await send({"type": "http.response.start", "status": 204, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        if (
            scope["type"] == "http"
            and scope["path"] == "/v1/chat/completions"
            and not self.installed
        ):
            engine = scope["app"].state.openai_serving_chat.engine_client
            self.orig = engine.generate
            engine.generate = self.stream
            self.installed = True
        return await self.app(scope, receive, send)

    async def stream(self, prompt, sampling_params, request_id, **kw):
        key = prompt.get("cache_salt") or ""
        if (
            key.startswith("rua-")
            and sampling_params.max_tokens in (136, 82)
            and self.current
            and self.current.key == key
        ):
            mode = "carry" if sampling_params.max_tokens == 136 else "miss"
            rid = "branch-" + mode + "-" + uuid.uuid4().hex
            parent = self.current.rid
            ids = prompt["prompt_token_ids"]
            n = next(
                (i for i, (a, b) in enumerate(zip(ids, self.current.raw)) if a != b),
                min(len(ids), len(self.current.raw)),
            )
            trace("predict", salt=key, rid=rid, mode=mode, parent=parent, common=n, length=len(ids))
            if n < 7600 or len(ids) > 10000:
                raise ValueError("unmatched prediction prefix")
            first = True
            async for item in self.orig(prompt, sampling_params, rid, **kw):
                if first and item.outputs:
                    trace("child_first", salt=key, rid=rid, mode=mode)
                    first = False
                yield item
            trace(
                "child_done",
                salt=key,
                rid=rid,
                mode=mode,
                live=self.current is not None and self.current.rid == parent,
            )
            return
        if not key.startswith("rua-") or sampling_params.max_tokens == 1:
            async for item in self.orig(prompt, sampling_params, request_id, **kw):
                yield item
            return
        if len(key) != 68 or any(ch not in "0123456789abcdef" for ch in key[4:]):
            raise ValueError("malformed episode salt")
        async with self.lock:
            try:
                async for item in self.step(prompt, sampling_params, key, kw):
                    yield item
            except BaseException as e:
                trace("failure", salt=key, error=repr(e)[:220], tb=traceback.format_exc()[-650:])
                await self.end("failed")
                raise

    async def step(self, x, sp, key, kw):
        t0 = time.monotonic()
        reason = "start"
        cut = None
        if self.current:
            if self.current.key == key:
                cut, reason = self.current.split(x)
            else:
                reason = "episode"
            if cut is None:
                await self.end(reason)
        if self.current is None:
            self.current = Session(self.orig, sp, key, kw)
        s = self.current
        ids = list(x["prompt_token_ids"])
        chunk = x if cut is None else suffix(x, cut, len(s.images))
        joined = s.raw + list(chunk["prompt_token_ids"])
        trace(
            "push",
            salt=key,
            rid=s.rid,
            full=len(ids),
            count=len(chunk["prompt_token_ids"]),
            actual=len(joined),
            images=len(media(chunk)),
            reason=reason,
            digest=digest(joined),
        )
        s.history = ids
        s.images = media(x)
        s.last = []
        stamp = root / "work" / "parent.json"
        temp = stamp.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(salt=key, parent=s.rid, since=time.monotonic())))
        temp.replace(stamp)
        await s.queue.put((chunk, sp))
        first = None
        path = root / "work" / (key + ".jpeg")
        while True:
            item = await asyncio.wait_for(anext(s.source), timeout=42)
            if not item.outputs:
                continue
            if first is None:
                first = time.monotonic() - t0
            out = item.outputs[0]
            s.last.extend(out.token_ids)
            done = out.finish_reason is not None
            if len(s.last) == len(out.token_ids) and s.last:
                trace("began", salt=key, rid=s.rid, n=len(s.last))
            if not done and path.exists():
                photo = path.read_bytes()
                trace(
                    "observation",
                    salt=key,
                    rid=s.rid,
                    received=len(s.last),
                    photo=hashlib.sha256(photo).hexdigest(),
                )
                path.unlink()
                self.current = None
                # AsyncLLM.generate handles GeneratorExit by aborting the internal request ID.
                (root / "work" / ("fork-" + s.rid)).touch()
                await s.queue.put(None)
                await s.source.aclose()
                s.finished = True
                trace("abort", salt=key, rid=s.rid, received=len(s.last))
                self.cut = True
                return
            # Present a normal per-decision response to the unmodified OpenAI tool parser.
            item.prompt_token_ids = ids
            item.finished = done
            if done:
                s.raw = joined + s.last
                trace(
                    "reply",
                    salt=key,
                    rid=s.rid,
                    first=first,
                    elapsed=time.monotonic() - t0,
                    output=len(s.last),
                    stop=s.last[-1:] or [],
                    finish=out.finish_reason,
                )
            yield item
            if done:
                break
