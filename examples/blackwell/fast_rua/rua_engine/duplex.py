"""An episode-scoped, local duplex connection to the native streaming-input bridge."""

import asyncio
import hashlib
import json
import os
import traceback
import uuid

from .bridge import Bridge, root, trace


def verify(m):
    return hashlib.sha256(
        json.dumps(m, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


async def put(w, b):
    w.write(len(b).to_bytes(4, "big") + b)
    await w.drain()


from vllm.multimodal.media.connector import MediaConnector


class Pictures:
    # The API process is single-tenant. Each socket owns its own read-only decoded-image buffer.
    def __init__(self):
        self.hit = self.miss = 0
        self.buffer = {}
        self.orig = MediaConnector.fetch_image_async
        box = self

        async def fetch(connector, image_url, *, image_mode="RGB"):
            if not image_url.startswith("data:image/jpeg;base64,"):
                return await box.orig(connector, image_url, image_mode=image_mode)
            ident = (image_url, image_mode)
            if ident in box.buffer:
                box.hit += 1
                return box.buffer[ident]
            pic = await box.orig(connector, image_url, image_mode=image_mode)
            box.miss += 1
            box.buffer[ident] = pic
            return pic

        MediaConnector.fetch_image_async = fetch

    def clear(self):
        self.buffer.clear()
        MediaConnector.fetch_image_async = self.orig

    def stamp(self, req, key):
        keep = set()
        for msg in req.messages:
            if not isinstance(msg.get("content"), list):
                continue
            for p in msg["content"]:
                if p.get("type") != "image_url":
                    continue
                url = p["image_url"]["url"]
                keep.add(url)
                if url.startswith("data:image/jpeg;base64,"):
                    p["uuid"] = hashlib.sha256((key + url).encode()).hexdigest()
        for ident in list(self.buffer):
            if ident[0] not in keep:
                del self.buffer[ident]


class Duplex(Bridge):
    def __init__(self, app):
        super().__init__(app)
        self.serv = None
        self.owner = asyncio.Lock()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/rua/open":
            if self.serv is None:
                self.chat = scope["app"].state.openai_serving_chat
                engine = self.chat.engine_client
                if not self.installed:
                    self.orig = engine.generate
                    engine.generate = self.stream
                    self.installed = True
                name = str(root / "work/duplex.sock")
                self.serv = await asyncio.start_unix_server(self.receive, path=name)
                os.chmod(name, 0o600)
            await send({"type": "http.response.start", "status": 204, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        await super().__call__(scope, receive, send)

    async def receive(self, r, w):
        from vllm.entrypoints.openai.chat_completion.serving import (
            ChatCompletionRequest,
        )

        async with self.owner:
            conn = uuid.uuid4().hex
            gallery = Pictures()
            prev = []
            key = None
            options = None
            try:
                while True:
                    n = int.from_bytes(await asyncio.wait_for(r.readexactly(4), 60), "big")
                    if n == 0:
                        break
                    if not 0 < n < 14000000:
                        raise ValueError("frame size")
                    req = json.loads(await r.readexactly(n))
                    if key is None:
                        key = req["key"]
                        if not isinstance(key, str) or not key.startswith("rua-") or len(key) != 68:
                            raise ValueError("invalid session identifier")
                        options = req["options"]
                        assert options["cache_salt"] == key and options["model"] == "rua"
                    assert key == req["key"]
                    if req["reset"]:
                        prev = []
                    assert len(prev) == req["at"]
                    msgs = prev + req["data"]
                    assert verify(msgs) == req["digest"]
                    trace(
                        "wire",
                        salt=key,
                        conn=conn,
                        total=req["full"],
                        sent=n,
                        added=len(req["data"]),
                        reset=req["reset"],
                        verified=True,
                    )
                    # Only real messages are reconstructed. The OpenAI parser stays unchanged.
                    self.cut = False
                    modelreq = ChatCompletionRequest(
                        messages=__import__("copy").deepcopy(msgs), **options
                    )
                    gallery.stamp(modelreq, key)
                    stream = await self.chat.create_chat_completion(modelreq, raw_request=None)
                    if not hasattr(stream, "__aiter__"):
                        raise RuntimeError(str(stream)[:200])
                    async for s in stream:
                        if isinstance(s, str):
                            s = s.encode()
                        assert s
                        await put(w, s)
                    trace(
                        "picture_buffer",
                        salt=key,
                        hits=gallery.hit,
                        miss=gallery.miss,
                        live=len(gallery.buffer),
                    )
                    if self.cut:
                        await put(w, b"event: revoked\n\n")
                    await put(w, b"")
                    prev = msgs
                await self.end("episode")
                await put(w, b"closed")
            except Exception as e:
                trace(
                    "wire_error",
                    salt=key,
                    error=repr(e)[:180],
                    detail=traceback.format_exc()[-440:],
                )
                await self.end("wire_error")
            finally:
                gallery.clear()
                w.close()
