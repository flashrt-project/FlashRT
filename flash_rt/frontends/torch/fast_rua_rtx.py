"""Fast-RUA (Qwen3.5-family VLM agent, tool calls in qwen3_xml form) on RTX SM120: FlashRT native frontend.

Composition, each part owned by its module:
  flash_rt.models.qwen3_5.weights_rtx / pipeline_rtx   target decoder (one resident sequence)
  flash_rt.models.dflash2.drafter_rtx                   DFlash 2 drafts
  flash_rt.models.qwen3_5.speculative_rtx               greedy speculative cycle (one CUDA graph)
  this file                                             chat rendering, images, positions, model primitives

The frontend exposes primitives over the model's resident sequence; which prefix to keep, restore or capture is
the caller's policy (FlashRT Nexus ``PrefixSession``):
  prepare(messages, tools) -> Prepared (token keys, positions, images, message boundaries)
  state_regions() / committed() / rewind(length, pos) / reset()        the state a capsule freezes
  prefill(prep, start, cuts, at_cut) -> first token                    rows start .. end of prompt
  decode(first, max_tokens) -> tokens                                  speculative greedy decode
  respond(prep, start, tokens, tools) -> OpenAI-shaped reply
"""
from __future__ import annotations

import hashlib
import os
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from flash_rt import hybrid_sm120 as hy
from flash_rt.models.dflash2.drafter_rtx import DFlash2DrafterRtx
from flash_rt.models.qwen3_5.pipeline_rtx import HybridDecoderRtx
from flash_rt.models.qwen3_5.speculative_rtx import SpecDecoderRtx
from flash_rt.models.qwen3_5.weights_rtx import load_decoder

BF16, I32, I64 = torch.bfloat16, torch.int32, torch.int64


# ----------------------------------------------------------------------------------------------- tool calls
_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls(text: str, tools: list | None) -> tuple[str | None, list]:
    """qwen3_xml reply -> (content before the first call or None, [{"name", "arguments" (JSON string)}])."""
    types = {}
    for t in tools or []:
        f = t.get("function", t)
        props = (f.get("parameters") or {}).get("properties") or {}
        types[f.get("name")] = {k: (v.get("type") if isinstance(v, dict) else None) for k, v in props.items()}
    calls = []
    for m in _CALL.finditer(text):
        name = m.group(1).strip()
        args = {}
        for pm in _PARAM.finditer(m.group(2)):
            key, val = pm.group(1).strip(), pm.group(2)
            ty = types.get(name, {}).get(key)
            if ty not in (None, "string"):
                try:
                    val = json.loads(val)
                except (ValueError, TypeError):
                    pass
            args[key] = val
        calls.append({"name": name, "arguments": json.dumps(args, ensure_ascii=False)})
    i = text.find("<tool_call>")
    content = text if i < 0 else text[:i]
    content = content.strip()
    return (content or None), calls


# ----------------------------------------------------------------------------------------------- request
@dataclass
class Prepared:
    ids: torch.Tensor            # [S] int64 (CPU)
    keys: np.ndarray             # [S] int64: token ids, image tokens replaced by per-image keys
    pos3: torch.Tensor           # [S, 3] int32 (CPU) rotary positions
    images: list                 # [(start, n_tokens, pixels, grid_thw [3], hash)]; pixels: pixel_values [P, C] or a
                                 # callable returning them (computed on the device on demand)
    next_pos: int                # rotary position after the prompt
    boundaries: list             # rows where a user message starts (later turns may diverge there)
    system_end: int              # first user message start (end of system + tools): shared across episodes


@dataclass
class Timing:
    render_ms: float = 0.0
    vision_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    prefill_tokens: int = 0
    reused_tokens: int = 0
    cycles: int = 0
    new_tokens: int = 0


class FastRuaRenderer:
    """Chat rendering for Qwen3.5-family VLMs: the official chat template with tools (non-thinking), images through
    the checkpoint's image processor (cached by content), M-RoPE positions, token keys for prefix reuse (image
    tokens keyed by their image's hash) and the message boundaries where later turns may diverge."""

    def __init__(self, processor, image_token: int, merge: int, device="cuda"):
        self.proc = processor
        self.tok = processor.tokenizer
        self.image_token = image_token
        self.merge = merge
        self.device = device
        self._img_cache = {}                      # content digest -> (grid_thw, hash, data URL or file bytes)
        self._pix_cache = {}                      # content digest -> pixel_values on the device (most recent few)
        self._pending = {}                        # content digest -> future of CPU-processed pixel_values
        self._pool = None
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.user_tok = self.tok.encode("user", add_special_tokens=False)[0]
        self.image_pad = "<|image_pad|>"
        self._last = None                         # (text, ids, <|im_start|> char offsets, their token indices)

    def render_ids(self, messages: list, tools: list | None, add_generation_prompt=True):
        """Token ids and the (pixels, grid, hash) of each image, in order."""
        msgs, imgs = [], []
        for m in messages:
            m = dict(m)
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if p.get("type") == "image_url":
                        imgs.append(self._image(p["image_url"]["url"]))
                        parts.append({"type": "image"})
                    else:
                        parts.append(p)
                m["content"] = parts
            if m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    f = dict(tc.get("function", tc))
                    if isinstance(f.get("arguments"), str):
                        try:
                            f["arguments"] = json.loads(f["arguments"])
                        except ValueError:
                            pass
                    calls.append({**tc, "function": f})
                m["tool_calls"] = calls
            msgs.append(m)
        text = self.proc.apply_chat_template(msgs, tools=tools, tokenize=False,
                                             add_generation_prompt=add_generation_prompt, enable_thinking=False)
        pieces = text.split(self.image_pad)
        if len(pieces) - 1 != len(imgs):
            raise ValueError(f"{len(pieces) - 1} image placeholders for {len(imgs)} images")
        out = [pieces[0]]
        for (_, grid, _), piece in zip(imgs, pieces[1:]):
            out.append(self.image_pad * (int(grid.prod()) // (self.merge * self.merge)))
            out.append(piece)
        return torch.tensor(self._tokenize("".join(out)), dtype=I64), imgs

    def _tokenize(self, text: str) -> np.ndarray:
        """Token ids of text, reusing the previous call's ids up to the last <|im_start|> inside the common prefix:
        <|im_start|> is a special token, so the tokenization never merges across it."""
        mark = "<|im_start|>"
        start, ids = 0, np.empty(0, dtype=np.int64)
        if self._last is not None:
            ptext, pids, pchars, ptoks = self._last
            lo, hi = 0, min(len(text), len(ptext))      # longest common prefix (C-speed comparisons)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if text[:mid] == ptext[:mid]:
                    lo = mid
                else:
                    hi = mid - 1
            k = int(np.searchsorted(pchars, lo, side="right")) - 1
            if k >= 0:
                start, ids = int(pchars[k]), pids[: ptoks[k]]
        tail = np.asarray(self.tok(text[start:], add_special_tokens=False)["input_ids"], dtype=np.int64)
        ids = np.concatenate([ids, tail])
        chars = np.array([m.start() for m in re.finditer(re.escape(mark), text)], dtype=np.int64)
        toks = np.nonzero(ids == self.im_start)[0]
        if len(chars) == len(toks):
            self._last = (text, ids, chars, toks)
        else:                                   # literal marks that did not become the special token: no reuse
            self._last = None
        return ids

    def _image(self, url: str):
        """(pixels, grid_thw [3], hash) of an image: pixels() gives pixel_values [P, C] on the device (preprocessed
        there, bitwise equal to the CPU processor). One identity, the digest of the image's content, keys the grid,
        the pixels and the prefix keys (the hash): a data URL is its own content; a file is read once here and
        its bytes, not its path, are what the digest, the decode and any later recompute see (a file rewritten
        in place, e.g. a camera frame, is a new image)."""
        src = _image_source(url)
        key = hashlib.blake2b(src.encode() if isinstance(src, str) else src, digest_size=16,
                              person=b"url" if isinstance(src, str) else b"bytes").digest()
        hit = self._img_cache.get(key)
        if hit is None:
            grid = self._start(key, src)
            hit = (grid, int.from_bytes(key[:7], "little"), src)
            if len(self._img_cache) > 64:
                self._img_cache.pop(next(iter(self._img_cache)))
            self._img_cache[key] = hit
        grid, hsh, src = hit
        return _Pixels(self, key, src), grid, hsh

    def _start(self, key, src):
        """Grid of a new image, and its pixels under way: without resizing they are computed on the device now
        (bitwise equal to the CPU processor), else the CPU processor runs on a worker thread (its resampling
        differs from the device one) while the caller carries on."""
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        ip = self.proc.image_processor
        img = _load_image(src)
        h, w = smart_resize(img.height, img.width, factor=ip.patch_size * ip.merge_size,
                            min_pixels=ip.size["shortest_edge"], max_pixels=ip.size["longest_edge"])
        grid = torch.tensor([1, h // ip.patch_size, w // ip.patch_size])
        if (h, w) == (img.height, img.width):
            self._keep(key, ip(images=[img], return_tensors="pt", device=self.device)["pixel_values"])
        else:
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self._pool = ThreadPoolExecutor(max_workers=1)
            self._pending[key] = self._pool.submit(lambda: ip(images=[img], return_tensors="pt")["pixel_values"])
        return grid

    def _keep(self, key, pix):
        self._pix_cache[key] = pix
        while len(self._pix_cache) > 8:
            self._pix_cache.pop(next(iter(self._pix_cache)))

    def _pixels(self, key, src):
        """pixel_values on the device (waits for a pending CPU worker; recomputes an evicted image)."""
        fut = self._pending.pop(key, None)
        if fut is not None:
            self._keep(key, fut.result().to(self.device))
        pix = self._pix_cache.get(key)
        if pix is None:
            self._start(key, src)
            return self._pixels(key, src)
        return pix

    def prepare(self, messages: list, tools: list | None) -> Prepared:
        ids, imgs = self.render_ids(messages, tools)
        return self.layout(ids, imgs)

    def layout(self, ids: torch.Tensor, imgs: list) -> Prepared:
        """Keys, positions, image spans and boundaries of rendered ids."""
        S = ids.numel()
        keys = ids.numpy().astype(np.int64).copy()
        pos3 = torch.zeros(S, 3, dtype=I32)
        images = []
        is_img = (ids == self.image_token).numpy()
        cur, i, img_i = 0, 0, 0
        while i < S:
            if not is_img[i]:
                j = i
                while j < S and not is_img[j]:
                    j += 1
                n = j - i
                pos3[i:j] = (torch.arange(n, dtype=I32) + cur)[:, None]
                cur += n
                i = j
            else:
                pix, grid, *rest = imgs[img_i]
                gt, gh, gw = [int(x) for x in grid]
                lh, lw = gh // self.merge, gw // self.merge
                n = gt * lh * lw
                hsh = rest[0] if rest else int.from_bytes(hashlib.blake2b(pix.cpu().numpy().tobytes(), digest_size=7)
                                                          .digest(), "little")
                t_ = torch.arange(gt, dtype=I32).view(-1, 1, 1).expand(gt, lh, lw).reshape(-1)
                h_ = torch.arange(lh, dtype=I32).view(1, -1, 1).expand(gt, lh, lw).reshape(-1)
                w_ = torch.arange(lw, dtype=I32).view(1, 1, -1).expand(gt, lh, lw).reshape(-1)
                pos3[i:i + n, 0] = t_ + cur
                pos3[i:i + n, 1] = h_ + cur
                pos3[i:i + n, 2] = w_ + cur
                keys[i:i + n] = -(hsh + np.arange(n, dtype=np.int64)) - 1
                images.append((i, n, pix, grid, hsh))
                cur += max(lh, lw)
                i += n
                img_i += 1
        starts = np.nonzero((keys[:-1] == self.im_start) & (keys[1:] == self.user_tok))[0].tolist()
        # boundaries where a later turn may diverge: user messages holding a picture (the harness drops old
        # pictures), and the end of the system prompt (shared across episodes)
        img_starts = [i for (i, *_r) in images]
        bounds, j = [], 0
        for k, st in enumerate(starts):
            end = starts[k + 1] if k + 1 < len(starts) else S
            while j < len(img_starts) and img_starts[j] < st:
                j += 1
            if k == 0 or (j < len(img_starts) and img_starts[j] < end):
                bounds.append(st)
        return Prepared(ids=ids, keys=keys, pos3=pos3, images=images, next_pos=cur, boundaries=bounds,
                        system_end=starts[0] if starts else 0)



def _load_ids(src):
    if src is None:
        return None
    if isinstance(src, (str, Path)):
        src = Path(src)
        return torch.as_tensor(np.load(src) if src.suffix == ".npy" else torch.load(src, weights_only=False))
    return torch.as_tensor(src)


class _Pixels:
    """Pixel values of one image on demand (callable); ready() tells whether the call would not wait."""

    def __init__(self, renderer, key, src):
        self.r, self.key, self.src = renderer, key, src

    def __call__(self):
        return self.r._pixels(self.key, self.src)

    def ready(self) -> bool:
        fut = self.r._pending.get(self.key)
        return fut is None or fut.done()


class VisionGraphs:
    """The vision tower per image grid: the grid-dependent tensors (position interpolation, rotary ids, attention
    lengths) are computed once, patch embedding -> blocks -> merger is captured as a CUDA graph and replayed
    (same kernels as the eager module, so the same bits)."""

    def __init__(self, model, device, max_grids=4):
        self.m, self.dev, self.max_grids = model, device, max_grids
        self.graphs = {}
        self.pool = None

    @torch.no_grad()
    def __call__(self, pixel_values: torch.Tensor, grid) -> torch.Tensor:
        key = tuple(int(x) for x in grid)
        g = self.graphs.get(key)
        if g is None:
            if len(self.graphs) >= self.max_grids:
                self.graphs.pop(next(iter(self.graphs)))
            g = self.graphs[key] = self._capture(key, pixel_values.shape[1])
        buf, out, graph, _keep = g
        buf.copy_(pixel_values)
        graph.replay()
        return out

    def _capture(self, key, channels):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        m = self.m
        grid = torch.tensor([key], device=self.dev)
        idx, wts = M.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=m.num_grid_per_side, mode=m.interpolation_mode,
            align_corners=m.interpolation_align_corners, spatial_merge_size=m.config.spatial_merge_size, kwargs={})
        position_ids = M.get_vision_position_ids(grid, m.spatial_merge_size, kwargs={})
        cu, max_len = M.get_vision_attention_seqlens(grid, m.config, kwargs={})
        cu = cu.cpu()   # the SDPA path splits by cu_seqlens on the host
        pos = (m.pos_embed(idx) * wts[:, :, None]).sum(1)
        buf = torch.zeros(key[0] * key[1] * key[2], channels, dtype=BF16, device=self.dev)

        def fwd():
            h = m.patch_embed(buf)
            h = h + pos.to(h.dtype)
            pe = m.rotary_pos_emb(h, position_ids)
            h = h.reshape(h.shape[0], -1)
            for blk in m.blocks:
                h = blk(h, cu_seqlens=cu, max_seqlen=max_len, position_embeddings=pe)
            return m.merger(h)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fwd()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(graph, pool=self.pool):
            out = fwd()
        # tensors made outside the capture that the graph reads must outlive it
        return buf, out, graph, (pos, position_ids, idx, wts)


class FastRuaTorchFrontendRtx:
    def __init__(self, ckpt_dir, drafter_dir, max_seq=16384, prefill_chunk=1024, device="cuda", draft_vocab=None,
                 drafter_fp4=False, proj_fp4_src=None, vision=None):
        """draft_vocab: token ids (or a .pt / .npy file of them) the drafter proposes from; its LM head reads only
        those rows. None: the whole vocabulary. drafter_fp4: the drafter's large weights in NVFP4 (else FP8).
        proj_fp4_src: the unquantized checkpoint, to quantize the attention / DeltaNet projections to NVFP4 from
        it (else the checkpoint's FP8); env FRT_FASTRUA_PROJ_FP4_SRC as the default. vision: "native" (FlashRT
        kernels, BF16 GEMMs), "fp8" (the same with MXFP8 GEMMs) or "hf" (the transformers module in a graph);
        env FRT_FASTRUA_VISION as the default."""
        import os
        proj_fp4_src = proj_fp4_src or os.environ.get("FRT_FASTRUA_PROJ_FP4_SRC") or None
        from transformers import AutoProcessor
        self.ckpt = Path(ckpt_dir)
        self.dev = torch.device(device)
        hy.require_device(self.dev)
        hy.lib()
        self.proc = AutoProcessor.from_pretrained(str(ckpt_dir))
        self.tok = self.proc.tokenizer
        cfg = json.loads((self.ckpt / "config.json").read_text())
        self.image_token = int(cfg["image_token_id"])
        self.merge = int(cfg["vision_config"]["spatial_merge_size"])
        self.eos = {int(cfg["text_config"].get("eos_token_id", 248044)), self.tok.convert_tokens_to_ids("<|im_end|>")}
        gen = self.ckpt / "generation_config.json"
        if gen.is_file():
            e = json.loads(gen.read_text()).get("eos_token_id")
            self.eos |= set(e if isinstance(e, list) else [e])
        self.vision = self._load_vision(cfg)
        vision = vision or os.environ.get("FRT_FASTRUA_VISION", "native")
        if vision == "hf":
            self.vision_graphs = VisionGraphs(self.vision, self.dev)
        elif vision in ("native", "fp8"):
            from flash_rt.models.qwen3_5.vision_rtx import VisionRtx
            self.vision_graphs = VisionRtx(self.vision, self.dev, fp8=vision == "fp8")
        else:
            raise ValueError(f"vision: native, fp8 or hf (got {vision!r})")
        self._vision_stream = torch.cuda.Stream(device=self.dev)
        w = load_decoder(ckpt_dir, device, fp4_proj_src=proj_fp4_src)
        dcfg = json.loads((Path(drafter_dir) / "config.json").read_text())
        taps = dcfg["dflash_config"]["target_layer_ids"]
        self.target = HybridDecoderRtx(w, max_seq=max_seq, prefill_chunk=prefill_chunk, taps=taps, device=device)
        t = self.target
        vocab_ids = _load_ids(draft_vocab)
        if vocab_ids is None:
            head = lambda x, logits, R: t.head(x, logits, R, hy.EPI_F32)
        else:
            vocab_ids = torch.unique(vocab_ids.long())   # ascending
            sub = hy.Linear([hy.gather_rows(w.head[0], vocab_ids)], hy.Linear.ROWS_MAX, t.scratch, device=self.dev)
            head = lambda x, logits, R: sub(x, logits, R, hy.EPI_F32)
            self._draft_head = sub
        self.drafter = DFlash2DrafterRtx(drafter_dir, w.embed, head, w.geo.vocab, device, scratch=t.scratch,
                                         max_ctx_rows=t.Rm, vocab_ids=vocab_ids, fp4=drafter_fp4)
        self.spec = SpecDecoderRtx(t, self.drafter, stop_ids=self.eos, max_new=2048)
        self.max_seq = max_seq
        self._graph_ready = False
        self._first_dev = torch.zeros(1, dtype=I64, device=self.dev)
        self._first_host = torch.zeros(1, dtype=I64, pin_memory=True)
        self.renderer = FastRuaRenderer(self.proc, self.image_token, self.merge, device=self.dev)

    # ------------------------------------------------------------------------------------------ vision
    def _load_vision(self, cfg):
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
        from flash_rt.models.qwen3_5.reference_torch import Checkpoint
        vc = Qwen3_5VisionConfig(**cfg["vision_config"])
        vc._attn_implementation = "sdpa"
        prev = torch.get_default_dtype()
        torch.set_default_dtype(BF16)
        try:
            with torch.device(self.dev):
                m = Qwen3_5VisionModel(vc)
        finally:
            torch.set_default_dtype(prev)
        ck = Checkpoint(self.ckpt)
        sd = {k[len("model.visual."):]: ck.get(k, self.dev) for k in ck.map if k.startswith("model.visual.")}
        m.load_state_dict(sd, strict=True)
        return m.eval()

    @torch.no_grad()
    def _vision(self, pixel_values: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """Merged image embeddings [tokens, H] of one image (grid [1, 3])."""
        return self.vision_graphs(pixel_values.to(self.dev, BF16), grid.view(-1))

    # ------------------------------------------------------------------------------------------ rendering
    def prepare(self, messages: list, tools: list | None) -> Prepared:
        return self.renderer.prepare(messages, tools)

    # ------------------------------------------------------------------------------------------ model port
    def state_regions(self):
        """The state a capsule must freeze to resume at a committed row count (KV rows are positional)."""
        t, d = self.target, self.drafter
        return [("deltanet_recurrent", t.rec_state), ("deltanet_conv", t.conv_state), ("drafter_ring_k", d.ring_k),
                ("drafter_ring_v", d.ring_v), ("drafter_ring_pos", d.ring_pos)]

    def committed(self) -> int:
        return self.target.host_len

    def rewind(self, length: int, pos: int):
        t = self.target
        t.kv_len.fill_(length)
        t.pos.fill_(pos)
        t.host_len = length

    def reset(self):
        self.target.reset()

    def pos_at(self, prep: Prepared, row: int) -> int:
        """Rotary position of the row after `row` committed rows."""
        return prep.next_pos if row >= prep.ids.numel() else int(prep.pos3[row, 0])

    # ------------------------------------------------------------------------------------------ prefill / decode
    @torch.no_grad()
    def prefill(self, prep: Prepared, start: int, cuts=(), at_cut=None, tm: "Timing | None" = None,
                cut_sink=None) -> int:
        """Commit prompt rows start .. S-1 (the state must hold rows 0 .. start-1). cuts: rows where at_cut(row)
        is called right after the rows before it are committed. Returns the first generated token.
        cut_sink(row) -> sink | None (sink.views: state regions to fill, sink.commit()): the cuts before S are then
        captured inside one prefill segment (the DeltaNet and drafter states copied out at those rows) instead of
        splitting the prefill there (each split reads every weight once more); at_cut serves the cut at S."""
        t, d = self.target, self.drafter
        S = prep.ids.numel()
        if S + 16 > self.max_seq:
            raise ValueError(f"prompt {S} exceeds max_seq {self.max_seq}")
        t1 = time.perf_counter()
        emb = t.w.embed[prep.ids[start:].to(self.dev)]
        # images on a side stream, overlapping the prefill of the rows before the first of them
        todo = [(i, ntok, pix, grid) for (i, ntok, pix, grid, _) in prep.images if i + ntok > start]
        if any(i < start for i, *_ in todo):
            raise RuntimeError("an image straddles the reuse point")
        vs, cur = self._vision_stream, torch.cuda.current_stream()
        launched = []                               # (first row, event after its embedding)
        t_vis = [None, None]

        def launch(img):
            i, ntok, pix, grid = img
            px = pix() if callable(pix) else pix      # may wait for a CPU worker
            if not launched:
                vs.wait_stream(cur)                   # the embedding lookup
                emb.record_stream(vs)
            with torch.cuda.stream(vs):
                if t_vis[0] is None:
                    t_vis[0] = torch.cuda.Event(enable_timing=True)
                    t_vis[0].record()
                emb[i - start:i - start + ntok] = self._vision(px, grid.view(1, 3))
                e = torch.cuda.Event(enable_timing=True)
                e.record()
            launched.append((i, e))
            t_vis[1] = e

        # images whose pixels are ready go first; the others join right before the segment holding them, after the
        # text segments before them are queued
        pending = []
        for img in todo:
            if callable(img[2]) and hasattr(img[2], "ready") and not img[2].ready():
                pending.append(img)
            else:
                launch(img)
        pos3 = prep.pos3[start:].to(self.dev)
        window = d.window or (1 << 30)
        lo_ctx = S - window - d.B
        sinks = []   # (row, sink): captures inside the segment
        if cut_sink is not None:
            for c in sorted(set(c for c in cuts if start < c < S)):
                sk = cut_sink(c)
                if sk is not None:
                    sinks.append((c, sk))
            bounds = [S]
        else:
            bounds = sorted(set(c for c in cuts if start < c <= S)) or [S]
            if bounds[-1] != S:
                bounds.append(S)
        a = start
        logits = None
        waited = set()
        for b in bounds:
            while pending and pending[0][0] < b:
                launch(pending.pop(0))
            for n, (i, e) in enumerate(launched):
                if i < b and n not in waited:             # this segment holds the image's rows
                    cur.wait_event(e)
                    waited.add(n)
            def after_chunk(off, R, base=a):
                first = base + off
                # drafter context of the chunk's rows, split at the captures inside it (their ring state)
                seg = first
                for c in [c for c, _ in sinks if first < c <= first + R] + [first + R]:
                    lo = max(seg, lo_ctx)
                    if lo < c:
                        d.context(t.taps_buf[lo - first:c - first].view(c - lo, -1), c - lo,
                                  torch.tensor([lo], device=self.dev, dtype=I64))
                    for cc, sk in sinks:
                        if cc == c:
                            v = sk.views
                            v["drafter_ring_k"].copy_(d.ring_k)
                            v["drafter_ring_v"].copy_(d.ring_v)
                            v["drafter_ring_pos"].copy_(d.ring_pos)
                            if c == first + R:   # on the chunk boundary: the live DeltaNet states
                                v["deltanet_recurrent"].copy_(t.rec_state)
                                v["deltanet_conv"].copy_(t.conv_state)
                            sk.commit()
                    seg = c
            logits = t.append(emb[a - start:b - start], pos3[a - start:b - start], want_logits=(b == S),
                              after_chunk=after_chunk,
                              snaps=[(c - a, sk.views) for c, sk in sinks if a < c < b])
            t.pos.fill_(self.pos_at(prep, b))
            if at_cut is not None:
                at_cut(b)
            a = b
        # the first token through pinned memory stored by a kernel (a copy-engine read would queue behind a
        # capsule's ~10 ms device-to-host copy); this stream only
        self._first_dev.copy_(torch.argmax(logits).view(1))
        hy.call("frt_hy_put_host", self._first_dev.data_ptr(), self._first_host.data_ptr(), 1,
                torch.cuda.current_stream().cuda_stream, 1)
        torch.cuda.current_stream().synchronize()
        if tm is not None:
            tm.prefill_ms += (time.perf_counter() - t1) * 1e3   # includes the overlapped images
            tm.prefill_tokens += S - start
            if t_vis[0] is not None:
                tm.vision_ms += t_vis[0].elapsed_time(t_vis[1])  # device time of the images (overlapped)
        return int(self._first_host[0])

    @torch.no_grad()
    def decode(self, first: int, max_tokens: int, use_graph=True, tm: "Timing | None" = None) -> list:
        t0 = time.perf_counter()
        if use_graph and not self._graph_ready:
            self._warm_graph(first)
        # the KV rows stay inside max_seq: each cycle writes B verification rows past the committed ones
        max_tokens = max(1, min(max_tokens, self.max_seq - self.target.host_len - 2 * self.spec.B))
        toks, cycles = self.spec.generate(first, max_tokens, use_graph=use_graph)
        self.target.host_len = int(self.target.kv_len.item())
        if tm is not None:
            tm.decode_ms += (time.perf_counter() - t0) * 1e3
            tm.cycles += cycles
            tm.new_tokens += len(toks)
        return toks

    def committed_keys(self, prep: Prepared) -> np.ndarray:
        """Keys of the resident sequence after decode: the prompt + every emitted token but the pending last."""
        S = prep.ids.numel()
        committed = self.spec.emitted[: self.target.host_len - S]
        return np.concatenate([prep.keys, np.asarray(committed, dtype=np.int64)])

    def respond(self, prep: Prepared, start: int, toks: list, tools) -> dict:
        finish = "stop" if toks and toks[-1] in self.eos else "length"
        body = toks[:-1] if finish == "stop" else toks
        text = self.tok.decode(body, skip_special_tokens=False)
        content, calls = parse_tool_calls(text, tools)
        return {"text": text, "content": content, "calls": calls, "finish": "tool_calls" if calls else finish,
                "prompt_tokens": prep.ids.numel(), "completion_tokens": len(toks), "cached_tokens": start,
                "tokens": toks}

    def _warm_graph(self, first_token):
        """One eager cycle warms every kernel, then capture; the resident state is restored afterwards."""
        t, d, sp = self.target, self.drafter, self.spec
        saved = (t.rec_state.clone(), t.conv_state.clone(), t.kv_len.clone(), t.pos.clone(),
                 d.ring_k.clone(), d.ring_v.clone(), d.ring_pos.clone())
        sp.start(first_token)
        sp._cycle()
        torch.cuda.synchronize()
        sp.start(first_token)
        sp.capture()
        torch.cuda.synchronize()
        t.rec_state.copy_(saved[0]); t.conv_state.copy_(saved[1]); t.kv_len.copy_(saved[2]); t.pos.copy_(saved[3])
        d.ring_k.copy_(saved[4]); d.ring_v.copy_(saved[5]); d.ring_pos.copy_(saved[6])
        self._graph_ready = True


def _image_source(url):
    """What identifies an image: a data URL as given (its text is the content), else the bytes of the file it names
    (a local path or file:// URL), read now."""
    if isinstance(url, (bytes, bytearray)):
        return bytes(url)
    if url.startswith("data:"):
        return url
    if url.startswith("file://"):
        from urllib.parse import unquote, urlparse
        url = unquote(urlparse(url).path)
    elif "://" in url:
        raise ValueError(f"image_url: a data URL or a local file (got {url[:40]!r})")
    return Path(url).read_bytes()


def _load_image(src):
    """Decoded RGB image of an image source (_image_source)."""
    import base64
    import io
    from PIL import Image
    data = base64.b64decode(src.split(",", 1)[1]) if isinstance(src, str) else src
    return Image.open(io.BytesIO(data)).convert("RGB")
