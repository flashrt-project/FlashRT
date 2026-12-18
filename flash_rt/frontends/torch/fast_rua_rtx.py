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
    images: list                 # [(start, n_tokens, pixel_values [P, C], grid_thw [3], hash)]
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

    def __init__(self, processor, image_token: int, merge: int):
        self.proc = processor
        self.tok = processor.tokenizer
        self.image_token = image_token
        self.merge = merge
        self._img_cache = {}                      # data URL digest -> (pixel_values, grid_thw)
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.user_tok = self.tok.encode("user", add_special_tokens=False)[0]
        self.image_pad = "<|image_pad|>"

    def render_ids(self, messages: list, tools: list | None, add_generation_prompt=True):
        """Token ids and the (pixel_values, grid) of each image, in order."""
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
        for (pix, grid, *_), piece in zip(imgs, pieces[1:]):
            out.append(self.image_pad * (int(grid.prod()) // (self.merge * self.merge)))
            out.append(piece)
        ids = torch.tensor(self.tok("".join(out), add_special_tokens=False)["input_ids"], dtype=I64)
        return ids, imgs

    def _image(self, url: str):
        """(pixel_values [P, C], grid_thw [3]) of an image, cached by content."""
        key = hashlib.blake2b(url.encode() if isinstance(url, str) else url, digest_size=16).digest()
        hit = self._img_cache.get(key)
        if hit is None:
            img = _load_image(url)
            out = self.proc.image_processor(images=[img], return_tensors="pt")
            pix = out["pixel_values"]
            hsh = int.from_bytes(hashlib.blake2b(pix.numpy().tobytes(), digest_size=7).digest(), "little")
            hit = (pix, out["image_grid_thw"][0], hsh)
            if len(self._img_cache) > 256:
                self._img_cache.pop(next(iter(self._img_cache)))
            self._img_cache[key] = hit
        return hit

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
                hsh = rest[0] if rest else int.from_bytes(hashlib.blake2b(pix.numpy().tobytes(), digest_size=7).digest(),
                                                          "little")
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



class FastRuaTorchFrontendRtx:
    def __init__(self, ckpt_dir, drafter_dir, max_seq=16384, prefill_chunk=1024, device="cuda"):
        from transformers import AutoProcessor
        self.ckpt = Path(ckpt_dir)
        self.dev = torch.device(device)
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
        w = load_decoder(ckpt_dir, device)
        dcfg = json.loads((Path(drafter_dir) / "config.json").read_text())
        taps = dcfg["dflash_config"]["target_layer_ids"]
        self.target = HybridDecoderRtx(w, max_seq=max_seq, prefill_chunk=prefill_chunk, taps=taps, device=device)
        t = self.target
        head = lambda x, logits, R: t.head(x, logits, R, hy.EPI_F32)
        self.drafter = DFlash2DrafterRtx(drafter_dir, w.embed, head, w.geo.vocab, device, scratch=t.scratch,
                                         max_ctx_rows=t.Rm)
        self.spec = SpecDecoderRtx(t, self.drafter, stop_ids=self.eos, max_new=2048)
        self.max_seq = max_seq
        self._graph_ready = False
        self.renderer = FastRuaRenderer(self.proc, self.image_token, self.merge)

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
        out = self.vision(pixel_values.to(self.dev, BF16), grid.to(self.dev))
        return out.pooler_output if hasattr(out, "pooler_output") else out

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
    def prefill(self, prep: Prepared, start: int, cuts=(), at_cut=None, tm: "Timing | None" = None) -> int:
        """Commit prompt rows start .. S-1 (the state must hold rows 0 .. start-1). cuts: rows where at_cut(row)
        is called right after the rows before it are committed. Returns the first generated token."""
        t, d = self.target, self.drafter
        S = prep.ids.numel()
        if S + 16 > self.max_seq:
            raise ValueError(f"prompt {S} exceeds max_seq {self.max_seq}")
        t0 = time.perf_counter()
        emb = t.w.embed[prep.ids[start:].to(self.dev)]
        for (i, ntok, pix, grid, _) in prep.images:
            if i + ntok <= start:
                continue
            if i < start:
                raise RuntimeError("an image straddles the reuse point")
            emb[i - start:i - start + ntok] = self._vision(pix, grid.view(1, 3)).to(BF16)
        if tm is not None:
            torch.cuda.synchronize()
            tm.vision_ms += (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        pos3 = prep.pos3[start:].to(self.dev)
        window = d.window or (1 << 30)
        lo_ctx = S - window - d.B
        bounds = sorted(set(c for c in cuts if start < c <= S)) or [S]
        if bounds[-1] != S:
            bounds.append(S)
        a = start
        logits = None
        for b in bounds:
            def after_chunk(off, R, base=a):
                first = base + off
                lo = max(first, lo_ctx)
                if lo < first + R:
                    k = lo - first
                    d.context(t.taps_buf[k:R].view(R - k, -1), R - k, torch.tensor([lo], device=self.dev, dtype=I64))
            logits = t.append(emb[a - start:b - start], pos3[a - start:b - start], want_logits=(b == S),
                              after_chunk=after_chunk)
            t.pos.fill_(self.pos_at(prep, b))
            if at_cut is not None:
                at_cut(b)
            a = b
        if tm is not None:
            torch.cuda.synchronize()
            tm.prefill_ms += (time.perf_counter() - t1) * 1e3
            tm.prefill_tokens += S - start
        return int(torch.argmax(logits))

    @torch.no_grad()
    def decode(self, first: int, max_tokens: int, use_graph=True, tm: "Timing | None" = None) -> list:
        t0 = time.perf_counter()
        if use_graph and not self._graph_ready:
            self._warm_graph(first)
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


def _load_image(url: str):
    import base64
    import io
    from PIL import Image
    if url.startswith("data:"):
        data = base64.b64decode(url.split(",", 1)[1])
        return Image.open(io.BytesIO(data)).convert("RGB")
    return Image.open(url).convert("RGB")
