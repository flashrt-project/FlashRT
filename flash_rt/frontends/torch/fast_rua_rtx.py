"""Fast-RUA (Qwen3.5-family VLM agent, tool calls in qwen3_xml form) on RTX SM120: FlashRT native frontend.

Composition, each part owned by its module:
  flash_rt.models.qwen3_5.weights_rtx / pipeline_rtx   target decoder (one resident sequence)
  flash_rt.models.dflash2.drafter_rtx                   DFlash 2 drafts
  flash_rt.models.qwen3_5.speculative_rtx               greedy speculative cycle (one CUDA graph)
  this file                                             chat rendering, images, positions, the session's resident
                                                        prefix, tool-call parsing

Session: the frontend keeps one resident conversation. A request is rendered to token keys (image tokens keyed by
their image's hash); the longest common prefix with the resident keys decides how much is reused. DeltaNet state
is not prefix-addressable, so the state is snapshotted at every request's prompt end; a request restores the
latest snapshot at or before the common prefix (KV needs only its length restored) and prefills the rest.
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


@dataclass
class Snapshot:
    length: int
    pos: int
    rec: torch.Tensor
    conv: torch.Tensor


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


class FastRuaTorchFrontendRtx:
    def __init__(self, ckpt_dir, drafter_dir, max_seq=16384, prefill_chunk=1024, device="cuda", max_snapshots=16):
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
        self.drafter = DFlash2DrafterRtx(drafter_dir, w.embed, head, w.geo.vocab, device, dense=t.dense)
        self.spec = SpecDecoderRtx(t, self.drafter, stop_ids=self.eos, max_new=2048)
        self.max_seq = max_seq
        self.keys = np.zeros(0, dtype=np.int64)   # resident sequence keys (committed rows)
        self.snaps: list[Snapshot] = []
        self.max_snapshots = max_snapshots
        self._graph_ready = False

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
        from PIL import Image
        msgs, imgs = [], []
        for m in messages:
            m = dict(m)
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if p.get("type") == "image_url":
                        imgs.append(_load_image(p["image_url"]["url"]))
                        parts.append({"type": "image"})
                    elif p.get("type") == "image":
                        imgs.append(p["image"])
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
        text = self.proc.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        enc = self.proc(text=[text], images=imgs or None, return_tensors="pt")
        ids = enc["input_ids"][0].to(I64)
        S = ids.numel()
        keys = ids.numpy().astype(np.int64).copy()
        pos3 = torch.zeros(S, 3, dtype=I32)
        images = []
        is_img = (ids == self.image_token).numpy()
        grids = enc.get("image_grid_thw")
        pv = enc.get("pixel_values")
        cur, i, img_i, patch_off = 0, 0, 0, 0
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
                gt, gh, gw = [int(x) for x in grids[img_i]]
                lh, lw = gh // self.merge, gw // self.merge
                n = gt * lh * lw
                npatch = gt * gh * gw
                pix = pv[patch_off:patch_off + npatch]
                hsh = int.from_bytes(hashlib.blake2b(pix.numpy().tobytes(), digest_size=7).digest(), "little")
                t_ = torch.arange(gt, dtype=I32).view(-1, 1, 1).expand(gt, lh, lw).reshape(-1)
                h_ = torch.arange(lh, dtype=I32).view(1, -1, 1).expand(gt, lh, lw).reshape(-1)
                w_ = torch.arange(lw, dtype=I32).view(1, 1, -1).expand(gt, lh, lw).reshape(-1)
                pos3[i:i + n, 0] = t_ + cur
                pos3[i:i + n, 1] = h_ + cur
                pos3[i:i + n, 2] = w_ + cur
                keys[i:i + n] = -(hsh + np.arange(n, dtype=np.int64)) - 1
                images.append((i, n, pix, grids[img_i], hsh))
                cur += max(lh, lw)
                i += n
                img_i += 1
                patch_off += npatch
        return Prepared(ids=ids, keys=keys, pos3=pos3, images=images, next_pos=cur)

    # ------------------------------------------------------------------------------------------ session
    def _snapshot(self, length: int, pos: int):
        t = self.target
        if self.snaps and self.snaps[-1].length == length:
            return
        snap = Snapshot(length, pos, t.rec_state.to("cpu", non_blocking=True).pin_memory()
                        if False else t.rec_state.clone(), t.conv_state.clone())
        self.snaps = [s for s in self.snaps if s.length < length] + [snap]
        # keep the GPU copies of the most recent few, older ones on the host
        for s in self.snaps[:-2]:
            if s.rec.is_cuda:
                s.rec = s.rec.to("cpu").pin_memory()
                s.conv = s.conv.to("cpu").pin_memory()
        if len(self.snaps) > self.max_snapshots:
            self.snaps = self.snaps[:1] + self.snaps[-(self.max_snapshots - 1):]

    def _restore(self, lcp: int) -> int:
        """Restore the latest snapshot at or before lcp; returns its length (0: fresh)."""
        t = self.target
        best = None
        for s in self.snaps:
            if s.length <= lcp:
                best = s
        if best is None:
            t.reset()
            self.keys = self.keys[:0]
            return 0
        if best.length == len(self.keys):
            return best.length   # resident state is exactly this snapshot (nothing appended after it)
        t.rec_state.copy_(best.rec, non_blocking=True)
        t.conv_state.copy_(best.conv, non_blocking=True)
        t.kv_len.fill_(best.length)
        t.pos.fill_(best.pos)
        t.host_len = best.length
        self.keys = self.keys[: best.length]
        self.snaps = [s for s in self.snaps if s.length <= best.length]
        return best.length

    def reset_session(self):
        self.target.reset()
        self.keys = self.keys[:0]
        self.snaps = []

    # ------------------------------------------------------------------------------------------ generate
    @torch.no_grad()
    def generate(self, messages, tools=None, max_tokens=512, use_graph=True) -> dict:
        tm = Timing()
        t0 = time.perf_counter()
        prep = self.prepare(messages, tools)
        S = prep.ids.numel()
        if S + max_tokens + 16 > self.max_seq:
            raise ValueError(f"prompt {S} + {max_tokens} exceeds max_seq {self.max_seq}")
        n = min(len(self.keys), S)
        diff = np.nonzero(self.keys[:n] != prep.keys[:n])[0]
        lcp = int(diff[0]) if len(diff) else n
        if lcp == S:  # the whole prompt is resident: recompute its last row for the first token
            lcp = S - 1
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        tm.render_ms = (t1 - t0) * 1e3
        t = self.target
        if lcp >= len(self.keys) and len(self.keys) == t.host_len and len(self.keys) > 0:
            start = len(self.keys)          # the resident sequence is a prefix of this prompt: append
        else:
            start = self._restore(lcp)
        tm.reused_tokens = start
        # embeddings of rows start .. S-1 (vision for images that start in this range)
        emb = t.w.embed[prep.ids[start:].to(self.dev)]
        for (i, ntok, pix, grid, _) in prep.images:
            if i + ntok <= start:
                continue
            if i < start:
                raise RuntimeError("an image straddles the reuse point")
            feats = self._vision(pix, grid.view(1, 3))
            emb[i - start:i - start + ntok] = feats.to(BF16)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        tm.vision_ms = (t2 - t1) * 1e3
        pos3 = prep.pos3[start:].to(self.dev)
        d = self.drafter
        window = d.window or (1 << 30)

        def after_chunk(a, R):
            # drafter context for the rows of this chunk inside the final window
            first = start + a
            lo = max(first, S - window - d.B)
            if lo < first + R:
                off = lo - first
                feats = [t.taps_buf[k][off:R] for k in range(len(t.taps))]
                d.context(feats, R - off, torch.tensor([lo], device=self.dev, dtype=I64))
        logits = t.append(emb, pos3, want_logits=True, after_chunk=after_chunk)
        t.pos.fill_(prep.next_pos)
        first = int(torch.argmax(logits))
        self.keys = prep.keys.copy()
        self._snapshot(S, prep.next_pos)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        tm.prefill_ms = (t3 - t2) * 1e3
        tm.prefill_tokens = S - start
        if use_graph and not self._graph_ready:
            self._warm_graph(first)
        toks, cycles = self.spec.generate(first, max_tokens, use_graph=use_graph)
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        tm.decode_ms = (t4 - t3) * 1e3
        tm.cycles = cycles
        tm.new_tokens = len(toks)
        # resident rows now: the prompt + every emitted token but the last (the pending anchor)
        t.host_len = int(t.kv_len.item())
        committed = self.spec.emitted[: t.host_len - S]
        self.keys = np.concatenate([prep.keys, np.asarray(committed, dtype=np.int64)])
        finish = "stop" if toks and toks[-1] in self.eos else "length"
        body = toks[:-1] if finish == "stop" else toks
        text = self.tok.decode(body, skip_special_tokens=False)
        content, calls = parse_tool_calls(text, tools)
        return {"text": text, "content": content, "calls": calls, "finish": "tool_calls" if calls else finish,
                "prompt_tokens": S, "completion_tokens": len(toks), "cached_tokens": start, "timing": tm,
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
