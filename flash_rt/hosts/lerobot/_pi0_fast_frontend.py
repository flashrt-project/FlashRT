"""The π0-FAST frontend as LeRobot drives it.

The native frontend tokenizes a prompt itself, builds and calibrates its graphs for that one prompt, writes
"Action: " without computing it, and picks every action token among the 2048 of the FAST range, where the end marker
is not: it decodes to its step limit. It also embeds a token with the output head, which openpi's checkpoints tie to
the embedding and LeRobot trains apart. :class:`HostPi0FastMixin` drives the same kernels with what the policy has:

* token ids of any length per call. The vision tower is one graph for every prompt; the language model runs launch by
  launch (its kernels are long, a graph gains nothing), so a new prompt length costs nothing;
* an odd prompt runs with one more row, as the attention needs, that nothing attends to and the first generated
  token takes the place of; the native frontend keeps a copy of the last token there and shifts every later position;
* the policy's greedy tokens: the most likely of the whole vocabulary, up to its end marker or its step limit;
* every product in FP16 or bfloat16. The native ones are FP8 with one scale a tensor, and that is too coarse for this
  policy: LeRobot's own language model rounded so chooses a third of its tokens otherwise.

It reads the native frontend's internals (weights, buffers), so a change there is followed here.
"""

from __future__ import annotations

import ctypes
import functools

import torch

from flash_rt.frontends.torch import pi0fast as native_module
from flash_rt.models.pi0fast import pipeline as P

HEAD_ROWS = 32              # rows of the whole-vocabulary product at a time (its output is 0.5 MB a row)
STEPS_AHEAD = 64            # decoded before the whole vocabulary is asked; a chunk of actions has 25 to 45 tokens


def _copy(to: int, start: int, size: int, stream: int) -> None:
    native_module._cudart.cudaMemcpyAsync(ctypes.c_void_p(to), ctypes.c_void_p(start), ctypes.c_size_t(size), 3,
                                          ctypes.c_void_p(stream))


class _VisionKernels:
    """The kernels module as the native vision pass calls it, its FP8 entries computed in FP16."""

    def __init__(self, module, gemm):
        self._module, self._gemm = module, gemm

    def __getattr__(self, name):
        return getattr(self._module, name)

    def layer_norm_fp8(self, x, out, weight, bias, rows, width, eps, stream):
        self._module.layer_norm_fp16(x, weight, bias, out, rows, width, eps, stream)

    def quantize_fp8_static_fp16(self, x, out, scale, n, stream):
        _copy(out, x, 2 * n, stream)

    def fp8_gemm_descale_fp16(self, a, b, out, m, n, k, scale_a, scale_b, stream):
        self._gemm.fp16_nn(a, b, out, m, n, k, stream)


class _LanguageKernels:
    """The kernels module as the native language model calls it, with

    * the FP8 entries computed without rounding to FP8: the products take FP16 weights and inputs where their output is
      FP16, bfloat16 ones where it is bfloat16 (it may be beyond FP16's range). The pipeline finds a layer's weights
      at so many bytes of FP8 behind the first; ``weights`` are the (address, bytes) it counts in, and there are two
      bytes a value here;
    * the attention of the prefill over the prompt's own rows only."""

    cutlass_fp8_wide = None     # the pipeline looks for this name: without it, it splits a product FP8 cannot compute

    def __init__(self, module, gemm, weights, ones: int):
        self._module, self._gemm, self._weights, self._ones = module, gemm, weights, ones
        self.valid = None       # the prefix without its padding row, while a prefill is launched

    def __getattr__(self, name):
        return getattr(self._module, name)

    def _at(self, address: int) -> int:
        start = next(start for start, size in self._weights if start <= address < start + size)
        return start + 2 * (address - start)

    def rms_norm_fp8_noweight_bf16(self, x, out, rows, width, scale, stream):
        self._module.rms_norm(x, self._ones, out, rows, width, 1e-6, stream)
        self._module.cast_bf16_to_fp16(out, out, rows * width, stream)

    def residual_add_rms_norm_fp8_noweight_bf16(self, x, more, out, rows, width, scale, stream):
        self._module.residual_add(x, more, rows * width, stream)
        self.rms_norm_fp8_noweight_bf16(x, out, rows, width, scale, stream)

    def quantize_fp8_static_fp16(self, x, out, scale, n, stream):
        self._module.cast_fp16_to_bf16(x, out, n, stream)

    def gate_geglu_merged_fp8_fp16(self, gate, out, rows, width, scale, stream):
        self._module.cast_fp16_to_bf16(gate, gate, rows * width * 2, stream)
        self._module.gate_geglu_merged(gate, out, rows, width, stream)

    def fp8_gemm_descale_fp16(self, a, b, out, m, n, k, scale_a, scale_b, stream):
        self._gemm.fp16_nn(a, self._at(b), out, m, n, k, stream)

    def fp8_gemm_descale_bf16out(self, a, b, out, m, n, k, scale_a, scale_b, stream):
        self._gemm.bf16_nn(a, self._at(b), out, m, n, k, stream)

    def attention_qkv_fp16(self, ctx, q, k, v, logits, out, rows, keys, heads, width, scale, stream):
        if self.valid is None or self.valid == keys:
            self._module.attention_qkv_fp16(ctx, q, k, v, logits, out, rows, keys, heads, width, scale, stream)
        else:
            self._module.attention_qkv_fp16_padded(ctx, q, k, v, logits, out, rows, self.valid, heads, width, scale,
                                                   stream)


class HostPi0FastMixin:
    """See the module's text; mixed in front of the native class."""

    holds_calibration = True        # nothing to calibrate: no product has a scale

    def __init__(self, checkpoint_dir: str, *, num_views: int, max_decode_steps: int, end: int, likely, **kwargs):
        """``end``: the end marker's id. ``likely``: the ids a decoding step looks at first (see :meth:`_decode`)."""
        super().__init__(checkpoint_dir, num_views=num_views, max_decode_steps=max_decode_steps, **kwargs)
        self.end = int(end)
        self._kernels = self._language_kernels()
        likely = torch.as_tensor(sorted({int(i) for i in likely} | {self.end}), device="cuda")
        self._likely, self._likely_head = likely, self.embedding_weight[likely]
        self._hidden = torch.empty(max_decode_steps, self.De, dtype=torch.float16, device="cuda")
        self._enc_rope.copy_(self._full_rope[:self.Se_max])
        # the vision graph writes the pictures' rows alone; the prompt's are written behind it
        self.Se, self._S_lang = self.sig_S, 0
        self._lang_emb = torch.zeros(1, self.De, dtype=torch.float16, device="cuda")
        self._capture_vision()

    # ── what the native frontend looks for on this machine and the policy has ──

    def _load_norm_stats(self, checkpoint_dir):
        self.norm_stats = None

    def _load_tokenizer(self):
        self._sp_tokenizer = self._fast_tokenizer = None

    def _load_weights(self, path):
        from safetensors import safe_open

        super()._load_weights(path)
        self._widen_language()
        with safe_open(str(path), framework="pt", device="cuda") as f:
            self._embed = f.get_tensor("paligemma.model.language_model.embed_tokens.weight").to(torch.bfloat16)
            self._embed_scale = torch.tensor(self.De ** 0.5, dtype=torch.bfloat16, device="cuda")
            self._widen_vision(f)
        torch.cuda.empty_cache()

    def _widen_vision(self, file) -> None:
        """The vision tower's FP8 weights and inputs replaced by FP16 ones, [K, N] a layer."""
        tower, tensors = "paligemma.model.vision_tower.vision_model.encoder.layers.", []
        for kind, names in (("qkv", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
                            ("o", ("self_attn.out_proj",)), ("up", ("mlp.fc1",)), ("down", ("mlp.fc2",))):
            layers = [torch.cat([file.get_tensor(f"{tower}{layer}.{name}.weight").to(torch.float16) for name in names])
                      .T.contiguous() for layer in range(self.sig_L)]
            self._sig_weights[kind + "_w"] = [w.data_ptr() for w in layers]
            tensors.append(layers)
        for name, width in (("x_fp8", self.sig_D), ("hid_fp8", self.sig_H)):
            tensors.append(torch.empty(self.sig_S, width, dtype=torch.float16, device="cuda"))
            self._sig_bufs[name] = tensors[-1].data_ptr()
        # the norms, the biases, and in place of the FP8 weights these
        self._sig_tensors = (*self._sig_tensors[:4], *self._sig_tensors[5::2], *tensors)

    def _capture_vision(self) -> None:
        kernels, stream = _VisionKernels(native_module.fvk, self._gemm), torch.cuda.Stream()

        def run():
            self._patch_embed_ops(stream.cuda_stream)
            P.siglip_forward_sm120(self._gemm, kernels, self._sig_bufs, self._sig_weights, self._sig_dims,
                                   stream=stream.cuda_stream)
            self._postln_project_ops(stream.cuda_stream)

        with torch.cuda.stream(stream), torch.no_grad():
            run()                                       # what is made at a kernel's first launch is not for a graph
        self._siglip_graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self._siglip_graph, stream=stream):
            run()

    def _widen_language(self) -> None:
        """The FP8 weights of the language model replaced by the ones they were rounded from, [K, N] a layer."""
        fp16, bf16 = torch.float16, torch.bfloat16
        products = {"_enc_qkv": fp16, "_enc_o": bf16, "_enc_gu": fp16, "_enc_d": bf16}
        for name in products:
            setattr(self, name + "_flat", None)
            setattr(self, name + "_w", [])
        for name, dtype in products.items():
            layers = getattr(self, name + "_fp16")
            flat = torch.empty(sum(w.numel() for w in layers), dtype=dtype, device="cuda")
            for part in flat.chunk(len(layers)):
                weight = layers.pop(0)
                part.view(weight.shape[1], weight.shape[0]).copy_(weight.T)
            setattr(self, name + "_flat", flat)

    def _language_kernels(self) -> _LanguageKernels:
        rows, D, H = self.Se_max, self.De, self.He
        self._ones = torch.ones(D, dtype=torch.bfloat16, device="cuda")
        # the products' inputs, FP8 in the native frontend
        for name, values in (("_enc_x_fp8", rows * D), ("_enc_o_fp8", rows * D), ("_enc_hid_fp8", rows * H),
                             ("_dec_x_fp8", D), ("_dec_o_fp8", D), ("_dec_hid_fp8", H)):
            setattr(self, name, torch.empty(values, dtype=torch.bfloat16, device="cuda"))
        weights = (self._enc_qkv_flat, self._enc_o_flat, self._enc_gu_flat, self._enc_d_flat)
        return _LanguageKernels(native_module.fvk, self._gemm, [(w.data_ptr(), w.numel()) for w in weights],
                                self._ones.data_ptr())

    # ── the buffers and weights as the native pipeline takes them ──

    @functools.cached_property
    def _prefill_buffers(self) -> dict:
        shared = {"x": self._enc_x, "x_fp8": self._enc_x_fp8, "qkv": self._enc_qkv_buf, "logits": self._enc_logits,
                  "attn_out": self._enc_attn, "o_fp8": self._enc_o_fp8, "gate": self._enc_gate,
                  "hidden": self._enc_hidden, "hid_fp8": self._enc_hid_fp8, "fg": self._enc_fg, "xn": self._enc_xn}
        return {**{name: tensor.data_ptr() for name, tensor in shared.items()}, "ctx": self._ctx}

    @functools.cached_property
    def _decode_buffers(self) -> dict:
        own = {"x": self._dec_x_bf16, "x_fp8": self._dec_x_fp8, "qkv": self._dec_qkv, "logits": self._dec_logits,
               "attn_out": self._dec_attn, "o_fp8": self._dec_o_fp8, "gate": self._dec_gate,
               "hid_fp8": self._dec_hid_fp8, "fg": self._dec_fg_bf16, "xn": self._dec_xn_bf16,
               "fg_scratch": self._dec_fg_scratch}
        return {name: tensor.data_ptr() for name, tensor in own.items()}

    @functools.cached_property
    def _language_weights(self) -> dict:
        shared = {"qkv_w_flat": self._enc_qkv_flat, "o_w_flat": self._enc_o_flat, "gate_w_flat": self._enc_gu_flat,
                  "down_w_flat": self._enc_d_flat, "w_scales": self._enc_w_dev, "rope": self._enc_rope,
                  "rope_base": self._full_rope, "Kc": self._Kc, "Vc": self._Vc, "final_norm_w": self._final_norm_w,
                  "act_scales": self._enc_calib_scales}
        return {name: tensor.data_ptr() for name, tensor in shared.items()}

    def _dims(self, **more) -> dict:
        return {"D": self.De, "H": self.He, "NH": self.NHe, "HD": self.HDe, "L": self.Le,
                "total_keys_max": self.max_total_keys, **more}

    # ── one observation ──

    def _prefix(self, images, ids) -> int:
        """The prefix of pictures [views, 224, 224, 3] in [-1, 1] and token ids, embedded; returns its rows."""
        rows = self.sig_S + len(ids)
        if rows > self.Se_max:
            raise ValueError(f"{len(ids)} prompt tokens; the pipeline takes {self.Se_max - self.sig_S}")
        images = images.to(torch.float16).contiguous()
        _copy(self._img_buf.ptr.value, images.data_ptr(), images.numel() * 2, torch.cuda.current_stream().cuda_stream)
        self._siglip_graph.replay()
        self._enc_x[self.sig_S:rows].copy_(self._embed[torch.as_tensor(ids, device="cuda")] * self._embed_scale)
        if rows % 2:
            self._enc_x[rows].copy_(self._enc_x[rows - 1])
        return rows

    def _prefill(self, rows: int) -> None:
        padded = rows if rows > P.SOFTMAX_MAX_KEYS else rows + rows % 2     # wide rows take any number of keys
        self._kernels.valid = rows
        try:
            P.prefill_forward_pi0fast(self._gemm, self._kernels, self._prefill_buffers, self._language_weights,
                                      self._dims(Se=padded), stream=torch.cuda.current_stream().cuda_stream)
        finally:
            self._kernels.valid = None

    def _feed(self, token: int, rows: int, step: int) -> None:
        """Run the ``step``-th generated token through the model; what follows it is read off ``_hidden[step + 1]``."""
        self._dec_x_bf16.copy_(self._embed[token] * self._embed_scale)
        P.decode_step_pi0fast_bf16(self._ctx, self._kernels, self._decode_buffers, self._language_weights,
                                   self._dims(prefill_len=rows), step=step,
                                   stream=torch.cuda.current_stream().cuda_stream)
        self._hidden[step + 1].copy_(self._dec_xn_bf16[0])

    def _most_likely(self, first: int, last: int) -> list:
        """The most likely token of the whole vocabulary after each of these steps."""
        return [i for at in range(first, last, HEAD_ROWS)
                for i in (self._hidden[at:min(at + HEAD_ROWS, last)] @ self.embedding_weight.T).argmax(-1).tolist()]

    def _decode(self, rows: int, steps: int) -> list:
        """The policy's greedy tokens. Each step picks among the likely ids (the FAST range and what surrounds it), a
        hundredth of the vocabulary; the whole of it is asked once at the end (or after ``STEPS_AHEAD`` of them), for
        all steps in one product, and where it disagrees the decoding goes on from there with its token. From then on
        it is asked after one step, two, four and so on: a prompt the policy answers with anything else does not
        decode its rest again and again."""
        tokens, checked, ahead = [], 0, STEPS_AHEAD
        while True:
            last = min(steps, checked + ahead)
            while len(tokens) < last and (not tokens or tokens[-1] != self.end):
                if tokens:
                    self._feed(tokens[-1], rows, len(tokens) - 1)
                tokens.append(int(self._likely[(self._hidden[len(tokens)] @ self._likely_head.T).argmax()]))
            for at, token in enumerate(self._most_likely(checked, len(tokens)), checked):
                if token != tokens[at]:
                    tokens[at:] = [token]
                    checked, ahead = at + 1, 1
                    break
            else:
                checked, ahead = len(tokens), 2 * ahead
                if checked == steps or tokens[-1] == self.end:
                    return tokens

    def _sample(self, rows: int, steps: int, temperature: float) -> list:
        """Tokens drawn as the policy draws them, from the softmax of the whole vocabulary's logits."""
        tokens = []
        while len(tokens) < steps and (not tokens or tokens[-1] != self.end):
            if tokens:
                self._feed(tokens[-1], rows, len(tokens) - 1)
            at = len(tokens)
            logits = (self._hidden[at:at + 1] @ self.embedding_weight.T).float()
            tokens.append(int(torch.multinomial(torch.softmax(logits / temperature, dim=-1), num_samples=1)))
        return tokens

    @torch.no_grad()
    def generate(self, images, ids, steps: int, temperature: float = 0.0) -> list:
        """The tokens the policy generates after pictures [views, 224, 224, 3] in [-1, 1] and token ids: the most
        likely ones, or at a ``temperature`` above 0 sampled ones."""
        rows, steps = self._prefix(images, ids), min(steps, self.max_decode_steps)
        self._prefill(rows)
        self._hidden[0].copy_(self._enc_xn[rows - 1])
        return self._sample(rows, steps, temperature) if temperature > 0 else self._decode(rows, steps)


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native π0-FAST frontend class ``native`` as LeRobot drives it."""
    if not (isinstance(native, type) and issubclass(native, native_module.Pi0FastTorchFrontend)):
        raise TypeError(f"{native!r} is not a pi0_fast frontend")
    return type(f"Host{native.__name__}", (HostPi0FastMixin, native), {"__module__": __name__, "native": native})
