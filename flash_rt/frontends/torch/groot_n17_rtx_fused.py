"""GR00T N1.7 RTX frontend on fused kernels: camera pictures to actions in one graph (SM120).

``GrootN17TorchFrontendRtxFused`` (``use_fp4=True`` on ``rtx_sm120`` with
``FLASHRT_GROOT_N17_KERNEL_MODE=fused``) runs the whole policy on the kernels of
``flash_rt.models.groot_n17.pipeline_rtx_fused``: the backbone on INT8, the
action head on NVFP4 as :class:`GrootN17TorchFrontendRtxFP4` has it. Weights are
made from the checkpoint's BF16 tensors; there is no calibration.

Two ways to call it, on the same kernels:

* :meth:`infer_pictures`: two 256 x 256 uint8 camera pictures and the
  normalized state in host memory -> the normalized actions in host memory. The
  graph reads and writes page-locked memory itself.
* :meth:`infer`: the arguments of the other RTX frontends with image embeddings
  from pixels (``aux`` with ``pixel_values`` and ``input_ids``), tensors on the
  device in and out. It does not wait for the device: the actions are ready in
  the order of the caller's stream, like the result of any PyTorch operation.

One sample, two views, up to 32 text tokens, 40 actions; any number of
denoising steps, fixed by ``set_prompt``. One call at a time: calls share the
buffers, so threads have to take turns. Linux only.
"""

from __future__ import annotations

import time
import weakref

import numpy as np
import torch

from flash_rt.frontends.torch.groot_n17_rtx_fp4 import GrootN17TorchFrontendRtxFP4
from flash_rt.models.groot_n17 import pipeline_rtx_fused as P

_LAYOUT = ("grid_thw", "visual_pos_masks", "rope_cos", "rope_sin")


def _check_token_ids(input_ids, image: torch.Tensor, vocabulary: int, placeholder: "int | None" = None) -> tuple:
    """(the token ids in host memory, the id at the image positions) of a
    prompt whose image positions are ``image``; ``placeholder``: the id that
    has to be there, None: any."""
    ids = torch.as_tensor(input_ids).reshape(-1).cpu()
    if ids.numel() != image.numel():
        raise ValueError(f"expected input_ids of {image.numel()} tokens, got {ids.numel()}; construct a new frontend "
                         "for another prompt length")
    if int(ids.min()) < 0 or int(ids.max()) >= vocabulary:
        raise ValueError(f"input_ids must be within the vocabulary of {vocabulary}")
    if placeholder is None:
        placeholder = int(ids[image][0])
    if not torch.equal(ids == placeholder, image):
        raise ValueError(f"input_ids must have the image placeholder ({placeholder}) at the prepared image positions "
                         "and nowhere else; construct a new frontend for another layout")
    return ids, placeholder


def _values(x):
    """Numbers as contiguous numpy fp32; those that are, as they are. Few steps: behind a sleep each takes microseconds."""
    if torch.is_tensor(x):
        x = x.detach().float().cpu().numpy()
    elif type(x) is not np.ndarray or x.dtype != np.float32:
        x = np.asarray(x, np.float32)
    return x if x.flags.c_contiguous else np.ascontiguousarray(x)


class GrootN17TorchFrontendRtxFused(GrootN17TorchFrontendRtxFP4):
    """See the module's text."""

    _DIT_QUANT = "nvfp4_fused"

    def __init__(self, checkpoint_path: "str | None", *, num_views: int = 2,
                 embodiment_tag: str = "oxe_droid_relative_eef_relative_joint", device: str = "cuda:0", weights=None):
        P.check_shapes(views=[(1, 16, 16)] * int(num_views))
        import flash_rt.flash_rt_kernels as fvk
        if not all(hasattr(fvk, name) for name in ("nvfp4_skinny_quantize_weight", "nvfp4_gemm_bias_res_bf16out",
                                                   "groot_n17_fused_kernels")):
            raise RuntimeError(f"the fused GR00T N1.7 pipeline needs {P.BUILD}")
        self._fvk = fvk
        super().__init__(checkpoint_path, num_views=num_views, embodiment_tag=embodiment_tag, device=device,
                         weights=weights, fp8_layout="kn", image_embeds_from_pixels=True)

    # ── Weights ───────────────────────────────────────────────────────────

    def _load_weights(self) -> None:
        """What the preparation of the action head and the prompt reads. The
        weights of the products come from the checkpoint when they are made
        (:meth:`_make_weights`)."""
        import glob
        import os
        from flash_rt.executors.torch_weights import MultiSafetensorsSource
        from flash_rt.executors.weight_loader import LayerBlock, ModelWeightSpec, WeightLoader
        from flash_rt.frontends.torch.groot_n17_thor import _DeviceDictSource
        from flash_rt.models.groot_n17.weight_spec import WEIGHT_SPEC

        if self._weights_mapping is not None:
            source = _DeviceDictSource(self._weights_mapping, self.device)
        else:
            shards = sorted(glob.glob(os.path.join(self.checkpoint_path, "model-*.safetensors")))
            if not shards:
                raise FileNotFoundError(f"no model-*.safetensors shards in {self.checkpoint_path}")
            source = MultiSafetensorsSource(shards, device=self.device)
        dit = next(block for block in WEIGHT_SPEC.blocks if block.name == "dit")
        items = [item for item in dit.items if item.name.endswith("_b") or item.name == "ada_w"]
        backbone = ("patch_embed", "dsm", "merger", "llm_norm", "vlln")
        singles = [item for item in WEIGHT_SPEC.singletons if not item.name.startswith(backbone)]
        WeightLoader(source=source, target=self, spec=ModelWeightSpec(
            framework="torch", blocks=[LayerBlock(prefix_fmt=dit.prefix_fmt, num_layers=dit.num_layers, items=items,
                                                  name=dit.name)], singletons=singles)).run()
        for name in ("q", "k", "v", "o", "ada", "ff_proj", "ff_down"):
            biases = getattr(self, f"_dit_{name}_b")
            biases[:] = [b.bfloat16().contiguous() for b in biases]
        self._dit_ada_w[:] = [(w.float() * float(scale)).bfloat16().contiguous()
                              for w, scale in zip(self._dit_ada_w, self._dit_alpha)]
        for item in singles:                 # the embodiment's slot of the encoders and the decoder
            if item.name.startswith(("st_enc", "ac_enc", "ac_dec")):
                setattr(self, f"_{item.name}", getattr(self, f"_{item.name}")[self._embodiment_id].contiguous())

    def _make_weights(self, position: torch.Tensor, steps: int) -> None:
        """Every weight the kernels read, once per frontend."""
        from flash_rt.frontends.torch._groot_n17_fused_weights import _Held, action_weights, backbone_weights
        held = _Held()
        self._prepare_kernel_dit(steps)
        w = backbone_weights(self._ckpt_bf16_tensor, held, position=position, vit_cos=self._vit_cos,
                             vit_sin=self._vit_sin)
        sites, kept = self._quantize_dit_nvfp4()
        tensors = {t.data_ptr(): t for t in kept}
        w.update(action_weights(
            held, sites={kind: [tuple(tensors[p] for p in site) for site in entries]
                         for kind, entries in sites.items()},
            scales=self._step_scales, shifts=self._step_shifts, mlp=self._kw, position=self._k_pos,
            time_embeddings=[tau[0] for tau in self._k_tau], out_scales=self._k_oproj_scale,
            out_shifts=self._k_oproj_shift))
        # Keys and values of the cross layers: the text layers' in one skinny
        # product, the image layers' in one block-scaled GEMM.
        name = "action_head.model.transformer_blocks.{}.attn1.to_{}.weight"
        blocks = range(0, P.A_LAYERS // 2, 2)
        weight = torch.cat([self._ckpt_bf16_tensor(name.format(2 * j, x)) for j in blocks for x in "kv"])
        bias = torch.cat([getattr(self, f"_dit_{x}_b")[2 * j] for j in blocks for x in "kv"])
        w["text_kv"] = dict(zip(("weight", "weight_sf", "weight_gs", "bias"), self._quantize_nvfp4_site(weight, bias)))
        self._image_kv = self._cross_kv_nvfp4_weights("image")
        for item in ("_dit_ada_w", "_dit_ada_b"):
            getattr(self, item).clear()
        self._weights, self._weights_held = w, held

    # ── What flash_rt_kernels launches ────────────────────────────────────

    def _captured(self) -> dict:
        fvk, gemm, b, mlp = self._fvk, self._gemm, self._buffers.pointers, self._kw
        codes, scales, bias, _, columns, _ = self._image_kv

        def embed_tokens(stream):            # copies 16-bit values; the table is FP16
            fvk.embedding_lookup_bf16(b["token_ids"], self._embed_tokens_w.data_ptr(), b["t_residual"],
                                      self.Se, P.L_WIDTH, stream)

        def encode_state(stream):
            hidden, out = b["state_hidden"], b["state_features"]
            gemm.bf16_nn(b["state"], mlp["st_l1"].data_ptr(), hidden, 1, 1024, P.ACTION_VALUES, stream)
            fvk.add_bias_bf16(hidden, mlp["st_l1b"].data_ptr(), 1, 1024, stream)
            fvk.relu_inplace_bf16(hidden, 1024, stream)
            gemm.bf16_nn(hidden, mlp["st_l2"].data_ptr(), out, 1, P.A_WIDTH, 1024, stream)
            fvk.add_bias_bf16(out, mlp["st_l2b"].data_ptr(), 1, P.A_WIDTH, stream)

        def image_kv(stream):
            status = fvk.nvfp4_gemm_bias_res_bf16out(
                b["image_operand"], codes.data_ptr(), b["image_operand_sf"], scales.data_ptr(), bias.data_ptr(), 0,
                b["image_kv"], P.IMAGE_TOKENS, columns, P.L_WIDTH, self._image_alpha.data_ptr(), 0.0, 0, stream)
            if status != 0:
                raise RuntimeError(f"GR00T N1.7 image keys and values failed: status {status}")

        return {"embed_tokens": embed_tokens, "encode_state": encode_state, "image_kv": image_kv}

    # ── Prompt ────────────────────────────────────────────────────────────

    def set_prompt(self, *, aux: dict, prompt: "str | None" = None, num_inference_timesteps: int = 4) -> None:
        """Prepare for prompts of this layout and make the graph.

        ``aux`` as for the other RTX frontends with image embeddings from
        pixels: ``pixel_values``, ``input_ids``, ``grid_thw``,
        ``visual_pos_masks``, ``rope_cos``, ``rope_sin``. The frame also sets
        the two global scales of the cross-attention operands. Another prompt
        of the same length and layout needs only its ``input_ids``
        (:meth:`set_token_ids`, or in ``infer``'s ``aux``).
        """
        if hasattr(self, "_image"):
            raise RuntimeError("set_prompt() prepares a frontend once; construct a new frontend instance for a new "
                               "prompt, or after one that failed")
        missing = [name for name in ("pixel_values", "input_ids", *_LAYOUT) if name not in aux]
        if missing:
            raise ValueError("backbone aux is missing required keys: " + ", ".join(missing))
        steps = int(num_inference_timesteps)
        if steps < 1:
            raise ValueError(f"num_inference_timesteps must be positive, got {num_inference_timesteps}")
        image, runs, placeholder = self._check_frame(aux)

        # Ordinary tensors also under inference_mode: calls write them in place.
        with torch.inference_mode(False), torch.no_grad():
            contract = self._snapshot_backbone_graph_contract(
                {**aux, **{name: torch.as_tensor(aux[name]).clone() for name in _LAYOUT}})
            self._image, self._placeholder = image, placeholder
            layout = self._layout(aux)
            self._prompt, self._own_image_embeds = prompt, True
            self.Se, self._visual_pos_masks = image.numel(), layout["visual_pos_masks"]
            self._vit_cos, self._vit_sin = layout["vit_cos"], layout["vit_sin"]
            self._num_vit_views, self._S_vit = layout["num_vit_views"], layout["S_vit"]
            with torch.cuda.device(self.device):
                self._make(layout, image, runs, placeholder, steps, aux)
        self._backbone_graph_contract = contract
        self.latency_records.clear()

    def _check_frame(self, aux: dict) -> tuple:
        """(image positions, the first one of each view, the token id there)
        of a frame the kernels are made for; ValueError for any other."""
        image = torch.as_tensor(aux["visual_pos_masks"]).cpu().bool()
        if image.ndim != 2 or image.shape[0] != 1:
            raise ValueError("the fused GR00T N1.7 pipeline takes one sample: visual_pos_masks of [1, tokens], got "
                             f"{list(image.shape)}")
        image = image[0]
        P.check_shapes(views=torch.as_tensor(aux["grid_thw"]).tolist(), image_tokens=int(image.sum()),
                       text_tokens=int((~image).sum()))
        runs = image.nonzero()[:, 0].view(P.VIEWS, -1)
        if not bool((runs == runs[:, :1] + torch.arange(runs.shape[1])).all()):
            raise ValueError("the fused GR00T N1.7 pipeline takes each view's image tokens in one run")
        for name in ("rope_cos", "rope_sin"):
            if tuple(aux[name].shape) != (1, image.numel(), P.L_HEAD):
                raise ValueError(f"expected {name} of {[1, image.numel(), P.L_HEAD]}, got {list(aux[name].shape)}")
        if torch.as_tensor(aux["pixel_values"]).numel() != P.PATCHES * P.PATCH_VALUES:
            raise ValueError(f"expected pixel_values of {[P.PATCHES, P.PATCH_VALUES]}, got "
                             f"{list(aux['pixel_values'].shape)}")
        _, placeholder = _check_token_ids(aux["input_ids"], image, self._embed_tokens_w.shape[0])
        return image, runs[:, 0].tolist(), placeholder

    def _make(self, layout: dict, image: torch.Tensor, runs: list, placeholder: int, steps: int, aux: dict) -> None:
        from flash_rt.frontends.torch._groot_n17_fused_weights import FusedBuffers, rope_table
        from flash_rt.runtime.kernel_graph import StreamLaunches

        device = self.device
        self._gemm = self._fvk.GemmRunner()
        self._kernels = P.load_kernels()
        self._make_weights(layout["pe_pos"], steps)
        self._buffers, self._ids_in_use = FusedBuffers(device), None
        self._host = self._fvk.GraphHostCall([*[(P.PICTURE_BYTES // P.VIEWS, False)] * P.VIEWS, (P.STATE_BYTES, True),
                                              (P.ACTION_BYTES, True)], P.HORIZON * P.ACTION_VALUES)
        # Its thread must not outlive the interpreter, whoever keeps this object: the process would end in a crash.
        self._sleep = weakref.finalize(self, self._host.sleep)
        self._layout_tensors = [
            rope_table(layout["mrope_cos"], layout["mrope_sin"], P.TOKENS),
            *((mask.nonzero()[:, 0].to(torch.uint32).contiguous().to(device)) for mask in (~image, image))]
        rope, text_rows, image_rows = (t.data_ptr() for t in self._layout_tensors)
        self._dims = {"tokens": self.Se, "text_tokens": int((~image).sum()), "image_runs": runs, "steps": steps,
                      "t_rope": rope, "text_rows": text_rows, "image_rows": image_rows,
                      "vocabulary": self._embed_tokens_w.shape[0], "placeholder": placeholder}
        self._k_nsteps = steps
        self._stream = torch.cuda.Stream(device)
        captured = self._captured()

        # The global scales of the cross-attention operands: from this frame's
        # features, as the NVFP4 frontend sets them (amax / 448).
        self._stage(aux)
        torch.cuda.synchronize()
        P.backbone(StreamLaunches(self._stream.cuda_stream), self._kernels, self._buffers.pointers, self._weights,
                   self._dims, embed_tokens=captured["embed_tokens"], stream=self._stream.cuda_stream, frame=True)
        torch.cuda.synchronize()
        features = self._buffers["features"][:self.Se].float()
        self._operand_scales = [(features[mask.to(device)].abs().amax() / 448.0).clamp_min(1e-12).reshape(1)
                                for mask in (~image, image)]
        self._image_alpha = self._operand_scales[1] * self._image_kv[3]
        self._weights["text_gs"], self._weights["image_gs"] = (t.data_ptr() for t in self._operand_scales)
        self._graphs: dict = {}
        self._graph("host")

    def _graph(self, source: str):
        """The call as a graph, made on first use. ``source``: "host": from
        and to page-locked host memory; "device": the frame, the state and the
        noise staged on the device (:meth:`_stage`); "again": the same with the
        pictures and token ids of the call before."""
        if source not in self._graphs:
            from flash_rt.runtime.kernel_graph import KernelGraph
            with torch.cuda.device(self.device):
                graph, stream = KernelGraph(), self._stream.cuda_stream
                P.policy(graph, self._kernels, self._buffers.pointers, self._weights, self._dims, self._captured(),
                         stream=stream, host=self._host_addresses() if source == "host" else None,
                         frame=source == "device")
                self._graphs[source] = graph.build()
                self._prime()
                torch.cuda.synchronize()
        return self._graphs[source]

    def _host_addresses(self) -> dict:
        host = self._host
        return {"pictures": host.input_address(0), "state": host.input_address(P.VIEWS),
                "noise": host.input_address(P.VIEWS + 1), "actions": host.output_address, "done": host.done_address}

    def _prime(self) -> None:
        """One early-start launch on the graphs' stream. Replays behind it have
        been measured to run their early-start edges tens of microseconds
        faster (driver 580); ordinary launches on the stream undo that, so
        nothing else is launched there."""
        self._kernels["clear_tile_words"].launch(self._stream.cuda_stream, early_start=True,
                                                 words=self._buffers.pointers["v_tile_words"], count=0)

    # ── Calls ─────────────────────────────────────────────────────────────

    def set_token_ids(self, input_ids) -> None:
        """Another prompt of the same length and layout."""
        self._check_prepared()
        row = torch.zeros(P.TOKENS + 1, dtype=torch.int64)       # behind the ids: that none of them was refused
        row[:self.Se] = self._checked_ids(input_ids)
        self._ids_in_use = None
        torch.cuda.current_stream(self.device).wait_stream(self._stream)      # a call may still be reading them
        self._buffers["token_ids"].copy_(row)                    # from host memory: there when this returns
        self._ids_in_use = row[:self.Se].numpy().tobytes()

    def _in_use(self, input_ids) -> bool:
        """Whether these are the token ids :meth:`set_token_ids` has set last,
        and no :meth:`infer` has brought others since."""
        if self._ids_in_use is None or torch.is_tensor(input_ids) and input_ids.is_cuda:
            return False
        ids = np.asarray(input_ids)
        return ids.dtype == np.int64 and ids.tobytes() == self._ids_in_use

    def _checked_ids(self, input_ids) -> torch.Tensor:
        return _check_token_ids(input_ids, self._image, self._embed_tokens_w.shape[0], self._placeholder)[0]

    def _stage(self, aux: dict) -> None:
        """The frame as it comes into the buffers the graph converts it from,
        on the caller's stream: copies, no arithmetic."""
        b, ids, self._ids_in_use = self._buffers, torch.as_tensor(aux["input_ids"]), None
        if not ids.is_cuda:                  # those on the device the graph checks (check_token_ids)
            ids = self._checked_ids(ids)
        b["token_ids_in"][:self.Se].copy_(ids.reshape(-1))
        b["pixel_values"].copy_(torch.as_tensor(aux["pixel_values"]).reshape(P.PATCHES, P.PATCH_VALUES))

    def _validate_backbone_graph_contract(self, aux: dict) -> None:
        """As in the other frontends, but nothing is read back: of a layout
        tensor on the device only the type and shape are compared. What it says
        follows from the image positions, and the graph checks those."""
        for name in _LAYOUT:
            given, prepared = aux.get(name), self._backbone_graph_contract[name]["value"]
            if not torch.is_tensor(given) or not (given.is_cuda or given.is_inference()):
                continue                     # an inference tensor has no version to know it again by
            if (given.dtype, given.shape) != (prepared.dtype, prepared.shape) or not (
                    given.is_cuda or torch.equal(given, prepared)):
                raise ValueError(f"expected {name} as in set_prompt, {prepared.dtype} {list(prepared.shape)}, got "
                                 f"{'other values' if given.shape == prepared.shape else list(given.shape)} in "
                                 f"{given.dtype}")
            aux = {**aux, name: prepared}
        super()._validate_backbone_graph_contract(aux)

    def _check_prepared(self) -> None:
        if not hasattr(self, "_backbone_graph_contract"):
            raise RuntimeError("call set_prompt first")

    def _check_call(self, steps: int, horizon: int) -> None:
        self._check_prepared()
        P.check_shapes(horizon=horizon)
        if steps != self._k_nsteps:
            raise ValueError(f"this frontend was prepared for {self._k_nsteps} denoising steps, got {steps}; pass "
                             "num_inference_timesteps to set_prompt of a new frontend")

    def infer_pictures(self, pictures, state_normalized, *, initial_noise=None, input_ids=None):
        """Camera pictures to actions, host memory to host memory.

        Args:
            pictures: two uint8 [256, 256, 3] RGB arrays, as the camera (or
                the dataset) gives them; the graph crops and resizes them as
                the policy's processor does at evaluation.
            state_normalized: up to 132 normalized state values (array or CPU
                tensor).
            initial_noise: [40, 132] values (array or CPU tensor); None:
                standard normal.
            input_ids: another prompt of the same length and layout from this
                call on; None: the one in use. They are checked in host memory.

        Returns:
            fp32 numpy array [1, 40, 132], the normalized actions.
        """
        self._check_prepared()
        if input_ids is not None and not self._in_use(input_ids):
            self.set_token_ids(input_ids)
        start = time.perf_counter()
        if len(pictures) != P.VIEWS:
            raise ValueError(f"expected {P.VIEWS} pictures, got {len(pictures)}")
        inputs = []
        for picture in pictures:
            if type(picture) is not np.ndarray:
                picture = np.asarray(picture)
            if picture.shape != (P.SIDE, P.SIDE, 3) or picture.dtype != np.uint8:
                raise ValueError(f"expected uint8 pictures of [{P.SIDE}, {P.SIDE}, 3], got {picture.dtype} "
                                 f"{list(picture.shape)}")
            inputs.append(picture if picture.flags.c_contiguous else np.ascontiguousarray(picture))
        state = _values(state_normalized)
        if state.size > P.ACTION_VALUES:
            raise ValueError(f"expected up to {P.ACTION_VALUES} state values, got {state.size}")
        if initial_noise is None:
            initial_noise = torch.empty(P.HORIZON * P.ACTION_VALUES, dtype=torch.bfloat16).normal_()
        noise = _values(initial_noise)
        if noise.size != P.HORIZON * P.ACTION_VALUES:
            raise ValueError(f"expected initial_noise of [{P.HORIZON}, {P.ACTION_VALUES}], got {noise.size} values")
        actions = np.empty((1, P.HORIZON, P.ACTION_VALUES), np.float32)
        graph = self._graph("host")
        if self._host.call(graph.executable, self._stream.cuda_stream, (*inputs, state, noise), actions) != 1:
            raise ValueError("the token ids in use, those of the last infer(), were refused: outside the vocabulary of "
                             f"{self._embed_tokens_w.shape[0]}, or without the image placeholder ({self._placeholder}) "
                             "at the prepared image positions and nowhere else")
        self.latency_records.append((time.perf_counter() - start) * 1000)
        return actions

    def stay_awake(self, core: "int | None" = None) -> None:
        """For a control loop that sleeps between its calls: until
        :meth:`sleep`, a thread that does not sleep makes the calls of
        :meth:`infer_pictures`, and keeps the GPU awake with an empty launch a
        millisecond. Without it the first microseconds of a call go to a
        slow core with cold caches. It takes a whole CPU core; ``core``: which
        one, None: any."""
        from flash_rt.runtime.kernel_graph import KernelGraph
        self._check_prepared()
        with torch.cuda.device(self.device):
            if not hasattr(self, "_idle"):
                graph = KernelGraph()
                graph.add(self._kernels["clear_tile_words"], grid=(1, 1, 1),
                          words=self._buffers.pointers["v_tile_words"], count=0)
                self._idle = graph.build(), torch.cuda.Stream(self.device)
            graph, stream = self._idle
            self._host.stay_awake(-1 if core is None else int(core), graph.executable, stream.cuda_stream)

    def sleep(self) -> None:
        """Ends :meth:`stay_awake`."""
        self._check_prepared()
        self._host.sleep()

    def infer(self, state_normalized: torch.Tensor, *, aux: "dict | None" = None, initial_noise=None,
              num_inference_timesteps: "int | None" = None, action_horizon: int = 40, num_timestep_buckets: int = 1000,
              use_dit_graph: bool = True) -> torch.Tensor:
        """The arguments of the other RTX frontends -> [1, 40, 132] fp32 on the
        device, without waiting for it: the actions come in the order of the
        caller's current stream. ``latency_records`` has no entry for such a
        call; time it with ``torch.cuda.synchronize()`` around it. The first
        call with ``aux`` and the first without make their graph and do wait.

        ``aux``: a frame like the one of ``set_prompt``; None: the pictures and
        token ids of the last call again. Tensors on the device in the types of
        the buffers (fp32 pixel values and state, int64 token ids, BF16 noise)
        are only copied; copying one from host memory waits for the call
        before. ``input_ids`` have to be within the vocabulary and have the
        image placeholder where the prompt of ``set_prompt`` has it. Those in
        host memory are checked here (ValueError), those on the device by the
        graph: it never looks up an id outside the vocabulary, and the actions
        of ids it refuses are NaN."""
        steps = getattr(self, "_k_nsteps", 0) if num_inference_timesteps is None else int(num_inference_timesteps)
        self._check_call(steps, action_horizon)
        if num_timestep_buckets != 1000 or not use_dit_graph:
            raise ValueError("the fused GR00T N1.7 pipeline runs its graph, with 1000 timestep buckets")
        b, caller = self._buffers, torch.cuda.current_stream(self.device)
        with torch.no_grad():
            if aux is not None:
                self._validate_backbone_graph_contract(aux)
            state = torch.as_tensor(state_normalized).reshape(P.ACTION_VALUES)
            noise = initial_noise
            if noise is not None:
                noise = torch.as_tensor(noise).reshape(P.HORIZON, P.ACTION_VALUES)
            graph = self._graph("again" if aux is None else "device")
            caller.wait_stream(self._stream)                     # the call before may still be reading the buffers
            if aux is not None:
                self._stage(aux)
            b["state_in"].copy_(state)
            if noise is None:
                b["actions"].normal_()
            else:
                b["actions"].copy_(noise)
            self._stream.wait_stream(caller)
            graph.launch(self._stream.cuda_stream)
            caller.wait_stream(self._stream)
            actions = b["actions_out"].clone()
            self._stream.wait_stream(caller)                     # the next call may come on another stream
            return actions

    def __del__(self):
        if hasattr(self, "_sleep"):
            self._sleep()
        stream = getattr(self, "_stream", None)
        if stream is not None:               # a call that nothing waited for may still be using the buffers
            try:
                stream.synchronize()
            except Exception:                # the interpreter is shutting down, or the device failed
                pass

    @property
    def backbone_features(self) -> torch.Tensor:
        """The backbone's output of the last call, FP16 [1, tokens, 2048]: the
        buffer itself, in the order of the stream ``infer`` was called on."""
        self._check_prepared()
        return self._buffers["features"][None, :self.Se]

    def run_backbone_graph(self, aux: dict):
        raise NotImplementedError("the fused GR00T N1.7 pipeline has the backbone in one graph with the action head; "
                                  "backbone_features has its output after a call")

    def calibrate(self, *args, **kwargs):
        raise NotImplementedError("the fused GR00T N1.7 pipeline measures its scales as it runs; there is nothing "
                                  "to calibrate")


__all__ = ["GrootN17TorchFrontendRtxFused"]
