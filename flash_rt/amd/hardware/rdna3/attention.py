"""gfx1100 attention policy over the shared wave32 implementation.

Native decoder GQA calls (at most 16 query rows) use the gfx1100 split-key
WMMA kernels by default. Environment switches, read when the backend is
constructed:

* ``FLASHRT_RDNA3_HIP_GQA_FAST=0`` restores the shared wave32 decoder
  kernels as on gfx1151; ``FLASHRT_RDNA35_HIP_GQA_SPLIT_KEY`` and
  ``FLASHRT_RDNA35_HIP_GQA_KEYS`` then choose between them.
* ``FLASHRT_RDNA35_HIP_GQA=0`` (or ``hip_gqa = False`` at runtime) routes
  every decoder call to PyTorch SDPA and takes precedence over both.

Calls whose inputs the vector loads of the native kernel that would be
selected cannot address take masked SDPA under either setting: every decoder
kernel reads K with 16-byte vectors and all but the row-owned one
(``FLASHRT_RDNA35_HIP_GQA_SPLIT_KEY=0`` without the split-key WMMA path) read
Q and V that way too; the encoder kernel reads Q and K fragments with 8-byte
vectors. The encoder reads V, and every native kernel writes the output, per
element, so those need no extra alignment. Valid BF16 GQA inputs outside the
native shape domain (more than 16 query heads, a head size other than 256,
or several K/V heads) also use SDPA. Decoder calls run on the tensors'
device whatever the current device is.

The split-key path launches a partial kernel that reads Q and writes FP32
per-chunk states, then a merge kernel on the same stream that writes the
output; stream order makes an exact in-place call safe. Its workspaces are
device allocations owned jointly by this backend and by every HIP graph that
recorded them, so a graph may outlive the backend:

* the backend creates a fixed pool of workspaces for the current device
  when it is constructed, and only when the split kernels can be selected
  and the current stream is not capturing (capacity is established outside
  capture). The setup runs in relaxed capture mode, so it cannot invalidate
  a capture in progress on another stream or thread, and a dispatch never
  allocates or frees device memory. Without a pool (the allocation failed or
  setup ran inside a capture) the backend keeps working with the shared
  kernel;
* an eager stream keeps the workspace it claimed until the pool runs out;
  then a claim whose latest launches have finished with its workspace is
  released, so warmup streams that come and go with graph recaptures cannot
  hold the pool, and a capture after a finished warmup takes the warmup's
  workspace and records the same kernels. A nonblocking completion check
  guards each handover;
* a capture sequence claims one workspace for all of its calls and its graph
  takes a reference before the claim is published. HIP drops the graph's
  reference only after the graph is destroyed and its launches have
  finished; only then can the workspace be claimed again, so two graphs or
  streams never share one. The binding enforces the same rules for any
  caller: a graph-held workspace serves only its capture, and another
  stream or a capture takes a workspace only once the latest eager launch
  has finished with it;
* claims and the launches that use them are serialized per backend
  instance, so concurrent host threads can neither claim the same workspace
  nor release a claim whose launch is still being submitted;
* a claim covers one stream state (eager, or one capture sequence). The
  launch passes that state to the binding, which records nothing if the
  stream has started or ended a capture since the claim, and raises (after
  invalidating any capture in progress) if another thread begins or ends a
  capture on the stream while the two kernels are being submitted. A stream
  whose capture state HIP cannot report, or whose capture was invalidated,
  uses the shared kernel;
* ``hipStreamPerThread`` names a different stream in every host thread, so
  it cannot key an exclusive workspace; calls on it use the shared kernel;
* a workspace whose last owner (this backend or a graph) is gone is
  retired at once: later workspaces of the device recycle its memory, and a
  background worker returns it to HIP (see ``bindings_rdna.cpp``).

When no workspace is available, the stream state changed after the claim,
or the call lies outside the measured range in which the split kernels win
(see ``split_max_rows`` and ``split_min_keys``), the shared wave32 kernel
runs instead; it needs no workspace. Inside a split call, the rows of any
16-row tile whose Q, K or V magnitudes leave the envelope that bounds the
WMMA accumulation error are computed by the merge kernel with the shared
kernel's algorithm (see ``decoder_flash_rdna.hip``).
"""

import os
import threading

import torch

from ..rdna35.attention import Rdna35AttentionBackend, sdpa


# HIP's per-thread default stream handle (hipStreamPerThread).
_HIP_STREAM_PER_THREAD = 2


class Rdna3AttentionBackend(Rdna35AttentionBackend):
    # Split-key workspaces created per device during setup; eager streams and
    # graph captures borrow them exclusively.
    workspaces_per_device = 16
    # Measured on W7900D through this backend with both split-key dispatches
    # charged, eager and graphs: for 1 to 128 query rows (all eight row
    # tiles) the split kernels win at 256 valid keys and at the start of
    # every chunk plateau up to 2048 keys, where their share of the work
    # steps up (1.09-4.95x), and lose at 64-128 keys (0.6-0.9x). 128 rows is
    # also the workspace bound.
    split_max_rows = 128
    split_min_keys = 256

    def __init__(self, kernels):
        super().__init__(kernels)
        # Dense prefixes use SDPA; padded prefixes retain native attention.
        self.hip_dense_encoder_gqa = False
        self.hip_gqa_fast = (
            os.getenv("FLASHRT_RDNA3_HIP_GQA_FAST", "1") == "1"
        )
        self._lock = threading.Lock()
        self._eager_workspaces = {}
        self._capture_workspaces = {}
        self._workspaces = {}
        provision = getattr(
            getattr(kernels, "DecoderGqaWorkspaceRdna", None), "provision",
            None)
        if (
            self.hip_gqa and self.hip_gqa_fast and callable(provision)
            and getattr(kernels, "attention_decoder_gqa_wmma_split_rdna",
                        None) is not None
            and torch.cuda.is_available()
        ):
            # Workspaces are optional: calls without one use the shared
            # kernel. None are created while the current stream is capturing
            # (capacity is established outside capture), and allocation never
            # invalidates a capture in progress on another stream.
            try:
                pool = provision(
                    self.workspaces_per_device,
                    int(torch.cuda.current_stream().cuda_stream))
            except (RuntimeError, MemoryError):
                pool = []
            if pool:
                self._workspaces[torch.cuda.current_device()] = list(pool)

    def gqa(self, q, k, v, *, valid_prefix, prefix_capacity, out=None):
        # Legal grouped attention shapes outside the native kernels' domain.
        if (q.ndim == 3 and k.ndim == 3
                and (q.shape[1] > 16 or q.shape[2] != 256 or k.shape[1] != 1)
                and k.shape == v.shape and k.shape[1] >= 1
                and q.shape[1] % k.shape[1] == 0 and q.shape[2] == k.shape[2]):
            return self._sdpa_gqa(q, k, v, valid_prefix, prefix_capacity, out)
        return super().gqa(
            q, k, v, valid_prefix=valid_prefix,
            prefix_capacity=prefix_capacity, out=out)

    def _gqa_inputs_aligned(self, q, k, v, valid_prefix, suffix_start):
        # Called only after selecting a native route. A forced or out-of-domain
        # SDPA call uses tensor operations throughout, including under Dynamo.
        if q.shape[0] > 16:
            return (q.data_ptr() | k.data_ptr()) & 7 == 0
        vectors = k.data_ptr()
        if self.hip_gqa_split_key or self._split_selected(
                q, k, valid_prefix, suffix_start):
            vectors |= q.data_ptr() | v.data_ptr()
        return vectors & 15 == 0

    def _sdpa_gqa(self, q, k, v, valid_prefix, prefix_capacity, out):
        """Masked SDPA for valid GQA shapes outside the native kernels."""
        self._check_bf16(q, k, v)
        width = q.shape[1] * q.shape[2]
        if out is not None:
            self._check_bf16(q, out)
            if out.shape != (q.shape[0], width):
                raise ValueError(
                    f"unsupported GQA output shape: {tuple(out.shape)}")
        if not 0 < valid_prefix <= prefix_capacity:
            raise ValueError(
                f"invalid prefix lengths: valid={valid_prefix} "
                f"capacity={prefix_capacity} kv={k.shape[0]}")
        compact_kv = k.shape[0] in (valid_prefix, valid_prefix + q.shape[0])
        if not compact_kv and prefix_capacity > k.shape[0]:
            raise ValueError(
                f"invalid padded KV layout: capacity={prefix_capacity} "
                f"kv={k.shape[0]}")
        value = self._masked_sdpa(
            q, k, v, valid_prefix,
            valid_prefix if compact_kv else prefix_capacity)
        if out is None:
            return value
        out.copy_(value)
        return out

    @staticmethod
    def _masked_sdpa(q, k, v, valid_prefix, suffix_start):
        if valid_prefix < suffix_start:
            # Additive masks cannot exclude NaNs in padded K/V from a matmul.
            # Feed SDPA exactly the keys used by the native decoder.
            if suffix_start == k.shape[0]:
                k, v = k[:valid_prefix], v[:valid_prefix]
            else:
                k = torch.cat((k[:valid_prefix], k[suffix_start:]))
                v = torch.cat((v[:valid_prefix], v[suffix_start:]))
        value = sdpa(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))
        return value.squeeze(0).reshape(q.shape[0], q.shape[1] * q.shape[2])

    def _workspace(self, device, stream):
        """Claim a workspace for this call's stream state.

        The caller holds ``self._lock`` until the launch that uses the claim
        has been submitted, so no other thread can reclaim it in between.
        Return a candidate and its claim key. Publish it only after the
        binding has checked the stream and accepted the split launch.
        """
        workspaces = self._workspaces.get(device)
        if not workspaces or stream == _HIP_STREAM_PER_THREAD:
            return None
        captures = self._capture_workspaces
        # A capture claim holds a graph reference from the moment it is made;
        # once the graph is gone (references back to zero) the claim is
        # retired. Saved stream handles are never queried again, as their
        # streams may have been destroyed since.
        for key in [key for key, claimed in captures.items()
                    if claimed.graph_references == 0]:
            del captures[key]
        capture = self.fvk.stream_capture_id_rdna(stream)
        if capture < -1:
            # HIP cannot report the stream's capture state, or its capture
            # was invalidated: use the kernel without a workspace.
            return None
        if capture < 0:
            owner, key = self._eager_workspaces, (device, stream)
        else:
            owner, key = captures, (device, capture, stream)
        workspace = owner.get(key)
        if workspace is not None and capture < 0 and workspace.graph_references:
            # A direct binding call may have lent an eager slot to a graph.
            del owner[key]
            workspace = None
        if workspace is None:
            claimed = {*self._eager_workspaces.values(), *captures.values()}
            for candidate in workspaces:
                # A newly provisioned slot can be recycled scratch whose last
                # owner is still using it on a different stream.
                if (candidate not in claimed and not candidate.graph_references
                        and candidate.idle):
                    workspace = candidate
                    break
            else:
                # Reclaim the oldest completed eager claim on this device.
                for old_key, candidate in self._eager_workspaces.items():
                    if (old_key[0] == device and not candidate.graph_references
                            and candidate.idle):
                        del self._eager_workspaces[old_key]
                        workspace = candidate
                        break
        if workspace is not None:
            return workspace, capture, owner, key
        return None

    def _split_wins(self, rows, keys):
        return rows <= self.split_max_rows and keys >= self.split_min_keys

    def _split_selected(self, q, k, valid_prefix, suffix_start):
        return (
            self.hip_gqa_fast
            and getattr(self.fvk, "attention_decoder_gqa_wmma_split_rdna",
                        None) is not None
            and self._split_wins(q.shape[0] * q.shape[1],
                                 valid_prefix + k.shape[0] - suffix_start)
        )

    def _decoder_gqa_handles(self, q, k, valid_prefix, suffix_start):
        # The split-key WMMA kernels cover up to 2048 K/V rows whatever the
        # shared kernels' limits; their fallback below respects those limits.
        return (
            super()._decoder_gqa_handles(q, k, valid_prefix, suffix_start)
            or self._split_selected(q, k, valid_prefix, suffix_start)
        )

    def _decoder_gqa(self, out, q, k, v, valid_prefix, suffix_start):
        # HIP resolves the default stream handle on, and launches on, the
        # current device: switch to the tensors' device if it differs.
        device = q.get_device()
        if device != torch.cuda.current_device():
            with torch.cuda.device(device):
                self._decoder_gqa_on(
                    device, out, q, k, v, valid_prefix, suffix_start)
            return
        self._decoder_gqa_on(device, out, q, k, v, valid_prefix, suffix_start)

    def _decoder_gqa_on(self, device, out, q, k, v, valid_prefix,
                        suffix_start):
        # Storage alignment was checked in gqa(). Resolve the bindings on each
        # call so a replaced kernels object is honored; builds for other
        # architectures do not provide them.
        if self._split_selected(q, k, valid_prefix, suffix_start):
            split = self.fvk.attention_decoder_gqa_wmma_split_rdna
            stream = self._stream(q)
            with self._lock:
                claim = self._workspace(device, stream)
                # The binding returns False, recording nothing, if the stream
                # began or ended a capture after the claim, or if the
                # workspace may not change hands yet.
                if claim is not None:
                    workspace, capture, owner, key = claim
                    if split(out.data_ptr(), q.data_ptr(), k.data_ptr(),
                             v.data_ptr(), workspace, q.shape[0], k.shape[0],
                             q.shape[1], 256, valid_prefix, suffix_start,
                             0.0625, stream, capture):
                        owner[key] = workspace
                        return
                    # A refused eager claim must not pin this stream to busy
                    # scratch. The next submission can take another slot.
                    owner.pop(key, None)
        if super()._decoder_gqa_handles(q, k, valid_prefix, suffix_start):
            super()._decoder_gqa(out, q, k, v, valid_prefix, suffix_start)
        else:
            # More K/V rows than the selected shared kernel covers.
            out.copy_(self._masked_sdpa(q, k, v, valid_prefix, suffix_start))
