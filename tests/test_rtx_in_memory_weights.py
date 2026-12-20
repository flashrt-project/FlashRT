"""The RTX frontends built from weights already in memory (``weights=``) hold what they hold when built from the
checkpoint's files, bit for bit: every tensor and number the loader leaves on the frontend.

GPU and checkpoints: ``PI05_CKPT`` (a pi0.5 HuggingFace-style PyTorch checkpoint with norm stats) and
``FLASHRT_GROOT_N17_CHECKPOINT`` (a GR00T N1.7 checkpoint in Isaac layout, ``model-*.safetensors`` shards).
"""

import gc
import glob
import os

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

PI05 = os.environ.get("PI05_CKPT")
GROOT = os.environ.get("FLASHRT_GROOT_N17_CHECKPOINT")


def _contents(frontend, skip=()):
    """name -> (shape, dtype, sum of the bits) for every tensor (in lists too) and number on the frontend."""
    out = {}

    def feed(name, v):
        if isinstance(v, torch.Tensor):
            flat = v.detach().contiguous().view(-1)
            if flat.dtype == torch.bool:
                flat = flat.view(torch.uint8)
            bits = flat.view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[flat.element_size()])
            out[name] = (tuple(v.shape), str(v.dtype), int(torch.sum(bits, dtype=torch.int64)))
        elif isinstance(v, (list, tuple)) and len(v) < 4096:
            for i, x in enumerate(v):
                feed(f"{name}[{i}]", x)
        elif isinstance(v, dict) and len(v) < 4096:
            for k, x in v.items():
                feed(f"{name}[{k!r}]", x)
        elif isinstance(v, (bool, int, float)) and not (isinstance(v, int) and v >= 1 << 32):
            out[name] = v                   # (device pointers left out: they differ between any two builds)

    for name, v in vars(frontend).items():
        if name not in skip:
            feed(name, v)
    return out


@pytest.mark.skipif(not (PI05 and os.path.isdir(PI05)), reason="needs PI05_CKPT")
def test_pi05_from_memory_is_from_the_file():
    from safetensors.torch import load_file

    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    kw = dict(num_views=2, chunk_size=10, use_fp8=True)
    skip = ("_checkpoint_path", "latency_records", "_lifecycle_lock")
    from_file = _contents(Pi05TorchFrontendRtx(PI05, **kw), skip)
    gc.collect()
    torch.cuda.empty_cache()
    state = load_file(os.path.join(PI05, "model.safetensors"))
    from_memory = _contents(Pi05TorchFrontendRtx(PI05, weights=state, **kw), skip)
    assert from_memory == from_file


@pytest.mark.skipif(not (GROOT and os.path.isdir(GROOT)), reason="needs FLASHRT_GROOT_N17_CHECKPOINT")
@pytest.mark.parametrize("name", ["GrootN17TorchFrontendRtxFP8", "GrootN17TorchFrontendRtxFP8FP16DiT"])
def test_groot_n17_from_memory_is_from_the_shards(name):
    from safetensors.torch import load_file

    from flash_rt.frontends.torch import groot_n17_rtx_fp8

    cls = getattr(groot_n17_rtx_fp8, name)
    kw = dict(num_views=2, embodiment_tag="libero_sim")
    skip = ("checkpoint_path", "_weights_mapping", "latency_records")
    from_file = _contents(cls(GROOT, **kw), skip)
    gc.collect()
    torch.cuda.empty_cache()
    state = {}
    for shard in sorted(glob.glob(os.path.join(GROOT, "model-*.safetensors"))):
        state.update(load_file(shard))
    from_memory = _contents(cls(None, weights=state, **kw), skip)
    assert from_memory == from_file


def test_a_frontend_needs_a_checkpoint_or_weights():
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
    from flash_rt.frontends.torch.groot_n17_thor import GrootN17TorchFrontendThor

    with pytest.raises(ValueError, match="checkpoint"):
        Pi05TorchFrontendRtx(None)
    with pytest.raises(ValueError, match="checkpoint"):
        GrootN17TorchFrontendThor(None)
