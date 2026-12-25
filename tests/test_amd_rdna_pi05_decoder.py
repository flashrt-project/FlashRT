"""Decoder WMMA packing, fixed-order math and profile isolation on W7900D."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from flash_rt.amd.hardware.capabilities_rdna import RDNA3, RDNA35, RDNA4
from flash_rt.amd.hardware.rdna3 import Rdna3GemmBackend
from flash_rt.amd.models.pi05_rdna.profile import Pi05RdnaProfile, select_profile
from flash_rt.amd.models.pi05_rdna.w7900d import DecoderGemm


def test_decoder_profile_is_narrow(monkeypatch):
    for name in ("HIP_SMALLM", "GEMM_AUTOTUNE", "GEMM_ALGOS"):
        monkeypatch.delenv("FLASHRT_RDNA35_" + name, raising=False)
    profile = dict(num_views=2, num_steps=10, chunk_size=10, cache_frames=1)
    props = SimpleNamespace(name="AMD Radeon Pro W7900D", gcnArchName="gfx1100:xnack-")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", {1: props}.__getitem__)
    stale = SimpleNamespace()
    with pytest.raises(RuntimeError, match="pi05_decoder_w7900d_rdna"):
        select_profile(RDNA3, stale, **profile)
    kernels = SimpleNamespace(
        pi05_decoder_w7900d_rdna=lambda: None,
        RdnaGemmRunner=SimpleNamespace(prefer_bf16_nt=lambda: None),
    )
    selected = select_profile(RDNA3, kernels, **profile)
    assert callable(selected.make_tokenizer)
    assert selected.prompt_device == "cpu" and selected.image_upload is not None
    three = dict(profile, num_views=3, chunk_size=50)
    # Horizon 50 uses the prefix layout without requiring any two-view symbols.
    prefix = select_profile(RDNA3, stale, **three)
    assert callable(prefix.make_tokenizer)
    assert prefix.pipeline is selected.pipeline
    assert prefix.prompt_device == "cpu" and prefix.image_upload is selected.image_upload
    for key in three:
        other = {**three, key: three[key] + 1}
        assert select_profile(RDNA3, stale, **other) == Pi05RdnaProfile(RDNA3.make_backends)
    for target in (RDNA35, RDNA4):
        assert select_profile(target, stale, **three) == Pi05RdnaProfile(target.make_backends)
        assert select_profile(target, stale, **profile) == Pi05RdnaProfile(target.make_backends)
    for key in profile:
        other = {**profile, key: profile[key] + 1}
        assert select_profile(RDNA3, stale, **other) == Pi05RdnaProfile(RDNA3.make_backends)
    for name in ("HIP_SMALLM", "GEMM_AUTOTUNE", "GEMM_ALGOS"):
        with monkeypatch.context() as disabled:
            disabled.setenv("FLASHRT_RDNA35_" + name, "0" if name == "HIP_SMALLM" else "1")
            assert select_profile(RDNA3, stale, **three) == Pi05RdnaProfile(RDNA3.make_backends)
            assert select_profile(RDNA3, stale, **profile) == Pi05RdnaProfile(RDNA3.make_backends)
    props.gcnArchName = "gfx1201"
    assert select_profile(RDNA3, stale, **profile) == Pi05RdnaProfile(RDNA3.make_backends)
    props.gcnArchName = "gfx1100"
    for props.name in ("AMD Radeon RX 7900 XTX", "AMD Radeon PRO W7900", "unknown"):
        assert select_profile(RDNA3, stale, **three) == Pi05RdnaProfile(RDNA3.make_backends)
        assert select_profile(RDNA3, stale, **profile) == Pi05RdnaProfile(RDNA3.make_backends)


@pytest.mark.parametrize("k,n", [(1024, 2560), (2048, 1024), (1024, 8192), (4096, 1024)])
def test_decoder_tiles_preserve_streamed_wmma(monkeypatch, k, n):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(":")[0] != "gfx1100" or props.name != "AMD Radeon Pro W7900D":
        pytest.skip("requires Radeon Pro W7900D")
    from flash_rt.amd import flash_rt_amd_kernels as ext

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_SMALLM", "1")
    stock = Rdna3GemmBackend(ext, torch.bfloat16, autotune=False)
    tiled = DecoderGemm(ext, torch.bfloat16)
    rng = torch.Generator(device="cuda").manual_seed(k + n)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device="cuda", dtype=torch.bfloat16)

    w = rand(k, n).mul_(k ** -0.5)
    stock.prepare_smallm_weight(w)
    tiled.prepare_smallm_weight(w)
    packed = tiled._prepared_weight_nt(w)
    assert packed.shape == (n // 16, k // 16, 16, 16)
    x, y, ref = rand(10, k), rand(10, n), rand(10, n)
    stock.linear(ref, x, w)
    tiled.linear(y, x, w)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
    torch.testing.assert_close(y.float(), x.float() @ w.float(), atol=0.03, rtol=0.01)

    side, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=side):
        tiled.linear(y, x, w)
    x.copy_(rand(*x.shape))
    stock.linear(ref, x, w)
    graph.replay()
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))

    for rows, bias in ((9, None), (10, rand(n))):
        tiled.linear(y[:rows], x[:rows], w, bias)
        stock.linear(ref[:rows], x[:rows], w, bias)
        assert torch.equal(y[:rows].view(torch.int16), ref[:rows].view(torch.int16))
    unaligned = rand(10 * k + 1)[1:].view(10, k)
    tiled.linear(y, unaligned, w)
    stock.linear(ref, unaligned.clone(), w)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
    assert tiled.linear_residual(y, x, w)
    assert stock.linear_residual(ref, x, w)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))

    stream = torch.cuda.current_stream().cuda_stream
    with pytest.raises(ValueError, match="unsupported M,N,K"):
        ext.pi05_decoder_w7900d_rdna(y.data_ptr(), x.data_ptr(), packed.data_ptr(), 9, n, k, stream)
    for src, dest in ((x.data_ptr(), x.data_ptr()), (x.data_ptr() + 2, y.data_ptr()), (0, y.data_ptr())):
        with pytest.raises(ValueError, match="alignment or overlapping"):
            ext.pi05_decoder_w7900d_rdna(dest, src, packed.data_ptr(), 10, n, k, stream)
