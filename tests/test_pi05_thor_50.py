"""SM110 regression tests for the full 50-row decoder."""
import pytest


@pytest.fixture
def thor():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0):
        pytest.skip("requires a Thor")
    from flash_rt import flash_rt_pi05_thor

    return torch, flash_rt_pi05_thor


def test_stale_fa4_rejected_before_fixed_graph_capture(thor, monkeypatch):
    from flash_rt.hardware.thor import fa4_backend

    if not fa4_backend.is_available():
        pytest.skip(fa4_backend.status())
    from flashrt_fa4.cute import sm100_hd256_2cta_fmha_forward as hd256

    monkeypatch.delattr(hd256, "SUPPORTS_DENSE_Q_PACKED_KV")
    with pytest.raises(RuntimeError, match="LINGBOT_FA4_SRC"):
        fa4_backend.require_dense_q_packed_kv()


def test_dynamic_rope_writes_only_the_current_suffix(thor):
    torch, ext = thor
    from flash_rt import flash_rt_kernels as kernels

    kw = dict(device="cuda", dtype=torch.half)
    stream = torch.cuda.current_stream().cuda_stream
    stream_rows = 762
    rng = torch.Generator(device="cuda").manual_seed(2026)
    qkv = torch.randn((50, 2560), **kw, generator=rng)
    rope = torch.randn((50, 256), **kw, generator=rng)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    for valid in (526, 559, 560, 712):
        pos.fill_(valid)

        def split(vec):
            q = torch.full((51, 2048), 17, **kw)
            k = torch.full((3 * stream_rows, 256), 17, **kw)
            v = torch.full_like(k, 17)
            ptrs = [x.data_ptr() for x in (qkv, rope, q, k, v)]
            dims = (50, 2048, 256, 256, 2560, stream_rows * 256, 256, stream)
            if vec:
                assert ext.pi05_qkv_split_rope_kvcache_fp16_vec(*ptrs, *dims, pos.data_ptr()) == 0
            else:
                kernels.qkv_split_rope_kvcache_fp16_devpos(*ptrs, pos.data_ptr(), *dims)
            assert (q[50] == 17).all()
            for cache in (k, v):
                assert (cache[:stream_rows + valid] == 17).all()
                assert (cache[stream_rows + valid + 50:] == 17).all()
            return q, k, v

        for actual, expected in zip(split(True), split(False)):
            torch.testing.assert_close(actual, expected, rtol=0.001, atol=0.002)


@pytest.mark.parametrize("site", ["encoder", "decoder"])
def test_fa4_changes_length_on_the_same_graph(thor, site):
    torch, _ = thor
    from flash_rt.hardware.thor import fa4_backend
    from flash_rt.hardware.thor.attn_backend import ThorFlashAttnBackend, make_pi05_attention_spec

    if not fa4_backend.is_available():
        pytest.skip(fa4_backend.status())

    spec = make_pi05_attention_spec(num_views=2, enc_seq_max=712, chunk_size=50)
    kw = dict(device="cuda", dtype=torch.float16)
    rng = torch.Generator(device="cuda").manual_seed(127)
    q = torch.randn((712, 8, 256), **kw, generator=rng)
    k, v = [torch.randn((762, 1, 256), **kw, generator=rng) for _ in range(2)]
    scratch = torch.empty_like(q)
    slots = dict(Q_O=q.data_ptr(), Kc=k.data_ptr(), Vc=v.data_ptr(),
                 layer_stride=k.numel() * 2, logits=scratch.data_ptr(), scale=1 / 16)
    backend = ThorFlashAttnBackend(
        spec, 0, siglip_slots=dict(qkv=q.data_ptr(), O=scratch.data_ptr(), D=1152),
        encoder_slots=slots, decoder_slots=slots, use_fa4=True)
    backend.set_fixed_shape(True)
    backend.set_fixed_valid_len(712)
    rows = spec.site(site).max_q_seq
    keys = spec.site(site).max_kv_seq

    def forward():
        return backend.run(site, 0, q_seq=rows, kv_seq=keys, direct=True,
                           stream=torch.cuda.current_stream().cuda_stream)

    assert forward() == scratch.data_ptr()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for prefix in (712, 526, 559, 560, 712):
        backend.set_fixed_valid_len(prefix)
        graph.replay()
        valid = prefix + (50 if site == "decoder" else 0)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[:rows].transpose(0, 1).float(), k[:valid].transpose(0, 1).float(),
            v[:valid].transpose(0, 1).float())
        torch.testing.assert_close(scratch[:rows].float(), ref.transpose(0, 1), rtol=0.01, atol=0.001)
