"""The rows attention fed by TMA (libflashrt_hybrid_sm100, csrc/hybrid_sm100/attn_rows_tma.cu) against the kernels it
replaces, bit for bit: attn_prep + attn_rows + combine + output gate over a K / V cache, and the drafter's ring
attention, at the real shapes (16 heads x 256 over 4 kv heads; 32 heads x 128 over 8), over the cache lengths where
the splits, the 128-key batches and the ring's end change what a block does."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

BF16, F32, I32 = torch.bfloat16, torch.float32, torch.int32
ROWS = [1, 3, 4, 8, 9, 12, 16]


@pytest.fixture(scope="module")
def sm100():
    from flash_rt.hardware.blackwell import hybrid_sm100
    hybrid_sm100.bind()
    return hybrid_sm100


class Cache:
    """One layer's cache, a projection's output and the scratch, as the decoder holds them."""
    H, KV, D = 16, 4, 256

    def __init__(self, max_seq, seed=0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        H, KV, D = self.H, self.KV, self.D
        rn = lambda *s, k=1.0: (torch.randn(*s, device="cuda", generator=g) * k).to(BF16)
        self.max_seq = max_seq
        self.k0, self.v0 = rn(max_seq, KV, D), rn(max_seq, KV, D, k=2.0)
        self.ldq = 24576
        self.qkv = rn(16, self.ldq, k=1.5)
        self.qn, self.kn = rn(D, k=0.2), rn(D, k=0.2)
        self.inv = (1.0 / (1e7 ** (torch.arange(0, 64, 2, device="cuda", dtype=F32) / 64))).contiguous()
        self.kl, self.pos = torch.zeros(1, dtype=I32, device="cuda"), torch.zeros(1, dtype=I32, device="cuda")
        self.pos3 = torch.randint(0, 900, (16, 3), dtype=I32, device="cuda", generator=g)
        n = (max_seq // 256 + 1) * 16 + (max_seq // 32 + 1) * 4
        self.op, self.ml = torch.zeros(n * H * D, dtype=F32, device="cuda"), torch.zeros(n * H * 2, dtype=F32, device="cuda")

    def split(self, R, small):
        if small and R <= 4:
            return small, (self.max_seq + small - 1) // small
        return 256, (self.max_seq + 255) // 256

    def chain(self, hy, R, T, small=32, pos3=False):
        H, KV, D = self.H, self.KV, self.D
        k, v = self.k0.clone(), self.v0.clone()
        q, out = torch.zeros(R, H, D, dtype=BF16, device="cuda"), torch.zeros(R, H, D, dtype=BF16, device="cuda")
        self.kl.fill_(T)
        self.pos.fill_(T // 2 + 3)
        s = torch.cuda.current_stream().cuda_stream
        hy.call("frt_hy_attn_prep", self.qkv.data_ptr(), self.ldq, self.qn.data_ptr(), self.kn.data_ptr(), q.data_ptr(),
                k.data_ptr(), v.data_ptr(), self.kl.data_ptr(), self.pos3.data_ptr() if pos3 else None,
                self.pos.data_ptr(), self.inv.data_ptr(), R, H, KV, D, 64, 1e-6, s, 1)
        chunk, ms = self.split(R, small)
        hy.call("frt_hy_attn_rows_gated", q.data_ptr(), k.data_ptr(), v.data_ptr(), self.kl.data_ptr(), out.data_ptr(),
                self.op.data_ptr(), self.ml.data_ptr(), R, H, KV, D, chunk, ms, 0, D ** -0.5, self.qkv.data_ptr(),
                self.ldq, s, 1)
        torch.cuda.synchronize()
        return q, k, v, out

    def new(self, sm100, R, T, small=32, pos3=False, k=None, v=None, prep=True, q=None, stream=None):
        H, KV, D = self.H, self.KV, self.D
        k, v = self.k0.clone() if k is None else k, self.v0.clone() if v is None else v
        out = torch.zeros(R, H, D, dtype=BF16, device="cuda")
        self.kl.fill_(T)
        self.pos.fill_(T // 2 + 3)
        chunk, ms = self.split(R, small)
        kw = dict(qkv=self.qkv.data_ptr(), ldq=self.ldq, q_norm=self.qn.data_ptr(), k_norm=self.kn.data_ptr(),
                  pos3=self.pos3.data_ptr() if pos3 else None, pos=self.pos.data_ptr(), inv_freq=self.inv.data_ptr(),
                  rot=64, eps=1e-6) if prep else dict(q=q.data_ptr(), gate=self.qkv.data_ptr(), ldg=self.ldq)
        sm100.attn_rows_tma(torch.cuda.current_stream().cuda_stream, k=k.data_ptr(), v=v.data_ptr(), slots=self.max_seq,
                            base=self.kl.data_ptr(), out=out.data_ptr(), o_part=self.op.data_ptr(),
                            ml_part=self.ml.data_ptr(), R=R, heads=H, kv_heads=KV, D=D, chunk=chunk, max_splits=ms,
                            scale=D ** -0.5, **kw)
        torch.cuda.synchronize()
        return k, v, out


LENGTHS = [0, 5, 100, 120, 128, 240, 250, 256, 500, 511, 1000, 1069, 2040, 2303, 3001, 4600, 4850, 8180, 9300, 16368]


@pytest.mark.parametrize("R", ROWS)
def test_cache_rows_equal_the_chain(sm100, R):
    c = Cache(16384, seed=R)
    hy = sm100.hy
    for T in LENGTHS:
        _, k, v, out = c.chain(hy, R, T)
        k1, v1, out1 = c.new(sm100, R, T)
        assert torch.equal(k, k1) and torch.equal(v, v1), (R, T)
        assert torch.equal(out, out1), (R, T, (out != out1).sum().item())
        assert out.float().abs().max() > 0 and out.isfinite().all()


@pytest.mark.parametrize("R", ROWS)
def test_cache_rows_other_forms(sm100, R):
    """Explicit (T, H, W) positions; 256-key splits for the decode sizes too; queries and keys made before the call."""
    c = Cache(8192, seed=100 + R)
    hy = sm100.hy
    for T in (7, 250, 1500, 2559, 6000):
        _, k, v, out = c.chain(hy, R, T, pos3=True)
        k1, v1, out1 = c.new(sm100, R, T, pos3=True)
        assert torch.equal(k, k1) and torch.equal(v, v1) and torch.equal(out, out1), (R, T)
        _, k, v, out = c.chain(hy, R, T, small=0)
        k1, v1, out1 = c.new(sm100, R, T, small=0)
        assert torch.equal(k, k1) and torch.equal(v, v1) and torch.equal(out, out1), (R, T)
        q, k, v, out = c.chain(hy, R, T)
        _, _, out1 = c.new(sm100, R, T, prep=False, q=q, k=k.clone(), v=v.clone())
        assert torch.equal(out, out1), (R, T)


@pytest.mark.parametrize("R", [1, 4])
@pytest.mark.parametrize("max_seq", [16384, 32768, 65536])   # 32-, 64- and 128-key splits
def test_cache_rows_decode_splits(sm100, R, max_seq):
    c = Cache(max_seq, seed=max_seq + R)
    small = max(32, (max_seq + 8191) // 8192 * 16)
    for T in (31, 1000, 3333, max_seq - 200):
        _, k, v, out = c.chain(sm100.hy, R, T, small=small)
        k1, v1, out1 = c.new(sm100, R, T, small=small)
        assert torch.equal(k, k1) and torch.equal(v, v1) and torch.equal(out, out1), (R, T)


@pytest.mark.parametrize("causal", [1, 0])
@pytest.mark.parametrize("R", [16, 9, 4])
def test_ring_equals_the_ring_kernels(sm100, R, causal):
    """The drafter's shapes: a 4096-token window over a ring of 8192 (causal block), and a layer over the whole kept
    context in a ring of 32768 (block bidirectional)."""
    hy = sm100.hy
    H, KV, D = 32, 8, 128
    ring, win = (8192, 4095) if causal else (32768, 32768 - 16)
    ms = 129 if not causal else 129   # the drafter's scratch covers its longest layer: the wide merge
    g = torch.Generator(device="cuda").manual_seed(R + causal)
    rn = lambda *s: torch.randn(*s, device="cuda", generator=g).to(BF16)
    k, v, q = rn(ring, KV, D), rn(ring, KV, D), rn(R, H, D)
    op, ml = torch.zeros(ms * R * H * D, dtype=F32, device="cuda"), torch.zeros(ms * R * H * 2, dtype=F32, device="cuda")
    pos = torch.zeros(1, dtype=I32, device="cuda")
    s = torch.cuda.current_stream().cuda_stream
    for p in (3, 120, 1000, 2047, 4090, 4100, 5555, 8000, 8186, 8200, 12000, 12290, 16000):
        for splits in (ms, 17) if causal else (ms,):
            pos.fill_(p)
            a, b = torch.zeros(R, H, D, dtype=BF16, device="cuda"), torch.zeros(R, H, D, dtype=BF16, device="cuda")
            hy.call("frt_hy_attn_ring_causal" if causal else "frt_hy_attn_ring", q.data_ptr(), k.data_ptr(), v.data_ptr(),
                    pos.data_ptr(), a.data_ptr(), op.data_ptr(), ml.data_ptr(), R, H, KV, D, win, ring, 256, splits, 0,
                    D ** -0.5, s, 1)
            sm100.attn_rows_tma(s, window=win, causal=causal, q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(), slots=ring,
                                base=pos.data_ptr(), out=b.data_ptr(), o_part=op.data_ptr(), ml_part=ml.data_ptr(), R=R,
                                heads=H, kv_heads=KV, D=D, chunk=256, max_splits=splits, scale=D ** -0.5)
            torch.cuda.synchronize()
            assert torch.equal(a, b), (R, p, splits, (a != b).sum().item())


@pytest.mark.parametrize("dims", [64, 128])   # the decoder's rotary dimensions, the drafter's
def test_rope_values_at_every_position(sm100, dims):
    """cos and sin from one sincosf are cosf's and sinf's, at every position a 262144-token context can hold."""
    inv = (1.0 / (1e7 ** (torch.arange(0, dims, 2, device="cuda", dtype=F32) / dims))).contiguous()
    n = torch.full((1,), -1, dtype=I32, device="cuda")
    sm100.hy.call("frt_hy_sincos_bf16_mismatches", inv.data_ptr(), dims // 2, 262144 + 1024, n.data_ptr(),
                  torch.cuda.current_stream().cuda_stream)
    assert int(n.item()) == 0


@pytest.mark.parametrize("causal", [1, 0])
@pytest.mark.parametrize("R", [16, 9, 4, 1])
def test_ring_block_from_its_projection(sm100, R, causal):
    """The drafter's block from the projection's output: frt_hy_df_qk + the ring attention, and the rings they leave."""
    hy = sm100.hy
    H, KV, D = 32, 8, 128
    ring, win, ms, nq, kvs = (8192 if causal else 32768), (4095 if causal else 32768 - 16), 129, H * D, KV * D
    g = torch.Generator(device="cuda").manual_seed(50 + R + causal)
    rn = lambda *s, k=1.0: (torch.randn(*s, device="cuda", generator=g) * k).to(BF16)
    k0, v0, qkv = rn(ring, KV, D), rn(ring, KV, D), rn(R, nq + 2 * kvs, k=1.5)
    qn, kn = rn(D, k=0.2) + 1, rn(D, k=0.2) + 1
    inv = (1.0 / (1e7 ** (torch.arange(0, D, 2, device="cuda", dtype=F32) / D))).contiguous()
    op, ml = torch.zeros(ms * R * H * D, dtype=F32, device="cuda"), torch.zeros(ms * R * H * 2, dtype=F32, device="cuda")
    pos, pos64 = torch.zeros(1, dtype=I32, device="cuda"), torch.zeros(1, dtype=torch.int64, device="cuda")
    s = torch.cuda.current_stream().cuda_stream
    for p in (0, 3, 120, 250, 1000, 2047, 4090, 4100, 8000, 8186, 8200, 12290, 16000):
        pos.fill_(p)
        pos64.fill_(p)
        k, v, k1, v1 = k0.clone(), v0.clone(), k0.clone(), v0.clone()
        q = torch.zeros(R, H, D, dtype=BF16, device="cuda")
        a, b = torch.zeros(R, H, D, dtype=BF16, device="cuda"), torch.zeros(R, H, D, dtype=BF16, device="cuda")
        hy.call("frt_hy_df_qk", qkv.data_ptr(), qkv.shape[1], nq, nq + kvs, qn.data_ptr(), kn.data_ptr(), q.data_ptr(),
                k.data_ptr(), v.data_ptr(), pos64.data_ptr(), None, R, H, KV, D, ring, inv.data_ptr(), 1e-6, s, 1)
        hy.call("frt_hy_attn_ring_causal" if causal else "frt_hy_attn_ring", q.data_ptr(), k.data_ptr(), v.data_ptr(),
                pos.data_ptr(), a.data_ptr(), op.data_ptr(), ml.data_ptr(), R, H, KV, D, win, ring, 256, ms, 0, D ** -0.5,
                s, 1)
        sm100.attn_rows_tma(s, window=win, causal=causal, qkv=qkv.data_ptr(), ldq=qkv.shape[1], k_off=nq, v_off=nq + kvs,
                            q_norm=qn.data_ptr(), k_norm=kn.data_ptr(), inv_freq=inv.data_ptr(), eps=1e-6,
                            k=k1.data_ptr(), v=v1.data_ptr(), slots=ring, base=pos.data_ptr(), out=b.data_ptr(),
                            o_part=op.data_ptr(), ml_part=ml.data_ptr(), R=R, heads=H, kv_heads=KV, D=D, chunk=256,
                            max_splits=ms, scale=D ** -0.5)
        torch.cuda.synchronize()
        assert torch.equal(k, k1) and torch.equal(v, v1), (R, p)
        assert torch.equal(a, b), (R, p, (a != b).sum().item())


def test_repeats_give_the_same_bits(sm100):
    """The same calls 200 times, back to back as the decoder launches them, next to other lengths."""
    c = Cache(16384, seed=5)
    ref = {}
    for i in range(200):
        for R, T in ((16, 2900), (16, 9000), (1, 2900), (9, 250)):
            k, v, out = c.new(sm100, R, T)
            key = (R, T)
            if key not in ref:
                ref[key] = (k, v, out)
            else:
                assert all(torch.equal(x, y) for x, y in zip(ref[key], (k, v, out))), (i, key)
