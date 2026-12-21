"""frt_hy_text_sample (csrc/hybrid_sm120/text_sample.cu) on the hybrid library of the card (SM 12.0, SM 11.0, SM 9.0,
SM 8.0): the text tokens of a verify block at a temperature.

- temperature 0: the masked greedy token of the BF16-rounded scores, ties to the lower id (the program's
  _masked_argmax), with and without the kept id;
- temperature > 0: every decision of a NumPy reference on the same uniforms (rows whose uniform falls within rounding
  of a threshold are not compared), at vocabulary scale, for several k;
- the distribution: whatever the draft (the likeliest token, an unlikely one, one outside the top k, none), the
  token is distributed as the target's top-k sample at T (speculative sampling is lossless).
"""
import numpy as np
import pytest
import torch

CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else None


def _bind():
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    if CAP == (9, 0):
        from flash_rt.hardware.rtx import hybrid_sm90 as m
    elif CAP == (8, 0):
        from flash_rt.hardware.rtx import hybrid_sm80 as m
    elif CAP == (11, 0):
        from flash_rt.hardware.thor import hybrid_sm110 as m
    else:
        return hy if hy.available() else None
    if not m.available():
        return None
    m.bind()
    return hy


HY = _bind() if CAP in ((12, 0), (11, 0), (9, 0), (8, 0)) else None
pytestmark = pytest.mark.skipif(HY is None, reason="needs the hybrid library of an SM 12.0 / 11.0 / 9.0 / 8.0 GPU")

V, LD, LIMIT, KEEP = 250000, 250016, 248000, 249000     # the size of Ora's vocabulary; ids >= LIMIT are not text
F32, I32, I64 = torch.float32, torch.int32, torch.int64


class Sampler:
    def __init__(self, R=16):
        self.R = R
        n = HY.lib().frt_hy_text_sample_scratch(R, V)
        self.cv = torch.zeros(n, dtype=F32, device="cuda")
        self.ci = torch.zeros(n, dtype=I32, device="cuda")
        self.cfg = torch.zeros(2, dtype=I32, device="cuda")
        self.temp = torch.zeros((), dtype=F32, device="cuda")
        self.out = torch.zeros(R, dtype=I64, device="cuda")

    def __call__(self, logits, k, T, keep, drafts, u):
        self.cfg.copy_(torch.tensor([k, keep], dtype=I32))
        self.temp.fill_(T)
        self.out.fill_(-7)
        HY.call("frt_hy_text_sample", logits.data_ptr(), logits.stride(0), self.R, V, LIMIT, self.cfg.data_ptr(),
                self.temp.data_ptr(), drafts.data_ptr(), drafts.numel(), u.data_ptr(), self.cv.data_ptr(),
                self.ci.data_ptr(), self.out.data_ptr(), torch.cuda.current_stream().cuda_stream, 1)
        torch.cuda.synchronize()
        return self.out.cpu().numpy()


def _masked(logits, keep):
    s = logits[:, :V].to(torch.bfloat16).float()
    m = torch.zeros(V, dtype=torch.bool, device=s.device)
    m[LIMIT:] = True
    if keep >= 0:
        m[keep] = False
    return s.masked_fill(m, float("-inf"))


def _reference(s, k, T, drafts, u):
    """The kernel's arithmetic in float32, in its order. Returns tokens and each row's margin to its nearest
    decision threshold (a row within rounding of one is not compared)."""
    R = s.shape[0]
    vals, ids = torch.sort(s, dim=-1, descending=True, stable=True)        # value descending, ties by lower id
    vals, ids = vals[:, :k].cpu().numpy(), ids[:, :k].cpu().numpy()
    out, margin = np.zeros(R, np.int64), np.full(R, np.inf)
    f = np.float32
    for i in range(R):
        if T == 0 or k == 1:
            out[i] = ids[i, 0]
            continue
        p = np.exp(((vals[i] - vals[i, 0]) / f(T)).astype(f)).astype(f)
        total = f(0)
        for x in p:
            total = f(total + x)
        p = (p / total).astype(f)
        d = int(drafts[i]) if i < len(drafts) else -1
        pd, rest = f(0), f(0)
        for j in range(k):
            if ids[i, j] == d:
                pd = p[j]
            else:
                rest = f(rest + p[j])
        if d >= 0:
            margin[i] = abs(float(u[i]) - float(pd))
            if u[i] < pd:
                out[i] = d
                continue
        target, cum, pick, last = f(u[R + i] * rest), f(0), -1, -1
        for j in range(k):
            if ids[i, j] == d or not p[j] > 0:
                continue
            cum = f(cum + p[j])
            last = ids[i, j]
            margin[i] = min(margin[i], abs(float(target) - float(cum)))
            if target < cum:
                pick = ids[i, j]
                break
        out[i] = pick if pick >= 0 else last if last >= 0 else ids[i, 0]
    return out, margin


def _scores(seed, R=16, spread=3.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(R, LD, generator=g, device="cuda") * spread
    x[:, V:] = 0
    return x


@pytest.mark.parametrize("keep", [KEEP, -1])
def test_greedy_is_the_masked_argmax(keep):
    sm = Sampler()
    x = _scores(1)
    x[:, LIMIT + 5] = 90.0                      # the largest scores are outside the text vocabulary
    x[:, KEEP] = 80.0                           # ... and at the kept id
    x[3:9, 1000:1200] = 31.5                    # exact ties: the lowest id wins
    x[5, KEEP] = -5.0
    ref = _masked(x, keep).argmax(-1).cpu().numpy()
    drafts = torch.zeros(15, dtype=I64, device="cuda")
    u = torch.rand(32, device="cuda")
    for k in (1, 10, 64):
        assert np.array_equal(sm(x, k, 0.0, keep, drafts, u), ref)
    assert np.array_equal(sm(x, 1, 0.7, keep, drafts, u), ref)          # k == 1 at a temperature
    if keep >= 0:
        assert (ref == KEEP).sum() == 15 and ref[5] == 1000
    else:
        assert not (ref >= LIMIT).any()


@pytest.mark.parametrize("k", [2, 10, 25, 64])
@pytest.mark.parametrize("T", [0.1, 0.6, 1.5])
def test_decisions_of_the_reference(k, T):
    sm = Sampler()
    compared = 0
    for seed in range(4):
        x = _scores(10 + seed, spread=1.0 if seed % 2 else 4.0)
        if seed == 3:
            x[:, 500:540] = x[:, 500:501]       # ties inside the top k
        s = _masked(x, KEEP)
        top = torch.sort(s, dim=-1, descending=True, stable=True)[1].cpu().numpy()
        rng = np.random.default_rng(seed)
        d = np.array([top[i, [0, 0, 1, min(k - 1, 3), k + 7, k][rng.integers(0, 6)]] for i in range(15)])
        drafts = torch.from_numpy(d).cuda()
        u = torch.rand(32, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
        got = sm(x, k, T, KEEP, drafts, u)
        ref, margin = _reference(s, k, T, d, u.cpu().numpy())
        ok = margin > 1e-5
        compared += int(ok.sum())
        assert np.array_equal(got[ok], ref[ok]), (k, T, seed)
    assert compared >= 56


@pytest.mark.parametrize("draft", ["top", "unlikely", "outside", "none"])
def test_token_distribution_is_the_targets(draft):
    k, T, N = 10, 0.8, 512
    sm = Sampler()
    x = _scores(77, R=1).repeat(16, 1).contiguous()
    base = 5000 + 37 * torch.arange(k + 4, device="cuda")
    x[:, base] = torch.tensor([9.0, 8.75, 8.5, 8.0, 7.5, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0, 4.0, 3.0, 2.0], device="cuda")
    s = _masked(x, KEEP)[:1]
    vals, ids = torch.sort(s, dim=-1, descending=True, stable=True)
    p = torch.softmax((vals[0, :k].double() - vals[0, 0].double()) / T, -1).cpu().numpy()
    ids = ids[0, :k].cpu().numpy()
    d = {"top": ids[0], "unlikely": ids[6], "outside": int(base[k + 1]), "none": 0}[draft]
    n_drafts = 0 if draft == "none" else 16
    drafts = torch.full((16,), int(d), dtype=I64, device="cuda")[:n_drafts].contiguous()
    if n_drafts == 0:
        drafts = torch.zeros(1, dtype=I64, device="cuda")[:0]
    g = torch.Generator(device="cuda").manual_seed(5)
    counts = {}
    for _ in range(N):
        u = torch.rand(32, device="cuda", generator=g)
        sm.cfg.copy_(torch.tensor([k, KEEP], dtype=I32))
        sm.temp.fill_(T)
        HY.call("frt_hy_text_sample", x.data_ptr(), x.stride(0), 16, V, LIMIT, sm.cfg.data_ptr(),
                sm.temp.data_ptr(), drafts.data_ptr() if n_drafts else 0, n_drafts, u.data_ptr(), sm.cv.data_ptr(),
                sm.ci.data_ptr(), sm.out.data_ptr(), torch.cuda.current_stream().cuda_stream, 1)
        for t in sm.out.tolist():
            counts[t] = counts.get(t, 0) + 1
    n = 16 * N
    assert set(counts) <= set(ids.tolist())                       # nothing outside the top k
    freq = np.array([counts.get(int(t), 0) for t in ids]) / n
    sigma = np.sqrt(p * (1 - p) / n)
    assert np.all(np.abs(freq - p) < 5 * sigma + 1e-4), (freq, p)
