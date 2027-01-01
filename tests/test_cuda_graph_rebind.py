"""flash_rt/core/cuda_graph_rebind.py: a captured CUDA graph replayed on other buffers than its capture's.

Any CUDA device and a torch whose CUDAGraph keeps its cudaGraph_t (keep_graph). The work is torch's own kernels and
device-to-device copies, on tensors of set A; the graph is then pointed at set B:
- the values land in B, A stays as it was, and back again;
- a launch that is enqueued keeps the buffers it was launched with (nothing is waited for between updates);
- check() accepts a capture made on B directly, and refuses one made on other buffers than it is told and a graph
  that is not told about a buffer the work addresses through a copy node or a kernel of its own (inside the
  functors of PyTorch's kernels only the addresses the graph moves are compared: the rest of such a parameter is
  not all the kernel's).
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph")),
    reason="needs a CUDA device and torch.cuda.CUDAGraph(keep_graph=True)")

N = 24


def _set(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return ([torch.rand(64, device="cuda", generator=g) for _ in range(N)]
            + [torch.zeros(3, 32, device="cuda", dtype=torch.bfloat16) for _ in range(N)])


def _work(ts, scratch):
    """Per pair: x += 1 (a kernel that reads and writes x), a row of y = x's head (a kernel with a cast, through a
    view), scratch = x (a device-to-device copy node), scratch's head = x's as integers (through a temporary the
    capture allocates), x *= 2."""
    for x, y in zip(ts[:N], ts[N:]):
        x.add_(1.0)
        y[1].copy_(x[:32])
        scratch.copy_(x)
        scratch[:8].copy_(x[:8].to(torch.int32).to(torch.float32))
        x.mul_(2.0)


def _capture(ts, scratch, stream):
    with torch.cuda.stream(stream):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=stream):
            _work(ts, scratch)
        g.instantiate()
    return g


@pytest.fixture(scope="module")
def made():
    from flash_rt.core.cuda_graph_rebind import GraphRebind
    A, B, C = _set(1), _set(2), _set(3)
    scratch = torch.zeros(64, device="cuda")
    st = torch.cuda.Stream()
    _work(_set(9), scratch)
    torch.cuda.synchronize()
    g = _capture(A, scratch, st)
    return dict(A=A, B=B, C=C, scratch=scratch, st=st, g=g, rb=GraphRebind(g, A))


def _expect(ts, times):
    out = [t.clone() for t in ts]
    for _ in range(times):
        for x, y in zip(out[:N], out[N:]):
            x.add_(1.0)
            y[1].copy_(x[:32])
            x.mul_(2.0)
    return out


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_the_graph_runs_on_the_buffers_it_is_pointed_at(made):
    A, B, g, rb, st = made["A"], made["B"], made["g"], made["rb"], made["st"]
    assert rb.n_kernels == 4 * N and rb.n_addresses >= 6 * N and len(rb.copies) == N
    a0, b0 = [t.clone() for t in A], [t.clone() for t in B]
    with torch.cuda.stream(st):
        g.replay()                         # as captured: A
        rb.apply(B)
        g.replay()
        g.replay()
        rb.apply(A)
        g.replay()
    torch.cuda.synchronize()
    assert _same(A, _expect(a0, 2)) and _same(B, _expect(b0, 2))
    last = made["scratch"] * 2                              # the copy nodes ran on A last (before x *= 2)
    assert torch.equal(last[8:], A[N - 1][8:]) and torch.equal(last[:8], (A[N - 1][:8] / 2).floor() * 2)


def test_an_enqueued_launch_keeps_its_buffers(made):
    A, B, C, g, rb, st = made["A"], made["B"], made["C"], made["g"], made["rb"], made["st"]
    a0, b0, c0 = ([t.clone() for t in ts] for ts in (A, B, C))
    with torch.cuda.stream(st):
        for _ in range(40):                # nothing is waited for: 120 launches, an update before each
            for ts in (A, B, C):
                rb.apply(ts)
                g.replay()
    torch.cuda.synchronize()
    for ts, t0 in ((A, a0), (B, b0), (C, c0)):
        assert _same(ts, _expect(t0, 40))


def test_check_against_a_capture_on_the_other_buffers(made):
    from flash_rt.core.cuda_graph_rebind import GraphRebind
    A, B, C, rb, st, scratch = made["A"], made["B"], made["C"], made["rb"], made["st"], made["scratch"]
    direct = _capture(B, scratch, st)
    assert rb.check(direct, B) == rb.n_addresses       # (the two captures' temporaries differ: each its own)
    with pytest.raises(RuntimeError, match="parameters differ"):
        rb.check(direct, C)                            # a capture on B is not the graph moved to C
    with pytest.raises(RuntimeError, match="parameters differ"):
        rb.check(direct, B[1:N] + B[:1] + B[N:])       # ... nor the buffers in another order
    # a buffer the work addresses through a copy node that the graph is not told about: it would stay the capture's
    part = GraphRebind(made["g"], A[N:])
    with pytest.raises(RuntimeError, match="parameters differ"):
        part.check(direct, B[N:])
    other = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(st), torch.cuda.graph(other, stream=st):
        for x in B[:N]:
            x.add_(1.0)
    with pytest.raises(RuntimeError, match="nodes against"):
        rb.check(other, B)                             # other work


def test_check_leaves_out_the_bytes_nothing_sets(made):
    """PyTorch's kernels take objects without members by value (a stateless functor, a trivial offset calculator): one
    byte that nothing sets, so it holds what the host stack held (on a Jetson two captures of the same work differ
    there). The check does not read such a byte; a count of the same kernel is compared as before."""
    from flash_rt.core import cuda_graph_rebind as R
    B, rb, st, scratch = made["B"], made["rb"], made["st"], made["scratch"]
    direct = _capture(B, scratch, st)
    own = [(i, a) for i, a in enumerate(rb.nodes) if a[1] == R._KERNEL and R._name(a[2].func).startswith(b"_ZN2at")]
    found = [(i, a, o) for i, a in own for o, n in a[3] if n == 1]
    if not found:
        pytest.skip("this PyTorch build passes no one-byte object to the kernels of the test's work")
    i, a, o = found[0]
    count = next(off for off, n in a[3] if n == 4)         # the kernel's element count
    for off, flip, ok in ((o, 0xFF, True), (count, 0x01, False)):
        a[4][off] ^= flip
        try:
            if ok:
                assert rb.check(direct, B) == rb.n_addresses
            else:
                with pytest.raises(RuntimeError, match="parameters differ"):
                    rb.check(direct, B)
        finally:
            a[4][off] ^= flip


def test_a_word_between_two_elements_of_a_buffer_is_no_address(made, monkeypatch):
    """A kernel that takes a one-dimensional tensor by value is passed {pointer, int32 length, padding}; the padding
    keeps half of an older pointer, and "length 1" in front of it reads as the byte after a 4 GiB boundary, which is
    inside a buffer that starts there. Such a word is not an address of the buffer: it is not moved (and so not
    expected to have moved in a capture on other buffers). A word on an element is."""
    from flash_rt.core import cuda_graph_rebind as R
    A, g, rb = made["A"], made["g"], made["rb"]
    taken = set(zip(rb.site_node.tolist(), rb.site_off.tolist()))
    free = [(i, q) for i, a in enumerate(rb.nodes) if a[1] == R._KERNEL for q in a[5] if (i, q) not in taken]
    if not free:
        pytest.skip("every word of this build's kernels' parameters is an address of the test's buffers")
    i, q = free[0]
    real, x = R._nodes, A[0]                       # float32: an element every 4 bytes

    def holding(value):
        def nodes(graph):
            out = real(graph)
            out[i][4][q:q + 8] = int(value).to_bytes(8, "little")
            return out
        return nodes
    for value, more in ((x.data_ptr() + 1, 0), (x.data_ptr() + 2, 0), (x.data_ptr() + 4, 1), (x.data_ptr(), 1)):
        monkeypatch.setattr(R, "_nodes", holding(value))
        other = R.GraphRebind(g, A)
        assert other.n_addresses == rb.n_addresses + more
        assert ((i, q) in set(zip(other.site_node.tolist(), other.site_off.tolist()))) == bool(more)


def test_buffers_of_other_shapes_are_refused(made):
    with pytest.raises(ValueError):
        made["rb"].apply(made["B"][:-1])
    with pytest.raises(ValueError):
        made["rb"].apply(made["B"][N:] + made["B"][:N])


_PTX = b"""
.version 6.4
.target sm_52
.address_size 64
.visible .entry frt_test_add(.param .u64 p, .param .f32 v)
{
    .reg .u64 %rd<2>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd1, [p];
    ld.param.f32 %f1, [v];
    ld.global.f32 %f2, [%rd1];
    add.f32 %f2, %f2, %f1;
    st.global.f32 [%rd1], %f2;
    ret;
}
"""


def test_kernels_launched_with_their_parameters_in_one_buffer():
    """A kernel launched through the driver with a list of parameters, and the same kernel launched with its
    parameters in one buffer (cuLaunchKernel's `extra`: how cuBLASLt launches its kernels): both follow the graph
    to the other tensor, and the check holds against a capture made there."""
    import ctypes as C

    from flash_rt.core.cuda_graph_rebind import GraphRebind, _driver
    a, b = torch.zeros(4, device="cuda"), torch.zeros(4, device="cuda")
    cu, st = _driver(), torch.cuda.Stream()
    mod, fn = C.c_void_p(), C.c_void_p()
    assert cu.cuModuleLoadData(C.byref(mod), _PTX) == 0
    assert cu.cuModuleGetFunction(C.byref(fn), mod, b"frt_test_add") == 0

    class Packed(C.Structure):
        _fields_ = [("p", C.c_uint64), ("v", C.c_float)]

    def capture(t):
        sh = C.c_void_p(st.cuda_stream)
        with torch.cuda.stream(st):
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(g, stream=st):
                p, v = C.c_uint64(t.data_ptr() + 4), C.c_float(1.0)                       # t[1] += 1
                args = (C.c_void_p * 2)(C.addressof(p), C.addressof(v))
                assert cu.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, sh, args, None) == 0
                pk, size = Packed(t.data_ptr() + 8, 0.5), C.c_size_t(12)                  # t[2] += 0.5 (the size:
                                                                                          # the parameters' bytes)
                extra = (C.c_void_p * 5)(1, C.addressof(pk), 2, C.addressof(size), 0)
                assert cu.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, sh, None, extra) == 0
            g.instantiate()
        return g

    g = capture(a)
    rb = GraphRebind(g, [a])
    assert rb.n_kernels == 2 and rb.n_addresses == 2
    assert rb.check(capture(b), [b]) == 2
    with torch.cuda.stream(st):
        g.replay()
        rb.apply([b])
        g.replay()
        g.replay()
    torch.cuda.synchronize()
    assert a.tolist() == [0, 1, 0.5, 0] and b.tolist() == [0, 2, 1, 0]


def test_check_refuses_a_strided_pytorch_kernel():
    """A strided assignment runs on a PyTorch kernel whose functor holds both tensors' offset calculators: mostly bytes
    nothing sets -- stale host stack, with addresses of the buffers among them now and then, the same in every
    capture. A graph with such a kernel is refused whatever those bytes hold at the time."""
    from flash_rt.core.cuda_graph_rebind import GraphRebind
    A, B = _set(4), _set(5)
    st = torch.cuda.Stream()

    def work(ts):
        for x, y in zip(ts[:N], ts[N:]):
            x.add_(1.0)
            y[:, 1].copy_(x[:3])       # a column of y: strided

    def capture(ts):
        with torch.cuda.stream(st):
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(g, stream=st):
                work(ts)
            g.instantiate()
        return g

    work(_set(9))
    torch.cuda.synchronize()
    rb = GraphRebind(capture(A), A)
    with pytest.raises(RuntimeError, match="functor"):
        rb.check(capture(B), B)
