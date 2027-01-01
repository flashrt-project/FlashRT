"""One captured CUDA graph, replayed on other buffers than the ones it was captured on.

A CUDA graph carries the addresses of the buffers its capture ran on, so work that addresses per-object state (a
session's caches) needs a graph per object -- or per group of objects, when a pass serves several at once. Here one
graph serves them all: `GraphRebind` finds every address in the graph's kernel and memcpy nodes that lies inside one
of the buffers the capture ran on, and before a replay rewrites those addresses for another set of buffers of the same
shapes (cuGraphExecKernelNodeSetParams / cuGraphExecMemcpyNodeSetParams). An update changes later launches only: a
launch that is already enqueued keeps the addresses it was launched with, so nothing waits for the device.

The graph is a `torch.cuda.CUDAGraph(keep_graph=True)` (the cudaGraph_t stays next to the executable graph: the nodes
are named through it), instantiated. An address is an 8-byte parameter value, or an 8-byte field of a parameter
passed by value, inside a buffer: what the kernels launched through this package and PyTorch's own kernels take.
`check` compares such a graph, moved, with a capture made on the other buffers directly: a scalar or pointer
parameter that differs and is neither a moved address nor memory of the capture itself is reported.
"""
from __future__ import annotations

import ctypes as C

import numpy as np
import torch

_KERNEL, _MEMCPY = 0, 1
_cu = None


class _KernelParams(C.Structure):                   # CUDA_KERNEL_NODE_PARAMS (v2)
    _fields_ = [("func", C.c_void_p), ("gx", C.c_uint), ("gy", C.c_uint), ("gz", C.c_uint), ("bx", C.c_uint),
                ("by", C.c_uint), ("bz", C.c_uint), ("shared", C.c_uint), ("kernelParams", C.c_void_p),
                ("extra", C.c_void_p), ("kern", C.c_void_p), ("ctx", C.c_void_p)]


# CUDA_MEMCPY3D (v2): 25 fields of 8 bytes; the device addresses of the source and of the destination
_COPY_BYTES, _COPY_SRC, _COPY_DST = 200, 48, 136
# the largest functor of a PyTorch kernel a rebound graph may hold: the contiguous operators' are the data pointers
# and a few scalars; a strided operator's holds its tensors' offset calculators (536 bytes for a copy)
_FUNCTOR_BYTES = 64
# cuLaunchKernel's `extra`: (CU_LAUNCH_PARAM_BUFFER_POINTER, buffer, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, END)
_BUFFER_POINTER, _BUFFER_SIZE = 1, 2


def _driver():
    global _cu
    if _cu is None:
        _cu = C.CDLL("libcuda.so.1")
        _cu.cuGraphExecKernelNodeSetParams_v2.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
        _cu.cuGraphExecMemcpyNodeSetParams.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
    return _cu


def _ok(r: int, what: str):
    if r != 0:
        raise RuntimeError(f"{what}: CUDA error {r}")


_layouts: dict = {}


def _layout(func: int):
    """[(offset, size)] of a kernel's parameters in the device-side layout."""
    lay = _layouts.get(func)
    if lay is None:
        cu, lay = _driver(), []
        while True:
            off, size = C.c_size_t(0), C.c_size_t(0)
            if cu.cuFuncGetParamInfo(C.c_void_p(func), C.c_size_t(len(lay)), C.byref(off), C.byref(size)) != 0:
                break
            lay.append((off.value, size.value))
        _layouts[func] = lay
    return lay


_names: dict = {}


def _name(func: int) -> bytes:
    """A kernel's (mangled) name."""
    name = _names.get(func)
    if name is None:
        p = C.c_char_p()
        ok = _driver().cuFuncGetName(C.byref(p), C.c_void_p(func)) == 0
        name = _names[func] = (p.value or b"") if ok else b""
    return name


def _nodes(graph: int):
    """Per node of a cudaGraph_t, in the order the graph lists them: (handle, type, kernel parameters or None,
    parameter layout, the parameter bytes in the device-side layout, the offsets where an address may stand,
    whether the kernel takes its parameters as one buffer)."""
    cu, n = _driver(), C.c_size_t(0)
    _ok(cu.cuGraphGetNodes(C.c_void_p(graph), None, C.byref(n)), "cuGraphGetNodes")
    arr = (C.c_void_p * n.value)()
    _ok(cu.cuGraphGetNodes(C.c_void_p(graph), arr, C.byref(n)), "cuGraphGetNodes")
    out = []
    for h in arr:
        t = C.c_int(0)
        _ok(cu.cuGraphNodeGetType(C.c_void_p(h), C.byref(t)), "cuGraphNodeGetType")
        if t.value == _KERNEL:
            kp = _KernelParams()
            _ok(cu.cuGraphKernelNodeGetParams_v2(C.c_void_p(h), C.byref(kp)), "cuGraphKernelNodeGetParams")
            lay = _layout(kp.func)
            buf = bytearray(max((o + s for o, s in lay), default=0))
            packed = bool(lay) and not kp.kernelParams
            if packed:               # launched with its parameters in one buffer (cuBLASLt's kernels are)
                data, ex, i = None, C.cast(kp.extra, C.POINTER(C.c_void_p)), 0
                while kp.extra and ex[i]:
                    if ex[i] == _BUFFER_POINTER:
                        data = ex[i + 1]
                    i += 2
                if data is None:
                    raise RuntimeError("a kernel node without its parameters")
                buf[:] = C.string_at(data, len(buf))
            else:
                ptrs = C.cast(kp.kernelParams, C.POINTER(C.c_void_p))
                for i, (o, s) in enumerate(lay):
                    buf[o:o + s] = C.string_at(ptrs[i], s)
            spots = [q for o, s in lay for q in range((o + 7) // 8 * 8, o + s - 7, 8)]
            out.append((h, _KERNEL, kp, lay, buf, spots, packed))
        elif t.value == _MEMCPY:
            b = (C.c_ubyte * _COPY_BYTES)()
            _ok(cu.cuGraphMemcpyNodeGetParams(C.c_void_p(h), b), "cuGraphMemcpyNodeGetParams")
            out.append((h, _MEMCPY, None, None, bytearray(b), [_COPY_SRC, _COPY_DST], False))
        else:
            out.append((h, t.value, None, None, bytearray(), [], False))
    return out


def _spans(tensors):
    return (np.array([t.data_ptr() for t in tensors], dtype=np.uint64),
            np.array([t.numel() * t.element_size() for t in tensors], dtype=np.uint64))


class _Ranges:
    """Address ranges (base, size): which range, and where in it, addresses fall."""

    def __init__(self, base: np.ndarray, size: np.ndarray):
        self.order = np.argsort(base)
        self.lo, self.hi = base[self.order], (base + size)[self.order]
        if (self.hi[:-1] > self.lo[1:]).any():
            raise ValueError("the buffers overlap")

    def find(self, values: np.ndarray):
        """(inside, range index, offset) per value."""
        if len(self.lo) == 0:
            none = np.zeros(len(values), dtype=np.int64)
            return none.astype(bool), none, none.astype(np.uint64)
        j = np.searchsorted(self.lo, values, side="right").astype(np.int64) - 1
        jj = np.maximum(j, 0)
        inside = (j >= 0) & (values < self.hi[jj])
        return inside, self.order[jj], values - self.lo[jj]


def _on_device(value: int) -> bool:
    """Is the value an address inside a device allocation of CUDA?"""
    kind = C.c_uint(0)
    return _driver().cuPointerGetAttribute(C.byref(kind), 2, C.c_uint64(value)) == 0 and kind.value in (2, 4)


def _own_memory(graph: torch.cuda.CUDAGraph) -> "_Ranges":
    """The memory a capture allocated for itself (PyTorch gives a graph a pool of its own)."""
    pool = tuple(graph.pool())
    segs = [(s["address"], s["total_size"]) for s in torch.cuda.memory_snapshot()
            if tuple(s["segment_pool_id"]) == pool]
    return _Ranges(np.array([a for a, _ in segs], dtype=np.uint64), np.array([n for _, n in segs], dtype=np.uint64))


def _addresses(nodes):
    """Every 8-byte value where an address may stand: (node number, offset, value) arrays."""
    at, off, val = [], [], []
    for i, (_, _, _, _, buf, spots, _) in enumerate(nodes):
        for q in spots:
            at.append(i)
            off.append(q)
            val.append(int.from_bytes(buf[q:q + 8], "little"))
    return np.array(at, dtype=np.int64), np.array(off, dtype=np.int64), np.array(val, dtype=np.uint64)


class GraphRebind:
    """The addresses in `graph` (torch.cuda.CUDAGraph(keep_graph=True), instantiated) of `slots`: the tensors its
    capture ran on, in a fixed order. apply(tensors) points the executable graph at another list of tensors of the
    same shapes, in that order; its next replay runs on them.

    set_nodes: frt_hy_graph_set_nodes of a kernel library that has it (the node updates in one call); without it
    they are one call each from Python (0.7 us a node against 0.1).
    unset: the same work captured once more on the same slots with other contents of the host stack (the kernel
    library's stack_filled): a launch leaves some parameter bytes as the stack had them -- the padding of a structure
    passed by value, fields a vendor kernel does not use -- and where those are the remains of a device address two
    captures differ in them at random. The bytes in which `graph` and `unset` differ are taken for such.

    An address of a slot is a value that falls on one of its elements; a value inside a slot between two elements is
    left as it is (an integer beside stale padding can read as one)."""

    def __init__(self, graph: torch.cuda.CUDAGraph, slots, set_nodes=None, unset: torch.cuda.CUDAGraph | None = None):
        self.graph, self.cu = graph, _driver()
        self.g, self.e = graph.raw_cuda_graph(), graph.raw_cuda_graph_exec()
        self.shapes = [(tuple(t.shape), t.dtype) for t in slots]
        self.span = _spans(slots)
        self.nodes = _nodes(self.g)
        # the bytes nothing sets, per node: where `unset` -- the same work captured on the same slots with other
        # contents of the host stack -- holds something else. They are no address and are not compared.
        self.unset = [None] * len(self.nodes)
        if unset is not None:
            again = _nodes(unset.raw_cuda_graph())
            if len(again) != len(self.nodes) or any(len(a[4]) != len(b[4]) for a, b in zip(self.nodes, again)):
                raise RuntimeError("GraphRebind: a second capture of the same work has other nodes")
            for i, (a, b) in enumerate(zip(self.nodes, again)):
                if a[4] != b[4]:
                    self.unset[i] = np.frombuffer(bytes(a[4]), np.uint8) != np.frombuffer(bytes(b[4]), np.uint8)
        at, off, self.val = _addresses(self.nodes)
        set_ = np.array([not self._unset(i, q, 8) for i, q in zip(at.tolist(), off.tolist())], dtype=bool)
        at, off, self.val = at[set_], off[set_], self.val[set_]
        self.inside, slot, rel = _Ranges(*self.span).find(self.val)
        # A value inside a slot that does not fall on one of its elements is no address of it. A kernel that takes a
        # one-dimensional tensor by value is passed {pointer, int32 length, four bytes of padding}, and the padding
        # keeps the upper half of a pointer the launcher had there before: read as one word, "length 1, then that
        # half" is the byte after a 4 GiB boundary -- inside a buffer that starts on that boundary. (FA4's seqused
        # tensor beside a session's 512 MiB caches, which the driver places on multiples of 512 MiB: taken for an
        # address, the word was moved, and the check refused the graph in eight starts of eighteen.)
        item = np.array([t.element_size() for t in slots], dtype=np.uint64)
        self.inside &= rel % item[slot] == 0
        at, off, self.slot, self.rel = at[self.inside], off[self.inside], slot[self.inside], rel[self.inside]
        self.site_node, self.site_off = at, off
        # the parameters of the nodes that hold an address, in one buffer (8-byte aligned blocks)
        mine = sorted(set(at.tolist()))
        start, total = {}, 0
        for i in mine:
            start[i] = total
            total += (len(self.nodes[i][4]) + 7) // 8 * 8
        self.store = np.zeros(max(total, 8), dtype=np.uint8)
        self.words = self.store.view(np.uint64)
        base = self.store.ctypes.data
        for i in mine:
            self.store[start[i]:start[i] + len(self.nodes[i][4])] = np.frombuffer(bytes(self.nodes[i][4]), np.uint8)
        kernels = [i for i in mine if self.nodes[i][1] == _KERNEL]
        self.copies = [(self.nodes[i][0], base + start[i]) for i in mine if self.nodes[i][1] == _MEMCPY]
        self.ptrs = np.zeros(max(sum(len(self.nodes[i][3]) for i in kernels), 1), dtype=np.uint64)
        self.k_nodes = (C.c_void_p * max(len(kernels), 1))()
        self.k_params = (_KernelParams * max(len(kernels), 1))()
        p, self.extras = 0, []
        for n, i in enumerate(kernels):
            h, _, kp, lay, buf, _, packed = self.nodes[i]
            self.k_nodes[n] = h
            C.memmove(C.byref(self.k_params[n]), C.byref(kp), C.sizeof(_KernelParams))
            if packed:               # its parameters go back as they came: one buffer
                ex = np.array([_BUFFER_POINTER, base + start[i], _BUFFER_SIZE, 0, 0, len(buf)], dtype=np.uint64)
                ex[3] = ex.ctypes.data + 40
                self.extras.append(ex)
                self.k_params[n].kernelParams = None
                self.k_params[n].extra = ex.ctypes.data
                continue
            self.k_params[n].kernelParams = self.ptrs.ctypes.data + 8 * p
            self.k_params[n].extra = None
            for o, _ in lay:
                self.ptrs[p] = base + start[i] + o
                p += 1
        self.n_kernels, self.n_addresses = len(kernels), int(self.inside.sum())
        self.word = np.array([(start[i] + q) // 8 for i, q in zip(at.tolist(), off.tolist())], dtype=np.int64)
        self.ctx = C.c_void_p()
        _ok(self.cu.cuCtxGetCurrent(C.byref(self.ctx)), "cuCtxGetCurrent")
        self.set_nodes = set_nodes
        self._set = C.cast(self.cu.cuGraphExecKernelNodeSetParams_v2, C.c_void_p)
        self.current = self.span[0].copy()   # the buffers the executable graph addresses now

    def _unset(self, node: int, at: int, n: int) -> bool:
        """Does any of the n bytes of a node's parameters from `at` hold what nothing set?"""
        m = self.unset[node]
        return m is not None and bool(m[at:at + n].any())

    def bases(self, tensors) -> np.ndarray:
        if len(tensors) != len(self.shapes) or any((tuple(t.shape), t.dtype) != s
                                                   for t, s in zip(tensors, self.shapes)):
            raise ValueError("GraphRebind: the tensors are not of the shapes the graph was captured on")
        return np.array([t.data_ptr() for t in tensors], dtype=np.uint64)

    def apply(self, tensors):
        """The executable graph's next launches address `tensors` where its capture addressed the slots (nothing
        is done when they are the tensors of the last call)."""
        bases = self.bases(tensors)
        if np.array_equal(bases, self.current):
            return
        self.current = None                  # (an update that fails half way leaves no known state)
        self.words[self.word] = bases[self.slot] + self.rel
        if self.set_nodes is not None:
            _ok(self.set_nodes(self.e, self._set, self.n_kernels, self.k_nodes, self.k_params,
                               C.sizeof(_KernelParams)), "cuGraphExecKernelNodeSetParams")
        else:
            f, e = self.cu.cuGraphExecKernelNodeSetParams_v2, self.e
            for n in range(self.n_kernels):
                _ok(f(e, self.k_nodes[n], C.byref(self.k_params[n])), "cuGraphExecKernelNodeSetParams")
        for h, at in self.copies:
            _ok(self.cu.cuGraphExecMemcpyNodeSetParams(self.e, h, at, self.ctx), "cuGraphExecMemcpyNodeSetParams")
        self.current = bases

    def check(self, other: torch.cuda.CUDAGraph, tensors) -> int:
        """`other`: the same work captured on `tensors` directly. Raises unless the two graphs list the same nodes
        (types, kernels, launch dimensions) and their parameters differ only as they may:
        - a parameter of up to 8 bytes (a scalar, a pointer) and every field of a copy node: equal, once this
          graph's slot addresses are moved to `tensors` -- or both sides an address in memory their own capture
          allocated (a temporary of the captured code: a replay uses the one of its capture);
        - a structure passed by value: the same for every 8-byte field that holds a slot address here or a device
          address on both sides. So an address that depends on which objects the pass serves and is not a slot's
          is reported instead of staying the capture's;
        - the functors of PyTorch's own kernels (at::...): where this graph holds a slot address, `other` holds
          that address moved, or no address of these buffers. Nothing else of them is compared: the bytes such a
          kernel does not read hold whatever the host stack held, stale device addresses among them (a buffer only
          those kernels address is not seen here: the caller's list of buffers has to be complete). Their
          one-byte parameters are objects without members (a stateless functor, a trivial offset calculator):
          a byte nothing sets, not compared either;
        - the parameter buffers of a vendor library's kernels (not PyTorch's, not this package's: cuBLASLt's): as
          PyTorch's functors, by the slot addresses alone. They are kilobytes of which the kernel sets a part.
        A PyTorch kernel whose functor is larger than _FUNCTOR_BYTES is refused: that is a strided operator, whose
        offset calculators hold 25 dimensions per tensor -- the bytes of the dimensions the tensors do not have are
        stale host stack, and where they hold an address of these buffers it stands in both captures alike, as an
        address the pass really reads from one fixed buffer would. The pass has to run that step on a kernel whose
        parameters are all set.
        Bytes nothing sets (the constructor's `unset`) are not compared at all.
        Returns the number of slot addresses."""
        theirs = _nodes(other.raw_cuda_graph())
        if len(theirs) != len(self.nodes):
            raise RuntimeError(f"GraphRebind: {len(self.nodes)} nodes against {len(theirs)} in a capture on other "
                               f"buffers")
        for i, (a, b) in enumerate(zip(self.nodes, theirs)):
            ka, kb = a[2], b[2]
            if a[1] != b[1] or len(a[4]) != len(b[4]) or (ka is not None and (
                    ka.func != kb.func or (ka.gx, ka.gy, ka.gz, ka.bx, ka.by, ka.bz, ka.shared)
                    != (kb.gx, kb.gy, kb.gz, kb.bx, kb.by, kb.bz, kb.shared))):
                raise RuntimeError(f"GraphRebind: node {i} is another node in a capture on other buffers")
        moved, sites = [None] * len(self.nodes), set()   # this graph's parameters, pointed at `tensors`
        vals = self.bases(tensors)[self.slot] + self.rel
        for i, q, v in zip(self.site_node.tolist(), self.site_off.tolist(), vals.tolist()):
            if moved[i] is None:
                moved[i] = bytearray(self.nodes[i][4])
            moved[i][q:q + 8] = int(v).to_bytes(8, "little")
            sites.add((i, q))
        lo, size = _spans(list(tensors))
        lo, first = np.unique(np.concatenate([lo, self.span[0]]), return_index=True)
        theirs_or_mine = _Ranges(lo, np.concatenate([size, self.span[1]])[first])
        mine, its = _own_memory(self.graph), _own_memory(other)
        within = lambda rng, v: bool(rng.find(np.array([v], dtype=np.uint64))[0][0])
        loose = [a[1] == _KERNEL and _name(a[2].func).startswith(b"_ZN2at") for a in self.nodes]   # at::...
        # a vendor library's kernels (cuBLASLt's): their parameter buffers hold fields nothing sets, some of them
        # other at every capture whatever the host stack held -- compared like PyTorch's functors, by the slot
        # addresses alone
        vendor = [a[1] == _KERNEL and not loose[i] and b"frt_hybrid" not in _name(a[2].func)
                  for i, a in enumerate(self.nodes)]
        for i, a in enumerate(self.nodes):
            big = max((n for _, n in a[3]), default=0) if loose[i] else 0
            if big > _FUNCTOR_BYTES:
                raise RuntimeError(f"GraphRebind: node {i} is a PyTorch kernel with a {big}-byte functor (a strided "
                                   f"operator: {_name(a[2].func).decode()[:120]}); its unset bytes cannot be told "
                                   f"from addresses of the buffers")
        bad = []
        for i, (a, b) in enumerate(zip(self.nodes, theirs)):
            ma, mb = moved[i] if moved[i] is not None else a[4], b[4]
            if ma == mb:
                continue
            lay = a[3] if a[1] == _KERNEL else [(q, 8) for q in range(0, _COPY_BYTES, 8)]
            for o, n in lay:
                if ma[o:o + n] == mb[o:o + n] or (n == 1 and loose[i]):
                    continue
                for q in ([o] if n <= 8 else range((o + 7) // 8 * 8, o + n - 7, 8)):
                    va = int.from_bytes(ma[q:q + min(n, 8)], "little")
                    vb = int.from_bytes(mb[q:q + min(n, 8)], "little")
                    if va == vb or self._unset(i, q, min(n, 8)):
                        continue
                    private = _on_device(va) and _on_device(vb) and within(mine, va) and within(its, vb)
                    if n > 8 and (loose[i] or vendor[i]):
                        if (i, q) in sites and within(theirs_or_mine, vb):
                            bad.append((i, q, va, vb))
                    elif n > 8:
                        if ((i, q) in sites or (_on_device(va) and _on_device(vb))) and not private:
                            bad.append((i, q, va, vb))
                    elif not (n == 8 and private):
                        bad.append((i, q, va, vb))
        if bad:
            i, q, va, vb = bad[0]
            what = _name(self.nodes[i][2].func).decode()[:120] if self.nodes[i][1] == _KERNEL else "a copy"
            raise RuntimeError(f"GraphRebind: {len(bad)} parameters differ from a capture on other buffers (the "
                               f"first: node {i}, {what}, parameter byte {q}: {va:#x} against {vb:#x})")
        return int(self.inside.sum())
