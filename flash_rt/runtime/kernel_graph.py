"""A CUDA graph put together node by node.

Capturing a stream gives a chain: every launch waits for the one before it.
Here a node names the nodes it waits for, so that work which does not depend
on the main line runs beside it, and says for each of them how it waits: until
it has finished, or (:func:`early`) only until it lets its successor start
(programmatic dependent launch; the kernel then waits itself before it reads
what that node writes).

    graph = KernelGraph()
    a = graph.add(kernel_a, input=x, output=y)
    b = graph.add(kernel_b, input=z, output=w)             # beside a
    c = graph.add(kernel_c, after=[early(a), b], ...)
    graph.build()
    graph.launch(stream)

:class:`StreamLaunches` has the same ``add`` / ``add_captured`` and launches at
once, one after the other: the same sequence without a graph.
"""

from __future__ import annotations

import ctypes

from flash_rt.runtime.kernel_launch import Kernel, check, driver

_CAPTURE_MODE_THREAD_LOCAL = 1               # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL


class _KernelNode(ctypes.Structure):         # CUDA_KERNEL_NODE_PARAMS_v2
    _fields_ = [("function", ctypes.c_void_p), ("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3),
                ("shared_bytes", ctypes.c_uint), ("parameters", ctypes.POINTER(ctypes.c_void_p)),
                ("extra", ctypes.c_void_p), ("kernel", ctypes.c_void_p), ("context", ctypes.c_void_p)]


class _Edge(ctypes.Structure):               # CUgraphEdgeData
    _fields_ = [("from_port", ctypes.c_ubyte), ("to_port", ctypes.c_ubyte), ("type", ctypes.c_ubyte),
                ("reserved", ctypes.c_ubyte * 5)]


_FULL, _PROGRAMMATIC = (0, 0, 0), (1, 0, 1)  # (from_port, to_port, type)


class _Early(int):
    """A node waited for only until it lets its successor start."""


def early(node):
    """``node`` as a predecessor whose successor may start before it has finished."""
    return None if node is None else _Early(node)


class KernelGraph:
    """See the module's text. The graph keeps what it needs of the kernels'
    arguments; the memory they point to is the caller's to keep."""

    def __init__(self, *, _body=None):
        self._graph, self._executable = ctypes.c_void_p(), ctypes.c_void_p()
        self._edges: dict = {_FULL: [], _PROGRAMMATIC: []}
        self._driver = driver()
        self._owned = _body is None
        if self._owned:
            check(self._driver.cuGraphCreate(ctypes.byref(self._graph), 0), "creating a graph")
        else:
            self._graph = ctypes.c_void_p(_body)   # lifetime belongs to the enclosing conditional node
        self.nodes = 0

    def _node(self, node: ctypes.c_void_p, after) -> int:
        for before in after:
            self._edges[_PROGRAMMATIC if isinstance(before, _Early) else _FULL].append((int(before), node.value))
        self.nodes += 1
        return node.value

    def add(self, kernel: Kernel, *, after=(), grid: "tuple | None" = None, **arguments) -> int:
        """A launch of ``kernel`` behind the nodes ``after``; returns its node."""
        pointers, _values = kernel.pack(arguments)
        what = _KernelNode(kernel.function, (ctypes.c_uint * 3)(*(grid or kernel.grid)),
                           (ctypes.c_uint * 3)(kernel.block, 1, 1), kernel.shared_bytes, pointers)
        node = ctypes.c_void_p()
        check(driver().cuGraphAddKernelNode_v2(ctypes.byref(node), self._graph, None, ctypes.c_size_t(0),
                                               ctypes.byref(what)), f"adding {kernel.name} to a graph")
        return self._node(node, after)

    def add_captured(self, launch, *, stream: int, after=()) -> int:
        """What ``launch(stream)`` launches, as one node (a child graph). The
        launches run in order, behind the nodes ``after``, which they wait
        for until those have finished; ``stream`` only takes the recording."""
        if any(isinstance(before, _Early) for before in after):
            raise ValueError("captured launches wait for their predecessors to finish")
        child, node, stream_ = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(stream)
        check(driver().cuStreamBeginCapture_v2(stream_, _CAPTURE_MODE_THREAD_LOCAL), "starting a capture")
        try:
            launch(stream)
        finally:
            status = driver().cuStreamEndCapture(stream_, ctypes.byref(child))
        check(status, "ending a capture")
        try:
            check(driver().cuGraphAddChildGraphNode(ctypes.byref(node), self._graph, None, ctypes.c_size_t(0), child),
                  "adding captured launches to a graph")
        finally:
            driver().cuGraphDestroy(child)
        return self._node(node, after)

    def add_external(self, create, *, after=()) -> int:
        """Add an unconnected node from a native builder, then record the requested edges."""
        return self._node(create(self._graph), after)

    def add_switch(self, create, cases, *, after=()) -> int:
        """Build a device decision and populate all child bodies before instantiation.

        The native builder returns two unconnected nodes (predicate and
        switch) and the non-owning handles of the switch's child graphs.
        """
        predicate, switch, handles = create(self._graph)
        if len(handles) != len(cases):
            raise ValueError("one graph body per switch case required")
        decision = self._node(predicate, after)
        end = self._node(switch, [decision])
        for handle, populate in zip(handles, cases):
            child = KernelGraph(_body=handle)
            populate(child)
            child._connect()
            self.nodes += child.nodes
        return end

    def _connect(self) -> None:
        # One call per kind of edge: a batch that mixes them has been seen to
        # take the first edge's kind for all (driver 580).
        for kind, edges in self._edges.items():
            if edges:
                n = len(edges)
                before = (ctypes.c_void_p * n)(*[a for a, _ in edges])
                behind = (ctypes.c_void_p * n)(*[b for _, b in edges])
                check(driver().cuGraphAddDependencies_v2(self._graph, before, behind,
                                                         (_Edge * n)(*[_Edge(*kind)] * n), ctypes.c_size_t(n)),
                      "connecting a graph")
        if self.edges() != {kind: len(edges) for kind, edges in self._edges.items() if edges}:
            raise RuntimeError(f"the driver connected the graph otherwise than asked: {self.edges()}")

    def build(self) -> "KernelGraph":
        """Connect the nodes and make the graph ready to launch."""
        if not self._owned:
            raise RuntimeError("only the parent of a conditional body can be instantiated")
        self._connect()
        check(driver().cuGraphInstantiateWithFlags(ctypes.byref(self._executable), self._graph, ctypes.c_ulonglong(0)),
              "instantiating a graph")
        return self

    def edges(self) -> dict:
        """{(from_port, to_port, type): number of edges} as the driver has them."""
        n = ctypes.c_size_t()
        check(driver().cuGraphGetEdges_v2(self._graph, None, None, None, ctypes.byref(n)), "reading a graph's edges")
        found: dict = {}
        if n.value:
            before, behind, data = (ctypes.c_void_p * n.value)(), (ctypes.c_void_p * n.value)(), (_Edge * n.value)()
            check(driver().cuGraphGetEdges_v2(self._graph, before, behind, data, ctypes.byref(n)),
                  "reading a graph's edges")
            for e in data:
                kind = (e.from_port, e.to_port, e.type)
                found[kind] = found.get(kind, 0) + 1
        return found

    def launch(self, stream: int) -> None:
        check(driver().cuGraphLaunch(self._executable, ctypes.c_void_p(stream)), "launching a graph")

    @property
    def executable(self) -> int:
        """The CUgraphExec, for a launch from C++."""
        return self._executable.value or 0

    def __del__(self):
        if self._executable.value:
            self._driver.cuGraphExecDestroy(self._executable)
        if self._graph.value and self._owned:
            self._driver.cuGraphDestroy(self._graph)


class StreamLaunches:
    """``add`` / ``add_captured`` of :class:`KernelGraph` as launches on
    ``stream``, each behind the one before it."""

    def __init__(self, stream: int):
        self.stream = int(stream)

    def add(self, kernel: Kernel, *, after=(), grid: "tuple | None" = None, **arguments) -> None:
        kernel.launch(self.stream, grid=grid, **arguments)

    def add_captured(self, launch, *, stream: int, after=()) -> None:
        launch(self.stream)


__all__ = ["KernelGraph", "StreamLaunches", "early"]
