"""Kernels of ``flash_rt_kernels`` launched from Python by parameter name.

Most kernels of the library come with a launcher in C++ and a binding each. A
pipeline with many kernels of its own can register them by name instead, with
their parameter lists (``csrc/kernels/groot_n17/sm120``); here such a kernel is
launched on a stream (:meth:`Kernel.launch`) or becomes a node of a graph
(:class:`flash_rt.runtime.kernel_graph.KernelGraph`):

    registered = fvk.groot_n17_fused_kernels()
    kernel = load_kernel("merger_norm", *registered["merger_norm"], handle=fvk.groot_n17_fused_kernel_handle,
                         grid=(128, 1, 1), block=256)
    kernel.launch(stream, input=ptr, output=ptr2, ..., eps=1e-6)

A tensor map parameter (``TENSOR`` in the source): the kernel copies boxes of
that tensor in bulk. Its form is given once (``tensors``); a launch passes the
tensor's address.

Linux only (``libcuda.so.1``).
"""

from __future__ import annotations

import ctypes
import re
from typing import NamedTuple

_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED = 8       # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
_LAUNCH_ATTRIBUTE_PROGRAMMATIC = 6           # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
_TENSOR_FORMATS = {1: 0, 2: 1, 4: 2, 8: 4}   # bytes per element -> CU_TENSOR_MAP_DATA_TYPE_U8 / U16 / U32 / U64
_TENSOR_SWIZZLES = {0: 0, 32: 1, 64: 2, 128: 3}

_CTYPES = {"uint32_t": ctypes.c_uint32, "float": ctypes.c_float, "pointer": ctypes.c_uint64}


class _Attribute(ctypes.Structure):          # CUlaunchAttribute
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_ubyte * 64)]


class _Config(ctypes.Structure):             # CUlaunchConfig
    _fields_ = [("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3), ("shared_bytes", ctypes.c_uint),
                ("stream", ctypes.c_void_p), ("attributes", ctypes.POINTER(_Attribute)),
                ("attribute_count", ctypes.c_uint)]


_driver_library = None


def driver():
    """The CUDA driver library."""
    global _driver_library
    if _driver_library is None:
        try:
            _driver_library = ctypes.CDLL("libcuda.so.1")
        except OSError as exc:
            raise RuntimeError(f"launching kernels by name needs the CUDA driver library: {exc}") from exc
    return _driver_library


def check(status: int, what: str) -> None:
    """Raise when a driver call did not return ``CUDA_SUCCESS``."""
    if status != 0:
        name = ctypes.c_char_p()
        driver().cuGetErrorName(status, ctypes.byref(name))
        raise RuntimeError(f"{what} failed: {name.value.decode() if name.value else status}")


class Tensor(NamedTuple):
    """The form of a tensor a kernel copies boxes of: ``rows`` x ``width``
    elements of ``element_bytes``, rows ``pitch`` bytes apart; ``box``:
    elements by rows of one copy; ``swizzle``: bytes of the pattern the box
    has in shared memory (0: none)."""

    element_bytes: int
    width: int
    rows: int
    pitch: int
    box: tuple
    swizzle: int = 0

    def map(self, address: int, rows: "int | None" = None) -> ctypes.Array:
        """The 128-byte tensor map of the tensor at ``address`` (``rows``: with
        another number of rows; a copy reads zeros past them and writes
        nothing there)."""
        memory = ctypes.create_string_buffer(128 + 64)           # the driver wants it on a 64-byte boundary
        out = (ctypes.c_uint64 * 16).from_buffer(memory, -ctypes.addressof(memory) % 64)
        check(driver().cuTensorMapEncodeTiled(
            ctypes.byref(out), _TENSOR_FORMATS[self.element_bytes], 2, ctypes.c_void_p(address),
            (ctypes.c_uint64 * 2)(self.width, self.rows if rows is None else rows),
            (ctypes.c_uint64 * 1)(self.pitch), (ctypes.c_uint32 * 2)(*self.box), (ctypes.c_uint32 * 2)(1, 1),
            0, _TENSOR_SWIZZLES[self.swizzle], 0, 0), "encoding a tensor map")
        return out


def parse_parameters(text: str) -> dict:
    """{parameter: type} of a parameter list as the source has it; the type is
    ``"uint32_t"``, ``"float"``, ``"pointer"`` or ``"tensor"``."""
    found = {}
    for parameter in text.split(","):
        kind, name = re.fullmatch(r"\s*(.*?)\s*(\w+)\s*", parameter, re.S).groups()
        kind = "tensor" if kind == "TENSOR" else "pointer" if kind.endswith("*") else kind
        if kind != "tensor" and kind not in _CTYPES:
            raise ValueError(f"parameter {name}: no way to pass a {kind!r}")
        found[name] = kind
    return found


class Kernel:
    """A kernel with its launch shape."""

    def __init__(self, name: str, function: ctypes.c_void_p, parameters: dict, grid: tuple, block: int,
                 shared_bytes: int = 0, tensors: "dict | None" = None):
        tensors = dict(tensors or {})
        if {n for n, t in parameters.items() if t == "tensor"} != tensors.keys():
            raise ValueError(f"{name}: tensor parameters do not match the forms given ({sorted(tensors)})")
        self.name, self.parameters, self.tensors = name, parameters, tensors
        self.grid, self.block, self.shared_bytes = tuple(grid), int(block), int(shared_bytes)
        self.function = function

    def pack(self, arguments: dict) -> tuple:
        """(array of pointers, the values they point to) for the driver.

        ``arguments``: every parameter by its name in the source, device
        addresses as integers; for a tensor its address, or ``(address,
        rows)`` when it has another number of rows than the kernel's form.
        """
        if arguments.keys() != self.parameters.keys():
            missing, unknown = self.parameters.keys() - arguments.keys(), arguments.keys() - self.parameters.keys()
            raise TypeError(f"{self.name}: missing arguments {sorted(missing)}, unknown arguments {sorted(unknown)}")
        values = []
        for name, kind in self.parameters.items():
            value = arguments[name]
            if kind == "tensor":
                values.append(self.tensors[name].map(*value) if isinstance(value, tuple)
                              else self.tensors[name].map(value))
            else:
                values.append(_CTYPES[kind](value))
        return (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values]), values

    def launch(self, stream: int, *, early_start: bool = False, grid: "tuple | None" = None, **arguments) -> None:
        """Launch on ``stream`` (a ``CUstream`` / ``cudaStream_t`` as an
        integer; 0: the default stream); see :meth:`pack` for ``arguments``.
        ``early_start``: the blocks may come onto the device before the launch
        in front has finished (programmatic dependent launch; the kernel
        waits itself before it reads what that launch writes)."""
        pointers, _values = self.pack(arguments)
        attribute = _Attribute(id=_LAUNCH_ATTRIBUTE_PROGRAMMATIC)
        attribute.value[0] = 1
        config = _Config((ctypes.c_uint * 3)(*(grid or self.grid)), (ctypes.c_uint * 3)(self.block, 1, 1),
                         self.shared_bytes, ctypes.c_void_p(stream), ctypes.pointer(attribute), 1 if early_start else 0)
        check(driver().cuLaunchKernelEx(ctypes.byref(config), self.function, pointers, None),
              f"launching {self.name}")


def load_kernel(name: str, parameters: str, threads: int, *, handle, grid: tuple, block: int, shared_bytes: int = 0,
                tensors: "dict | None" = None) -> Kernel:
    """The registered kernel ``name`` in the current CUDA context.

    ``parameters`` / ``threads``: its parameter list and the threads of a
    block, as registered; ``handle``: name -> its ``CUkernel`` as an integer.
    ``grid`` / ``block``: its launch shape. ``shared_bytes``: shared memory a
    launch provides beyond what the kernel declares; more than the kernel uses
    limits how many of its blocks share a multiprocessor. ``tensors``: the
    form (:class:`Tensor`) of every tensor parameter.
    """
    if block != threads:
        raise ValueError(f"{name} is made for blocks of {threads} threads, not {block}")
    context, function = ctypes.c_void_p(), ctypes.c_void_p()
    status = driver().cuCtxGetCurrent(ctypes.byref(context))
    if status != 0 or not context.value:
        raise RuntimeError("kernels need a current CUDA context: initialize CUDA (e.g. torch.cuda.init()) first")
    check(driver().cuKernelGetFunction(ctypes.byref(function), ctypes.c_void_p(handle(name))),
          f"loading {name}")
    if shared_bytes:
        check(driver().cuFuncSetAttribute(function, _FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED, ctypes.c_int(shared_bytes)),
              f"shared memory of {name}")
    return Kernel(name, function, parse_parameters(parameters), grid, block, shared_bytes, tensors)


__all__ = ["Kernel", "Tensor", "check", "driver", "load_kernel", "parse_parameters"]
