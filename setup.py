"""FlashRT — pip install support.

Usage:
    # Development mode (editable, recommended for development):
    pip install -e .

    # Standard install:
    pip install .

    # With optional dependencies:
    pip install -e ".[torch]"       # PyTorch frontend
    pip install -e ".[jax]"         # JAX frontend
    pip install -e ".[server]"      # FastAPI server
    pip install -e ".[all]"         # Everything

Note: CUDA kernels must be built separately. CMake drops the .so
files directly into ``flash_rt/`` at build time — no follow-up
``make install`` / ``ninja install`` / manual ``cp`` step is needed:

    cmake -B build -S .
    cmake --build build -j

After this, ``flash_rt/flash_rt_kernels*.so`` (and on RTX,
``flash_rt_fa2*.so``; on Thor/Hopper, ``flash_rt_fp4*.so``) exist
and ``import flash_rt`` works in editable installs.

Optional pip dependency: the legacy upstream attention path
(``FVK_RTX_FA2=0`` or sites excluded via ``FVK_RTX_FA2_SITES``) and
the GROOT backend require the ``flash-attn`` wheel. The default RTX
Pi0 / Pi0.5 path uses the vendored ``flash_rt_fa2`` and does NOT
need it — environments without a prebuilt flash-attn wheel (Modal,
older CUDA images) can still install and run.
"""

import pathlib

from setuptools import setup
from setuptools.command.build_py import build_py

# FlashAttention-4 for Thor is Python, compiled on the device: flash_rt/hardware/thor/fa4_backend.py imports it from
# the checkout, or from beside itself in an installed package.
FA4_SOURCES = pathlib.Path("csrc/attention/flash_attn_4_src")
FA4_INSTALLED = pathlib.Path("flash_rt/hardware/thor/flash_attn_4_src")


class BuildPy(build_py):
    """The package, with the vendored FlashAttention-4 sources in it."""

    def _fa4_files(self):
        found = sorted(p for p in FA4_SOURCES.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        return {str(p): str(pathlib.Path(self.build_lib) / FA4_INSTALLED / p.relative_to(FA4_SOURCES)) for p in found}

    def run(self):
        super().run()
        if self.editable_mode:          # the checkout is what gets imported
            return
        for source, target in self._fa4_files().items():
            self.mkpath(str(pathlib.Path(target).parent))
            self.copy_file(source, target, preserve_mode=False)

    def get_source_files(self):
        return [*super().get_source_files(), *self._fa4_files()]

    def get_outputs(self, include_bytecode=1):
        outputs = super().get_outputs(include_bytecode)
        return outputs if self.editable_mode else [*outputs, *self._fa4_files().values()]

    def get_output_mapping(self):
        mapping = super().get_output_mapping()
        return mapping if self.editable_mode else {**mapping, **{t: s for s, t in self._fa4_files().items()}}


if __name__ == "__main__":
    setup(cmdclass={"build_py": BuildPy})
