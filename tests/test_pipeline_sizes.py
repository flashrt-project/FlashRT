"""The sizes three VLA pipelines take as arguments: the denoising steps of π0; the cameras, the prompt, the chunk and
the steps of X-VLA; the cameras of MolmoAct2. The defaults are the published checkpoints'. CPU only."""

import inspect
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ml_dtypes")


def _import(name):
    try:
        return __import__(name, fromlist=["_"])
    except (ImportError, OSError) as exc:
        pytest.skip(f"{name} does not import here: {exc}")


# ── π0 ──

@pytest.mark.parametrize("name, frontend", [("flash_rt.frontends.torch.pi0_rtx", "Pi0TorchFrontendRtx"),
                                            ("flash_rt.frontends.jax.pi0_rtx", "Pi0JaxFrontendRtx")])
def test_pi0_takes_the_denoising_steps(name, frontend):
    assert inspect.signature(getattr(_import(name), frontend)).parameters["num_steps"].default == 10


@pytest.mark.parametrize("steps", [0, -1, 2.5])
def test_pi0_refuses_what_is_not_a_number_of_steps(steps):
    with pytest.raises(ValueError, match="num_steps"):
        _import("flash_rt.frontends.torch.pi0_rtx").Pi0TorchFrontendRtx("/nonexistent", num_steps=steps)


@pytest.mark.parametrize("steps", [4, 10])
def test_pi0_gives_its_pipeline_the_steps(monkeypatch, steps):
    module = _import("flash_rt.frontends.torch.pi0_rtx")
    made = {}
    monkeypatch.setattr(module, "Pi0Pipeline", lambda **kwargs: made.update(kwargs) or SimpleNamespace(
        set_language_embeds=lambda embeds: None))
    monkeypatch.setattr(module, "_embed_prompt", lambda *a, **k: (torch.zeros(3, 4, dtype=torch.float16), 3))
    rt = object.__new__(module.Pi0TorchFrontendRtx)
    rt.__dict__.update(pipeline=None, embedding_weight=None, max_prompt_len=48, _use_fp8=True, _use_fp8_decoder=True,
                       gemm=None, fvk=None, attn_backend=None, num_views=2, chunk_size=10, num_steps=steps,
                       fp8_layout="kn", _build_pipeline_weights=dict)
    rt.set_prompt("a task")
    assert made["num_steps"] == steps


# ── X-VLA ──

def test_the_default_sizes_of_xvla_are_the_checkpoint_s():
    P = _import("flash_rt.models.xvla.pipeline_rtx")
    d = P.XVLADims()
    assert (d.cameras, d.views, d.text, d.chunk, d.steps) == (2, 3, 50, 30, 10)
    assert (d.enc_seq, d.aux_tokens, d.prefix, d.seq) == (100, 100, 230, 262) == (P.ENC_SEQ, P.AUX_TOKENS, P.PREFIX, P.SEQ)
    assert (d.fp4out_rows, d.fp4out_rows_last) == (384, 128)
    taken = inspect.signature(P.XVLARTXPipeline).parameters
    assert {name: taken[name].default for name in ("cameras", "views", "text", "chunk", "steps")} == {
        "cameras": 2, "views": 3, "text": 50, "chunk": 30, "steps": 10}


def test_other_sizes_of_xvla():
    P = _import("flash_rt.models.xvla.pipeline_rtx")
    d = P.XVLADims(cameras=1, views=1, text=64, chunk=16, steps=4)
    assert (d.enc_seq, d.aux_tokens, d.prefix, d.seq) == (114, 0, 130, 162)
    assert (d.fp4out_rows, d.fp4out_rows_last) == (256, 128)
    for wrong in ({"cameras": 0}, {"cameras": 4}, {"chunk": 0}, {"steps": 0}):
        with pytest.raises(ValueError):
            P.XVLADims(**wrong)


# ── MolmoAct2 ──

class _Buffer:
    made: dict = {}

    def __init__(self, count, dtype):
        self.count = count
        self.ptr = SimpleNamespace(value=1)

    def upload(self, value):
        pass

    empty = device_zeros = classmethod(lambda cls, count, dtype: cls(count, dtype))


@pytest.mark.parametrize("views, tiled", [(1, 768), (2, 1536), (3, 2304), (4, 2944)])
def test_the_cameras_of_molmoact2(monkeypatch, views, tiled):
    P = _import("flash_rt.models.molmoact2.pipeline_rtx")
    monkeypatch.setattr(P, "CudaBuffer", _Buffer)
    monkeypatch.setattr(P, "load_cudart", lambda: SimpleNamespace(cudaMemcpyAsync=SimpleNamespace(),
                                                                  cudaMemcpy2DAsync=SimpleNamespace()))
    for name in ("_build_rope_tables", "_upload_precomputed"):
        monkeypatch.setattr(P.MolmoAct2Pipeline, name, lambda self: None)
    given = {} if views == P.NUM_VIEWS else {"num_views": views}
    pipe = P.MolmoAct2Pipeline(None, SimpleNamespace(), None, {}, prompt_len=700, vis_fused=True, **given)
    assert (pipe.num_views, pipe.total_patches, pipe.total_pooled) == (views, 729 * views, 196 * views)
    assert pipe.vis_pad == pipe.vis_tiled == tiled
    assert pipe.bufs["patches"].count == 729 * views * P.PATCH_DIM_PAD
    assert pipe.bufs["proj"].count == 196 * views * P.TXT_D
    assert pipe.bufs["lse_vis"].count == views * P.VIS_NH * P.POS_TOKENS
    with pytest.raises(ValueError, match="num_views"):
        P.MolmoAct2Pipeline(None, None, None, {}, prompt_len=700, num_views=0)


def test_the_nvfp4_scope_of_molmoact2_is_an_argument_or_the_environment_s(monkeypatch):
    module = _import("flash_rt.frontends.torch.molmoact2_rtx")
    monkeypatch.setattr(module, "_require_kernels", lambda: None)

    class Read(Exception):
        pass

    def scope(**given):
        rt = object.__new__(module.MolmoAct2TorchFrontendRtx)
        rt._load_stats = lambda: (_ for _ in ()).throw(Read)
        with pytest.raises(Read):
            rt.__init__("/nonexistent", precision="nvfp4", **given)
        return rt._nvfp4_scope, bool(rt._vis_fused_layers)

    monkeypatch.delenv("FLASHRT_MOLMO_NVFP4_SCOPE", raising=False)
    monkeypatch.delenv("FLASHRT_MOLMO_VIS_FUSED", raising=False)
    assert scope() == ("tvp", True) and scope(nvfp4_scope="text") == ("text", False)
    monkeypatch.setenv("FLASHRT_MOLMO_NVFP4_SCOPE", "tv")
    assert scope() == ("tv", False) and scope(nvfp4_scope="tvp") == ("tvp", True)
