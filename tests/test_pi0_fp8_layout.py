"""The FP8 weight layout of π0 on RTX: ``[K, N]`` weights run ``fp8_gemm_descale_fp16`` as they always did, ``[N, K]``
weights (SM89, where cuBLASLt has no FP8 kernels for the former) run ``GemmRunner.fp8_nt_dev_fp16`` with the same
arguments, and the frontend stores the layout it tells the pipeline. CPU only.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ml_dtypes")

try:
    from flash_rt.frontends.torch import pi0_rtx as frontend
    from flash_rt.models.pi0 import pipeline_rtx as native
except (ImportError, OSError) as exc:
    pytest.skip(f"the pipeline does not import here: {exc}", allow_module_level=True)


class _Calls:
    def __init__(self):
        self.made = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.made.append((name, args))


def _pipeline(layout, calibrated):
    pipe = object.__new__(native.Pi0Pipeline)
    pipe.fp8_layout, pipe.fvk, pipe.gemm = layout, _Calls(), _Calls()
    pipe.weights = {"fp8": {"encoder_attn_o_w_0": (11, 12)}}
    scale = SimpleNamespace(ptr=SimpleNamespace(value=13))
    pipe.fp8_calibrated, pipe.fp8_act_scales = calibrated, {"encoder_attn_o_w_0": scale}
    pipe._pick_fp8_scratch = lambda name, n: (10, None)
    return pipe


@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize("layout, runs, idle, entry", [
    ("kn", "fvk", "gemm", "fp8_gemm_descale_fp16"), ("nk", "gemm", "fvk", "fp8_nt_dev_fp16")])
def test_each_layout_runs_its_gemm(layout, runs, idle, entry, calibrated):
    pipe = _pipeline(layout, calibrated)
    pipe._fp8_gemm(1, 6, "encoder_attn_o_w_0", 2, 3, 4, 5, 9)
    pipe._fp8_gemm_fused(10, "encoder_attn_o_w_0", 2, 3, 4, 5, 13, 9)
    gemms = [call for call in getattr(pipe, runs).made if not call[0].startswith("quantize")]
    assert gemms == [(entry, (10, 11, 2, 3, 4, 5, 13, 12, 9))] * 2
    assert not [call for call in getattr(pipe, idle).made if not call[0].startswith("quantize")]


@pytest.mark.parametrize("layout", ["kn", "nk"])
def test_the_frontend_stores_the_layout(layout, monkeypatch):
    for name in ("VIS_L", "ENC_L", "DEC_L"):
        monkeypatch.setattr(frontend, name, 1)
    draw = torch.Generator().manual_seed(0)
    weights = {f"{part}_{kind}_w": [torch.randn(6, 4, generator=draw)]
               for part, kinds in (("vision", ("attn_qkv", "attn_o", "ffn_up", "ffn_down")),
                                   ("encoder", ("attn_qkv", "attn_o", "ffn_gate", "ffn_up", "ffn_down")),
                                   ("decoder", ("attn_qkv", "attn_o", "ffn_gate", "ffn_up", "ffn_down")))
               for kind in kinds}
    weights["encoder_multi_modal_projector_w"] = torch.randn(6, 4, generator=draw)
    rt = object.__new__(frontend.Pi0TorchFrontendRtx)
    rt.fp8_layout, rt._ckpt_fp16, rt._fp8_store, rt._fp8_weights = layout, weights, [], {}
    monkeypatch.setattr(frontend, "_quantize_fp8_e4m3", lambda w: (w.to(torch.float8_e4m3fn), torch.ones(1)))
    rt._quantize_all_fp8()

    stored = dict(zip(rt._fp8_weights, rt._fp8_store[::2]))
    gate_up = torch.cat([weights["decoder_ffn_gate_w"][0], weights["decoder_ffn_up_w"][0]], dim=1)
    for name, whole in (("decoder_ffn_gate_up_w_0", gate_up), ("vision_attn_o_w_0", weights["vision_attn_o_w"][0])):
        expected = whole.to(torch.float8_e4m3fn).float()
        assert stored[name].is_contiguous()
        assert torch.equal(stored[name].float(), expected if layout == "kn" else expected.t())
        assert rt._fp8_weights[name][0] == stored[name].data_ptr()
