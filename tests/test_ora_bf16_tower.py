"""The unquantized release's vision tower on the tcgen05 cards (models/ora/vision_thor_bf16.py) with random weights of the
real shapes, two blocks: the forward on the library's fused kernels is the present forward bit for bit, eager and from a
CUDA graph, and leaves no matrix product of PyTorch's in the graph."""
import json
import os

import pytest
import torch

BF16 = torch.bfloat16
CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
pytestmark = pytest.mark.skipif(CAP not in ((10, 0), (11, 0)), reason="needs an SM 10.0 or 11.0 GPU")
CFG = dict(deepstack_visual_indexes=[], depth=2, hidden_act="gelu_pytorch_tanh", hidden_size=1152, in_channels=3,
           intermediate_size=4304, num_heads=16, num_position_embeddings=2304, out_hidden_size=4096, patch_size=16,
           spatial_merge_size=2, temporal_patch_size=2)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from safetensors.torch import save_file
    d = tmp_path_factory.mktemp("tower")
    g = torch.Generator().manual_seed(7)
    H, I, m4 = 1152, 4304, 4608
    w = lambda n, k: (torch.randn(n, k, generator=g) * k ** -0.5).to(BF16)
    b = lambda n, s=0.1: (torch.randn(n, generator=g) * s).to(BF16)
    one = lambda n: (1 + torch.randn(n, generator=g) * 0.1).to(BF16)
    t = {"patch_embed.proj.weight": w(H, 1536).view(H, 3, 2, 16, 16).contiguous(), "patch_embed.proj.bias": b(H),
         "pos_embed.weight": (torch.randn(2304, H, generator=g) * 0.3).to(BF16), "merger.norm.weight": one(H),
         "merger.norm.bias": b(H), "merger.linear_fc1.weight": w(m4, m4), "merger.linear_fc1.bias": b(m4),
         "merger.linear_fc2.weight": w(4096, m4), "merger.linear_fc2.bias": b(4096)}
    for i in range(CFG["depth"]):
        for n in ("norm1", "norm2"):
            t[f"blocks.{i}.{n}.weight"], t[f"blocks.{i}.{n}.bias"] = one(H), b(H)
        for n, (o, k) in {"attn.qkv": (3 * H, H), "attn.proj": (H, H), "mlp.linear_fc1": (I, H), "mlp.linear_fc2": (H, I)}.items():
            t[f"blocks.{i}.{n}.weight"], t[f"blocks.{i}.{n}.bias"] = w(o, k), b(o)
    save_file({"model.visual." + k: v for k, v in t.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({"vision_config": CFG}))
    return d


def _tower(ckpt, grids, fused, norm_rows=None):
    if CAP == (10, 0):
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_100a")          # as OraSm100 sets them for FA4
        os.environ.setdefault("FLASH_ATTENTION_ARCH", "sm_110a")
    from flash_rt.hardware.thor import hybrid_sm110
    from flash_rt.hardware.thor.attn_backend_ora import ThorAttnBackendOra, make_ora_attention_spec
    from flash_rt.models.ora.pipeline_thor import image_groups
    from flash_rt.models.ora.vision_thor_bf16 import VisionTowerThorBf16
    hybrid_sm110.bind()
    spec = make_ora_attention_spec(vision_groups=image_groups(grids), vision_heads=16, vision_head_dim=72,
                                   vision_layers=CFG["depth"], heads=16, kv_heads=4, head_dim=256, attn_layers=1,
                                   max_rows=64, max_seq=256, vision_fa4={"q_stage": 2})
    return VisionTowerThorBf16(ckpt, grids, attn=ThorAttnBackendOra(spec), fused=fused, norm_rows=norm_rows)


# the cameras of the real preset (540 x 960 and two 360 x 640) and three equal ones
@pytest.mark.parametrize("grids", [[(34, 60), (22, 40), (22, 40)], [(28, 38)] * 3])
def test_fused_forward_is_the_forward(ckpt, grids):
    ref_t, new_t = _tower(ckpt, grids, False), _tower(ckpt, grids, True)
    assert not ref_t.fused and new_t.fused
    g = torch.Generator(device="cuda").manual_seed(1)
    graph = None
    for trial in range(3):
        inp = (torch.rand(ref_t.inp.shape, device="cuda", generator=g) * 2 - 1).to(BF16)
        ref_t.inp.copy_(inp)
        new_t.inp.copy_(inp)
        ref = ref_t.forward().clone()
        assert bool(torch.isfinite(ref).all()) and float(ref.float().std()) > 0.05
        if graph is None:
            out = new_t.forward().clone()
            assert torch.equal(new_t.x, ref_t.x), "the residual stream after the blocks"
            assert torch.equal(out, ref)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                new_t.forward()
        new_t.result.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(new_t.result, ref), f"trial {trial}"


def test_norms_by_rows(ckpt):
    """The present forward with the LayerNorms by rows alone: the same bits."""
    grids = [(34, 60), (22, 40), (22, 40)]
    ref_t, new_t = _tower(ckpt, grids, False, False), _tower(ckpt, grids, False, True)
    assert ref_t.norm_fn == "frt_hy_layernorm_res" and new_t.norm_fn == "frt_hy_layernorm_res_rows"
    inp = (torch.rand(ref_t.inp.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(2)) * 2 - 1).to(BF16)
    outs = []
    for t in (ref_t, new_t):
        t.inp.copy_(inp)
        outs.append((t.forward().clone(), t.x.clone()))
    torch.cuda.synchronize()
    assert bool(torch.isfinite(outs[0][0]).all())
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


def test_no_matrix_product_of_pytorch(ckpt, monkeypatch):
    grids = [(28, 38)] * 3
    t = _tower(ckpt, grids, True)
    for name in ("addmm", "mm", "matmul"):
        monkeypatch.setattr(torch, name, lambda *a, **k: pytest.fail("a matrix product of PyTorch's"))
    t.forward()
    torch.cuda.synchronize()


def test_off_by_default(ckpt):
    if "FRT_ORA_BF16_TOWER_FUSED" in os.environ:
        pytest.skip("the environment sets it")
    assert _tower(ckpt, [(28, 38)] * 3, None).fused is False
