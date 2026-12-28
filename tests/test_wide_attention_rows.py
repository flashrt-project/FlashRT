"""FP16 attention over more than 1024 keys.

The softmax of ``attention_qkv_fp16`` normalises 1024 keys of a row; a prefix of four pictures, or a long generation
behind three, has more. Without a GPU: which kernel the callers take on either side of the limit. On a GPU: the wide
attention against the same sums in FP32.
"""

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hardware.thor import attn_backend as thor  # noqa: E402
from flash_rt.models.pi0fast import pipeline as pi0fast  # noqa: E402

CONTEXT = type("Context", (), {"cpp": 0xdead})
HEADS, WIDTH = 8, 256


class _Kernels:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args))


def _backend(spec):
    slots = {"Q_O": 0x3000, "Kc": 0x40000, "Vc": 0x50000, "logits": 0x6000, "layer_stride": 512, "scale": 0.0625}
    lengths = {}

    def set_lengths(encoder, decoder, position):
        lengths.update(encoder=encoder, decoder=decoder)

    backend = thor.ThorFlashAttnBackend(
        spec, CONTEXT(), siglip_slots={"qkv": 0x1000, "O": 0x2000, "D": 16 * 72}, encoder_slots=slots,
        decoder_slots=slots, fixed_control={"enc_seqused": 0x10, "dec_seqused": 0x20, "dec_devpos": 0x30,
                                            "set_valid_len": set_lengths})
    backend._fvk = _Kernels()
    return backend, lengths


def _taken(backend, site, rows, keys, **kwargs):
    backend._fvk.calls.clear()
    backend.run(site, 0, q_seq=rows, kv_seq=keys, **kwargs)
    (name, args), = backend._fvk.calls
    return name, args


def test_thor_takes_the_kernel_for_the_row():
    limit = thor.SOFTMAX_MAX_KEYS
    backend, lengths = _backend(thor.make_pi05_attention_spec(num_views=3, enc_seq_max=limit - 10, chunk_size=10))
    assert _taken(backend, "decoder", 10, limit)[0] == "attention_qkv_fp16"
    assert not lengths
    backend.set_fixed_shape(True)
    assert _taken(backend, "decoder", 10, limit)[0] == "attention_qkv_fp16_seqused"

    # a prefix of 1020 keys: the encoder's rows are narrow, the decoder's wide
    backend, lengths = _backend(thor.make_pi05_attention_spec(num_views=3, enc_seq_max=1020, chunk_size=10))
    assert lengths == {"encoder": 1020, "decoder": 1030}            # captured at its own length: every key
    assert _taken(backend, "encoder", 1020, 1020)[0] == "attention_qkv_fp16"
    name, args = _taken(backend, "decoder", 10, 1030)
    assert name == "attention_qkv_fp16_seqused_v2" and 0x20 in args
    backend.set_fixed_shape(True)
    backend.set_fixed_valid_len(900)
    assert lengths == {"encoder": 900, "decoder": 910}
    assert _taken(backend, "encoder", 1020, 1020)[0] == "attention_qkv_fp16_seqused"
    assert _taken(backend, "decoder", 10, 1030)[0] == "attention_qkv_fp16_seqused_v2"
    backend.set_fixed_shape(False)
    assert lengths == {"encoder": 1020, "decoder": 1030}


def test_thor_refuses_wide_state_masked_rows():
    backend, _ = _backend(thor.make_pi0_attention_spec(num_views=4, enc_seq_max=1072, S_dec=11))
    with pytest.raises(NotImplementedError, match="1024"):
        _taken(backend, "decoder", 11, 1083, state_nk=1073)


def _operands(rows, keys):
    """Queries, keys, values and their attention in FP32."""
    generator = torch.Generator("cuda").manual_seed(0)
    random = lambda *shape: torch.randn(*shape, device="cuda", dtype=torch.float16, generator=generator)  # noqa: E731
    q, k, v = random(rows, HEADS, WIDTH) * 2, random(keys, WIDTH), random(keys, WIDTH)
    weights = torch.softmax(torch.einsum("rhw,kw->rhk", q.float(), k.float()) / 16, -1)
    return q, k, v, torch.einsum("rhk,kw->rhw", weights, v.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("fixed", [False, True], ids=["own length", "fixed length"])
def test_thor_wide_attention_is_attention(fixed):
    kernels = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(kernels, "attention_qkv_fp16_seqused_v2"):
        pytest.skip("a build without the Thor kernels")
    rows, keys, valid = 10, 1290, 1160 if fixed else 1290
    q, k, v, _ = _operands(rows, keys)
    weights = torch.softmax(torch.einsum("rhw,kw->rhk", q.float(), k[:valid].float()) / 16, -1)
    exact = torch.einsum("rhk,kw->rhw", weights, v[:valid].float())
    scratch = torch.empty(rows * HEADS * keys, dtype=torch.float16, device="cuda")
    slots = {"Q_O": q.data_ptr(), "Kc": k.data_ptr(), "Vc": v.data_ptr(), "logits": scratch.data_ptr(),
             "layer_stride": 0, "scale": 1 / 16}
    backend = thor.ThorFlashAttnBackend(
        thor.make_pi05_attention_spec(num_views=4, enc_seq_max=keys - rows, chunk_size=rows), kernels.FvkContext(),
        siglip_slots={"qkv": 0x1000, "O": 0x2000, "D": 16 * 72}, encoder_slots=slots, decoder_slots=slots)
    backend.set_fixed_shape(fixed)
    if fixed:
        backend.set_fixed_valid_len(valid - rows)
    backend.run("decoder", 0, q_seq=rows, kv_seq=keys)
    torch.cuda.synchronize()
    assert (q.float() - exact).norm() <= 5e-3 * exact.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("rows, keys", [(1, 1025), (1, 1224), (1225, 1225)])
def test_pi0_fast_wide_attention_is_attention(rows, keys):
    kernels = pytest.importorskip("flash_rt.flash_rt_kernels")
    pytest.importorskip("flash_rt.flash_rt_fa2")
    q, k, v, exact = _operands(rows, keys)
    scratch = torch.empty(rows * HEADS * keys, dtype=torch.float16, device="cuda")
    pi0fast.wide_attention(kernels, q.data_ptr(), k.data_ptr(), v.data_ptr(), scratch.data_ptr(), rows, keys, HEADS,
                           WIDTH, 1 / 16, 0)
    torch.cuda.synchronize()
    assert (q.float() - exact).norm() <= 2e-3 * exact.norm()
