"""FA2 ``fwd_fp16_seqused``: fp16 attention whose K/V length per batch entry is read from device memory.

  * each batch entry is ``fwd_fp16`` run on that entry alone at its valid length, bit for bit (the same
    instantiations; the keys past the valid count are never read, also when the padded length divides into
    whole blocks);
  * keys and values past the valid count change no bit;
  * it is close to a float64 reference, and the comparison sees one key too many.

GPU only (a build with the FA2 module and fp16).
"""

import math

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
fa2 = pytest.importorskip("flash_rt.flash_rt_fa2")
if not hasattr(fa2, "fwd_fp16_seqused"):
    pytest.skip("built without fwd_fp16_seqused", allow_module_level=True)


def _strides(t):
    return (t.stride(0), t.stride(1), t.stride(2))


def _seqused(q, k, v, lengths):
    B, S, H, D = q.shape
    o = torch.zeros_like(q)
    lse = torch.empty(B, H, (S + 127) // 128 * 128, dtype=torch.float32, device="cuda")
    used = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    fa2.fwd_fp16_seqused(Q=q.data_ptr(), K=k.data_ptr(), V=v.data_ptr(), O=o.data_ptr(),
                         softmax_lse=lse.data_ptr(), seqused_k=used.data_ptr(), batch=B, seqlen_q=S,
                         seqlen_k=k.shape[1], num_heads_q=H, num_heads_kv=k.shape[2], head_dim=D,
                         q_strides=_strides(q), k_strides=_strides(k), v_strides=_strides(v),
                         o_strides=_strides(o), softmax_scale=1.0 / math.sqrt(D), num_sms=0, stream=0)
    torch.cuda.synchronize()
    return o


def _alone(q, k, v):
    """fwd_fp16 on one entry, as the single-sample pipeline runs it (no split scratch)."""
    S, H, D = q.shape
    q, k, v = q[None].contiguous(), k[None].contiguous(), v[None].contiguous()
    o = torch.zeros_like(q)
    lse = torch.empty(1, H, (S + 127) // 128 * 128, dtype=torch.float32, device="cuda")
    fa2.fwd_fp16(Q=q.data_ptr(), K=k.data_ptr(), V=v.data_ptr(), O=o.data_ptr(), softmax_lse=lse.data_ptr(),
                 softmax_lse_accum=0, o_accum=0, batch=1, seqlen_q=S, seqlen_k=k.shape[1], num_heads_q=H,
                 num_heads_kv=k.shape[2], head_dim=D, q_strides=_strides(q), k_strides=_strides(k),
                 v_strides=_strides(v), o_strides=_strides(o), softmax_scale=1.0 / math.sqrt(D), num_sms=0,
                 stream=0)
    torch.cuda.synchronize()
    return o[0]


def _inputs(B, S, H, D, gen):
    q = (torch.randn(B, S, H, D, generator=gen, device="cuda") * 0.5).half()
    k = (torch.randn(B, S, H, D, generator=gen, device="cuda") * 0.5).half()
    v = torch.randn(B, S, H, D, generator=gen, device="cuda").half()
    return q, k, v


@pytest.mark.parametrize("H, D", [(32, 64), (16, 128)])
@pytest.mark.parametrize("lengths, S", [([144], 144), ([144, 149, 152], 152), ([17, 64, 128, 129], 160),
                                         ([100, 128], 128), ([250, 256, 129], 256)])
def test_each_entry_is_fwd_fp16_alone_at_its_length(H, D, lengths, S):
    gen = torch.Generator(device="cuda").manual_seed(S + len(lengths))
    q, k, v = _inputs(len(lengths), S, H, D, gen)
    got = _seqused(q, k, v, lengths)
    for b, n in enumerate(lengths):
        ref = _alone(q[b, :n], k[b, :n], v[b, :n])
        assert torch.equal(got[b, :n].view(torch.int16), ref.view(torch.int16)), (b, n)


@pytest.mark.parametrize("lengths, S", [([140, 152, 147], 152), ([250, 256, 200], 256)])
def test_keys_past_the_valid_count_change_no_bit(lengths, S):
    """Also at lengths whose blocks divide evenly (256), where FA2 picks its unmasked full-block kernel unless
    told the lengths vary."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    q, k, v = _inputs(3, S, 32, 64, gen)
    first = _seqused(q, k, v, lengths)
    k2, v2 = k.clone(), v.clone()
    for b, n in enumerate(lengths):
        k2[b, n:] = 30.0
        v2[b, n:] = -7.0
    assert torch.equal(_seqused(q, k2, v2, lengths).view(torch.int16), first.view(torch.int16))


def test_close_to_the_attention_and_sees_one_key_too_many():
    gen = torch.Generator(device="cuda").manual_seed(5)
    S, H, D, n = 152, 32, 64, 141
    q, k, v = _inputs(1, S, H, D, gen)
    qd, kd, vd = (t[0].double().transpose(0, 1) for t in (q, k, v))     # heads, rows, dim
    p = torch.softmax(qd @ kd[:, :n].transpose(1, 2) / math.sqrt(D), dim=-1)
    ref = (p @ vd[:, :n]).transpose(0, 1)
    err = (_seqused(q, k, v, [n])[0].double() - ref).abs().max().item()
    wrong = (_seqused(q, k, v, [n + 1])[0].double() - ref).abs().max().item()
    assert err < 5e-3, err
    assert wrong > 4 * err, (err, wrong)
