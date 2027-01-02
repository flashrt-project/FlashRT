"""The SM 10.0 program's options by weight pair, and the packaged cuBLASLt algorithm tables (no GPU needed)."""
import dataclasses
import json
from types import SimpleNamespace

import pytest

from flash_rt.hardware.blackwell import lt_tables
from flash_rt.models.ora import pipeline_sm100 as S
from flash_rt.models.ora.program_rtx import LONG_STATE


@pytest.fixture
def no_env(monkeypatch):
    for k in ("FRT_ORA_LONG_STATE", "FRT_ORA_ROWS_SWIGLU", "FRT_SM100_UMMA_CLUSTER", "FRT_SM100_OPT"):
        monkeypatch.delenv(k, raising=False)


def test_the_quantized_pairs_keep_their_options(no_env):
    o = S.ora_sm100_options()
    assert o.long_state == () and o.linear.rows_swiglu == 0 and o.linear.bf16_cluster_rows == 0
    assert S.ora_sm100_options(unquantized=False) == o


@pytest.mark.parametrize("precision", ["bf16", "fp8", "nvfp4", None])
def test_observe_batch_uses_loaded_precision(tmp_path, monkeypatch, no_env, precision):
    from flash_rt.models.ora import program_rtx

    def init_cpu(self, policy_dir, **kwargs):
        self.dir, self.opt, self.drafter = policy_dir, self.options(), None
        self.mgrids = ()
        self.L = SimpleNamespace(turn=lambda *_: SimpleNamespace(ids=[1, 2]))
        self.dec = SimpleNamespace(Rm=6, opt=SimpleNamespace(gdn_long="wy", norm_quant=True, prefill_attn=True))

    monkeypatch.setattr(S.OraThor, "__init__", init_cpu)
    monkeypatch.setattr(S, "CERT_TMA", False)
    monkeypatch.setattr(program_rtx, "FUSED_SAMPLER", True)
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    monkeypatch.delenv("FLASH_ATTENTION_ARCH", raising=False)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"ora_precision": precision} if precision else {}))
    model = S.OraSm100(policy_dir=tmp_path)
    assert model.opt == S.ora_sm100_options(unquantized=precision == "bf16")

    config.unlink()
    for enabled in (False, True, False):
        model.bf16_obs_batch = enabled
        allowed = enabled or precision != "bf16"
        assert [model.observe_batch_ok(n) for n in (1, 2, 3, 4)] == [False, allowed, allowed, False]


def test_the_unquantized_pair_differs_in_three_fields_only(no_env):
    o, u = S.ora_sm100_options(), S.ora_sm100_options(unquantized=True)
    assert u.long_state == LONG_STATE and u.linear.rows_swiglu == 4 and u.linear.bf16_cluster_rows == 1
    assert dataclasses.replace(u, long_state=o.long_state, linear=dataclasses.replace(
        u.linear, rows_swiglu=0, bf16_cluster_rows=0)) == o


@pytest.mark.parametrize("var,value,field", [("FRT_ORA_LONG_STATE", "0", lambda o: o.long_state == ()),
                                               ("FRT_ORA_LONG_STATE", "norm,conv", lambda o: o.long_state == ("norm", "conv")),
                                               ("FRT_ORA_ROWS_SWIGLU", "0", lambda o: o.linear.rows_swiglu == 0),
                                               ("FRT_ORA_ROWS_SWIGLU", "2", lambda o: o.linear.rows_swiglu == 2),
                                               ("FRT_SM100_UMMA_CLUSTER", "1", lambda o: o.linear.bf16_cluster_rows == 0),
                                               ("FRT_SM100_UMMA_CLUSTER", "4", lambda o: o.linear.bf16_cluster_rows == 0)])
def test_a_variable_that_is_set_decides(no_env, monkeypatch, var, value, field):
    monkeypatch.setenv(var, value)
    assert field(S.ora_sm100_options(unquantized=True))


@pytest.mark.parametrize("bits,min_rows,asked,on", [(1, 1, 0, []), (1, 1, 13, [13, 16]), (0, 1, 13, [13, 16]),
                                                    (5, 1, 0, [1, 3, 12, 13, 16]), (5, 13, 0, [13, 16]),
                                                    (4, 13, 1, [13, 16]), (4, 1, 13, [1, 3, 12, 13, 16])])
def test_which_bf16_rows_calls_take_the_cluster_kernel(monkeypatch, bits, min_rows, asked, on):
    """FRT_SM100_UMMA_CLUSTER's BF16 bit with its minimum of rows, or else what the model's options ask for; weights
    of the other formats never by either."""
    from flash_rt.hardware.blackwell import hybrid_sm100 as s100
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    monkeypatch.setattr(s100, "UMMA_CLUSTER", bits)
    monkeypatch.setattr(s100, "UMMA_CLUSTER_MIN_ROWS", min_rows)
    lin = s100.Linear.__new__(s100.Linear)
    lin.opt = hy.LinearOptions(bf16_cluster_rows=asked)
    lin.parts = [SimpleNamespace(w=SimpleNamespace(fmt=hy.BF16, K=4096))]
    assert [R for R in (1, 3, 12, 13, 16, 17) if lin._bf16_cluster(R)] == on
    lin.parts = [SimpleNamespace(w=SimpleNamespace(fmt=hy.NVFP4, K=4096))]
    assert not any(lin._bf16_cluster(R) for R in (1, 13, 16))


def test_a_table_is_its_card_and_its_library_version():
    (cap_sms, text), = lt_tables.TABLES.items()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert all(ln.startswith("algo 2 ") and len(ln.split("|")[0].split()) == 16 for ln in lines)   # BF16 weights only
    versions = {int(ln.split()[7]) for ln in lines}
    for v in versions:
        got = lt_tables.table_for(cap_sms[:2], cap_sms[2], v)
        assert got.splitlines() == [ln for ln in lines if int(ln.split()[7]) == v]
    assert lt_tables.table_for(cap_sms[:2], cap_sms[2], max(versions) + 1) == ""
    assert lt_tables.table_for(cap_sms[:2], cap_sms[2] + 1, max(versions)) == ""
    assert lt_tables.table_for((12, 0), 170, max(versions)) == ""


def test_the_unquantized_pair_s_loader_and_tower_choices_are_the_program_s(monkeypatch):
    """Class attributes read once, at import: the packed a | b projections and the tower's norms by rows are on unless
    their variables said otherwise then; the programs of the other cards leave both to the variables (None)."""
    import importlib
    import os

    from flash_rt.models.ora.pipeline_thor import OraThor
    from flash_rt.models.ora.program_rtx import OraRtx
    assert OraRtx.bf16_ab_packed is None and OraThor.bf16_ab_packed is None and OraThor.bf16_tower_norm_rows is None
    for var, attr in (("FRT_ORA_BF16_AB_PACKED", "bf16_ab_packed"), ("FRT_ORA_BF16_TOWER_NORM_ROWS", "bf16_tower_norm_rows")):
        assert getattr(S.OraSm100, attr) is bool(int(os.environ.get(var, "1")))
    monkeypatch.setenv("FRT_ORA_BF16_AB_PACKED", "0")
    monkeypatch.setenv("FRT_ORA_BF16_TOWER_NORM_ROWS", "0")
    try:
        M = importlib.reload(S)
        assert M.OraSm100.bf16_ab_packed is False and M.OraSm100.bf16_tower_norm_rows is False
    finally:
        monkeypatch.undo()
        importlib.reload(S)
