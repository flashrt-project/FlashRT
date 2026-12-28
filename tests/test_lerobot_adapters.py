"""What every LeRobot binding does with a policy that is not the released checkpoint's: an adapter is merged into the
weights (:func:`flash_rt.hosts.lerobot._attach.merged`). On the CPU."""

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot import _attach  # noqa: E402


class _Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.words, self.last = torch.nn.Linear(8, 16), torch.nn.Embedding(5, 8), torch.nn.Linear(16, 3)

    def forward(self, x, ids):
        return self.last(torch.tanh(self.first(x + self.words(ids))))


@pytest.mark.parametrize("kind", ["LoraConfig", "LoHaConfig", "LoKrConfig"])
def test_an_adapter_is_merged_and_the_policy_comes_out_of_its_wrapper(kind):
    peft = pytest.importorskip("peft")
    targets = ["first", "last"] + (["words"] if kind == "LoraConfig" else [])
    policy, x, ids = _Policy(), torch.randn(4, 8), torch.arange(4)
    plain = policy(x, ids)
    wrapped = peft.get_peft_model(policy, getattr(peft, kind)(r=2, target_modules=targets, init_weights=False)
                                  if kind != "LoraConfig" else
                                  peft.LoraConfig(r=2, target_modules=targets, init_lora_weights=False)).eval()
    own, checked = wrapped(x, ids), []
    merged = _attach.merged(wrapped, checked.append)
    assert merged is policy and checked == [policy]
    assert type(merged.first) is torch.nn.Linear and type(merged.words) is torch.nn.Embedding
    assert torch.allclose(merged(x, ids), own, atol=1e-5) and not torch.allclose(own, plain, atol=1e-2)


def test_a_policy_without_an_adapter_stays_and_one_the_pipeline_does_not_compute_is_left_alone():
    peft = pytest.importorskip("peft")
    policy = _Policy()
    assert _attach.merged(policy, None) is policy

    def refuse(policy):
        raise _attach.Unsupported("not this one")
    wrapped = peft.get_peft_model(policy, peft.LoraConfig(r=2, target_modules=["first"]))
    with pytest.raises(_attach.Unsupported, match="not this one"):
        _attach.merged(wrapped, refuse)
    assert hasattr(wrapped, "get_base_model") and hasattr(policy.first, "lora_A")


def test_an_adapter_that_is_not_a_change_of_the_weights_is_refused():
    class Prompts:
        peft_config = {"default": type("Config", (), {"peft_type": "PROMPT_TUNING"})}

        def get_base_model(self):
            return self
    with pytest.raises(_attach.Unsupported, match="PROMPT_TUNING"):
        _attach.merged(Prompts(), lambda policy: None)


def test_a_binding_is_given_a_policy_not_its_wrapper():
    with pytest.raises(_attach.Unsupported, match="merge_and_unload"):
        _attach.refuse_adapter(type("Wrapper", (), {"get_base_model": None})())
