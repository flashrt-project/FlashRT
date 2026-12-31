"""LeRobot's π0-FAST on the native pipeline (:mod:`flash_rt.hosts.lerobot.pi0_fast`).

On the CPU: the names, what is refused, what the binding hands the frontend, how the tokens are chosen. With
``PI0_FAST_LEROBOT_CHECKPOINT`` (a directory holding ``lerobot/pi0fast-libero``), LeRobot and an SM120 GPU: its
actions against the policy's own.
"""

import os
import types

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot import pi0_fast as binding  # noqa: E402

CKPT = os.environ.get("PI0_FAST_LEROBOT_CHECKPOINT", "")
MODEL = "model.paligemma_with_expert.paligemma."
BOS = 2


def test_the_output_head_and_the_embedding_stay_two_tables():
    head, embed = torch.zeros(2, 2), torch.ones(2, 2)
    out = binding.native_tensors({f"{MODEL}lm_head.weight": head,
                                  f"{MODEL}model.language_model.embed_tokens.weight": embed})
    assert out["paligemma.lm_head.weight"] is head
    assert out["paligemma.model.language_model.embed_tokens.weight"] is embed


def _policy(**config):
    names = ("observation.images.a", "observation.images.b")
    config = {"type": "pi0_fast", "paligemma_variant": "gemma_2b", "image_resolution": [224, 224], "rtc_config": None,
              "n_obs_steps": 1, "temperature": 0.0, "image_features": dict.fromkeys(names), "empty_cameras": 0,
              "max_decoding_steps": 6, "n_action_steps": 10,
              "output_features": {"action": types.SimpleNamespace(shape=(7,))}, **config}
    policy = types.SimpleNamespace(config=types.SimpleNamespace(**config), calls=[],
                                   _paligemma_tokenizer=types.SimpleNamespace(bos_token_id=BOS))

    def detokenize_actions(tokens, action_horizon, action_dim):
        policy.calls.append((tokens.tolist(), action_horizon, action_dim))
        return torch.zeros(len(tokens), action_horizon, action_dim)
    policy.detokenize_actions = detokenize_actions
    return policy


@pytest.mark.parametrize("config, message", [
    ({"type": "pi0"}, "policy type 'pi0'"),
    ({"paligemma_variant": "gemma_300m"}, "paligemma_variant"),
    ({"image_resolution": (448, 448)}, "image_resolution"),
    ({"rtc_config": object()}, "rtc_config"),
    ({"image_features": {}}, "no camera"),
])
def test_a_policy_the_pipeline_does_not_compute_is_refused_by_name(config, message):
    with pytest.raises(binding.Unsupported, match=message):
        binding.check_supported(_policy(**config))


def test_the_tier():
    binding.check_supported(_policy())
    assert binding.resolve_tier(None, "rtx_sm120") == "bf16"
    for precision, hardware in (("fp8", "rtx_sm120"), (None, "thor")):
        with pytest.raises(binding.Unsupported):
            binding.resolve_tier(precision, hardware)


class _Frontend:
    num_views, Se_max, sig_S = 2, 768, 512

    def __init__(self):
        self.calls = []

    def generate(self, images, ids, steps, temperature):
        self.calls.append((float(images[0, 0, 0, 0]), ids, steps, temperature))
        return [len(ids)] * (len(ids) - 1)


@pytest.fixture
def inputs(monkeypatch):
    """What the policy's model gets for a batch, given as (views, token ids of every row)."""
    monkeypatch.setattr(binding, "model_inputs", lambda policy, batch: batch)


def test_each_row_runs_with_its_own_prompt_and_the_policy_reads_the_tokens(inputs):
    frontend, policy = _Frontend(), _policy(temperature=0.5)
    views = torch.arange(2.0).view(2, 1, 1, 1, 1).expand(2, 2, 224, 224, 3)
    out = binding.predict_chunk(frontend, policy, (views, [[11, 12], [13]]))
    assert frontend.calls == [(0.0, [11, 12, BOS], 6, 0.5), (1.0, [13, BOS], 6, 0.5)]
    assert policy.calls == [([[3, 3, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]], 10, 7)]          # zeros behind the end
    assert out.shape == (2, 10, 7)


@pytest.mark.parametrize("views, tokens, kwargs, message", [
    (2, 256, {}, "257 prompt tokens"),
    (2, 4, {"noise": torch.zeros(1)}, "noise"),
    (2, 4, {"prev_chunk_left_over": 1}, "prev_chunk_left_over"),
])
def test_what_the_pipeline_does_not_take_is_refused_by_name(inputs, views, tokens, kwargs, message):
    frontend = _Frontend()
    with pytest.raises(binding.Unsupported, match=message):
        binding.predict_chunk(frontend, _policy(), (torch.zeros(1, views, 224, 224, 3), [[5] * tokens]), **kwargs)
    assert frontend.calls == []


def test_a_token_outside_the_likely_ones_is_found_by_the_whole_vocabulary():
    """The tokens are those of a decoding over the whole vocabulary, whatever the likely ids leave out."""
    pytest.importorskip("flash_rt.flash_rt_kernels", exc_type=ImportError)
    from flash_rt.hosts.lerobot._pi0_fast_frontend import HostPi0FastMixin

    END = 9
    follows = {None: 3, 3: 7, 7: 4, 4: 8, 8: 5, 5: END}       # the model: which token comes after which
    head = torch.eye(12)

    class Frontend(HostPi0FastMixin):
        def __init__(self, likely):
            self.end, self.fed, self.embedding_weight = END, [], head
            self._likely, self._likely_head = torch.tensor(likely), head[likely]
            self._hidden = torch.zeros(20, 12)
            self._hidden[0] = head[follows[None]]

        def _feed(self, token, rows, step):
            self.fed.append(token)
            self._hidden[step + 1] = head[follows.get(token, 0)]

    for likely in (list(range(12)), [3, 4, 5, END], [END, 0]):
        assert Frontend(likely)._decode(600, 20) == [3, 7, 4, 8, 5, END]
        assert Frontend(likely)._decode(600, 4) == [3, 7, 4, 8]           # the policy's step limit


def test_an_answer_of_other_tokens_than_the_likely_ones_is_decoded_once():
    """What a policy writes about black pictures: not one of the tokens is a likely one."""
    pytest.importorskip("flash_rt.flash_rt_kernels", exc_type=ImportError)
    from flash_rt.hosts.lerobot._pi0_fast_frontend import STEPS_AHEAD, HostPi0FastMixin

    steps, vocabulary = 250, 300
    head = torch.eye(vocabulary)

    class Frontend(HostPi0FastMixin):
        def __init__(self):
            self.end, self.embedding_weight, self.fed = 0, head, 0
            self._likely, self._likely_head = torch.arange(20), head[:20]
            self._hidden = torch.zeros(steps + 1, vocabulary)
            self._hidden[0] = head[20]

        def _feed(self, token, rows, step):
            self.fed += 1
            self._hidden[step + 1] = head[token + 1 if token >= 20 else 299]

    frontend = Frontend()
    assert frontend._decode(600, steps) == list(range(20, 20 + steps))
    assert frontend.fed < steps + 2 * STEPS_AHEAD


def test_an_fp8_product_is_computed_on_the_weights_it_was_rounded_from():
    """The pipeline finds a layer's weights by counting one byte a value; they have two here."""
    pytest.importorskip("flash_rt.flash_rt_kernels", exc_type=ImportError)
    from flash_rt.hosts.lerobot._pi0_fast_frontend import _LanguageKernels

    calls = []

    class Recorder:
        def __init__(self, module):
            self.module = module

        def __getattr__(self, name):
            return lambda *args: calls.append((self.module, name, args))

    x, weights, out, scale, stream = 1000, 5000, 90, 7, 3
    kernels = _LanguageKernels(Recorder("fvk"), Recorder("gemm"), [(weights, 640)], ones=11)
    kernels.fp8_gemm_descale_fp16(x, weights + 32, out, 1, 4, 8, scale, scale, stream)
    kernels.fp8_gemm_descale_bf16out(x, weights + 64, out, 1, 4, 8, scale, scale, stream)
    kernels.residual_add(out, out, 8, stream)
    assert calls == [("gemm", "fp16_nn", (x, weights + 64, out, 1, 4, 8, stream)),
                     ("gemm", "bf16_nn", (x, weights + 128, out, 1, 4, 8, stream)),
                     ("fvk", "residual_add", (out, out, 8, stream))]
    with pytest.raises(StopIteration):
        kernels.fp8_gemm_descale_fp16(x, weights + 640, out, 1, 4, 8, scale, scale, stream)      # not one of them


# ── on the GPU ────────────────────────────────────────────────────────

requires_gpu_ckpt = pytest.mark.skipif(not (CKPT and torch.cuda.is_available()),
                                       reason="PI0_FAST_LEROBOT_CHECKPOINT and a GPU")


def _follow(policy, batch, tokens):
    """How far each of ``tokens`` is from the policy's own choice where it stands: the policy writes them, and what
    its output head gave them is compared with the most it gave any."""
    behind, left = [], list(tokens)

    def write(module, args, logits):
        token = left.pop(0)
        behind.append(float(logits[0, -1].max() - logits[0, -1, token]))
        return torch.nn.functional.one_hot(torch.tensor([[token]], device=logits.device), logits.shape[-1]).float()
    hook = policy.model.paligemma_with_expert.paligemma.lm_head.register_forward_hook(write)
    try:
        policy.predict_action_chunk(batch)
    finally:
        hook.remove()
    return behind


@requires_gpu_ckpt
@pytest.mark.parametrize("cameras", [2, 4])     # with four the text attends to more than 1024 keys
def test_against_the_policys_own_tokens_and_actions(cameras):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy

    config = PreTrainedConfig.from_pretrained(CKPT)
    config.device, config.compile_model, config.trust_remote_code = "cuda", False, True
    config.max_decoding_steps = 40              # on ramps the policy need not come to an end
    views = [f"observation.images.{name}" for name in ("image", "image2", "image3", "image4")][:cameras]
    config.input_features.update(dict.fromkeys(views, config.input_features[views[0]]))
    policy = PI0FastPolicy.from_pretrained(CKPT, config=config).eval()
    written, own_method = [], policy.detokenize_actions

    def detokenize_actions(tokens, **kwargs):
        written.append(tokens.tolist())
        return own_method(tokens, **kwargs)
    policy.detokenize_actions = detokenize_actions

    def run(batches):
        """The actions of every batch, and the first row's tokens up to the end marker."""
        written.clear()
        actions = [policy.predict_action_chunk(b) for b in batches]
        return actions, [t[0][:t[0].index(0)] if 0 in t[0] else t[0] for t in written]

    g = torch.Generator().manual_seed(0)
    ramp = torch.linspace(0, 1, 256).expand(3, 256, 256)
    image = lambda: (ramp * torch.rand(3, 1, 1, generator=g))[None].cuda()  # noqa: E731
    batches, moved = [], []
    for task in ("put the bowl on the plate", "open the drawer", "pick up the red mug and place it in the basket"):
        state = " ".join(map(str, torch.randint(100, 156, (8,), generator=g).tolist()))
        ids = policy._paligemma_tokenizer.encode(f"Task: {task}, State: {state};\n")
        tokens = torch.zeros(1, 200, dtype=torch.long)
        tokens[0, :len(ids)] = torch.tensor(ids)
        batches.append({**{view: image() for view in views}, "observation.language.tokens": tokens.cuda(),
                        "observation.language.attention_mask": (torch.arange(200) < len(ids))[None].cuda()})
        moved.append({**batches[-1], **{view: batches[-1][view] + (torch.randint(0, 2, (1, 3, 256, 256), generator=g)
                                                                   .cuda() * 2 - 1) / 255 for view in views}})
    own, own_tokens = run(batches)
    moved_tokens = run(moved)[1]                # the policy's own, every pixel one grey level up or down

    binding.attach(policy)
    ours, tokens = run(batches)
    assert [t[:3] for t in tokens] == [t[:3] for t in own_tokens]          # "Action: "
    again = run(batches[::-1])[0][::-1]
    assert all(torch.equal(a, b) for a, b in zip(ours, again))
    together = policy.predict_action_chunk({k: torch.cat([b[k] for b in batches]) for k in batches[0]})
    assert all(torch.equal(together[i], ours[i][0]) for i in range(3))

    binding.detach(policy)
    assert all(torch.equal(a, b) for a, b in zip(run(batches)[0], own))
    # one token chosen otherwise changes all that follow: each is judged where it stands
    ours, theirs = (torch.tensor([gap for b, t in zip(batches, some) for gap in _follow(policy, b, t)])
                    for some in (tokens, moved_tokens))
    print("tokens behind the policy's choice (share, mean): FlashRT", float((ours > 0).float().mean()),
          float(ours.mean()), "the policy, pictures moved", float((theirs > 0).float().mean()), float(theirs.mean()))
    assert ours.mean() < 2 * theirs.mean()
