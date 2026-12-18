"""CPU checks for the SM120 language target. No extension or checkpoint required."""

import ast
import inspect
import unittest
from collections import defaultdict

from flash_rt.frontends.torch._fast_rua_rtx_spec import LM, WEIGHT_SPEC, TensorSpec
from flash_rt.frontends.torch.fast_rua_rtx import FastRuaTorchFrontendRtx
from flash_rt.hardware import resolve_pipeline_class
from flash_rt.models.fast_rua import pipeline_rtx as rt


class Trace:
    def __init__(self):
        self.calls = defaultdict(list)

    def __getattr__(self, name):
        def op(*args):
            self.calls[name].append(args)
            return 0

        return op


def target():
    # Distinct base addresses reveal accidental reuse between KV and recurrent slots.
    b = defaultdict(lambda: (len(b) + 1) << 36)
    b["state_steps"] = 1 << 36
    f = Trace()
    w8 = rt.FP8(91, 92, 93)
    w4 = rt.FP4(94, 95, 0.03125)
    linear = rt.ConvBlock(w8, w8, w8, 1, 2, 3, 4, 5)
    full = rt.DenseBlock(w8, w8, w8, w8, 6, 7)
    layers = tuple(rt.Layer(i, full if i % 4 == 3 else linear, 100 + i, w4, w4) for i in range(64))
    return rt.FastRuaPipeline(f, f, f.fa2, rt.Weights(1, layers, 2, w4), b, 256), f.calls


class TargetTest(unittest.TestCase):
    def test_causal_uses_allocated_strides_and_live_length(self):
        call = {}
        fn = rt.CausalAttention(call.update, 2048, 11, 12, 13, 170)
        fn(1, 2, 3, 4, 8, 21, 15)
        self.assertEqual((call["seqlen_q"], call["seqlen_k"]), (8, 21))
        self.assertEqual(call["q_strides"], (8 * 6144, 6144, 256))
        self.assertEqual(call["k_strides"], (2048 * 1024, 1024, 256))
        self.assertEqual(call["v_strides"], call["k_strides"])
        self.assertEqual(call["softmax_scale"], 256**-0.5)
        self.assertEqual(
            (call["softmax_lse"], call["softmax_lse_accum"], call["o_accum"]), (11, 12, 13)
        )

    def test_reject_visual_or_invalid_ids_before_writing_a_prefix(self):
        target = object.__new__(FastRuaTorchFrontendRtx)
        target.position, target.max_seq = 0, 32
        for token in (248053, 248054, 248056, 248057, True, -1, 248320):
            with self.assertRaises(ValueError):
                target.predict([1] * 8 + [token])
            with self.assertRaises(ValueError):
                target.verify(1, [2] * 6 + [token])

    def test_route(self):
        self.assertIs(
            resolve_pipeline_class("fast_rua", "torch", "rtx_sm120"), FastRuaTorchFrontendRtx
        )
        for hw in ("thor", "rtx_sm89", "rtx_sm90"):
            with self.assertRaises(RuntimeError):
                resolve_pipeline_class("fast_rua", "torch", hw)

    def test_weight_contract(self):
        self.assertEqual(len(WEIGHT_SPEC), 1846)
        self.assertEqual(sum(not w.shape for w in WEIGHT_SPEC.values()), 802)
        self.assertEqual(WEIGHT_SPEC["lm_head.weight"], TensorSpec("U8", (248320, 2560)))
        self.assertEqual(WEIGHT_SPEC["lm_head.weight_scale"], TensorSpec("F8_E4M3", (248320, 320)))
        self.assertEqual(
            WEIGHT_SPEC[LM + "layers.0.linear_attn.in_proj_qkv.weight"],
            TensorSpec("F8_E4M3", (10240, 5120)),
        )
        self.assertEqual(
            WEIGHT_SPEC[LM + "layers.63.self_attn.q_proj.weight"],
            TensorSpec("F8_E4M3", (12288, 5120)),
        )

    def test_forward_has_no_framework_execution(self):
        tree = ast.parse(inspect.getsource(rt))
        imports = [
            node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        self.assertEqual([getattr(n, "module", None) for n in imports], ["typing"])

    def test_verify(self):
        pipe, calls = target()
        pipe.forward(13, 8, verify=True, stream=11)
        for name, count in (
            ("fp8_nt_dev", 208),
            ("fp4_w4a4_mma_sm120_warpsplit_mrows_bf16out", 129),
            ("causal_conv1d_qwen36_update_inout_bf16", 384),
            ("gated_deltanet_recurrent_qwen36_f32state_bf16io", 384),
            ("residual_add_rms_norm_to_nvfp4_swizzled_bf16", 64),
            ("silu_mul_merged_to_nvfp4_swizzled_bf16", 64),
            ("fa2", 16),
        ):
            self.assertEqual(len(calls[name]), count, name)
        for i, args in enumerate(calls["fa2"]):
            self.assertEqual(args[1], pipe.b["keys"] + i * 256 * 2048)
            self.assertEqual(args[4:], (8, 21, 11))
        self.assertEqual(calls["qwen36_spec_accept_greedy_bf16"][0][1], pipe.b["ids"] + 8)
        self.assertEqual(calls["qwen36_spec_accept_greedy_bf16"][0][4:], (8, 248320, 7, 11))
        self.assertEqual(rt.TAPS, (5, 19, 33, 47, 61))
        self.assertEqual(sum(c[1] == pipe.b["hidden"] for c in calls["gpu_copy"]), 5)
        self.assertTrue(all(c[-1] == 11 for ops in calls.values() for c in ops))

    def test_select_prefix(self):
        pipe, calls = target()
        for accepted in range(8):
            calls.clear()
            self.assertEqual(pipe.commit_verify(accepted, stream=13), 1 + accepted)
            expected = []
            if accepted < 7:
                for name, stride in (
                    ("conv", 48 * 10240 * 4 * 2),
                    ("state", 48 * 48 * 128 * 128 * 4),
                ):
                    expected.append(
                        (pipe.b[name], pipe.b[name + "_steps"] + accepted * stride, stride, 13)
                    )
            self.assertEqual(calls["gpu_copy"], expected)
        for n in (-1, 8, True):
            with self.assertRaises(ValueError):
                pipe.commit_verify(n, stream=13)

    def test_decode_and_invalid_input(self):
        pipe, calls = target()
        for pos, rows, verify in ((-1, 1, False), (249, 8, True), (0, 1, True), (0, 4, False)):
            with self.assertRaises(ValueError):
                pipe.forward(pos, rows, verify=verify, stream=5)
        self.assertFalse(calls)
        pipe.forward(255, 1, verify=False, stream=5)
        self.assertEqual(len(calls["causal_conv1d_qwen36_update_chunk_bf16"]), 48)
        self.assertEqual(len(calls["qwen36_argmax_bf16"]), 1)
        self.assertFalse(calls["qwen36_spec_accept_greedy_bf16"])
        self.assertEqual(calls["fa2"][-1][4:], (1, 256, 5))
        self.assertEqual(
            calls["fp4_w4a4_mma_sm120_warpsplit_mrows_bf16out"][-1][3:6], (1, 248320, 5120)
        )

    def test_native_failure_propagates(self):
        pipe, calls = target()
        pipe.fvk.fp4_w4a4_mma_sm120_warpsplit_mrows_bf16out = lambda *args: 5
        with self.assertRaisesRegex(RuntimeError, "34816,5120"):
            pipe.forward(0, 1, verify=False, stream=9)
        self.assertFalse(calls["qwen36_argmax_bf16"])
