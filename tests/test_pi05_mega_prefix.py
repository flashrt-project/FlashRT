"""Routing, fallback and optional byte tests for the Pi0.5 mega prefix."""

import importlib.util
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

from flash_rt.frontends.torch._pi05_rtx_precision import resolve_precision
from flash_rt.models.pi05 import mega_prefix as ops

# NGC can ship an unrelated top-level tools package. Load this checkout's benchmark.
_spec = importlib.util.spec_from_file_location(
    "bench_pi05_e2e", Path(__file__).resolve().parents[1] / "tools" / "bench_pi05_e2e.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


class TestMegaSelection(TestCase):
    def test_mega_alone_enables_both_nvfp4_tiers(self):
        expected = ("mega", "nvfp4", "nvfp4")
        self.assertEqual(resolve_precision("mega", None, None, {}), expected)
        env = {"FLASHRT_PI05_KERNEL_MODE": "mega"}
        self.assertEqual(resolve_precision(None, None, None, env), expected)
        self.assertEqual(resolve_precision("skinny", None, None, env), ("skinny", "fp8", "fp8"))

    def test_keep_previous_defaults(self):
        self.assertEqual(resolve_precision(None, None, None, {}), ("cublaslt", "fp8", "fp8"))
        self.assertEqual(resolve_precision("skinny", None, None, {}), ("skinny", "fp8", "fp8"))
        self.assertEqual(resolve_precision(None, None, "nvfp4", {}), ("skinny", "fp8", "nvfp4"))
        self.assertEqual(resolve_precision(None, "nvfp4", "nvfp4", {}), ("skinny", "nvfp4", "nvfp4"))

    def test_mega_requires_nvfp4_full(self):
        env = {"FLASHRT_PI05_PREFIX_PRECISION": "fp8"}
        with self.assertRaisesRegex(ValueError, "nvfp4-full"):
            resolve_precision("mega", None, None, env)
        self.assertEqual(resolve_precision("mega", "nvfp4", None, env), ("mega", "nvfp4", "nvfp4"))
        for prefix, decoder in (("fp8", None), (None, "fp8")):
            with self.assertRaisesRegex(ValueError, "nvfp4-full"):
                resolve_precision("mega", prefix, decoder, {})

    def test_unknown_mode_and_precision(self):
        for mode, prefix, decoder in (("invalid", None, None), ("mega", "fp16", None),
                                      ("mega", None, "bf16"), ("cublaslt", None, "nvfp4")):
            with self.assertRaises(ValueError):
                resolve_precision(mode, prefix, decoder, {})

    def test_benchmark_selects_both_tiers(self):
        required = ["--checkpoint", "ckpt", "--observations", "fixture.npz", "--output", "result.json"]
        for flags, expected in (
                ([], ("cublaslt", "fp8", "fp8")),
                (["--kernel-mode", "mega"], ("mega", "nvfp4", "nvfp4")),
                (["--decoder-kernel", "mega"], ("mega", "nvfp4", "nvfp4")),
                (["--profile", "nvfp4-full", "--decoder-kernel", "mega"], ("mega", "nvfp4", "nvfp4")),
                (["--profile", "nvfp4-full", "--decoder-kernel", "skinny"], ("skinny", "nvfp4", "nvfp4")),
                (["--kernel-mode", "skinny"], ("skinny", "fp8", "fp8")),
                (["--profile", "nvfp4-full"], ("skinny", "nvfp4", "nvfp4")),
                (["--profile", "nvfp4-full", "--kernel-mode", "mega"], ("mega", "nvfp4", "nvfp4")),
                (["--profile", "nvfp4"], ("skinny", "nvfp4", "fp8"))):
            options = bench.frontend_options(bench.parse_args(required + flags))
            actual = resolve_precision(options.get("kernel_mode"), options.get("prefix_precision"),
                                       options.get("decoder_precision"), {})
            self.assertEqual(actual, expected, flags)

    def test_legacy_mega_selects_full_pipeline(self):
        expected = ("mega", "nvfp4", "nvfp4")
        env = {"FLASHRT_PI05_DECODER_KERNEL": "mega"}
        with self.assertWarnsRegex(FutureWarning, "NVFP4"):
            self.assertEqual(resolve_precision(None, None, None, env), expected)
        with self.assertWarnsRegex(FutureWarning, "NVFP4"):
            self.assertEqual(resolve_precision(None, None, None, {}, decoder_kernel="mega"), expected)
        self.assertEqual(resolve_precision(None, "nvfp4", "nvfp4", env), expected)

    def test_explicit_mode_overrides_either_environment_name(self):
        for key in ("FLASHRT_PI05_KERNEL_MODE", "FLASHRT_PI05_DECODER_KERNEL"):
            env = {key: "mega"}
            expected = ("skinny", "fp8", "fp8")
            self.assertEqual(resolve_precision("skinny", None, None, env), expected)
            self.assertEqual(resolve_precision(None, None, None, env, decoder_kernel="skinny"), expected)

    def test_conflicting_aliases_fail_at_the_same_precedence(self):
        env = {"FLASHRT_PI05_KERNEL_MODE": "skinny", "FLASHRT_PI05_DECODER_KERNEL": "mega"}
        with self.assertRaisesRegex(ValueError, "FLASHRT_PI05_DECODER_KERNEL"):
            resolve_precision(None, None, None, env)
        with self.assertRaisesRegex(ValueError, "decoder_kernel"):
            resolve_precision("skinny", None, None, {}, decoder_kernel="mega")
        self.assertEqual(resolve_precision("mega", None, None, {}, decoder_kernel="MEGA"),
                         ("mega", "nvfp4", "nvfp4"))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            bench.parse_args(["--checkpoint", "ckpt", "--observations", "fixture.npz", "--output", "result.json",
                              "--decoder-kernel", "mega", "--kernel-mode", "skinny"])

    def test_legacy_incompatible_precision_has_migration_hint(self):
        for tier in ("PREFIX", "DECODER"):
            env = {"FLASHRT_PI05_DECODER_KERNEL": "mega", f"FLASHRT_PI05_{tier}_PRECISION": "fp8"}
            with self.assertRaisesRegex(ValueError, "nvfp4-full.*skinny"):
                resolve_precision(None, None, None, env)
        with self.assertRaisesRegex(ValueError, "skinny"):
            resolve_precision(None, None, "nvfp4", {"FLASHRT_PI05_DECODER_KERNEL": "cublaslt"})

    def test_benchmark_rejects_incompatible_profile(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            bench.parse_args(["--checkpoint", "ckpt", "--observations", "fixture.npz", "--output", "result.json",
                              "--profile", "nvfp4", "--kernel-mode", "mega"])
        self.assertEqual(error.exception.code, 2)


class TestPrefixOperators(TestCase):
    def test_schedules(self):
        self.assertEqual(ops.gu_variant(525, 170), 1)
        for rows in range(659, 663):
            self.assertEqual(ops.gu_variant(rows, 170), 0)
        self.assertEqual(ops.gu_variant(525, 188), 0)
        self.assertEqual(ops.gu_variant(661, 188), 0)

    def test_unsupported_device_does_not_load_library(self):
        with mock.patch.object(ops.sys, "platform", "linux"), mock.patch.object(ops.C, "CDLL") as load:
            with mock.patch.object(ops, "_device_info", return_value=((8, 9), 128)):
                with self.assertLogs(ops.logger, level="WARNING"):
                    self.assertIsNone(ops.PrefixOperators.create(None))
            load.assert_not_called()

    def test_device_query_failure_is_fatal(self):
        with self.assertRaisesRegex(RuntimeError, "cudaGetDevice"):
            ops._device_info(SimpleNamespace(cudaGetDevice=lambda out: 9))

    def test_missing_library_or_launcher(self):
        incomplete = mock.Mock()
        del incomplete.pi05_mega_siglip_residual
        with mock.patch.object(ops.sys, "platform", "linux"), mock.patch.object(
                ops, "_device_info", return_value=((12, 0), 170)):
            with mock.patch.object(ops.C, "CDLL", side_effect=[OSError("missing"), incomplete]):
                for reason in ("missing", "pi05_mega_siglip_residual"):
                    with self.assertLogs(ops.logger, level="WARNING") as logs:
                        self.assertIsNone(ops.PrefixOperators.create(None))
                    self.assertIn(reason, logs.output[0])

    def test_fallback_is_local_and_launch_errors_raise(self):
        lib = mock.Mock()
        lib.pi05_mega_gemma_rope_vec.side_effect = [-1, -1, 9, 0]
        a = ops.PrefixOperators(lib, 170)
        b = ops.PrefixOperators(lib, 188)
        args = (0, 1, 2, 3, 4, 5, 525, 0)
        with self.assertLogs(ops.logger, level="WARNING") as logs:
            self.assertFalse(a.gemma_rope_vec(*args))
            self.assertFalse(a.gemma_rope_vec(*args))
        self.assertEqual(len(logs.records), 1)
        with self.assertRaisesRegex(RuntimeError, "CUDA error 9"):
            a.gemma_rope_vec(*args)
        self.assertTrue(b.gemma_rope_vec(*args))
        self.assertEqual(a.info()["fallbacks"], ["Grv@525"])
        self.assertFalse(a.info()["calls"])
        self.assertFalse(b.info()["fallbacks"])
        self.assertEqual(b.info()["calls"][0]["op"], "Grv")

    def test_kv_uses_model_owned_weights(self):
        lib = mock.Mock()
        lib.pi05_mega_gemma_qkv_rope.return_value = 0
        prefix = ops.PrefixOperators(lib, 170)
        name = "encoder_attn_qkv_w_17"
        for layout, suffix in (("kn", "__nk"), ("nk", "")):
            weights = {name + suffix: (123, 456)}
            pipe = SimpleNamespace(fp8_layout=layout, weights={"fp8": weights}, _weight_fp8=weights.__getitem__,
                                   _attn_ptrs={"enc_Q": 20}, _enc_kv_layer_ptrs=lambda *a, **k: (21, 22),
                                   bufs={"encoder_rope_weights": SimpleNamespace(ptr=SimpleNamespace(value=23))})
            self.assertTrue(prefix.gemma_kv_last(pipe, 17, 525, 10, 11, 0))
            lib.pi05_mega_gemma_qkv_rope.assert_called_with(10, 123, 20, 11, 456, 23, 21, 22, 525, 2048, 2, None, 0)

    def test_sm120_rope_matches_reference_bytes(self):
        if not ops._LIBRARY.is_file():
            self.skipTest("build the optional Pi0.5 prefix library first")
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from flash_rt import flash_rt_kernels as kernels

        from flash_rt.core.cuda_buffer import _cudart
        prefix = ops.PrefixOperators.create(_cudart)
        self.assertIsNotNone(prefix)
        gen = torch.Generator(device="cuda").manual_seed(2026)
        stream = torch.cuda.current_stream().cuda_stream
        for rows in (525, 659, 660, 661, 662):
            with self.subTest(rows=rows):
                qkv = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16, generator=gen)
                rope = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
                ref = [qkv.new_empty((rows, width)) for width in (2048, 256, 256)]
                out = [torch.full_like(t, float("nan")) for t in ref]
                kernels.qkv_split_rope(qkv.data_ptr(), rope.data_ptr(), *(t.data_ptr() for t in ref),
                                       rows, 2048, 256, 256, 256, stream)
                launched = prefix.gemma_rope_vec(0, qkv.data_ptr(), rope.data_ptr(),
                                              *(t.data_ptr() for t in out), rows, stream)
                self.assertTrue(launched, prefix.info()["fallbacks"])
                for name, a, b in zip("QKV", ref, out):
                    self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name)
