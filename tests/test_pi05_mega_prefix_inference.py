"""Check Pi0.5 mega dispatch and prefix bytes on a calibrated SM120 pipeline."""

import os
from pathlib import Path
from unittest import TestCase, mock

import numpy as np


FIXTURE = Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz"
PROMPT = "pick up the black bowl and place it on the plate"


def _snapshot(rt, frame, noise):
    import torch

    actions = rt.infer(frame, noise=noise)["actions"]
    # The decoder appends its own K/V after the encoder rows.
    attn = rt.pipeline.attn
    n = rt.pipeline.encoder_seq_len
    return (attn.enc_K[:, :n].view(torch.uint8).cpu(), attn.enc_V[:, :n].view(torch.uint8).cpu(),
            rt._noise_out.view(torch.uint8).cpu(), actions.tobytes())


class MegaPrefixInferenceTest(TestCase):
    @mock.patch.dict(os.environ)
    def test_mega_matches_reference_prefix(self):
        checkpoint = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT", "")
        if not os.path.isdir(checkpoint):
            self.skipTest("set PI05_LIBERO_PYTORCH_CHECKPOINT to the converted checkpoint")
        try:
            import torch
            from flash_rt import flash_rt_kernels as kernels
        except ImportError:
            self.skipTest("requires PyTorch and the FlashRT CUDA extensions")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires an SM120 GPU")
        if not hasattr(kernels, "pi05_mega_create"):
            self.skipTest("build with both Pi0.5 NVFP4 and skinny decoder support")

        from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

        with np.load(FIXTURE, allow_pickle=False) as data:
            frames = [dict(image=data[f"img_{i}"], wrist_image=data[f"wrist_{i}"],
                           state=data[f"state_{i}"]) for i in range(int(data["n"]))]
        for option in ("PREFIX_PRECISION", "DECODER_PRECISION", "KERNEL_MODE", "STATE_PROMPT_MODE"):
            os.environ.pop("FLASHRT_PI05_" + option, None)
        rt = Pi05TorchFrontendRtx(checkpoint, kernel_mode="mega")
        self.assertEqual((rt._prefix_precision, rt._decoder_precision), ("nvfp4", "nvfp4"))
        gen = torch.Generator().manual_seed(2026)
        stats = rt.norm_stats["state"]

        for use_state in (False, True):
            for i, frame in enumerate(frames):
                state = None
                if use_state:
                    s = np.asarray(frame["state"], dtype=np.float32)
                    lo, hi = (np.asarray(stats[key], dtype=np.float32)[:s.size] for key in ("q01", "q99"))
                    state = (s - lo) / (hi - lo + 1e-6) * 2.0 - 1.0
                rt.set_prompt(PROMPT, state=state)
                if not rt.calibrated:
                    rt.calibrate(frames)
                pipe = rt.pipeline
                reason = getattr(pipe, "_mega_unavailable", "")
                if "resident CTAs" in reason:
                    self.skipTest(reason)
                self.assertIsNotNone(pipe._mega, reason)
                self.assertTrue(pipe._graph.captured)
                self.assertIsNotNone(pipe._mega_prefix)
                info = pipe._mega_prefix.info()
                self.assertFalse(info["fallbacks"])
                expected = {"Vqk", "Vab", "Vot", "Vup", "Vdn", "Vfl", "Ggu", "Grv", "Gkv"}
                if (not pipe._enc_o_fp4 and pipe.attn._fa2_sites["encoder"]
                        and hasattr(getattr(pipe.attn, "_fa2", None), "fwd_bf16_fp8out")):
                    expected.add("Fo8")
                self.assertFalse(expected - {call["op"] for call in info["calls"]})

                noise = torch.randn(rt.chunk_size, 32, dtype=torch.bfloat16, generator=gen)
                actual = _snapshot(rt, frame, noise)
                # Replay cannot switch kernels. Run eagerly with the same weights,
                # scales, noise and mega decoder, changing only the prefix operators.
                with mock.patch.object(pipe, "_graph", None), mock.patch.object(pipe, "_mega_prefix", None):
                    reference = _snapshot(rt, frame, noise)
                with self.subTest(state=use_state, frame=i):
                    for name, a, b in zip(("K", "V", "raw actions"), actual[:3], reference[:3]):
                        self.assertTrue(torch.equal(a, b), name)
                    self.assertEqual(actual[3], reference[3])
