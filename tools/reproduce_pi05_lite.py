"""Rebuild Pi0.5 Lite from a checkpoint and LIBERO, then measure it against Fused.

Run from the FlashRT root. See docs/pi05_lite.md for the Python environments.
Calibration samples the LIBERO training split. Only evaluation uses simulator
rollouts. Use --stage to run an individual stage.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ("check", "cal", "fit", "replay", "reference", "evaluate", "closed", "report")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", help="Converted FP32 pi05_libero checkpoint")
    p.add_argument("--out", required=True, type=Path, help="New experiment directory, shared across stages")
    p.add_argument("--libero-root", type=Path, help="LIBERO checkout containing libero/libero/{assets,init_files}")
    p.add_argument("--sim-python", default=sys.executable, help="Interpreter with LIBERO and MuJoCo")
    p.add_argument("--jobs", type=int, default=1, help="Parallel CPU simulators. GPU batch size stays one.")
    p.add_argument("--stage", choices=("all", *STAGES), default="all")
    p.add_argument(
        "--dataset", type=Path, metavar="DIR",
        help="Local physical-intelligence/libero training dataset. By default, fetch the selected files from Hugging Face.",
    )
    p.add_argument("--resume", action="store_true", help="Resume an interrupted replay or closed stage")
    p.add_argument("--use-fa4", action="store_true", help="Use FA4 in the Thor policy, fitting and evaluation")
    p.add_argument("--render-all", action="store_true", help="Render even the unused intermediate camera frames")
    p.add_argument(
        "--policy-launcher",
        default=os.getenv("PI05_LITE_LAUNCHER"),
        help="Optional executable that runs a Python command in the GPU environment",
    )
    p.add_argument(
        "--reference",
        choices=("openpi", "teacher"),
        default="openpi",
        help="Use independent OpenPI for the reported accuracy, or the in-tree FP32 teacher for a check",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--openpi-python", help="Separate interpreter with the OpenPI PyTorch dependencies")
    group.add_argument("--openpi-launcher", help="Executable that runs a Python command in the OpenPI environment")
    p.add_argument(
        "--tokenizer",
        default=os.getenv("FLASH_RT_PALIGEMMA_TOKENIZER"),
        help="PaliGemma tokenizer path in the inference and reference environments",
    )
    p.add_argument("--dry-run", action="store_true", help="Show commands without running them or creating files")
    a = p.parse_args(argv)
    if a.dataset is not None and a.stage not in ("all", "cal"):
        p.error("use --dataset with --stage cal or the full run")
    if a.stage not in ("cal", "report") and not a.checkpoint:
        p.error("pass --checkpoint for this stage")
    if a.jobs < 1:
        p.error("--jobs must be positive")
    if a.resume and a.stage not in ("replay", "closed"):
        p.error("use --resume with --stage replay or closed")
    if a.reference == "teacher" and (a.stage == "reference" or a.openpi_python or a.openpi_launcher):
        p.error("the in-tree teacher needs no separate reference stage or OpenPI environment")
    if a.stage not in ("cal", "report") and not a.tokenizer:
        p.error("set FLASH_RT_PALIGEMMA_TOKENIZER or pass --tokenizer")
    return a


def commands(a):
    """Yield (stage, command) pairs. Paths stay relative across container mounts."""
    w = a.out
    data, model, fit = w / "recordings", w / "lite", w / "fit"
    ck = ["--checkpoint", a.checkpoint]
    attention = ["--use-fa4"] if a.use_fa4 else []
    runtime = [*ck, "--jobs", str(a.jobs), *attention]
    if a.render_all:
        runtime.append("--render-all")
    if a.resume:
        runtime.append("--resume")
    if a.policy_launcher:
        runtime.extend(["--policy-launcher", a.policy_launcher])
    gpu = [a.policy_launcher, "python"] if a.policy_launcher else [sys.executable]
    op = [a.openpi_launcher, "python"] if a.openpi_launcher else [a.openpi_python] if a.openpi_python else gpu
    for stage in STAGES if a.stage == "all" else [a.stage]:
        if stage == "check":
            script = "tools/pi05_lite_fit/check.py"
            yield "simulator", [a.sim_python, script, "simulator"]
            yield stage, [*gpu, script, "policy", *ck, "--tokenizer", a.tokenizer, *attention]
            if a.reference == "openpi":
                yield stage, [*op, script, "openpi", *ck, "--tokenizer", a.tokenizer]
        elif stage == "cal":
            source = ["--dataset", a.dataset] if a.dataset is not None else ["--download"]
            yield stage, [sys.executable, "-u", "tools/prepare_pi05_lite_demos.py", *source, "--out", data]
        elif stage == "replay":
            yield (
                stage,
                [a.sim_python, "-u", "tools/pi05_lite_fit/collect.py", *runtime, "--split", stage, "--out", data],
            )
        elif stage == "fit":
            inputs = [*ck, "--observations", data / "observations.npz"]
            yield (
                stage,
                [
                    *gpu,
                    "-u",
                    "tools/pi05_lite_teacher.py",
                    *inputs,
                    "--out",
                    fit / "teacher",
                    "--count",
                    "640",
                    "--probes",
                    "3",
                ],
            )
            yield (
                stage,
                [
                    *gpu,
                    "-u",
                    "tools/fit_pi05_selector.py",
                    *attention,
                    *inputs,
                    "--out",
                    fit / "select",
                    "--sensitivity",
                    fit / "teacher/sensitivity.npz",
                    "--frames",
                    "256",
                ],
            )
            yield (
                stage,
                [
                    *gpu,
                    "-u",
                    "tools/fit_pi05_lite.py",
                    *attention,
                    *ck,
                    "--rows",
                    fit / "select/rows.pt",
                    "--frames",
                    fit / "select/frames.pt",
                    "--out",
                    model / "lite.pt",
                    "--limit",
                    "192",
                    "--max-rows",
                    "16384",
                    "--target",
                    "fp32",
                    "--ridge",
                    "0.03",
                    "0.3",
                    "2.0",
                ],
            )
            yield (
                stage,
                [
                    *gpu,
                    "-u",
                    "tools/fit_pi05_lite_heads.py",
                    *attention,
                    *inputs,
                    "--teacher",
                    fit / "teacher",
                    "--store",
                    model / "lite.pt",
                    "--out",
                    model / "heads",
                ],
            )
        elif stage == "reference" and a.reference == "openpi":
            yield (
                stage,
                [
                    *op,
                    "-u",
                    "tools/pi05_lite_fit/reference.py",
                    *ck,
                    "--observations",
                    data / "replay.npz",
                    "--tokenizer",
                    a.tokenizer,
                    "--output",
                    w / "openpi.npz",
                ],
            )
        elif stage == "evaluate":
            target = ["--reference-file", w / "openpi.npz"] if a.reference == "openpi" else []
            yield (
                stage,
                [
                    *gpu,
                    "-u",
                    "tools/pi05_lite_fit/evaluate.py",
                    *ck,
                    "--lite-dir",
                    model,
                    "--observations",
                    data / "replay.npz",
                    *target,
                    "--out",
                    w / "eval",
                ],
            )
        elif stage == "closed":
            yield (
                stage,
                [
                    a.sim_python,
                    "-u",
                    "tools/pi05_lite_fit/closed_loop.py",
                    *runtime,
                    "--lite-dir",
                    model,
                    "--out",
                    w / "closed",
                ],
            )
        elif stage == "report":
            yield stage, [sys.executable, "tools/pi05_lite_fit/report.py", "--out", w]


def environment(a, simulation):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(HERE.parent), env.get("PYTHONPATH"))))
    if a.tokenizer:
        env["FLASH_RT_PALIGEMMA_TOKENIZER"] = a.tokenizer
    if simulation:
        env["PI05_LITE_POLICY_PYTHON"] = sys.executable
        if a.libero_root:
            root = a.libero_root.resolve()
            for part in ("assets", "bddl_files", "init_files"):
                path = root / "libero/libero" / part
                if not path.is_dir():
                    raise FileNotFoundError(f"missing {path} in the LIBERO checkout")
            env["PYTHONPATH"] = str(root) + os.pathsep + env["PYTHONPATH"]
            # An explicit checkout takes precedence over the user's global LIBERO config.
            env["LIBERO_CONFIG_PATH"] = str(a.out.resolve() / ".libero")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LP_NUM_THREADS"):
            env[name] = "1"
        env.setdefault("MUJOCO_GL", "osmesa")
        env.setdefault("PYOPENGL_PLATFORM", env["MUJOCO_GL"])
    return env


def main(argv=None):
    a = parse_args(argv)
    if Path.cwd().resolve() != HERE.parent:
        raise SystemExit("run tools/reproduce_pi05_lite.py from the FlashRT root")
    if not a.dry_run and a.stage == "all" and a.out.exists() and any(a.out.iterdir()):
        raise SystemExit("choose an empty --out for a full run or specify --stage")
    for stage, cmd in commands(a):
        print(f"[{stage}] {shlex.join(list(map(str, cmd)))}", flush=True)
        if a.dry_run:
            continue
        if (a.out / "STOP").exists():
            raise SystemExit("STOP present in the output directory")
        a.out.mkdir(mode=0o700, parents=True, exist_ok=True)
        if stage == "fit":
            (a.out / "lite").mkdir(mode=0o700, exist_ok=True)
        env = environment(a, stage in ("simulator", "replay", "closed"))
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
