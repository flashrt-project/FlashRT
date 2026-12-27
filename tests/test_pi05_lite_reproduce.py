"""Check the complete Lite recipe and its input contracts without CUDA or LIBERO."""

import hashlib
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def recipe(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root / "tools"))
    monkeypatch.delenv("PI05_LITE_LAUNCHER", raising=False)
    monkeypatch.delenv("FLASH_RT_PALIGEMMA_TOKENIZER", raising=False)
    import reproduce_pi05_lite

    return reproduce_pi05_lite


def _args(path):
    return ["--checkpoint", "ck", "--tokenizer", "tokenizer.model", "--out", str(path)]


def test_full_pipeline_commands_use_only_fresh_inputs(recipe, tmp_path):
    dest = tmp_path / "new directory"
    a = recipe.parse_args(_args(dest) + ["--sim-python", "sim", "--openpi-python", "reference", "--jobs", "3"])
    commands = [(stage, list(map(str, cmd))) for stage, cmd in recipe.commands(a)]
    assert [s for s, _ in commands] == [
        "simulator",
        "check",
        "check",
        "cal",
        "fit",
        "fit",
        "fit",
        "fit",
        "replay",
        "reference",
        "evaluate",
        "closed",
        "report",
    ]
    for stage, cmd in commands:
        assert next(Path(x) for x in cmd if x.endswith(".py")).is_file()
        if stage in ("cal", "replay", "closed"):
            assert cmd[0] == "sim" and cmd[cmd.index("--jobs") + 1] == "3"
        if stage in ("reference", "evaluate"):
            assert cmd[cmd.index("--observations") + 1] == str(dest / "recordings/replay.npz")
        if stage == "reference":
            assert cmd[0] == "reference"
        if stage == "evaluate":
            assert cmd[cmd.index("--reference-file") + 1] == str(dest / "openpi.npz")
        if stage == "fit":
            assert cmd[0] == sys.executable and not any("replay" in x for x in cmd)
            if "--observations" in cmd:
                assert cmd[cmd.index("--observations") + 1] == str(dest / "recordings/observations.npz")
    recipe.main(_args(dest) + ["--dry-run"])
    assert not dest.exists()


def test_teacher_check_does_not_claim_an_openpi_reference(recipe, tmp_path):
    a = recipe.parse_args(_args(tmp_path) + ["--reference", "teacher", "--policy-launcher", "./policy"])
    calls = list(recipe.commands(a))
    assert not any(stage == "reference" for stage, cmd in calls)
    for stage, cmd in calls:
        if stage in ("fit", "evaluate"):
            assert cmd[:2] == ["./policy", "python"]
            assert "--reference-file" not in cmd
        if stage in ("cal", "replay", "closed"):
            assert cmd[cmd.index("--policy-launcher") + 1] == "./policy"


def test_stage_guards(recipe, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        recipe.parse_args(["--checkpoint", "ck", "--out", str(tmp_path)])
    for flags in (["--jobs", "0"], ["--resume"], ["--stage", "reference", "--reference", "teacher"]):
        with pytest.raises(SystemExit):
            recipe.parse_args(_args(tmp_path) + flags)
    (tmp_path / "existing").touch()
    with pytest.raises(SystemExit, match="empty"):
        recipe.main(_args(tmp_path))
    with pytest.raises(FileNotFoundError, match="LIBERO"):
        recipe.environment(recipe.parse_args(_args(tmp_path) + ["--libero-root", str(tmp_path)]), True)
    attempted = []
    monkeypatch.setattr(recipe.subprocess, "run", lambda cmd, **options: attempted.append((cmd, options)))
    recipe.main(_args(tmp_path) + ["--stage", "closed", "--resume"])
    ((cmd, opts),) = attempted
    assert "--resume" in cmd and opts["check"]
    assert opts["env"]["PI05_LITE_POLICY_PYTHON"] == sys.executable


def test_reject_stale_collection_provenance(recipe, tmp_path):
    from pi05_lite_fit.inputs import check_recording
    from pi05_lite_fit.rollout import encoded

    path = tmp_path / "cal.npz"
    record = {"policy": {"checkpoint": "ck", "normalization": "norm"}}
    sig = hashlib.sha256(encoded(record)).hexdigest()
    data = {"split": "cal", "sha256": "cal", "signature": sig, "runtime": dict(record, signature=sig)}
    meta = path.with_suffix(".json")
    meta.write_text(json.dumps(data))
    hashes = {"archive_hash": "cal", "checkpoint_hash": "ck", "norm_hash": "norm"}
    check_recording(path, "cal", **hashes)
    for field in hashes:
        with pytest.raises(ValueError):
            check_recording(path, "cal", **{**hashes, field: "changed"})
    with pytest.raises(ValueError):
        check_recording(path, "replay", **hashes)
    data["runtime"]["policy"]["checkpoint"] = "other"
    meta.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="metadata"):
        check_recording(path, "cal", **hashes)
