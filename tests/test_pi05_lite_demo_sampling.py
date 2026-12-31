"""The training demonstrations must stay balanced even when fitting uses a prefix."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def sampler(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import prepare_pi05_lite_demos as s

    return s


def test_deterministic_sampling_and_prefix_balance(sampler):
    episodes = [{"episode_index": i, "tasks": [str(i % 40)], "length": 80 + i % 120} for i in range(1693)]
    tasks = {str(i): i for i in range(40)}
    rows, spare, tune = sampler.plan(episodes, tasks)
    assert (rows, spare, tune) == sampler.plan(episodes, tasks)
    assert len(set(spare)) == len(set(tune)) == 40
    assert len(rows) == len({r["index"] for r in rows}) == 800
    assert Counter(r["episode"] for r in rows) == {ep: 4 for ep in {r["episode"] for r in rows}}
    assert not {r["episode"] for r in rows} & (set(spare) | sampler.FIXTURE_EPISODES)
    assert not set(spare) & sampler.FIXTURE_EPISODES
    for task in range(40):
        selected = [r for r in rows if r["task"] == task]
        assert sorted(r["bin"] for r in selected) == list(range(20))
        ids = {r["episode"] for r in selected}
        assert len(ids) == 5 and tune[task] in ids
        for i in ids:
            assert {r["bin"] // 5 for r in selected if r["episode"] == i} == set(range(4))
    for n, (fit, tune_count) in ((192, (152, 40)), (256, (210, 46)), (640, (520, 120)), (800, (640, 160))):
        prefix = rows[:n]
        assert Counter(r["fold"] for r in prefix) == {"fit": fit, "tune": tune_count}
        assert Counter(r["suite"] for r in prefix) == dict.fromkeys(sampler.SUITES, n // 4)
        counts = Counter(r["task"] for r in prefix)
        assert len(counts) == 40 and max(counts.values()) - min(counts.values()) <= 1
        for task in range(40):
            group = [r for r in prefix if r["task"] == task]
            assert {r["fold"] for r in group} == {"fit", "tune"}
            assert {r["sample"] % 2 for r in group} == {0, 1}


def test_decoder_keeps_camera_order_and_rejects_bad_indices(sampler, tmp_path):
    import io

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    image = pytest.importorskip("PIL.Image")

    def frame(value):
        stream = io.BytesIO()
        image.new("RGB", (256, 256), (value, 0, 0)).save(stream, format="PNG")
        return {"bytes": stream.getvalue()}

    path = tmp_path / "demo.parquet"
    pq.write_table(pa.table(dict(image=[frame(11)], wrist_image=[frame(35)], state=[[0.] * 8],
                                 index=[99], frame_index=[0], episode_index=[1], task_index=[2])), path)
    info = {"data_path": path.name, "chunks_size": 1000}
    row = dict(index=99, episode=1, frame=0, frames=1, task=2, sample=0, prompt="test")
    data = sampler.read_frames(lambda name: tmp_path / name, info, [row])
    assert data["images"].shape == (1, 2, 224, 224, 3)
    np.testing.assert_array_equal(data["images"][0, :, 0, 0, 0], [11, 35])
    with pytest.raises(ValueError, match="wrong observation"):
        sampler.read_frames(lambda name: tmp_path / name, info, [dict(row, index=98)])


@pytest.mark.parametrize("name", ["observations.json", "observations.npz", "sample-index.csv"])
def test_prepare_refuses_overwrite_before_fetch(sampler, tmp_path, name):
    existing = tmp_path / name
    existing.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        sampler.build(lambda _: pytest.fail("fetched data before checking destination"), tmp_path)
    assert existing.read_bytes() == b"original"


def test_direct_fit_requires_training_manifest_and_matching_index(sampler, tmp_path):
    from pi05_lite_fit.inputs import load_train

    path = tmp_path / "observations.npz"
    meta, index = path.with_suffix(".json"), tmp_path / "sample-index.csv"
    np.savez(path, query=np.arange(796))
    with pytest.raises(FileNotFoundError, match="observations.json"):
        load_train(path)
    for legacy in ({}, {"split": "cal", "sampler": "pi05-lite-collection-v1"}, {"split": "train"}):
        meta.write_text(json.dumps(legacy))
        with pytest.raises(ValueError, match="training demonstration manifest"):
            load_train(path)
    info = {"split": "train", "sampler": sampler.TRAIN_SAMPLER, "sample_index_sha256": "stale"}
    meta.write_text(json.dumps(info))
    with pytest.raises(FileNotFoundError, match="sample-index.csv"):
        load_train(path)
    index.write_text("changed")
    with pytest.raises(ValueError, match="sample index"):
        load_train(path)
