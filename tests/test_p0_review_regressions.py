"""Regression tests for P0 fixes identified in the deep review."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.energon.epathlib import EPath
from megatron.energon.flavors.jsonl import CrudeJsonlDatasetFactory
from megatron.energon.flavors.jsonl.ijsonl import IJsonlFile
from megatron.energon.flavors.jsonl.ijsonl_reader import IJsonlReader
from megatron.energon.global_handle_manager import _get_dataset_path
from megatron.energon.metadataset.metadataset_v2 import Subset
from megatron.energon.rng import WorkerRng
from megatron.energon.worker import WorkerConfig
from megatron.energon.wrappers.blend_dataset import BlendDataset
from megatron.energon.wrappers.buffer import SavableSampleBuffer
from megatron.energon.wrappers.packing_dataset import PackingDataset
from megatron.energon.wrappers.repeat_dataset import RepeatDataset
from megatron.energon.flavors.base_dataset import SavableDataset
from megatron.energon.wrappers.base import get_sample_restore_key


class _DummySample(dict):
    pass


class _ListSavableDataset(SavableDataset):
    def __init__(self, items, worker_config, path=None):
        super().__init__(worker_config=worker_config)
        self.items = list(items)
        self.path = path
        self.idx = 0
        self._savable_fields = ("idx",)

    def len_worker(self, worker_idx=None):
        return len(self.items)

    def reset_state_own(self):
        self.idx = 0

    def worker_has_samples(self):
        return len(self.items) > 0

    def can_restore_sample(self):
        return True

    def __iter__(self):
        while self.idx < len(self.items):
            val = self.items[self.idx]
            cur = self.idx
            self.idx += 1
            sample = _DummySample(val=val, __restore_key__=("List", cur))
            yield sample
        self.idx = 0

    def restore_sample(self, restore_key):
        _, cur = restore_key
        return _DummySample(val=self.items[cur], __restore_key__=("List", cur))

    def config(self):
        return {"type": "List", "path": self.path}


def _write_jsonl(path: Path, n: int, prefix: str = "x") -> EPath:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"text": f"{prefix}-{i}"}) + "\n")
    ep = EPath(str(path))
    CrudeJsonlDatasetFactory.prepare_dataset(ep)
    return ep


def test_get_dataset_path_resolves_jsonl_and_blend_resumes(tmp_path):
    p1 = _write_jsonl(tmp_path / "src_a.jsonl", 20, "a")
    p2 = _write_jsonl(tmp_path / "dir_b" / "part0.jsonl", 10, "b0")
    p3 = _write_jsonl(tmp_path / "dir_b" / "part1.jsonl", 10, "b1")
    wc = WorkerConfig(rank=0, world_size=1, num_workers=0)

    ds1 = CrudeJsonlDatasetFactory(p1, training=True, worker_config=wc).build(worker_rotation_offset=0)
    ds2 = CrudeJsonlDatasetFactory(
        EPath(str(tmp_path / "dir_b")), training=True, worker_config=wc
    ).build(worker_rotation_offset=0)
    ds_inline_1 = CrudeJsonlDatasetFactory([p2], training=True, worker_config=wc).build(
        worker_rotation_offset=0
    )
    ds_inline_2 = CrudeJsonlDatasetFactory([p2, p3], training=True, worker_config=wc).build(
        worker_rotation_offset=0
    )

    path1 = _get_dataset_path(ds1)
    path2 = _get_dataset_path(ds2)
    path_i1 = _get_dataset_path(ds_inline_1)
    path_i2 = _get_dataset_path(ds_inline_2)
    assert path1 is not None and "src_a.jsonl" in path1
    assert path2 is not None and "dir_b" in path2
    assert path_i1 is not None and path_i2 is not None and path_i1 != path_i2

    # Verify BlendDataset resume does NOT reset JSONL progress to sample 0.
    wc.worker_activate(sample_index=0)
    try:
        blend = BlendDataset((ds1, 0.5), (ds2, 0.5), worker_config=wc)
        it = iter(blend)
        first_batch = [next(it)["json"] for _ in range(10)]
        saved = blend.save_state()
        assert all(p is not None for p in saved["_dataset_paths"])

        ds1_b = CrudeJsonlDatasetFactory(p1, training=True, worker_config=wc).build(
            worker_rotation_offset=0
        )
        ds2_b = CrudeJsonlDatasetFactory(
            EPath(str(tmp_path / "dir_b")), training=True, worker_config=wc
        ).build(worker_rotation_offset=0)
        blend_b = BlendDataset((ds1_b, 0.5), (ds2_b, 0.5), worker_config=wc)
        blend_b.restore_state(saved)
        it_b = iter(blend_b)
        next_orig = [next(it)["json"] for _ in range(6)]
        next_resumed = [next(it_b)["json"] for _ in range(6)]
        assert next_resumed == next_orig
        assert next_resumed[0] != first_batch[0]
    finally:
        wc.worker_deactivate()


def test_blend_duplicate_paths_preserve_distinct_states():
    wc = WorkerConfig(rank=0, world_size=1, num_workers=0)
    d1 = _ListSavableDataset(list(range(10)), wc, path="/dup/source")
    d2 = _ListSavableDataset(list(range(100, 110)), wc, path="/dup/source")
    d1.idx = 3
    d2.idx = 7
    blend = BlendDataset((d1, 0.5), (d2, 0.5), worker_config=wc)
    saved = blend.save_state()

    d1_r = _ListSavableDataset(list(range(10)), wc, path="/dup/source")
    d2_r = _ListSavableDataset(list(range(100, 110)), wc, path="/dup/source")
    blend_r = BlendDataset((d1_r, 0.5), (d2_r, 0.5), worker_config=wc)
    blend_r.restore_state(saved)
    assert d1_r.idx == 3
    assert d2_r.idx == 7


def test_packing_dataset_restore_sample_with_sample_encoder():
    wc = WorkerConfig(rank=0, world_size=1, num_workers=0)
    base = _ListSavableDataset([10, 20, 30, 40], wc)

    def pre_packer(samples):
        return [samples[:2], samples[2:]]

    def sample_encoder(s):
        return _DummySample(val=s["val"] * 2, __restore_key__=s["__restore_key__"])

    def final_packer(pack):
        return _DummySample(vals=[s["val"] for s in pack], __restore_key__=())

    ds = PackingDataset(
        base,
        buffer_size=4,
        pre_packer=pre_packer,
        final_packer=final_packer,
        final_packer_stateless=True,
        sample_encoder=sample_encoder,
        sample_encoder_stateless=True,
        worker_config=wc,
    )
    wc.worker_activate(sample_index=0)
    try:
        first_pack = next(iter(ds))
        restored = ds.restore_sample(get_sample_restore_key(first_pack))
        assert restored["vals"] == first_pack["vals"]
    finally:
        wc.worker_deactivate()


def test_savable_sample_buffer_restore_state_clears_existing_items():
    wc = WorkerConfig(rank=0, world_size=1, num_workers=0)
    base = _ListSavableDataset([1, 2, 3], wc)
    buf = SavableSampleBuffer(base, worker_config=wc)
    buf.append(_DummySample(val=1, __restore_key__=("List", 0)))
    saved = buf.save_state()
    buf.append(_DummySample(val=2, __restore_key__=("List", 1)))
    buf.restore_state(saved)
    buf.worker_start()
    assert [s["val"] for s in buf.buffer] == [1]


def test_worker_rng_choice_idx_never_picks_zero_prob_when_rand_is_zero():
    wc = WorkerConfig(rank=0, world_size=1, num_workers=0)
    rng = WorkerRng(wc)
    probs = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    with patch("torch.rand", return_value=torch.tensor([0.0])):
        assert rng.choice_idx(probs) == 2
    with patch("torch.rand", return_value=torch.tensor([1.0])):
        assert rng.choice_idx(probs) == 2


def test_ijsonl_reader_str_key_bounds_list_and_close(tmp_path):
    ep = _write_jsonl(tmp_path / "mini.jsonl", 3, "m")
    reader = IJsonlReader(ep)
    try:
        assert json.loads(reader["0"]["json"])["text"] == "m-0"
        assert json.loads(reader[2]["json"])["text"] == "m-2"
        with pytest.raises(IndexError):
            _ = reader[3]
        with pytest.raises(IndexError):
            _ = reader[-1]
        listed = [k for k, _, _ in reader.list_all_samples()]
        assert listed == ["0", "1", "2"]
        parts = [k for k, _, _ in reader.list_all_sample_parts()]
        assert parts == ["0.json", "1.json", "2.json"]
    finally:
        reader.close()
        assert reader.ijsonl_file is None


def test_ijsonl_file_handles_short_reads_and_truncated_eof():
    class _ChunkedStream:
        def __init__(self, data: bytes, chunk: int = 3):
            self._data = data
            self._pos = 0
            self._chunk = chunk

        def tell(self):
            return self._pos

        def seek(self, pos):
            self._pos = pos

        def read(self, n):
            take = min(n, self._chunk, len(self._data) - self._pos)
            out = self._data[self._pos : self._pos + take]
            self._pos += take
            return out

        def close(self):
            pass

    payload = b'{"hello":"world"}\n'
    f = IJsonlFile(_ChunkedStream(payload, chunk=4))
    assert f.next(0, len(payload)) == payload

    f_trunc = IJsonlFile(_ChunkedStream(payload[:6], chunk=4))
    with pytest.raises(EOFError):
        f_trunc.next(0, len(payload))

    # Immediate 0-byte EOF on a sized read must also raise EOFError so IJsonlReader retries
    f_zero = IJsonlFile(_ChunkedStream(b"", chunk=4))
    with pytest.raises(EOFError):
        f_zero.next(0, len(payload))


def test_repeat_dataset_no_livelock_on_empty_and_resets_index_on_restart():
    wc = WorkerConfig(rank=0, world_size=1, num_workers=0)

    class _AlwaysEmpty(SavableDataset):
        def __init__(self):
            super().__init__(worker_config=wc)

        def len_worker(self, worker_idx=None):
            return 5

        def reset_state_own(self):
            pass

        def worker_has_samples(self):
            return True

        def __iter__(self):
            return iter(())

        def restore_sample(self, restore_key):
            raise NotImplementedError

        def config(self):
            return {"type": "Empty"}

    rep = RepeatDataset(_AlwaysEmpty(), repeats=None, worker_config=wc)
    assert list(rep) == []

    # Fractional repeats < 1 with restart=True after restoring past stop_after
    base = _ListSavableDataset(list(range(10)), wc)
    rep_frac = RepeatDataset(base, repeats=0.4, restart=True, worker_config=wc)
    rep_frac._index = 4  # restored right at stop_after
    assert list(rep_frac) == []  # finishes current pass cleanly
    # Next epoch must yield 4 samples, not 0 forever.
    assert len(list(rep_frac)) == 4


def test_subset_percentage_to_end():
    sub = Subset(range=("25%", "end")).as_dataset_subset()
    assert sub.range == (0.25, 1.0)
    assert sub.absolute_range is None


def test_epath_s3_glob_does_not_match_sibling_prefix():
    from pathlib import PurePosixPath

    p = EPath.__new__(EPath)
    p.internal_path = PurePosixPath("/data/train")
    p.profile = "s3"
    seen_prefixes = []

    def _list_rec(prefix):
        seen_prefixes.append(prefix)
        return [
            SimpleNamespace(key="data/train/a.jsonl"),
            SimpleNamespace(key="data/train_v2/b.jsonl"),
        ]

    p.fs = SimpleNamespace(glob=lambda pat: [], list_recursive=_list_rec, list=lambda prefix: [])
    with patch.object(EPath, "is_local", return_value=False):
        results = list(p.glob("*.jsonl"))
    assert seen_prefixes == ["data/train/"]
    assert len(results) == 1
    assert str(results[0].internal_path) == "/data/train/a.jsonl"


def test_jsonl_shards_validation_subset_len_and_subflavors_copy(tmp_path):
    from megatron.energon.flavors.jsonl.crude_jsonl_dataset import DefaultCrudeJsonlDatasetFactory
    from megatron.energon.flavors.jsonl.ijsonl import IJsonlIndexReader
    from megatron.energon.flavors.jsonl.jsonl_shards import item_path, resolve_jsonl_shards
    from megatron.energon.metadataset.loader_interface import DatasetSubset
    from megatron.energon.metadataset.metadataset_v2 import MetadatasetBlend

    # item_path rejects missing 'path' and unsupported extra keys (e.g. subflavors)
    with pytest.raises(ValueError, match="missing required key 'path'"):
        item_path({"tag": "foo"})
    with pytest.raises(ValueError, match="Unsupported key"):
        item_path({"path": "a.jsonl", "subflavors": {"enable_thinking": False}})
    assert item_path({"path": "a.jsonl", "tag": "ok"}) == "a.jsonl"

    # resolve_jsonl_shards rejects an empty/missing dir in an inline list
    p1 = _write_jsonl(tmp_path / "good.jsonl", 10, "g")
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="resolved to 0"):
        resolve_jsonl_shards([p1, EPath(str(empty_dir))])

    # CrudeJsonlDatasetFactory.__len__ respects subset
    wc = WorkerConfig(rank=0, world_size=1, num_workers=0)
    fac = DefaultCrudeJsonlDatasetFactory(
        p1,
        training=True,
        worker_config=wc,
        subset=DatasetSubset(range=(0.0, 0.3)),
        subflavors={"enable_thinking": False},
    )
    assert len(fac) == 3

    # subflavors dict is copied per sample (no cross-sample mutation leak)
    ds = fac.build(worker_rotation_offset=0)
    wc.worker_activate(sample_index=0)
    try:
        it = iter(ds)
        s0 = next(it)
        s0["__subflavors__"]["mutated"] = True
        s1 = next(it)
        assert "mutated" not in s1["__subflavors__"]
    finally:
        wc.worker_deactivate()

    # Corrupt .jsonl.idx (not multiple of 8) rejected cleanly
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\n', encoding="utf-8")
    bad_idx = tmp_path / "bad.jsonl.idx"
    bad_idx.write_bytes(b"12345")
    with pytest.raises(ValueError, match="Corrupted JSONL index"):
        IJsonlIndexReader(EPath(str(bad)))

    # Empty MetadatasetBlend rejected cleanly instead of ZeroDivisionError
    with pytest.raises(ValueError, match="cannot be empty"):
        MetadatasetBlend(blend=[]).get_datasets(training=True, split_part="train", worker_config=wc)
