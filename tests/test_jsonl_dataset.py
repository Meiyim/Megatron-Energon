# Copyright (c) 2025, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSD-3-Clause

"""This module defines tests for meta datasets."""

import gc
import json
import logging
import random
import sys
import tempfile
import unittest
import warnings
from collections import Counter
from pathlib import Path
from typing import Iterable

import torch
from click.testing import CliRunner

from megatron.energon import (
    Cooker,
    CrudeSample,
    DefaultTaskEncoder,
    Sample,
    WorkerConfig,
    basic_sample_keys,
    edataclass,
    get_loader,
    get_train_dataset,
    stateless,
)
from megatron.energon.tools.prepare import command as prepare_command
from tests.epath_s3_emulator import setup_s3_emulator

# Speed up tests significantly by reducing the torch status check interval for broken worker shutdown
try:
    torch.utils.data._utils.worker.MP_STATUS_CHECK_INTERVAL = 0.1
    torch.utils.data._utils.MP_STATUS_CHECK_INTERVAL = 0.1
except AttributeError:
    pass


@edataclass
class TextSample(Sample):
    idx: int
    text: str


@stateless()
def cook_text(sample: CrudeSample) -> TextSample:
    return TextSample(
        **basic_sample_keys(sample), idx=sample["json"]["idx"], text=sample["json"]["txt"]
    )


class SimpleCookingTaskEncoder(DefaultTaskEncoder):
    cookers = [Cooker(cook=cook_text)]


class TestJsonlDataset(unittest.TestCase):
    # Set up the test fixture
    def setUp(self):
        random.seed(42)

        logging.basicConfig(stream=sys.stderr, level=logging.INFO)
        warnings.simplefilter("ignore", ResourceWarning)

        # Create a temporary directory
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temp_dir.name)
        # self.dataset_path = Path("./test_dataset")

        self.dataset_path.mkdir(exist_ok=True, parents=True)

        # Create a small dummy datasets
        self.create_text_test_dataset(self.dataset_path / "ds1.jsonl", range(55), range(55))
        self.create_text_test_dataset(
            self.dataset_path / "ds2.jsonl", range(100, 155), range(100, 155)
        )
        self.create_text_test_dataset(self.dataset_path / "ds3.jsonl", range(200, 255), range(55))

        self.mds_all_path = self.dataset_path / "metadataset_all.yaml"
        with open(self.mds_all_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: MetadatasetV2",
                        "splits:",
                        "  train:",
                        "    blend:",
                        "      - path: ds1.jsonl",
                        "        subflavors:",
                        "          ds: ds1",
                        "      - path: ds2.jsonl",
                        "        subflavors:",
                        "          ds: ds2",
                        "      - path: ds3.jsonl",
                        "        subflavors:",
                        "          ds: ds3",
                    ]
                )
            )

    def tearDown(self):
        # Remove all temporary files
        gc.collect()
        self.temp_dir.cleanup()

    @staticmethod
    def create_text_test_dataset(
        path: Path, txt_range: Iterable[int], key_range: Iterable[int], prefix: str = ""
    ):
        """Creates a small dummy test dataset for testing purposes."""

        # Write jsonl file
        with open(path, "w") as wf:
            for key, txt in zip(key_range, txt_range):
                # Write JSON entries to the file, one per line.
                wf.write(json.dumps({"idx": key, "txt": f"{prefix}{txt}"}) + "\n")

        from megatron.energon.flavors import CrudeJsonlDatasetFactory

        CrudeJsonlDatasetFactory.prepare_dataset(path)

    def test_dataset(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=0,
            seed_offset=42,
        )

        # Train mode dataset
        train_dataset = get_train_dataset(
            self.dataset_path / "ds1.jsonl",
            worker_config=worker_config,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
        )
        print(len(train_dataset))
        assert len(train_dataset) == 55, f"Expected 55 samples, got {len(train_dataset)}"

        train_loader1 = get_loader(train_dataset)

        train_order1 = [
            text for idx, data in zip(range(55 * 10), train_loader1) for text in data.text
        ]
        print(train_order1[:10])
        print(Counter(train_order1))
        assert len(Counter(train_order1)) == 55
        assert all(v == 10 for v in Counter(train_order1).values())

    def test_metadataset_all(self):
        torch.manual_seed(42)
        worker_config = WorkerConfig(
            rank=0,
            world_size=1,
            num_workers=2,
            seed_offset=42,
        )

        # Train mode dataset
        train_dataset = get_train_dataset(
            self.mds_all_path,
            worker_config=worker_config,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
        )
        print(len(train_dataset))
        assert len(train_dataset) == 55 * 3, f"Expected 55 * 3 samples, got {len(train_dataset)}"

        train_loader1 = get_loader(train_dataset)

        train_order1 = [
            text for idx, data in zip(range(55 * 10), train_loader1) for text in data.text
        ]
        print(train_order1[:10])
        print(Counter(train_order1))
        assert len(Counter(train_order1)) == 55 * 3
        assert all(2 <= v <= 5 for v in Counter(train_order1).values())

    def test_metadataset_multirank(self):
        torch.manual_seed(42)

        sample_counts = Counter()
        expected_lens = [19, 19, 17]

        for cur_rank in range(3):
            worker_config = WorkerConfig(
                rank=cur_rank,
                world_size=3,
                num_workers=5,
                seed_offset=42,
            )

            # Train mode dataset
            train_dataset = get_train_dataset(
                self.dataset_path / "ds1.jsonl",
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            print(len(train_dataset))
            assert len(train_dataset) == expected_lens[cur_rank], (
                f"Expected {expected_lens[cur_rank]} samples, got {len(train_dataset)}"
            )

            train_loader1 = get_loader(train_dataset)

            for data in train_loader1:
                sample_counts[int(data.text[0])] += 1

        for i in range(55):
            assert sample_counts[i] == 1, (
                f"Sample {i} should have been seen exactly once, but was seen {sample_counts[i]} times."
            )

    def test_jsonl_directory_as_one_dataset(self):
        """A directory of *.jsonl shards loads as one dataset (one logical source)."""
        torch.manual_seed(42)
        srcdir = self.dataset_path / "srcdir"
        srcdir.mkdir()
        self.create_text_test_dataset(srcdir / "part-00000.jsonl", range(0, 30), range(0, 30))
        self.create_text_test_dataset(srcdir / "part-00001.jsonl", range(100, 130), range(100, 130))
        self.create_text_test_dataset(srcdir / "part-00002.jsonl", range(200, 230), range(200, 230))
        expected = set(range(0, 30)) | set(range(100, 130)) | set(range(200, 230))

        worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42)
        train_dataset = get_train_dataset(
            srcdir,
            worker_config=worker_config,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=None,
            task_encoder=SimpleCookingTaskEncoder(),
            repeat=False,
        )
        assert len(train_dataset) == 90, f"Expected 90 samples, got {len(train_dataset)}"
        seen = Counter(int(i) for data in get_loader(train_dataset) for i in data.idx)
        assert set(seen) == expected, "directory must yield exactly the union of its shards"
        assert all(v == 1 for v in seen.values()), "each sample exactly once per epoch"

    def test_jsonl_directory_multirank(self):
        """3-way rank split over a jsonl directory covers every sample exactly once."""
        torch.manual_seed(42)
        srcdir = self.dataset_path / "srcdir_mr"
        srcdir.mkdir()
        self.create_text_test_dataset(srcdir / "part-00000.jsonl", range(0, 30), range(0, 30))
        self.create_text_test_dataset(srcdir / "part-00001.jsonl", range(100, 130), range(100, 130))
        self.create_text_test_dataset(srcdir / "part-00002.jsonl", range(200, 230), range(200, 230))
        expected = set(range(0, 30)) | set(range(100, 130)) | set(range(200, 230))

        seen = Counter()
        for cur_rank in range(3):
            worker_config = WorkerConfig(
                rank=cur_rank, world_size=3, num_workers=2, seed_offset=42
            )
            train_dataset = get_train_dataset(
                srcdir,
                worker_config=worker_config,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            for data in get_loader(train_dataset):
                for i in data.idx:
                    seen[int(i)] += 1
        assert set(seen) == expected and all(v == 1 for v in seen.values()), (
            f"multirank split wrong: {Counter(seen.values())}"
        )

    def test_jsonl_shard_order_is_relpath_sorted(self):
        """Shards sort by relative path, not basename — same-named parts in two
        subdirs keep a stable, cross-run order (else the global index drifts)."""
        from megatron.energon.epathlib import EPath
        from megatron.energon.flavors.jsonl.jsonl_shards import list_jsonl_shards

        root = self.dataset_path / "collide"
        (root / "a").mkdir(parents=True)
        (root / "b").mkdir(parents=True)
        # Same basename in two subdirs — basename sort would tie.
        self.create_text_test_dataset(root / "a" / "part-00000.jsonl", range(0, 5), range(0, 5))
        self.create_text_test_dataset(root / "b" / "part-00000.jsonl", range(5, 10), range(5, 10))
        shards = list_jsonl_shards(EPath(str(root)))
        rels = [str(p.relative_to(EPath(str(root)))) for p in shards]
        assert rels == ["a/part-00000.jsonl", "b/part-00000.jsonl"], rels

    def test_jsonl_directory_build_is_reproducible(self):
        """Two builds of the same directory (same seed) yield the identical global
        order — guards the shard enumeration + cumsum mapping against drift."""
        torch.manual_seed(42)
        srcdir = self.dataset_path / "srcdir_repro"
        srcdir.mkdir()
        self.create_text_test_dataset(srcdir / "part-00000.jsonl", range(0, 20), range(0, 20))
        self.create_text_test_dataset(srcdir / "part-00001.jsonl", range(100, 120), range(100, 120))

        def one_pass():
            wc = WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42)
            ds = get_train_dataset(
                srcdir,
                worker_config=wc,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            return [int(i) for data in get_loader(ds) for i in data.idx]

        order1 = one_pass()
        order2 = one_pass()
        assert order1 == order2, "same directory + seed must give identical global order"
        assert sorted(order1) == sorted(
            set(range(0, 20)) | set(range(100, 120))
        ), "all samples present exactly once"

    def test_multi_jsonl_reader_cumsum_bisect_boundary(self):
        """ShardInfosIJsonlReader: global idx → (shard, local) at shard edges and
        across a synthetic count=0 shard (energon's prepare rejects an empty file,
        so this is the only way the boundary can be exercised)."""
        import json as _json

        from megatron.energon.epathlib import EPath
        from megatron.energon.flavors.jsonl.ijsonl_reader import ShardInfosIJsonlReader
        from megatron.energon.flavors.webdataset.structs import ShardInfo

        a = self.dataset_path / "a.jsonl"
        c = self.dataset_path / "c.jsonl"
        self.create_text_test_dataset(a, range(0, 20), range(0, 20))
        self.create_text_test_dataset(c, range(100, 120), range(100, 120))
        shards = [
            ShardInfo(name="a.jsonl", path=EPath(str(a)), count=20),
            ShardInfo(name="empty.jsonl", path=EPath(str(a)), count=0),  # count=0 in the middle
            ShardInfo(name="c.jsonl", path=EPath(str(c)), count=20),
        ]
        reader = ShardInfosIJsonlReader(EPath(str(self.dataset_path)), shards, index_cache_size=4)
        assert len(reader) == 40

        def probe(global_idx):
            s = reader[global_idx]
            # restore_key carries the GLOBAL index so savable restore re-addresses
            # the same sample (same contract as webdataset's ShardInfosITarReader).
            assert s["__restore_key__"] == ("Webdataset", global_idx), s["__restore_key__"]
            return _json.loads(s["json"])["idx"], s["__shard__"], s["__key__"]

        # shard a: globals 0..19 -> local 0..19
        assert probe(0) == (0, "a.jsonl", "0")
        assert probe(19) == (19, "a.jsonl", "19")
        # the count=0 shard is skipped: global 20 is the first sample of shard c
        assert probe(20) == (100, "c.jsonl", "20")
        assert probe(39) == (119, "c.jsonl", "39")
        with self.assertRaises(IndexError):
            reader[40]
        reader.close()

    def test_jsonl_directory_s3(self):
        """A directory of jsonl shards on object storage (msc://) loads as one dataset."""
        torch.manual_seed(42)
        srcdir = self.dataset_path / "srcdir_s3"
        srcdir.mkdir()
        self.create_text_test_dataset(srcdir / "part-00000.jsonl", range(0, 30), range(0, 30))
        self.create_text_test_dataset(srcdir / "part-00001.jsonl", range(100, 130), range(100, 130))
        self.create_text_test_dataset(srcdir / "part-00002.jsonl", range(200, 230), range(200, 230))
        expected = set(range(0, 30)) | set(range(100, 130)) | set(range(200, 230))

        from megatron.energon.epathlib import EPath
        from megatron.energon.flavors.webdataset.metadata import (
            EnergonDatasetType,
            get_dataset_type,
        )

        with setup_s3_emulator(profile_name="s3test_jsonl_dir") as emu:
            emu.add_file(srcdir, "test/srcdir")  # uploads the *.jsonl + their .jsonl.idx
            remote = EPath("msc://s3test_jsonl_dir/test/srcdir")

            assert get_dataset_type(remote) == EnergonDatasetType.JSONL, (
                "a msc:// directory of *.jsonl must be detected as JSONL"
            )

            train_dataset = get_train_dataset(
                remote,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42),
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            assert len(train_dataset) == 90, f"Expected 90, got {len(train_dataset)}"
            seen = Counter(int(i) for data in get_loader(train_dataset) for i in data.idx)
            assert set(seen) == expected and all(v == 1 for v in seen.values())

    def test_s3(self):
        # Create a joined dataset configuration
        mixed_mds_path = self.dataset_path / "metadataset_mixed.yaml"
        with open(mixed_mds_path, "w") as f:
            f.write(
                "\n".join(
                    [
                        "__module__: megatron.energon",
                        "__class__: MetadatasetV2",
                        "splits:",
                        "  train:",
                        "    path: msc://s3test_jsonl_dataset/test/dataset/metadataset_all.yaml",
                    ]
                )
            )

        with setup_s3_emulator(profile_name="s3test_jsonl_dataset") as emu:
            # Upload the dataset to the S3 emulator
            # EPath(self.dataset_path).copy(EPath("msc://s3/test/dataset"))
            emu.add_file(self.dataset_path, "test/dataset")

            train_dataset = get_loader(
                get_train_dataset(
                    mixed_mds_path,
                    worker_config=WorkerConfig(
                        rank=0,
                        world_size=1,
                        num_workers=2,
                    ),
                    batch_size=1,
                    shuffle_buffer_size=10,
                    max_samples_per_sequence=None,
                    virtual_epoch_length=55 * 10,
                    task_encoder=SimpleCookingTaskEncoder(),
                )
            )

            data = list(enumerate(train_dataset))
            assert len(data) == 55 * 10, len(data)
            cnt = Counter(t for _, entry in data for t in entry.text)
            assert len(cnt) == 55 * 3
            assert all(2 <= v <= 5 for v in cnt.values())

    def test_remote_reader_preserves_identity(self):
        """Regression: reading a remote (msc://) jsonl must use the remote path and the
        remote .jsonl.idx directly via seek()+read(size). It must NOT stage the whole
        file into a per-reader local temp copy, which would (a) break .idx addressing
        (the tmp .jsonl.idx is never created) and (b) corrupt SourceInfo/__shard__
        identity by replacing the msc:// path with a random /tmp name."""
        from megatron.energon.cache.file_store import JsonlFileStore
        from megatron.energon.epathlib import EPath

        with setup_s3_emulator(profile_name="s3test_jsonl_reader") as emu:
            emu.add_file(self.dataset_path, "test/dataset")
            remote_path = EPath("msc://s3test_jsonl_reader/test/dataset/ds1.jsonl")

            reader = JsonlFileStore(remote_path)
            try:
                # Index lookup over the remote .jsonl.idx must work.
                assert len(reader) == 55, f"Expected 55, got {len(reader)}"
                # The reader must keep the original remote path (no local /tmp staging).
                assert str(reader.jsonl_path).startswith("msc://"), reader.jsonl_path
                # Random access uses seek(offset)+read(size); identity must be preserved.
                sample = reader[0]
                assert sample is not None
                src = sample["__sources__"][0]
                assert src.dataset_path.startswith("msc://"), src.dataset_path
                assert sample["__shard__"] == "ds1.jsonl", sample["__shard__"]
            finally:
                reader.close()

    def test_remote_prepare_writes_idx_to_source_path(self):
        """Regression: preparing a remote (msc://) jsonl must download it locally for the
        readline()-based index scan (the >512MB RemoteFileReader lacks readline()), yet
        write the resulting .jsonl.idx back to the ORIGINAL remote path -- not to the
        random /tmp copy. After preparation, indexed reads over the remote path must work
        and preserve the remote identity."""
        from megatron.energon.cache.file_store import JsonlFileStore
        from megatron.energon.epathlib import EPath
        from megatron.energon.flavors.jsonl.jsonl_prepare import JsonlPreparator

        # A raw jsonl with NO .idx yet (do not run prepare locally).
        raw_path = self.dataset_path / "remote_prep.jsonl"
        with open(raw_path, "w") as f:
            for i in range(30):
                f.write(json.dumps({"idx": i, "txt": f"{i}"}) + "\n")

        with setup_s3_emulator(profile_name="s3test_remote_prepare") as emu:
            # Upload only the raw jsonl (bucket "test", key "prep/remote_prep.jsonl").
            emu.add_file(raw_path, "test/prep/remote_prep.jsonl")
            assert "prep/remote_prep.jsonl.idx" not in emu.list_objects("test")

            remote_path = EPath("msc://s3test_remote_prepare/test/prep/remote_prep.jsonl")

            # Prepare on the remote path: local copy for the scan, idx written remotely.
            count = JsonlPreparator.prepare_dataset(remote_path)
            assert count == 30, count

            # The .idx must land next to the original remote jsonl, not the temp copy.
            assert "prep/remote_prep.jsonl.idx" in emu.list_objects("test")

            # Indexed reads over the remote path must work and keep the remote identity.
            reader = JsonlFileStore(remote_path)
            try:
                assert len(reader) == 30, len(reader)
                sample = reader[7]
                assert sample is not None
                assert json.loads(sample["json"])["idx"] == 7, sample["json"]
                src = sample["__sources__"][0]
                assert src.dataset_path.startswith("msc://"), src.dataset_path
                assert sample["__shard__"] == "remote_prep.jsonl", sample["__shard__"]
            finally:
                reader.close()

    def test_prepare(self):
        print("Creating new dataset")
        with open(self.dataset_path / "ds_prep.jsonl", "w") as f:
            for i in range(10):
                f.write(json.dumps({"idx": i, "txt": f"{i}"}) + "\n\n")

        runner = CliRunner()
        result = runner.invoke(
            prepare_command,
            [str(self.dataset_path / "ds_prep.jsonl")],
            catch_exceptions=False,
        )
        print(result.stdout)
        assert result.exit_code == 0, "Prepare failed, see output"
        assert "Done" in result.stdout, "Prepare failed, see output"
        assert "Found 10 samples" in result.stdout, "Prepare failed, see output"
        assert (self.dataset_path / "ds_prep.jsonl.idx").exists()

        torch.manual_seed(42)

        # Train mode dataset
        train_loader = get_loader(
            get_train_dataset(
                self.dataset_path / "ds_prep.jsonl",
                worker_config=WorkerConfig(
                    rank=0,
                    world_size=1,
                    num_workers=0,
                    seed_offset=42,
                ),
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
            )
        )
        assert len(train_loader) == 10, f"Expected 10 samples, got {len(train_loader)}"

        train_order1 = [text for _, data in zip(range(50), train_loader) for text in data.text]
        print(train_order1[:10])
        print(Counter(train_order1))
        assert len(Counter(train_order1)) == 10
        assert all(v == 5 for v in Counter(train_order1).values())

    def test_multishard_stratified_per_file_distribution_and_resume(self):
        """Multi-file JSONL source partitions EACH file across all global workers:
        - small heterogeneous files spread evenly across every rank (no single-rank skew)
        - exact 1.0 epoch (union = all samples, each seen once)
        - world_size * num_workers invariance (4x2 == 2x4)
        - save_state / restore_state mid-epoch resumes bit-identically
        """
        from megatron.energon import get_savable_loader

        srcdir = self.dataset_path / "srcdir_stratified"
        srcdir.mkdir()
        self.create_text_test_dataset(srcdir / "00_big_a.jsonl", range(0, 100), range(0, 100))
        self.create_text_test_dataset(srcdir / "01_small_mid.jsonl", range(1000, 1012), range(1000, 1012))
        self.create_text_test_dataset(srcdir / "02_big_b.jsonl", range(2000, 2100), range(2000, 2100))
        expected = set(range(0, 100)) | set(range(1000, 1012)) | set(range(2000, 2100))

        seen_global = Counter()
        per_rank_small = {}
        for r in range(4):
            wc = WorkerConfig(rank=r, world_size=4, num_workers=2, seed_offset=42)
            ds = get_train_dataset(
                srcdir,
                worker_config=wc,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=10,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=False,
            )
            rank_ids = [int(i) for batch in get_loader(ds) for i in batch.idx]
            for idx in rank_ids:
                seen_global[idx] += 1
            per_rank_small[r] = [i for i in rank_ids if 1000 <= i < 1012]
            # Every rank must see samples from all 3 files (specifically 3 from 01_small_mid)
            assert len(per_rank_small[r]) == 3, f"rank {r} got {per_rank_small[r]}"
            assert any(0 <= i < 100 for i in rank_ids)
            assert any(2000 <= i < 2100 for i in rank_ids)

        assert set(seen_global) == expected
        assert all(v == 1 for v in seen_global.values())

        # world_size * num_workers invariance: (4, 2) global worker ranges == (2, 4)
        from megatron.energon.epathlib import EPath
        from megatron.energon.flavors.webdataset.sharder import Sharder
        from megatron.energon.flavors.webdataset.structs import ShardInfo

        shards = [
            ShardInfo(name="a", path=EPath(str(srcdir / "00_big_a.jsonl")), count=100),
            ShardInfo(name="b", path=EPath(str(srcdir / "01_small_mid.jsonl")), count=12),
            ShardInfo(name="c", path=EPath(str(srcdir / "02_big_b.jsonl")), count=100),
        ]
        gw_4x2 = [
            w
            for r in range(4)
            for w in Sharder.shard_workers_per_shard(
                shards, WorkerConfig(rank=r, world_size=4, num_workers=2), max_samples_per_sequence=10
            )
        ]
        gw_2x4 = [
            w
            for r in range(2)
            for w in Sharder.shard_workers_per_shard(
                shards, WorkerConfig(rank=r, world_size=2, num_workers=4), max_samples_per_sequence=10
            )
        ]
        assert gw_4x2 == gw_2x4

        # Exact mid-epoch save_state / restore_state determinism (num_workers=0)
        wc0 = WorkerConfig(rank=0, world_size=4, num_workers=0, seed_offset=42)
        ds_full = get_train_dataset(
            srcdir,
            worker_config=wc0,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=10,
            task_encoder=SimpleCookingTaskEncoder(),
            repeat=False,
        )
        full_seq = [int(i) for b in get_savable_loader(ds_full) for i in b.idx]
        assert len(full_seq) == 53

        ds_part = get_train_dataset(
            srcdir,
            worker_config=wc0,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=10,
            task_encoder=SimpleCookingTaskEncoder(),
            repeat=False,
        )
        loader1 = get_savable_loader(ds_part)
        prefix = []
        state = None
        for step, b in enumerate(loader1):
            prefix.extend(int(i) for i in b.idx)
            if step == 19:
                state = loader1.save_state_rank()
                break
        assert state is not None

        ds_res = get_train_dataset(
            srcdir,
            worker_config=wc0,
            batch_size=1,
            shuffle_buffer_size=None,
            max_samples_per_sequence=10,
            task_encoder=SimpleCookingTaskEncoder(),
            repeat=False,
        )
        loader2 = get_savable_loader(ds_res)
        loader2.restore_state_rank(state)
        suffix = [int(i) for b in loader2 for i in b.idx]
        assert prefix + suffix == full_seq

    def test_multishard_per_shard_remainder_balance_and_repeat_safety(self):
        """P0-1 regression: cumulative remainder rotation avoids empty workers when shard.count < G,
        and P1-6 regression: incompatible checkpoint restore raises ValueError instead of silent drift.
        """
        from megatron.energon.epathlib import EPath
        from megatron.energon.flavors.webdataset.sample_loader import (
            SliceState,
            WebdatasetSampleLoaderDataset,
        )
        from megatron.energon.flavors.webdataset.sharder import Sharder
        from megatron.energon.flavors.webdataset.structs import ShardInfo

        # 4 files x 32 samples = 128 across G=64 -> every single worker must get exactly 2 samples
        shards = [ShardInfo(name=f"f{i}.jsonl", path=EPath(f"/tmp/f{i}.jsonl"), count=32) for i in range(4)]
        counts_8x8 = [
            sum(e - s for s, e in wr)
            for r in range(8)
            for wr in Sharder.shard_workers_per_shard(
                shards, WorkerConfig(rank=r, world_size=8, num_workers=8), max_samples_per_sequence=100
            )
        ]
        assert counts_8x8 == [2] * 64, f"imbalanced 8x8: {counts_8x8}"

        # 2 files x 4 samples = 8 across world_size=8, num_workers=0 with RepeatDataset(repeat=True)
        srcdir = self.dataset_path / "srcdir_small_repeat"
        srcdir.mkdir()
        self.create_text_test_dataset(srcdir / "a.jsonl", range(0, 4), range(0, 4))
        self.create_text_test_dataset(srcdir / "b.jsonl", range(10, 14), range(10, 14))
        for r in range(8):
            wc = WorkerConfig(rank=r, world_size=8, num_workers=0, seed_offset=42)
            ds = get_train_dataset(
                srcdir,
                worker_config=wc,
                batch_size=1,
                shuffle_buffer_size=None,
                max_samples_per_sequence=None,
                task_encoder=SimpleCookingTaskEncoder(),
                repeat=True,
            )
            first = next(iter(get_loader(ds)))
            assert len(first.idx) == 1

        # P1-6: restoring an out-of-bounds SliceState raises ValueError
        wc_bad = WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42)
        loader_ds = WebdatasetSampleLoaderDataset(
            join_readers=[],
            workers_sample_slice_offsets=[((0, 5),)],
            worker_config=wc_bad,
            shuffle_over_epochs=1,
            parallel_slice_iters=1,
        )
        loader_ds._active_slice_state = [SliceState(index=9, current=100)]
        loader_ds._pending_slices_offset = 1
        loader_ds._pending_slice_indexes = []
        with self.assertRaises(ValueError):
            next(iter(loader_ds))

        # P1-3: exact s_end boundary (current == 5 for range [0, 5)) and out-of-bounds pending_slice_indexes
        loader_ds._active_slice_state = [SliceState(index=0, current=5)]
        with self.assertRaises(ValueError):
            next(iter(loader_ds))

        loader_ds._active_slice_state = [SliceState(index=0, current=2)]
        loader_ds._pending_slice_indexes = [9]
        with self.assertRaises(ValueError):
            next(iter(loader_ds))


if __name__ == "__main__":
    unittest.main()
