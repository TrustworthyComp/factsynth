from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from anchor.config import Settings
from anchor.datasets import DataContractError, DatasetLoader, DatasetName


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "DATASETS_ROOT": str(tmp_path / "Datasets"),
            "FACTSYNTH_ROOT": str(tmp_path / "FactSynth"),
            "TRUEAICODE_ROOT": str(tmp_path / "code"),
            "TRUEAICODE_RUNTIME_ROOT": str(tmp_path / "runtime"),
        },
        require_api_keys=False,
    )


def _frames(
    root: Path, dataset_dir: str, vid: str, *, missing: int | None = None
) -> None:
    directory = root / dataset_dir / "frames" / vid
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(8):
        if index != missing:
            (directory / f"{index}.png").write_bytes(b"frame")


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _write_split(path: Path, vids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{vid}\n" for vid in vids), encoding="utf-8")


def _build_fakesv(tmp_path: Path) -> tuple[Settings, list[str]]:
    settings = _settings(tmp_path)
    root = settings.datasets_root
    real_vids = [f"real-{index:02d}" for index in range(35)]
    records: list[dict[str, object]] = []
    for index, vid in enumerate(real_vids):
        records.append(
            {
                "video_id": vid,
                "title": f" 标题 {index} ",
                "ocr": f" OCR {index} ",
                "annotation": "真",
            }
        )
        _frames(root, "FakeSV", vid)
    records.extend(
        [
            {"video_id": "fake-00", "title": "fake", "ocr": "", "annotation": "假"},
            {"video_id": "debunk-00", "title": "debunk", "ocr": "", "annotation": "辟谣"},
        ]
    )
    _frames(root, "FakeSV", "fake-00")
    _frames(root, "FakeSV", "debunk-00")
    metadata = root / "FakeSV" / "data_complete.json"
    _write_jsonl(metadata, records)
    _write_split(
        root / "FakeSV" / "vid_time3_test.txt", real_vids + ["fake-00", "debunk-00"]
    )
    transcript = root / "ASR_OUT" / "transcripts" / "FakeSV" / "real-00.txt"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text("  实际语音  \n", encoding="utf-8")
    return settings, real_vids


def test_fakesv_exact_join_modalities_and_binary_filter(tmp_path: Path) -> None:
    settings, real_vids = _build_fakesv(tmp_path)
    batch = DatasetLoader(settings).load_test_real("fakesv")

    assert batch.dataset is DatasetName.FAKESV
    assert [sample.vid for sample in batch.ready] == real_vids
    assert batch.candidate_count == 35
    assert len(batch.skipped) == 1
    assert batch.skipped[0].status == "skipped_filtered"
    first = batch.ready[0]
    assert [path.name for path in first.frames] == [
        f"{index}.png" for index in range(8)
    ]
    assert first.frames_complete
    assert first.title == "标题 0"
    assert first.ocr == "OCR 0"
    assert first.text == "标题 0\nOCR 0"
    assert first.transcript == "实际语音"
    assert first.annotation == "真"
    assert first.label == 0


def test_fakesv_load_selection_can_target_train_real(tmp_path: Path) -> None:
    settings, real_vids = _build_fakesv(tmp_path)
    root = settings.datasets_root
    train_vids = real_vids[:3]
    _write_split(root / "FakeSV" / "vid_time3_train.txt", train_vids)
    selection = settings.splits_root / "train-real-selection.txt"
    _write_split(selection, train_vids[::2])

    batch = DatasetLoader(settings).load_selection(
        "FakeSV",
        selection,
        split="train",
    )

    assert batch.split == "train"
    assert [sample.vid for sample in batch.ready] == train_vids[::2]
    assert all(sample.split == "train" for sample in batch.ready)


def test_fakesv_pilot_is_seeded_persisted_and_never_resampled(tmp_path: Path) -> None:
    settings, real_vids = _build_fakesv(tmp_path)
    loader = DatasetLoader(settings)
    persisted = settings.splits_root / "pilot.txt"

    first = loader.select_fakesv_pilot(size=30, seed=42, persist_path=persisted)
    expected = random.Random(42).sample(sorted(real_vids), 30)
    assert [sample.vid for sample in first] == expected
    assert persisted.read_text(encoding="utf-8").splitlines() == expected

    # A later invocation reuses the on-disk contract even if a caller supplies
    # a different seed; failed samples are never replaced by new candidates.
    second = loader.select_fakesv_pilot(size=30, seed=999, persist_path=persisted)
    assert [sample.vid for sample in second] == expected
    assert first.split_sha256 == second.split_sha256


def test_persisted_pilot_change_in_eligibility_is_an_error_not_resample(
    tmp_path: Path,
) -> None:
    settings, _ = _build_fakesv(tmp_path)
    persisted = settings.splits_root / "pilot.txt"
    persisted.parent.mkdir(parents=True)
    persisted.write_text(
        "missing-vid\n" + "\n".join(f"real-{i:02d}" for i in range(29)) + "\n"
    )

    with pytest.raises(DataContractError, match="refusing to resample"):
        DatasetLoader(settings).select_fakesv_pilot(
            size=30, seed=42, persist_path=persisted
        )


def test_wildfake_real_test_filters_debunking_and_records_missing_frames(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    root = settings.datasets_root
    records = [
        {
            "video_id": "wf-good",
            "title": " Real report ",
            "annotation": "真",
            "fake_type": "真实",
        },
        {
            "video_id": "wf-missing",
            "title": "Missing",
            "annotation": "真",
            "fake_type": "真实",
        },
        {
            "video_id": "wf-debunk",
            "title": "Debunk",
            "annotation": "真",
            "fake_type": "辟谣",
        },
        {
            "video_id": "wf-fake",
            "title": "False",
            "annotation": "假",
            "fake_type": "事件捏造",
        },
    ]
    _write_jsonl(root / "wildefake" / "WildFake.jsonl", records)
    _write_split(
        root / "wildefake" / "vid_time3_test.txt",
        ["wf-good", "wf-missing", "wf-debunk", "wf-fake"],
    )
    _frames(root, "wildefake", "wf-good")
    _frames(root, "wildefake", "wf-missing", missing=6)
    _frames(root, "wildefake", "wf-debunk")
    _frames(root, "wildefake", "wf-fake")

    batch = DatasetLoader(settings).load_full("WildFake")

    assert [sample.vid for sample in batch.ready] == ["wf-good"]
    assert batch.ready[0].text == "Real report"
    assert batch.ready[0].ocr is None
    assert batch.ready[0].transcript is None
    assert batch.candidate_count == 2
    skipped = {item.vid: item for item in batch.skipped}
    assert skipped["wf-missing"].status == "skipped_missing_frames"
    assert skipped["wf-missing"].missing_frames == (6,)
    assert skipped["wf-debunk"].status == "skipped_filtered"
    assert "wf-fake" not in skipped


def test_metadata_is_jsonl_and_duplicate_vid_is_rejected(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    root = settings.datasets_root
    duplicate = {"video_id": "same", "title": "x", "ocr": "", "annotation": "真"}
    _write_jsonl(root / "FakeSV" / "data_complete.json", [duplicate, duplicate])
    _write_split(root / "FakeSV" / "vid_time3_test.txt", ["same"])
    _frames(root, "FakeSV", "same")

    with pytest.raises(DataContractError, match="duplicate video_id"):
        DatasetLoader(settings).load_test_real("FakeSV")


def test_split_vid_requires_exact_metadata_match(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    root = settings.datasets_root
    _write_jsonl(
        root / "FakeSV" / "data_complete.json",
        [{"video_id": "known", "title": "x", "ocr": "", "annotation": "真"}],
    )
    _write_split(root / "FakeSV" / "vid_time3_test.txt", ["near-but-not-known"])

    with pytest.raises(DataContractError, match="no exact metadata match"):
        DatasetLoader(settings).load_test_real("FakeSV")
