"""Strict processed-data loaders for FakeSV and WildFake.

This module intentionally has no raw-video path or decoder.  Source agents only
receive the eight preprocessed frames, title/OCR text, binary label, and optional
ASR transcript defined by the project data contract.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from enum import Enum
from pathlib import Path
from typing import Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import Settings


class DataContractError(RuntimeError):
    """Raised when an on-disk dataset violates the declared data contract."""


class DatasetName(str, Enum):
    FAKESV = "FakeSV"
    WILDFAKE = "WildFake"


def normalize_dataset(dataset: DatasetName | str) -> DatasetName:
    if isinstance(dataset, DatasetName):
        return dataset
    normalized = str(dataset).strip().lower()
    if normalized == "fakesv":
        return DatasetName.FAKESV
    if normalized in {"wildfake", "wildefake"}:
        return DatasetName.WILDFAKE
    raise ValueError(f"unsupported dataset: {dataset!r}")


class DatasetSample(BaseModel):
    """One sample assembled only from the approved preprocessed modalities."""

    model_config = ConfigDict(frozen=True)

    vid: str
    dataset: DatasetName
    split: Literal["train", "val", "test"]
    frames: tuple[Path, ...]
    frames_complete: bool
    missing_frames: tuple[int, ...] = ()
    title: str
    ocr: str | None = None
    text: str
    annotation: str
    label: int | None
    transcript: str | None = None
    fake_type: str | None = None

    @field_validator("frames")
    @classmethod
    def _exactly_eight_frame_slots(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        if len(value) != 8:
            raise ValueError(
                "processed sample must contain exactly eight ordered frame paths"
            )
        expected = [f"{index}.png" for index in range(8)]
        if [path.name for path in value] != expected:
            raise ValueError("frames must be ordered exactly as 0.png through 7.png")
        return value


class SkippedSample(BaseModel):
    model_config = ConfigDict(frozen=True)

    vid: str
    dataset: DatasetName
    split: Literal["train", "val", "test"]
    status: Literal["skipped_missing_frames", "skipped_filtered"]
    reason: str
    missing_frames: tuple[int, ...] = ()


class DatasetBatch(BaseModel):
    """Ready samples plus explicit, manifest-ready exclusions."""

    model_config = ConfigDict(frozen=True)

    dataset: DatasetName
    split: Literal["train", "val", "test"]
    ready: tuple[DatasetSample, ...] = ()
    skipped: tuple[SkippedSample, ...] = ()
    candidate_count: int = 0
    metadata_sha256: str
    split_sha256: str
    selection_path: Path | None = None

    @property
    def samples(self) -> tuple[DatasetSample, ...]:
        return self.ready

    def __len__(self) -> int:
        return len(self.ready)

    def __iter__(self) -> Iterator[DatasetSample]:
        return iter(self.ready)


class _DatasetPaths(BaseModel):
    model_config = ConfigDict(frozen=True)

    metadata: Path
    frames_root: Path
    transcripts_root: Path
    split_template: str

    def split(self, name: str) -> Path:
        return Path(self.split_template.format(split=name))


class DatasetLoader:
    """Read each JSONL metadata file once and join every sample by exact vid."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        datasets_root: Path | str | None = None,
        splits_root: Path | str | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env(require_api_keys=False)
        self.datasets_root = Path(datasets_root or self.settings.datasets_root)
        self.splits_root = Path(splits_root or self.settings.splits_root)
        self._metadata_cache: dict[DatasetName, dict[str, dict[str, object]]] = {}

    def paths_for(self, dataset: DatasetName | str) -> _DatasetPaths:
        name = normalize_dataset(dataset)
        if name is DatasetName.FAKESV:
            root = self.datasets_root / "FakeSV"
            return _DatasetPaths(
                metadata=root / "data_complete.json",
                frames_root=root / "frames",
                transcripts_root=self.datasets_root
                / "ASR_OUT"
                / "transcripts"
                / "FakeSV",
                split_template=str(root / "vid_time3_{split}.txt"),
            )
        root = self.datasets_root / "wildefake"
        return _DatasetPaths(
            metadata=root / "WildFake.jsonl",
            frames_root=root / "frames",
            transcripts_root=self.datasets_root
            / "ASR_OUT"
            / "transcripts"
            / "wildfake",
            split_template=str(root / "vid_time3_{split}.txt"),
        )

    @staticmethod
    def _validate_vid(vid: object) -> str:
        value = str(vid).strip()
        if not value or value.startswith("._"):
            raise DataContractError(f"invalid video_id: {value!r}")
        if Path(value).name != value or value in {".", ".."}:
            raise DataContractError(
                f"video_id cannot contain path components: {value!r}"
            )
        return value

    @staticmethod
    def _clean_text(value: object) -> str:
        return "" if value is None else str(value).strip()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _metadata_index(self, dataset: DatasetName) -> dict[str, dict[str, object]]:
        cached = self._metadata_cache.get(dataset)
        if cached is not None:
            return cached
        metadata_path = self.paths_for(dataset).metadata
        if not metadata_path.is_file():
            raise DataContractError(f"metadata JSONL does not exist: {metadata_path}")
        index: dict[str, dict[str, object]] = {}
        with metadata_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DataContractError(
                        f"invalid JSONL at {metadata_path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise DataContractError(
                        f"metadata row must be an object at {metadata_path}:{line_number}"
                    )
                if "video_id" not in record:
                    raise DataContractError(
                        f"missing video_id at {metadata_path}:{line_number}"
                    )
                vid = self._validate_vid(record["video_id"])
                if vid in index:
                    raise DataContractError(f"duplicate video_id in metadata: {vid}")
                index[vid] = record
        self._metadata_cache[dataset] = index
        return index

    def load_persisted_vids(self, path: Path | str) -> tuple[str, ...]:
        split_path = Path(path)
        if not split_path.is_file():
            raise DataContractError(f"split file does not exist: {split_path}")
        vids: list[str] = []
        seen: set[str] = set()
        with split_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                vid = self._validate_vid(line)
                if vid in seen:
                    raise DataContractError(
                        f"duplicate vid {vid!r} in {split_path}:{line_number}"
                    )
                seen.add(vid)
                vids.append(vid)
        return tuple(vids)

    @staticmethod
    def _annotation_label(annotation: str) -> int | None:
        if annotation == "真":
            return 0
        if annotation == "假":
            return 1
        return None

    def resolve(
        self,
        dataset: DatasetName | str,
        vid: str,
        *,
        split: Literal["train", "val", "test"] = "test",
    ) -> DatasetSample:
        """Resolve exactly one metadata record and its processed modalities."""

        name = normalize_dataset(dataset)
        safe_vid = self._validate_vid(vid)
        try:
            record = self._metadata_index(name)[safe_vid]
        except KeyError as exc:
            raise DataContractError(
                f"vid {safe_vid!r} from {name.value} split has no exact metadata match"
            ) from exc

        paths = self.paths_for(name)
        frame_paths = tuple(
            paths.frames_root / safe_vid / f"{index}.png" for index in range(8)
        )
        missing = tuple(
            index for index, path in enumerate(frame_paths) if not path.is_file()
        )

        title = self._clean_text(record.get("title"))
        ocr_value = self._clean_text(record.get("ocr"))
        ocr = ocr_value or None
        text = "\n".join(value for value in (title, ocr_value) if value)
        annotation = self._clean_text(record.get("annotation"))
        fake_type_value = self._clean_text(record.get("fake_type"))

        transcript_path = paths.transcripts_root / f"{safe_vid}.txt"
        transcript: str | None = None
        if transcript_path.is_file():
            value = transcript_path.read_text(
                encoding="utf-8-sig", errors="replace"
            ).strip()
            transcript = value or None

        return DatasetSample(
            vid=safe_vid,
            dataset=name,
            split=split,
            frames=frame_paths,
            frames_complete=not missing,
            missing_frames=missing,
            title=title,
            ocr=ocr,
            text=text,
            annotation=annotation,
            label=self._annotation_label(annotation),
            transcript=transcript,
            fake_type=fake_type_value or None,
        )

    @staticmethod
    def _is_debunking(sample: DatasetSample) -> bool:
        return sample.annotation == "辟谣" or sample.fake_type == "辟谣"

    def load_split(
        self,
        dataset: DatasetName | str,
        *,
        split: Literal["train", "val", "test"] = "test",
        label: Literal[0, 1] | None = 0,
        require_complete_frames: bool = True,
    ) -> DatasetBatch:
        """Load a declared split, optionally selecting one binary label."""

        name = normalize_dataset(dataset)
        paths = self.paths_for(name)
        split_path = paths.split(split)
        vids = self.load_persisted_vids(split_path)
        index = self._metadata_index(name)

        ready: list[DatasetSample] = []
        skipped: list[SkippedSample] = []
        candidate_count = 0
        for vid in vids:
            if vid not in index:
                raise DataContractError(
                    f"vid {vid!r} from {split_path} has no exact metadata match"
                )
            sample = self.resolve(name, vid, split=split)
            if self._is_debunking(sample) or sample.label is None:
                skipped.append(
                    SkippedSample(
                        vid=vid,
                        dataset=name,
                        split=split,
                        status="skipped_filtered",
                        reason="debunking or non-binary annotation excluded by contract",
                    )
                )
                continue
            if label is not None and sample.label != label:
                continue
            candidate_count += 1
            if require_complete_frames and not sample.frames_complete:
                skipped.append(
                    SkippedSample(
                        vid=vid,
                        dataset=name,
                        split=split,
                        status="skipped_missing_frames",
                        reason="one or more required processed frames are missing",
                        missing_frames=sample.missing_frames,
                    )
                )
                continue
            ready.append(sample)

        return DatasetBatch(
            dataset=name,
            split=split,
            ready=tuple(ready),
            skipped=tuple(skipped),
            candidate_count=candidate_count,
            metadata_sha256=self._sha256(paths.metadata),
            split_sha256=self._sha256(split_path),
            selection_path=split_path,
        )

    def load_test_real(
        self,
        dataset: DatasetName | str,
        *,
        require_complete_frames: bool = True,
    ) -> DatasetBatch:
        return self.load_split(
            dataset,
            split="test",
            label=0,
            require_complete_frames=require_complete_frames,
        )

    def load_full(
        self,
        dataset: DatasetName | str,
        *,
        require_complete_frames: bool = True,
    ) -> DatasetBatch:
        """Full generation mode means all eligible real samples in test only."""

        return self.load_test_real(
            dataset, require_complete_frames=require_complete_frames
        )

    def load_selection(
        self,
        dataset: DatasetName | str,
        selection_path: Path | str,
        *,
        split: Literal["train", "val", "test"] = "test",
        require_complete_frames: bool = True,
    ) -> DatasetBatch:
        """Load an exact persisted subset of eligible real samples from one split."""

        name = normalize_dataset(dataset)
        eligible = self.load_split(
            name,
            split=split,
            label=0,
            require_complete_frames=require_complete_frames,
        )
        by_vid = {sample.vid: sample for sample in eligible.ready}
        path = Path(selection_path)
        selected_vids = self.load_persisted_vids(path)
        unavailable = [vid for vid in selected_vids if vid not in by_vid]
        if unavailable:
            raise DataContractError(
                f"persisted selection contains ineligible {split}-real vids: "
                + ", ".join(unavailable)
            )
        selected = tuple(by_vid[vid] for vid in selected_vids)
        return DatasetBatch(
            dataset=name,
            split=split,
            ready=selected,
            skipped=(),
            candidate_count=len(selected),
            metadata_sha256=eligible.metadata_sha256,
            split_sha256=self._sha256(path),
            selection_path=path,
        )

    def persist_vids(self, path: Path | str, vids: tuple[str, ...]) -> Path:
        """Atomically persist an already validated ordered vid selection."""

        target = Path(path)
        for vid in vids:
            self._validate_vid(vid)
        if len(set(vids)) != len(vids):
            raise DataContractError("cannot persist a selection containing duplicate vids")
        self._atomic_write_vids(target, vids)
        return target

    @staticmethod
    def _atomic_write_vids(path: Path, vids: tuple[str, ...]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                for vid in vids:
                    handle.write(f"{vid}\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o644)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def select_fakesv_pilot(
        self,
        *,
        size: int = 30,
        seed: int = 42,
        persist_path: Path | str | None = None,
    ) -> DatasetBatch:
        """Select once, persist, and thereafter reuse the exact FakeSV pilot vids."""

        if size <= 0:
            raise ValueError("pilot size must be positive")
        full = self.load_test_real(DatasetName.FAKESV, require_complete_frames=True)
        by_vid = {sample.vid: sample for sample in full.ready}
        selection_path = Path(
            persist_path or self.splits_root / f"fakesv_pilot_seed{seed}_{size}.txt"
        )

        if selection_path.exists():
            selected_vids = self.load_persisted_vids(selection_path)
            if len(selected_vids) != size:
                raise DataContractError(
                    f"persisted pilot has {len(selected_vids)} vids; expected {size}: {selection_path}"
                )
            unavailable = [vid for vid in selected_vids if vid not in by_vid]
            if unavailable:
                raise DataContractError(
                    "persisted pilot is no longer eligible; refusing to resample: "
                    + ", ".join(unavailable)
                )
        else:
            candidates = sorted(by_vid)
            if len(candidates) < size:
                raise DataContractError(
                    f"only {len(candidates)} eligible FakeSV test-real samples; need {size}"
                )
            selected_vids = tuple(random.Random(seed).sample(candidates, size))
            self._atomic_write_vids(selection_path, selected_vids)

        selected = tuple(by_vid[vid] for vid in selected_vids)
        return DatasetBatch(
            dataset=DatasetName.FAKESV,
            split="test",
            ready=selected,
            skipped=(),
            candidate_count=len(selected),
            metadata_sha256=full.metadata_sha256,
            split_sha256=self._sha256(selection_path),
            selection_path=selection_path,
        )
