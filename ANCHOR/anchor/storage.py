"""Atomic per-video state and derived JSONL manifests."""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping

import fcntl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .datasets import DatasetName, normalize_dataset


_PRIVATE_FILE_MODE = 0o600


def _now() -> datetime:
    return datetime.now(timezone.utc)


class RunStage(str, Enum):
    PENDING = "pending"
    SOURCE = "source"
    EDITOR = "editor"
    PRODUCER = "producer"
    GENERATION = "generation"
    POSTPROCESS = "postprocess"
    AUDITOR = "auditor"
    FINALIZE = "finalize"
    TERMINAL = "terminal"


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DEFERRED_TIMEOUT = "deferred_timeout"
    RETRYABLE_ERROR = "retryable_error"
    SUBMIT_UNKNOWN = "submit_unknown"
    ACCEPTED = "accepted"
    DISCARDED_UNFAITHFUL = "discarded_unfaithful"
    DISCARDED_UNPLANNABLE = "discarded_unplannable"
    SKIPPED_MISSING_FRAMES = "skipped_missing_frames"
    SKIPPED_FILTERED = "skipped_filtered"
    FAILED_PERMANENT = "failed_permanent"


TERMINAL_STATUSES = frozenset(
    {
        RunStatus.ACCEPTED,
        RunStatus.DISCARDED_UNFAITHFUL,
        RunStatus.DISCARDED_UNPLANNABLE,
        RunStatus.SKIPPED_MISSING_FRAMES,
        RunStatus.SKIPPED_FILTERED,
        RunStatus.FAILED_PERMANENT,
    }
)


class ResumeAction(str, Enum):
    RESUME = "resume"
    SKIP_TERMINAL = "skip_terminal"
    INSPECT_SUBMISSION = "inspect_submission"


_SENSITIVE_KEY = re.compile(
    r"(?:api[_-]?key|authorization|password|secret)", re.IGNORECASE
)
_SENSITIVE_VALUE = re.compile(
    r"(?:\bBearer\s+[A-Za-z0-9._~+\-/]+=*|\bsk-[A-Za-z0-9_-]{12,})",
    re.IGNORECASE,
)


def _reject_secret_keys(value: object, path: str = "state") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_string = str(key)
            if _SENSITIVE_KEY.search(key_string):
                raise ValueError(
                    f"secret-bearing key is forbidden in persisted state: {path}.{key_string}"
                )
            _reject_secret_keys(child, f"{path}.{key_string}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_secret_keys(child, f"{path}[{index}]")
    elif isinstance(value, str) and _SENSITIVE_VALUE.search(value):
        raise ValueError(
            f"probable credential value is forbidden in persisted state: {path}"
        )


class RunState(BaseModel):
    """Crash-safe, non-secret progress record for a single dataset vid."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    dataset: DatasetName
    vid: str
    split: str = "test"
    label: int | None = 0
    stage: RunStage = RunStage.PENDING
    status: RunStatus = RunStatus.PENDING
    audit_attempt: int = Field(default=0, ge=0)
    retry_count: int = Field(default=0, ge=0)
    task_ids: dict[str, str] = Field(default_factory=dict)
    task_statuses: dict[str, str] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    config_summary: dict[str, Any] = Field(default_factory=dict)
    data_fingerprint: dict[str, str] = Field(default_factory=dict)
    last_error: str | None = None
    final_path: str | None = None
    media_validated: bool = False
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def _validate_state(self) -> "RunState":
        if not self.vid or Path(self.vid).name != self.vid or self.vid.startswith("._"):
            raise ValueError("vid must be a non-empty path-safe identifier")
        if self.status in TERMINAL_STATUSES and self.stage is not RunStage.TERMINAL:
            raise ValueError("terminal status requires stage='terminal'")
        if self.stage is RunStage.TERMINAL and self.status not in TERMINAL_STATUSES:
            raise ValueError("stage='terminal' requires an explicit terminal status")
        _reject_secret_keys(self.model_dump(exclude={"created_at", "updated_at"}))
        return self

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES


class StateStore:
    """Store state in ``work/{dataset}/{vid}/state.json`` and aggregate manifests."""

    def __init__(
        self,
        work_root: Path | str,
        manifests_root: Path | str | None = None,
    ) -> None:
        self.work_root = Path(work_root)
        self.manifests_root = Path(
            manifests_root or self.work_root.parent / "manifests"
        )

    @staticmethod
    def _safe_vid(vid: str) -> str:
        value = str(vid).strip()
        if not value or value.startswith("._") or Path(value).name != value:
            raise ValueError(f"invalid vid for state path: {vid!r}")
        return value

    def state_path(self, dataset: DatasetName | str, vid: str) -> Path:
        name = normalize_dataset(dataset)
        return self.work_root / name.value / self._safe_vid(vid) / "state.json"

    @contextmanager
    def run_lease(self, dataset: DatasetName | str, vid: str) -> Iterator[None]:
        """Hold a non-blocking, process-wide lease for one vid's full pipeline."""
        state_path = self.state_path(dataset, vid)
        lease_path = state_path.with_name(".run.lock")
        lease_path.parent.mkdir(parents=True, exist_ok=True)
        with lease_path.open("a+", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), _PRIVATE_FILE_MODE)
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BlockingIOError(
                    f"another process already holds the run lease for {normalize_dataset(dataset).value}/{vid}"
                ) from exc
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    @contextmanager
    def _exclusive_lock(lock_path: Path) -> Iterator[None]:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), _PRIVATE_FILE_MODE)
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _read_path(path: Path) -> RunState | None:
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as handle:
                # Harden legacy state files before reading task IDs or status.
                os.fchmod(handle.fileno(), _PRIVATE_FILE_MODE)
                payload = json.load(handle)
            return RunState.model_validate(payload)
        except FileNotFoundError:
            # A concurrent cleanup may remove the file after is_file().
            return None
        except (json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(f"invalid state file {path}: {exc}") from exc

    @staticmethod
    def _atomic_write(path: Path, state: RunState) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        temporary = Path(temporary_name)
        fd_needs_close = True
        try:
            os.fchmod(fd, _PRIVATE_FILE_MODE)
            serialized = state.model_dump_json(indent=2)
            handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
            fd_needs_close = False
            with handle:
                handle.write(serialized)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            os.chmod(path, _PRIVATE_FILE_MODE)
        finally:
            if fd_needs_close:
                try:
                    os.close(fd)
                except OSError:
                    pass
            temporary.unlink(missing_ok=True)

    def read(self, dataset: DatasetName | str, vid: str) -> RunState | None:
        return self._read_path(self.state_path(dataset, vid))

    def write(self, state: RunState) -> RunState:
        path = self.state_path(state.dataset, state.vid)
        lock_path = path.with_name(".state.lock")
        with self._exclusive_lock(lock_path):
            current = self._read_path(path)
            created_at = current.created_at if current is not None else state.created_at
            updated = state.model_copy(
                update={"created_at": created_at, "updated_at": _now()}
            )
            # model_copy does not revalidate updates in Pydantic v2.
            validated = RunState.model_validate(updated.model_dump())
            self._atomic_write(path, validated)
            return validated

    def start_or_resume(
        self,
        dataset: DatasetName | str,
        vid: str,
        *,
        split: str = "test",
        label: int | None = 0,
        config_summary: Mapping[str, Any] | None = None,
        data_fingerprint: Mapping[str, str] | None = None,
    ) -> RunState:
        name = normalize_dataset(dataset)
        path = self.state_path(name, vid)
        lock_path = path.with_name(".state.lock")
        with self._exclusive_lock(lock_path):
            current = self._read_path(path)
            if current is not None:
                return current
            state = RunState(
                dataset=name,
                vid=self._safe_vid(vid),
                split=split,
                label=label,
                config_summary=dict(config_summary or {}),
                data_fingerprint=dict(data_fingerprint or {}),
            )
            self._atomic_write(path, state)
            return state

    def update(self, dataset: DatasetName | str, vid: str, **changes: Any) -> RunState:
        path = self.state_path(dataset, vid)
        lock_path = path.with_name(".state.lock")
        with self._exclusive_lock(lock_path):
            current = self._read_path(path)
            if current is None:
                current = RunState(
                    dataset=normalize_dataset(dataset), vid=self._safe_vid(vid)
                )
            changes["updated_at"] = _now()
            candidate = current.model_dump()
            candidate.update(changes)
            updated = RunState.model_validate(candidate)
            self._atomic_write(path, updated)
            return updated

    def mark_stage(
        self,
        dataset: DatasetName | str,
        vid: str,
        stage: RunStage | str,
        *,
        audit_attempt: int | None = None,
        last_error: str | None = None,
    ) -> RunState:
        changes: dict[str, Any] = {
            "stage": RunStage(stage),
            "status": RunStatus.RUNNING,
            "last_error": last_error,
        }
        if audit_attempt is not None:
            changes["audit_attempt"] = audit_attempt
        return self.update(dataset, vid, **changes)

    def mark_terminal(
        self,
        dataset: DatasetName | str,
        vid: str,
        status: RunStatus | str,
        *,
        final_path: Path | str | None = None,
        media_validated: bool = False,
        last_error: str | None = None,
        audit_attempt: int | None = None,
    ) -> RunState:
        terminal_status = RunStatus(status)
        if terminal_status not in TERMINAL_STATUSES:
            raise ValueError(
                f"not an explicit terminal status: {terminal_status.value}"
            )
        changes: dict[str, Any] = {
            "stage": RunStage.TERMINAL,
            "status": terminal_status,
            "final_path": str(final_path) if final_path is not None else None,
            "media_validated": media_validated,
            "last_error": last_error,
        }
        if audit_attempt is not None:
            changes["audit_attempt"] = audit_attempt
        return self.update(dataset, vid, **changes)

    def mark_submit_unknown(
        self,
        dataset: DatasetName | str,
        vid: str,
        *,
        last_error: str,
    ) -> RunState:
        current = self.read(dataset, vid)
        retry_count = (current.retry_count if current else 0) + 1
        return self.update(
            dataset,
            vid,
            status=RunStatus.SUBMIT_UNKNOWN,
            retry_count=retry_count,
            last_error=last_error,
        )

    def record_task(
        self,
        dataset: DatasetName | str,
        vid: str,
        task_key: str,
        task_id: str,
        *,
        task_status: str = "submitted",
    ) -> RunState:
        if not task_key.strip() or not task_id.strip():
            raise ValueError("task_key and task_id must be non-empty")
        path = self.state_path(dataset, vid)
        lock_path = path.with_name(".state.lock")
        with self._exclusive_lock(lock_path):
            current = self._read_path(path) or RunState(
                dataset=normalize_dataset(dataset), vid=self._safe_vid(vid)
            )
            task_ids = dict(current.task_ids)
            task_statuses = dict(current.task_statuses)
            task_ids[task_key] = task_id
            task_statuses[task_key] = task_status
            candidate = current.model_dump()
            candidate.update(
                task_ids=task_ids,
                task_statuses=task_statuses,
                status=RunStatus.RUNNING,
                updated_at=_now(),
            )
            updated = RunState.model_validate(candidate)
            self._atomic_write(path, updated)
            return updated

    def record_artifact(
        self,
        dataset: DatasetName | str,
        vid: str,
        artifact_key: str,
        path: Path | str,
    ) -> RunState:
        state_path = self.state_path(dataset, vid)
        lock_path = state_path.with_name(".state.lock")
        with self._exclusive_lock(lock_path):
            current = self._read_path(state_path) or RunState(
                dataset=normalize_dataset(dataset), vid=self._safe_vid(vid)
            )
            artifacts = dict(current.artifacts)
            artifacts[artifact_key] = str(path)
            candidate = current.model_dump()
            candidate.update(artifacts=artifacts, updated_at=_now())
            updated = RunState.model_validate(candidate)
            self._atomic_write(state_path, updated)
            return updated

    def is_terminal(self, dataset: DatasetName | str, vid: str) -> bool:
        state = self.read(dataset, vid)
        return bool(state and state.terminal)

    def resume_action(self, dataset: DatasetName | str, vid: str) -> ResumeAction:
        state = self.read(dataset, vid)
        if state is None:
            return ResumeAction.RESUME
        if state.status is RunStatus.SUBMIT_UNKNOWN:
            # Caller must reconcile the provider request before any new POST.
            return ResumeAction.INSPECT_SUBMISSION
        if state.terminal:
            if state.status is RunStatus.ACCEPTED:
                if not state.media_validated or not state.final_path:
                    return ResumeAction.RESUME
                if not Path(state.final_path).is_file():
                    return ResumeAction.RESUME
            return ResumeAction.SKIP_TERMINAL
        return ResumeAction.RESUME

    def should_resume(self, dataset: DatasetName | str, vid: str) -> bool:
        return self.resume_action(dataset, vid) is ResumeAction.RESUME

    def should_skip(self, dataset: DatasetName | str, vid: str) -> bool:
        return self.resume_action(dataset, vid) is ResumeAction.SKIP_TERMINAL

    def resume_stage(self, dataset: DatasetName | str, vid: str) -> RunStage:
        state = self.read(dataset, vid)
        return RunStage.PENDING if state is None else state.stage

    def iter_states(
        self, dataset: DatasetName | str | None = None
    ) -> Iterator[RunState]:
        roots: list[Path]
        if dataset is None:
            roots = [
                self.work_root / DatasetName.FAKESV.value,
                self.work_root / DatasetName.WILDFAKE.value,
            ]
        else:
            roots = [self.work_root / normalize_dataset(dataset).value]
        paths: list[Path] = []
        for root in roots:
            if root.is_dir():
                paths.extend(root.glob("*/state.json"))
        for path in sorted(
            paths, key=lambda item: (item.parent.parent.name, item.parent.name)
        ):
            if path.name.startswith("._") or path.parent.name.startswith("._"):
                continue
            state = self._read_path(path)
            if state is not None:
                yield state

    def manifest_path(self, dataset: DatasetName | str | None = None) -> Path:
        if dataset is None:
            return self.manifests_root / "manifest.jsonl"
        return self.manifests_root / normalize_dataset(dataset).value / "manifest.jsonl"

    def rebuild_manifest(self, dataset: DatasetName | str | None = None) -> Path:
        path = self.manifest_path(dataset)
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_name(".manifest.lock")
        with self._exclusive_lock(lock_path):
            states = list(self.iter_states(dataset))
            fd, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.", dir=path.parent
            )
            temporary = Path(temporary_name)
            fd_needs_close = True
            try:
                os.fchmod(fd, _PRIVATE_FILE_MODE)
                handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
                fd_needs_close = False
                with handle:
                    for state in states:
                        handle.write(
                            json.dumps(
                                state.model_dump(mode="json"), ensure_ascii=False
                            )
                        )
                        handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
                os.chmod(path, _PRIVATE_FILE_MODE)
            finally:
                if fd_needs_close:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                temporary.unlink(missing_ok=True)
        return path

    async def aread(self, dataset: DatasetName | str, vid: str) -> RunState | None:
        return await asyncio.to_thread(self.read, dataset, vid)

    async def awrite(self, state: RunState) -> RunState:
        return await asyncio.to_thread(self.write, state)

    async def astart_or_resume(
        self, dataset: DatasetName | str, vid: str, **kwargs: Any
    ) -> RunState:
        return await asyncio.to_thread(self.start_or_resume, dataset, vid, **kwargs)

    async def aupdate(
        self, dataset: DatasetName | str, vid: str, **changes: Any
    ) -> RunState:
        return await asyncio.to_thread(self.update, dataset, vid, **changes)

    async def amark_stage(
        self, dataset: DatasetName | str, vid: str, stage: RunStage | str, **kwargs: Any
    ) -> RunState:
        return await asyncio.to_thread(self.mark_stage, dataset, vid, stage, **kwargs)

    async def amark_terminal(
        self,
        dataset: DatasetName | str,
        vid: str,
        status: RunStatus | str,
        **kwargs: Any,
    ) -> RunState:
        return await asyncio.to_thread(
            self.mark_terminal, dataset, vid, status, **kwargs
        )

    async def arecord_task(
        self,
        dataset: DatasetName | str,
        vid: str,
        task_key: str,
        task_id: str,
        **kwargs: Any,
    ) -> RunState:
        return await asyncio.to_thread(
            self.record_task, dataset, vid, task_key, task_id, **kwargs
        )

    async def arecord_artifact(
        self,
        dataset: DatasetName | str,
        vid: str,
        artifact_key: str,
        path: Path | str,
    ) -> RunState:
        return await asyncio.to_thread(
            self.record_artifact, dataset, vid, artifact_key, path
        )

    async def arebuild_manifest(self, dataset: DatasetName | str | None = None) -> Path:
        return await asyncio.to_thread(self.rebuild_manifest, dataset)
