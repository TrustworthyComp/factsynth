from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import stat
import threading
import time

import pytest
from pydantic import ValidationError

from anchor.config import Settings
from anchor.storage import (
    ResumeAction,
    RunStage,
    RunState,
    RunStatus,
    StateStore,
)


def test_settings_read_secrets_but_never_serialize_them(tmp_path: Path) -> None:
    gpt_secret = "gpt-secret-value"
    t2v_secret = "t2v-secret-value"
    settings = Settings.from_env(
        {
            "GPT_API_KEY": gpt_secret,
            "T2V_API_KEY": t2v_secret,
            "T2V_PROVIDER": "kling",
            "T2V_MODEL": "kling-test-model",
            "GPT_BASE_URL": "https://llm.example.test/v1",
            "T2V_BASE_URL": "https://api.example.test/v1/videos/text2video",
            "DATASETS_ROOT": str(tmp_path / "data"),
            "FACTSYNTH_ROOT": str(tmp_path / "factsynth"),
            "TRUEAICODE_RUNTIME_ROOT": str(tmp_path / "runtime"),
            "LLM_CONCURRENCY": "7",
            "ASR_MODEL": "small",
        }
    )

    assert settings.gpt_api_key is not None
    assert settings.gpt_api_key.get_secret_value() == gpt_secret
    assert settings.t2v_api_key is not None
    assert settings.llm_concurrency == 7
    assert settings.shot_duration == 4
    assert settings.audit_frames_per_shot == 3
    assert settings.asr_model == "small"
    assert settings.asr_cache_root == tmp_path / "runtime" / "models" / "faster-whisper"
    serialized = settings.model_dump_json()
    safe = json.dumps(settings.safe_summary())
    for secret in (gpt_secret, t2v_secret):
        assert secret not in serialized
        assert secret not in safe
    assert "gpt_api_key" not in settings.model_dump()
    assert "t2v_api_key" not in settings.model_dump()


def test_fixed_generation_contract_rejects_accidental_drift() -> None:
    with pytest.raises(ValidationError, match="SHOT_DURATION"):
        Settings.from_env(
            {"SHOT_DURATION": "3"},
            require_api_keys=False,
        )


def test_state_path_atomic_updates_resume_and_manifest(tmp_path: Path) -> None:
    work = tmp_path / "work"
    manifests = tmp_path / "manifests"
    store = StateStore(work, manifests)
    state = store.start_or_resume(
        "fakesv",
        "vid-1",
        config_summary={"gpt_model": "gpt-5.4", "shot_duration": 4},
        data_fingerprint={"metadata_sha256": "abc"},
    )
    assert state.status is RunStatus.PENDING
    assert (
        store.state_path("FakeSV", "vid-1") == work / "FakeSV" / "vid-1" / "state.json"
    )

    state = store.mark_stage("FakeSV", "vid-1", RunStage.EDITOR)
    assert state.status is RunStatus.RUNNING
    state = store.record_task("FakeSV", "vid-1", "round-1/shot-1", "task-123")
    assert state.task_ids["round-1/shot-1"] == "task-123"
    state = store.record_artifact(
        "FakeSV", "vid-1", "claim_anchor", work / "FakeSV" / "vid-1" / "editor.json"
    )
    assert "claim_anchor" in state.artifacts
    assert store.resume_stage("FakeSV", "vid-1") is RunStage.EDITOR
    assert store.should_resume("FakeSV", "vid-1")

    final = tmp_path / "FactSynth" / "FakeSV" / "vid-1.mp4"
    final.parent.mkdir(parents=True)
    final.write_bytes(b"video")
    accepted = store.mark_terminal(
        "FakeSV",
        "vid-1",
        RunStatus.ACCEPTED,
        final_path=final,
        media_validated=True,
        audit_attempt=2,
    )
    assert accepted.terminal
    assert store.should_skip("FakeSV", "vid-1")
    assert not store.should_resume("FakeSV", "vid-1")

    manifest = store.rebuild_manifest("FakeSV")
    rows = [
        json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["vid"] == "vid-1"
    assert rows[0]["status"] == "accepted"
    assert rows[0]["config_summary"]["gpt_model"] == "gpt-5.4"

    final.unlink()
    assert store.resume_action("FakeSV", "vid-1") is ResumeAction.RESUME


def test_concurrent_record_task_preserves_both_read_modify_write_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = StateStore(tmp_path / "work", tmp_path / "manifests")
    store.start_or_resume("FakeSV", "shared-vid")

    original_read = store._read_path

    def delayed_read(path: Path):
        state = original_read(path)
        # Widen the lost-update window: without the per-vid lock, both threads
        # read the same old task mapping before either atomic write completes.
        time.sleep(0.05)
        return state

    monkeypatch.setattr(store, "_read_path", delayed_read)
    start = threading.Barrier(3)

    def record(task_key: str, task_id: str, task_status: str) -> None:
        start.wait(timeout=2)
        store.record_task(
            "FakeSV",
            "shared-vid",
            task_key,
            task_id,
            task_status=task_status,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            record, "round-1/shot-1", "task-one", "submitted"
        )
        second = executor.submit(
            record, "round-1/shot-2", "task-two", "processing"
        )
        start.wait(timeout=2)
        first.result(timeout=5)
        second.result(timeout=5)

    state = store.read("FakeSV", "shared-vid")
    assert state is not None
    assert state.task_ids == {
        "round-1/shot-1": "task-one",
        "round-1/shot-2": "task-two",
    }
    assert state.task_statuses == {
        "round-1/shot-1": "submitted",
        "round-1/shot-2": "processing",
    }


def test_non_video_terminal_states_resume_without_output_video(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "work", tmp_path / "manifests")
    state = store.mark_terminal(
        "WildFake",
        "wf-missing",
        RunStatus.SKIPPED_MISSING_FRAMES,
        last_error="missing frame 7",
    )
    assert state.stage is RunStage.TERMINAL
    assert store.should_skip("WildFake", "wf-missing")

    discarded = store.mark_terminal(
        "WildFake",
        "wf-unfaithful",
        RunStatus.DISCARDED_UNFAITHFUL,
        audit_attempt=3,
    )
    assert discarded.terminal
    assert store.should_skip("WildFake", "wf-unfaithful")


def test_submit_unknown_demands_reconciliation_and_preserves_no_fake_task_id(
    tmp_path: Path,
) -> None:
    store = StateStore(tmp_path / "work")
    store.start_or_resume("FakeSV", "ambiguous")
    state = store.mark_stage("FakeSV", "ambiguous", RunStage.GENERATION)
    assert state.stage is RunStage.GENERATION
    state = store.mark_submit_unknown(
        "FakeSV", "ambiguous", last_error="connection dropped after POST"
    )
    assert state.status is RunStatus.SUBMIT_UNKNOWN
    assert state.task_ids == {}
    assert store.resume_action("FakeSV", "ambiguous") is ResumeAction.INSPECT_SUBMISSION
    assert not store.should_skip("FakeSV", "ambiguous")
    assert not store.should_resume("FakeSV", "ambiguous")


def test_state_rejects_secret_bearing_config_keys() -> None:
    with pytest.raises(ValidationError, match="secret-bearing key"):
        RunState(
            dataset="FakeSV",
            vid="vid",
            config_summary={"GPT_API_KEY": "must-not-persist"},
        )


def test_async_state_helpers(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = StateStore(tmp_path / "work", tmp_path / "manifests")
        await store.astart_or_resume("WildFake", "async-vid")
        state = await store.amark_stage("WildFake", "async-vid", RunStage.PRODUCER)
        assert state.stage is RunStage.PRODUCER
        state = await store.arecord_task(
            "WildFake", "async-vid", "round-1/shot-1", "task-async"
        )
        assert state.task_ids["round-1/shot-1"] == "task-async"
        path = await store.arebuild_manifest()
        assert path.is_file()

    asyncio.run(scenario())


def _file_mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_state_manifest_atomic_temps_and_locks_are_private(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_atomic_sources: list[tuple[str, int]] = []
    real_replace = os.replace

    def checked_replace(
        source: str | bytes | os.PathLike[str],
        destination: str | bytes | os.PathLike[str],
    ) -> None:
        source_path = Path(source)
        observed_atomic_sources.append((source_path.name, _file_mode(source_path)))
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", checked_replace)

    work = tmp_path / "work"
    manifests = tmp_path / "manifests"
    store = StateStore(work, manifests)
    with store.run_lease("FakeSV", "private-vid"):
        assert _file_mode(work / "FakeSV" / "private-vid" / ".run.lock") == 0o600

    store.start_or_resume("FakeSV", "private-vid")
    state = store.record_task(
        "FakeSV",
        "private-vid",
        "round-1/shot-1",
        "provider-task-id",
        task_status="processing",
    )
    manifest = store.rebuild_manifest("FakeSV")

    state_path = store.state_path("FakeSV", "private-vid")
    assert state.task_ids["round-1/shot-1"] == "provider-task-id"
    assert store.read("FakeSV", "private-vid") == state
    for private_path in (
        state_path,
        state_path.with_name(".state.lock"),
        state_path.with_name(".run.lock"),
        manifest,
        manifest.with_name(".manifest.lock"),
    ):
        assert _file_mode(private_path) == 0o600

    assert observed_atomic_sources
    assert any(name.startswith(".state.json.") for name, _ in observed_atomic_sources)
    assert any(name.startswith(".manifest.jsonl.") for name, _ in observed_atomic_sources)
    assert all(mode == 0o600 for _, mode in observed_atomic_sources)
    assert not list(state_path.parent.glob(".state.json.*"))
    assert not list(manifest.parent.glob(".manifest.jsonl.*"))


def test_resume_hardens_legacy_state_without_losing_progress(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "work", tmp_path / "manifests")
    store.start_or_resume("WildFake", "legacy-vid")
    before = store.record_task(
        "WildFake",
        "legacy-vid",
        "round-2/shot-3",
        "legacy-task-id",
        task_status="submitted",
    )
    state_path = store.state_path("WildFake", "legacy-vid")
    os.chmod(state_path, 0o644)

    resumed = store.start_or_resume("WildFake", "legacy-vid")

    assert resumed.task_ids == before.task_ids
    assert resumed.task_statuses == before.task_statuses
    assert resumed.stage is before.stage
    assert resumed.status is before.status
    assert resumed.created_at == before.created_at
    assert _file_mode(state_path) == 0o600
