from __future__ import annotations

import json
from pathlib import Path

import pytest

from anchor.cli import main
from anchor.io_utils import atomic_write_json, read_json
from anchor.storage import ResumeAction, RunStatus, StateStore


def configure_cli_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[Path, tuple[str, str]]:
    factsynth_root = tmp_path / "factsynth"
    secrets = ("unit-test-gpt-secret", "unit-test-t2v-secret")
    monkeypatch.setenv("FACTSYNTH_ROOT", str(factsynth_root))
    monkeypatch.setenv("DATASETS_ROOT", str(tmp_path / "datasets"))
    monkeypatch.setenv("TRUEAICODE_ROOT", str(tmp_path / "code"))
    monkeypatch.setenv("TRUEAICODE_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("GPT_API_KEY", secrets[0])
    monkeypatch.setenv("KLING_API_KEY", secrets[1])
    monkeypatch.setenv("GPT_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("GPT_MODEL", "gpt-5.4")
    monkeypatch.setenv("T2V_PROVIDER", "kling")
    monkeypatch.setenv(
        "KLING_BASE_URL",
        "https://api.example.test/v1/videos/text2video",
    )
    monkeypatch.setenv("KLING_MODEL", "kling-test-model")
    monkeypatch.setenv("T2V_QUALITY", "std")
    monkeypatch.setenv(
        "RUN_NAMESPACE",
        "run",
    )
    monkeypatch.setenv("T2V_NATIVE_RESOLUTION", "720p")
    monkeypatch.setenv("T2V_DELIVERY_RESOLUTION", "480p")
    return factsynth_root, secrets


def seed_reconciliation_case(
    factsynth_root: Path,
    *,
    dataset: str = "FakeSV",
    vid: str = "vid-reconcile",
    submit_unknown_state: bool = True,
) -> tuple[StateStore, Path]:
    store = StateStore(
        factsynth_root / "work" / "run",
        factsynth_root
        / "manifests"
        / "run",
    )
    store.start_or_resume(dataset, vid)
    if submit_unknown_state:
        store.mark_submit_unknown(
            dataset,
            vid,
            last_error="connection dropped after POST",
        )
    task_file = (
        factsynth_root
        / "work"
        / "run"
        / dataset
        / vid
        / "rounds"
        / "01"
        / "shots"
        / "S1"
        / "task.json"
    )
    atomic_write_json(
        task_file,
        {
            "status": "submit_unknown",
            "payload_sha256": "test-payload-sha256",
            "error": "ReadTimeout",
        },
    )
    return store, task_file


def cli_prefix(tmp_path: Path) -> list[str]:
    return [
        "--env-file",
        str(tmp_path / "does-not-exist.env"),
        "reconcile-submit",
    ]


def assert_secrets_absent(secrets: tuple[str, str], *values: str) -> None:
    combined = "\n".join(values)
    for secret in secrets:
        assert secret not in combined


def test_reconcile_submit_found_task_restores_task_id_without_secret_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    factsynth_root, secrets = configure_cli_environment(monkeypatch, tmp_path)
    store, task_file = seed_reconciliation_case(factsynth_root)

    exit_code = main(
        [
            *cli_prefix(tmp_path),
            "--task-file",
            str(task_file),
            "--task-id",
            "provider-task-123",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    output = json.loads(captured.out)
    assert output["status"] == "reconciled"
    assert output["operator_assertion"] == "provider_task_found"
    task_record = read_json(task_file)
    assert task_record["status"] == "submitted"
    assert task_record["task_id"] == "provider-task-123"
    assert (
        task_record["reconciliation"]["operator_assertion"]
        == "provider_task_found"
    )
    state = store.read("FakeSV", "vid-reconcile")
    assert state is not None
    assert state.status is RunStatus.RUNNING
    assert state.task_ids == {"reconciled_shots_S1": "provider-task-123"}
    assert state.task_statuses == {"reconciled_shots_S1": "submitted"}
    assert_secrets_absent(
        secrets,
        captured.out,
        captured.err,
        task_file.read_text(encoding="utf-8"),
        store.state_path("FakeSV", "vid-reconcile").read_text(encoding="utf-8"),
    )


def test_reconcile_submit_not_created_archives_task_and_makes_state_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    factsynth_root, _secrets = configure_cli_environment(monkeypatch, tmp_path)
    store, task_file = seed_reconciliation_case(factsynth_root)

    exit_code = main(
        [
            *cli_prefix(tmp_path),
            "--task-file",
            str(task_file),
            "--confirm-not-created",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert not task_file.exists()
    archives = list(task_file.parent.glob("task.json.*.reconciled"))
    assert len(archives) == 1
    archived_record = read_json(archives[0])
    assert archived_record["status"] == "reconciled_not_created"
    assert (
        archived_record["reconciliation"]["operator_assertion"]
        == "provider_confirmed_not_created"
    )
    state = store.read("FakeSV", "vid-reconcile")
    assert state is not None
    assert state.status is RunStatus.RETRYABLE_ERROR
    assert state.task_ids == {}
    assert (
        state.last_error
        == "ambiguous submission manually confirmed not created"
    )
    assert (
        store.resume_action("FakeSV", "vid-reconcile")
        is ResumeAction.RESUME
    )


def test_reconcile_submit_rejects_dataset_or_vid_path_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    factsynth_root, _secrets = configure_cli_environment(monkeypatch, tmp_path)
    store, task_file = seed_reconciliation_case(factsynth_root)

    exit_code = main(
        [
            *cli_prefix(tmp_path),
            "--task-file",
            str(task_file),
            "--dataset",
            "WildFake",
            "--vid",
            "vid-reconcile",
            "--task-id",
            "must-not-be-recorded",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "--dataset/--vid do not match the task-file path" in captured.err
    assert read_json(task_file)["status"] == "submit_unknown"
    state = store.read("FakeSV", "vid-reconcile")
    assert state is not None
    assert state.status is RunStatus.SUBMIT_UNKNOWN
    assert state.task_ids == {}


def test_reconcile_submit_rejects_non_ambiguous_per_vid_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    factsynth_root, _secrets = configure_cli_environment(monkeypatch, tmp_path)
    store, task_file = seed_reconciliation_case(
        factsynth_root,
        submit_unknown_state=False,
    )

    exit_code = main(
        [
            *cli_prefix(tmp_path),
            "--task-file",
            str(task_file),
            "--task-id",
            "must-not-be-recorded",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "per-vid state is not submit_unknown" in captured.err
    assert read_json(task_file)["status"] == "submit_unknown"
    state = store.read("FakeSV", "vid-reconcile")
    assert state is not None
    assert state.status is RunStatus.PENDING
    assert state.task_ids == {}
