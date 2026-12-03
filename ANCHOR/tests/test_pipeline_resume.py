from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from anchor.datasets import DatasetName, DatasetSample, SkippedSample
from anchor.errors import (
    MediaValidationError,
    T2VPollTimeout,
    T2VRequestError,
    T2VSubmissionRejected,
)
from anchor.io_utils import atomic_write_json, read_json, sha256_file, sha256_json
from anchor.pipeline import AnchorPipeline, _gather_shots_fail_fast_on_timeout
from anchor.storage import RunStatus, StateStore
from anchor.seedance_t2v import (
    SEEDANCE_PROVIDER,
    SeedanceClient,
    build_seedance_payload,
    build_seedance_route_descriptor,
)


SEEDANCE_BASE_URL = "https://api.example.test/v3/contents/generations/tasks"
ALTERNATE_SEEDANCE_BASE_URL = "https://alternate.example.test/custom/tasks"


class FakeMedia:
    def __init__(self) -> None:
        self.watermark_calls = 0

    async def validate_video(self, path: Path, **_: object) -> object:
        if not path.is_file():
            raise MediaValidationError(f"missing media: {path}")
        return object()

    async def add_watermark(self, source: Path, destination: Path) -> None:
        self.watermark_calls += 1
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes() + b":watermarked")


def bare_pipeline(*, states: StateStore | None = None) -> AnchorPipeline:
    pipeline = object.__new__(AnchorPipeline)
    pipeline.media = FakeMedia()
    pipeline._contract_sha256 = "c" * 64
    if states is not None:
        pipeline.states = states
    return pipeline


@pytest.mark.parametrize(
    ("provider", "native_resolution", "expected_short_edge"),
    [
        ("seedance", "480p", 480),
        ("kling", "720p", 720),
    ],
)
def test_raw_expected_short_edge_follows_provider_contract(
    provider: str,
    native_resolution: str,
    expected_short_edge: int,
) -> None:
    pipeline = bare_pipeline()
    pipeline.settings = SimpleNamespace(
        t2v_provider=provider,
        t2v_native_resolution=native_resolution,
    )

    assert pipeline._raw_expected_short_edge() == expected_short_edge


def test_only_seedance_480p_false_rejections_are_recoverable() -> None:
    pipeline = bare_pipeline()
    pipeline.settings = SimpleNamespace(
        t2v_provider="seedance",
        t2v_native_resolution="480p",
    )
    record = {
        "status": "invalid_media",
        "task_id": "task-123",
        "last_query": {
            "status": "succeeded",
            "content": {"video_url": "[redacted-url]"},
        },
        "media_error": (
            "MediaValidationError: Video is not 720p-class (864x496): "
            "/tmp/raw.mp4"
        ),
    }

    assert pipeline._is_recoverable_seedance_480p_rejection(record)

    record["media_error"] = (
        "MediaValidationError: Video is not 480p-class (640x640): /tmp/raw.mp4"
    )
    assert pipeline._is_recoverable_seedance_480p_rejection(record)

    record["media_error"] = (
        "MediaValidationError: Video is not 480p-class (320x180): /tmp/raw.mp4"
    )
    assert not pipeline._is_recoverable_seedance_480p_rejection(record)


def test_sample_recovery_detects_only_persisted_seedance_false_rejections(
    tmp_path: Path,
) -> None:
    pipeline = bare_pipeline()
    pipeline.settings = SimpleNamespace(
        t2v_provider="seedance",
        t2v_native_resolution="480p",
    )
    task_path = tmp_path / "rounds" / "01" / "shots" / "S1" / "task.json"
    task_path.parent.mkdir(parents=True)
    atomic_write_json(
        task_path,
        {
            "status": "invalid_media",
            "task_id": "task-123",
            "last_query": {
                "status": "succeeded",
                "content": {"video_url": "[redacted-url]"},
            },
            "media_error": (
                "MediaValidationError: Video is not 720p-class (496x864): "
                "/tmp/raw.mp4"
            ),
        },
    )

    assert pipeline._sample_has_recoverable_seedance_480p_rejection(tmp_path)

    record = read_json(task_path)
    record["last_query"]["status"] = "running"
    atomic_write_json(task_path, record)
    assert not pipeline._sample_has_recoverable_seedance_480p_rejection(tmp_path)

    record["media_error"] = (
        "MediaValidationError: Video is not 720p-class (864x496): /tmp/raw.mp4"
    )
    pipeline.settings = SimpleNamespace(
        t2v_provider="kling",
        t2v_native_resolution="720p",
    )
    assert not pipeline._is_recoverable_seedance_480p_rejection(record)


@pytest.mark.asyncio
async def test_seedance_existing_task_id_is_reused_without_post(
    tmp_path: Path,
) -> None:
    client = SeedanceClient(
        api_key="test-key",
        base_url=SEEDANCE_BASE_URL,
        poll_interval_seconds=0.001,
        max_poll_seconds=0.1,
        request_timeout_seconds=1.0,
        model="seedance-test-model",
    )
    prompt = "A calm, factual four-second news shot."
    ratio = "16:9"
    task_path = tmp_path / "task.json"
    request_path = tmp_path / "request.json"
    atomic_write_json(
        task_path,
        {
            "status": "invalid_media",
            "task_id": "task-existing",
            "provider_id": client.provider_id,
            "route_fingerprint": client.route_fingerprint,
            "payload_sha256": sha256_json(client.build_payload(prompt, ratio)),
        },
        mode=0o600,
    )
    calls: list[httpx.Request] = []

    def reject_network(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError("existing task recovery must not make a POST")

    headers = client.client.headers.copy()
    await client.client.aclose()
    client.client = httpx.AsyncClient(
        headers=headers,
        transport=httpx.MockTransport(reject_network),
        follow_redirects=False,
        trust_env=False,
    )
    try:
        task_id = await client.submit(
            prompt=prompt,
            ratio=ratio,
            request_path=request_path,
            task_path=task_path,
        )
    finally:
        await client.aclose()

    assert task_id == "task-existing"
    assert calls == []
    assert not request_path.exists()


@pytest.mark.asyncio
async def test_seedance_drain_mode_reuses_existing_but_rejects_new_post(
    tmp_path: Path,
) -> None:
    client = SeedanceClient(
        api_key="test-key",
        base_url=SEEDANCE_BASE_URL,
        allow_new_submissions=False,
        request_timeout_seconds=1.0,
        model="seedance-test-model",
    )
    prompt = "A calm, factual four-second news shot."
    ratio = "16:9"
    existing_task = tmp_path / "existing-task.json"
    existing_request = tmp_path / "existing-request.json"
    atomic_write_json(
        existing_task,
        {
            "status": "running",
            "task_id": "task-existing",
            "provider_id": client.provider_id,
            "route_fingerprint": client.route_fingerprint,
            "payload_sha256": sha256_json(client.build_payload(prompt, ratio)),
        },
        mode=0o600,
    )
    try:
        assert (
            await client.submit(
                prompt=prompt,
                ratio=ratio,
                request_path=existing_request,
                task_path=existing_task,
            )
            == "task-existing"
        )
        with pytest.raises(
            T2VRequestError, match="disabled for provider-drain mode"
        ):
            await client.submit(
                prompt=prompt,
                ratio=ratio,
                request_path=tmp_path / "new-request.json",
                task_path=tmp_path / "new-task.json",
            )
    finally:
        await client.aclose()

    assert not (tmp_path / "new-task.json").exists()
    assert not (tmp_path / "new-request.json").exists()


@pytest.mark.asyncio
async def test_seedance_poll_timeout_is_deferred_without_post(
    tmp_path: Path,
) -> None:
    client = SeedanceClient(
        api_key="test-key",
        base_url=SEEDANCE_BASE_URL,
        poll_interval_seconds=0.001,
        max_poll_seconds=0.02,
        request_timeout_seconds=1.0,
        model="seedance-test-model",
    )
    task_path = tmp_path / "task.json"
    atomic_write_json(
        task_path,
        {
            "status": "submitted",
            "task_id": "task-existing",
            "provider_id": client.provider_id,
            "route_fingerprint": client.route_fingerprint,
            "payload_sha256": "a" * 64,
        },
        mode=0o600,
    )
    methods: list[str] = []

    def keep_running(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        return httpx.Response(
            200,
            json={"id": "task-existing", "status": "running"},
        )

    headers = client.client.headers.copy()
    await client.client.aclose()
    client.client = httpx.AsyncClient(
        headers=headers,
        transport=httpx.MockTransport(keep_running),
        follow_redirects=False,
        trust_env=False,
    )
    try:
        with pytest.raises(T2VPollTimeout, match="polling limit"):
            await client.poll("task-existing", task_path=task_path)
    finally:
        await client.aclose()

    assert methods
    assert set(methods) == {"GET"}
    assert read_json(task_path)["status"] == "running"


def test_pipeline_marks_poll_timeout_deferred_and_resumable(
    tmp_path: Path,
) -> None:
    store = StateStore(tmp_path / "work", tmp_path / "manifests")
    store.start_or_resume(DatasetName.WILDFAKE, "vid-timeout")
    pipeline = bare_pipeline(states=store)
    pipeline.sample_sem = asyncio.Semaphore(1)

    sample = DatasetSample(
        vid="vid-timeout",
        dataset=DatasetName.WILDFAKE,
        split="test",
        frames=tuple(tmp_path / f"{index}.png" for index in range(8)),
        frames_complete=True,
        missing_frames=(),
        title="title",
        ocr=None,
        text="title",
        annotation="真",
        label=0,
        transcript=None,
    )

    async def time_out(_: DatasetSample) -> object:
        raise T2VPollTimeout("Seedance task exceeded 1200s polling limit")

    pipeline.run_sample = time_out  # type: ignore[method-assign]
    outcome = asyncio.run(pipeline._guarded_sample(sample))
    state = store.read(DatasetName.WILDFAKE, "vid-timeout")

    assert outcome.status == RunStatus.DEFERRED_TIMEOUT.value
    assert state is not None
    assert state.status is RunStatus.DEFERRED_TIMEOUT
    assert state.retry_count == 0
    assert store.should_resume(DatasetName.WILDFAKE, "vid-timeout")


@pytest.mark.asyncio
async def test_shot_timeout_cancels_sibling_local_poll() -> None:
    sibling_cancelled = asyncio.Event()

    async def time_out() -> object:
        raise T2VPollTimeout("one shot exceeded 1200s")

    async def wait_forever() -> object:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            sibling_cancelled.set()
            raise

    tasks = [
        asyncio.create_task(time_out()),
        asyncio.create_task(wait_forever()),
    ]
    with pytest.raises(T2VPollTimeout, match="exceeded 1200s"):
        await _gather_shots_fail_fast_on_timeout(tasks)  # type: ignore[arg-type]

    assert sibling_cancelled.is_set()
    assert tasks[1].cancelled()


def test_pipeline_marks_definitive_submission_rejection_permanent(
    tmp_path: Path,
) -> None:
    store = StateStore(tmp_path / "work", tmp_path / "manifests")
    store.start_or_resume(DatasetName.WILDFAKE, "vid-rejected")
    pipeline = bare_pipeline(states=store)
    pipeline.sample_sem = asyncio.Semaphore(1)

    sample = DatasetSample(
        vid="vid-rejected",
        dataset=DatasetName.WILDFAKE,
        split="test",
        frames=tuple(tmp_path / f"{index}.png" for index in range(8)),
        frames_complete=True,
        missing_frames=(),
        title="title",
        ocr=None,
        text="title",
        annotation="真",
        label=0,
        transcript=None,
    )

    async def reject(_: DatasetSample) -> object:
        raise T2VSubmissionRejected(
            "Seedance submission failed with HTTP 404 (ModelNotOpen)"
        )

    pipeline.run_sample = reject  # type: ignore[method-assign]
    outcome = asyncio.run(pipeline._guarded_sample(sample))
    state = store.read(DatasetName.WILDFAKE, "vid-rejected")

    assert outcome.status == RunStatus.FAILED_PERMANENT.value
    assert state is not None
    assert state.status is RunStatus.FAILED_PERMANENT
    assert state.retry_count == 0


@pytest.mark.asyncio
async def test_seedance_routes_are_isolated_by_the_configured_endpoint(
    tmp_path: Path,
) -> None:
    first = SeedanceClient(
        api_key="test-key",
        base_url=SEEDANCE_BASE_URL,
        provider_id=SEEDANCE_PROVIDER,
        model="seedance-test-model",
    )
    second = SeedanceClient(
        api_key="test-key",
        base_url=ALTERNATE_SEEDANCE_BASE_URL,
        provider_id=SEEDANCE_PROVIDER,
        model="seedance-test-model",
    )
    calls: list[httpx.Request] = []

    def reject_network(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError("a different endpoint must not reuse or resubmit the task")

    headers = second.client.headers.copy()
    await second.client.aclose()
    second.client = httpx.AsyncClient(
        headers=headers,
        transport=httpx.MockTransport(reject_network),
        follow_redirects=False,
        trust_env=False,
    )
    task_path = tmp_path / "task.json"
    prompt = "A factual four-second news shot."
    atomic_write_json(
        task_path,
        {
            "status": "submitted",
            "task_id": "task-existing",
            "provider_id": SEEDANCE_PROVIDER,
            "route_fingerprint": first.route_fingerprint,
            "payload_sha256": sha256_json(first.build_payload(prompt, "16:9")),
        },
    )
    try:
        assert first.provider_id == second.provider_id == "seedance"
        assert first.submit_url == SEEDANCE_BASE_URL
        assert second.submit_url == ALTERNATE_SEEDANCE_BASE_URL
        assert first.route_fingerprint != second.route_fingerprint
        with pytest.raises(T2VRequestError, match="route"):
            await second.submit(
                prompt=prompt,
                ratio="16:9",
                request_path=tmp_path / "request.json",
                task_path=task_path,
            )
        assert calls == []
        assert read_json(task_path)["task_id"] == "task-existing"
    finally:
        await first.aclose()
        await second.aclose()


def test_finalize_persists_and_verifies_content_provenance(tmp_path: Path) -> None:
    pipeline = bare_pipeline()
    assembled = tmp_path / "rounds" / "01" / "assembled.mp4"
    assembled.parent.mkdir(parents=True)
    assembled.write_bytes(b"deterministic-assembly")
    shots = [
        {"shot_id": "S1", "video_sha256": "1" * 64},
        {"shot_id": "S2", "video_sha256": "2" * 64},
    ]
    assembly_fingerprint = sha256_json(shots)
    assembled_inputs = assembled.with_name("assembled.inputs.json")
    atomic_write_json(
        assembled_inputs,
        {
            "fingerprint": assembly_fingerprint,
            "shots": shots,
            "assembled_sha256": sha256_file(assembled),
        },
    )
    final_path = tmp_path / "FactSynth" / "FakeSV" / "vid.mp4"
    final_metadata = tmp_path / "work" / "final.json"
    watermarked_path = tmp_path / "FactSynth" / "watermarked" / "FakeSV" / "vid.mp4"
    watermark_metadata = tmp_path / "work" / "watermark.json"

    asyncio.run(
        pipeline._finalize(
            assembled=assembled,
            assembled_inputs_path=assembled_inputs,
            assembly_fingerprint=assembly_fingerprint,
            final_path=final_path,
            final_metadata_path=final_metadata,
            watermarked_path=watermarked_path,
            watermark_metadata_path=watermark_metadata,
            expected_duration=8.0,
            ratio="16:9",
            target_dimensions=(854, 480),
        )
    )

    final_record = read_json(final_metadata)
    watermark_record = read_json(watermark_metadata)
    assert final_record["final_sha256"] == sha256_file(final_path)
    assert final_record["version"] == 2
    assert final_record["pipeline_contract_sha256"] == "c" * 64
    assert final_record["provider_generate_audio"] is False
    assert final_record["audio_handling"] == "preserve-if-returned-else-silence"
    assert final_record["assembled_fingerprint"] == assembly_fingerprint
    assert final_record["expected_duration"] == 8.0
    assert watermark_record["source_final_sha256"] == final_record["final_sha256"]
    assert watermark_record["watermarked_sha256"] == sha256_file(watermarked_path)

    validated = asyncio.run(
        pipeline._validate_accepted_final(
            final_path=final_path,
            metadata_path=final_metadata,
            ratio="16:9",
            target_dimensions=(854, 480),
        )
    )
    assert validated["final_sha256"] == final_record["final_sha256"]

    watermark_record["source_final_sha256"] = "0" * 64
    atomic_write_json(watermark_metadata, watermark_record)
    calls_before = pipeline.media.watermark_calls
    asyncio.run(
        pipeline._ensure_watermark(
            final_path=final_path,
            final_sha256=final_record["final_sha256"],
            watermarked_path=watermarked_path,
            metadata_path=watermark_metadata,
            expected_duration=8.0,
            ratio="16:9",
            target_dimensions=(854, 480),
        )
    )
    assert pipeline.media.watermark_calls == calls_before + 1
    assert read_json(watermark_metadata)["source_final_sha256"] == sha256_file(final_path)

    final_path.write_bytes(b"tampered-final")
    assert assembled.read_bytes() == b"deterministic-assembly"
    with pytest.raises(MediaValidationError, match="provenance"):
        asyncio.run(
            pipeline._validate_accepted_final(
                final_path=final_path,
                metadata_path=final_metadata,
                ratio="16:9",
                target_dimensions=(854, 480),
            )
        )


def test_skipped_inputs_do_not_overwrite_a_stronger_terminal(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "work", tmp_path / "manifests")
    final_path = tmp_path / "final.mp4"
    final_path.write_bytes(b"final")
    store.start_or_resume(DatasetName.FAKESV, "vid-accepted")
    store.mark_terminal(
        DatasetName.FAKESV,
        "vid-accepted",
        RunStatus.ACCEPTED,
        final_path=final_path,
        media_validated=True,
        audit_attempt=2,
    )
    pipeline = bare_pipeline(states=store)
    skipped = SkippedSample(
        vid="vid-accepted",
        dataset=DatasetName.FAKESV,
        split="test",
        status="skipped_missing_frames",
        reason="frames disappeared after completion",
        missing_frames=(3,),
    )

    asyncio.run(pipeline._record_skipped((skipped,)))
    state = store.read(DatasetName.FAKESV, "vid-accepted")
    assert state is not None
    assert state.status is RunStatus.ACCEPTED
    assert state.audit_attempt == 2

    sample = DatasetSample(
        vid="vid-accepted",
        dataset=DatasetName.FAKESV,
        split="test",
        frames=tuple(tmp_path / f"{index}.png" for index in range(8)),
        frames_complete=False,
        missing_frames=(3,),
        title="title",
        ocr=None,
        text="title",
        annotation="真",
        label=0,
        transcript=None,
    )
    outcome = asyncio.run(pipeline.run_sample(sample))
    assert outcome.status == RunStatus.ACCEPTED.value
    assert store.read(DatasetName.FAKESV, "vid-accepted").status is RunStatus.ACCEPTED


def test_dependency_artifact_guards_detect_later_and_derived_files(
    tmp_path: Path,
) -> None:
    rounds = tmp_path / "rounds"
    current = rounds / "01"
    current.mkdir(parents=True)
    producer = current / "producer.json"
    producer_inputs = current / "producer.inputs.json"
    producer.write_text("{}", encoding="utf-8")
    producer_inputs.write_text("{}", encoding="utf-8")

    assert not AnchorPipeline._later_round_exists(rounds, 1, 3)
    assert not AnchorPipeline._round_has_derived_artifacts(
        current, excluded=(producer, producer_inputs)
    )

    task = current / "shots" / "S1" / "task.json"
    task.parent.mkdir(parents=True)
    task.write_text("{}", encoding="utf-8")
    assert AnchorPipeline._round_has_derived_artifacts(
        current, excluded=(producer, producer_inputs)
    )
    assert AnchorPipeline._tree_has_files(rounds)

    (rounds / "03").mkdir()
    assert AnchorPipeline._later_round_exists(rounds, 1, 3)


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "http://api.example.test/tasks",
        "https://user:password@api.example.test/tasks",
        "https://api.example.test/tasks?token=secret",
        "https://api.example.test/tasks#fragment",
    ],
)
def test_seedance_requires_a_credential_free_https_endpoint(base_url: str) -> None:
    with pytest.raises(ValueError, match="T2V_BASE_URL"):
        SeedanceClient(api_key="test-key", base_url=base_url, model="seedance-test-model")


def test_seedance_route_uses_the_configured_endpoint() -> None:
    descriptor = build_seedance_route_descriptor(base_url=f"{SEEDANCE_BASE_URL}/", model="seedance-test-model")
    assert descriptor["provider_id"] == SEEDANCE_PROVIDER
    assert descriptor["submit_url"] == SEEDANCE_BASE_URL
    assert descriptor["poll_url_template"] == f"{SEEDANCE_BASE_URL}/{{task_id}}"


@pytest.mark.parametrize("model", ["", "   "])
def test_seedance_rejects_an_empty_user_model(model: str) -> None:
    with pytest.raises(ValueError, match="MODEL|model"):
        SeedanceClient(api_key="test-key", base_url=SEEDANCE_BASE_URL, model=model)


@pytest.mark.parametrize("model", ["seedance-test-model", "seedance-test-model-v2"])
def test_seedance_payload_uses_the_user_model(model: str) -> None:
    payload = build_seedance_payload("A verified factual shot.", "16:9", model=model)
    assert payload["model"] == model
    descriptor = build_seedance_route_descriptor(base_url=SEEDANCE_BASE_URL, model=model)
    assert descriptor["model"] == model
