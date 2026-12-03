"""Offline contract and security tests for the Kling-compatible adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest

import anchor.kling_t2v as t2v_module
from anchor.errors import AmbiguousSubmissionError, T2VRequestError
from anchor.io_utils import atomic_write_json, read_json, sha256_json
from anchor.kling_t2v import (
    ADAPTER_VERSION,
    KLING_PROVIDER,
    KLING_NATIVE_RESOLUTION,
    KLING_QUALITY,
    KlingClient,
    build_kling_payload,
    build_kling_route_descriptor,
)


KLING_TEST_MODEL = "kling-test-model"
BASE_URL = "https://api.example.test/v1/videos/text2video"
SUBMIT_URL = BASE_URL
POLL_URL = f"{SUBMIT_URL}/task-123"
PROMPT = "A calm newsroom presenter states a verified public fact."


def make_client(**overrides: Any) -> KlingClient:
    values: dict[str, Any] = {
        "api_key": "test-key",
        "base_url": BASE_URL,
        "model": KLING_TEST_MODEL,
        "provider_id": KLING_PROVIDER,
        "native_resolution": KLING_NATIVE_RESOLUTION,
        "quality": KLING_QUALITY,
        "duration_seconds": 4,
        "generate_audio": False,
        "provider_watermark": False,
        "poll_interval_seconds": 0.001,
        "max_poll_seconds": 0.1,
        "request_timeout_seconds": 1.0,
    }
    values.update(overrides)
    return KlingClient(**values)


async def install_api_transport(
    client: KlingClient,
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    headers = client.client.headers.copy()
    await client.client.aclose()
    client.client = httpx.AsyncClient(
        headers=headers,
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
        trust_env=False,
    )


def persist_submitted_task(
    client: KlingClient,
    task_path: Path,
    *,
    task_id: str = "task-123",
) -> None:
    atomic_write_json(
        task_path,
        {
            "status": "submitted",
            "task_id": task_id,
            "provider_id": KLING_PROVIDER,
            "route_fingerprint": client.route_fingerprint,
            "payload_sha256": sha256_json(
                client.build_payload(PROMPT, "16:9")
            ),
        },
        mode=0o600,
    )


def all_mapping_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        keys = {str(key).lower() for key in value}
        for item in value.values():
            keys.update(all_mapping_keys(item))
        return keys
    if isinstance(value, (list, tuple)):
        keys: set[str] = set()
        for item in value:
            keys.update(all_mapping_keys(item))
        return keys
    return set()


def test_route_descriptor_is_the_dedicated_kling_v3_contract() -> None:
    descriptor = build_kling_route_descriptor(base_url=f"{BASE_URL}/", model="kling-test-model")

    assert descriptor["provider_id"] == KLING_PROVIDER
    assert descriptor["adapter_version"] == ADAPTER_VERSION
    assert descriptor["model"] == KLING_TEST_MODEL
    assert descriptor["submit_url"] == SUBMIT_URL
    assert descriptor["poll_url_template"] == f"{SUBMIT_URL}/{{task_id}}"
    assert descriptor["native_resolution"] == "720p"
    assert descriptor["quality"] == "std"
    assert descriptor["delivery_resolution"] == "480p"
    assert descriptor["duration_seconds"] == 4
    assert descriptor["generate_audio"] is False
    assert descriptor["audio_parameter"] == "sound=off"
    assert descriptor["provider_watermark"] is False


def test_payload_is_exactly_std_four_seconds_with_sound_off() -> None:
    payload = build_kling_payload(PROMPT, "16:9", model="kling-test-model")

    assert payload == {
        "model_name": "kling-test-model",
        "prompt": PROMPT,
        "sound": "off",
        "mode": "std",
        "aspect_ratio": "16:9",
        "duration": "4",
    }
    assert not {"audio", "generate_audio", "native_audio"}.intersection(
        all_mapping_keys(payload)
    )
    assert "model" not in payload


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model": ""}, "T2V_MODEL"),
        ({"native_resolution": "480p"}, "720p"),
        ({"quality": "pro"}, "quality"),
        ({"duration_seconds": 5}, "4 seconds"),
        ({"generate_audio": True}, "disabled"),
        ({"provider_watermark": True}, "watermark"),
    ],
)
def test_constructor_rejects_contract_drift(
    overrides: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        make_client(**overrides)


@pytest.mark.asyncio
@pytest.mark.parametrize("task_field", ["id", "task_id"])
async def test_submit_uses_exact_url_body_and_accepts_both_task_fields(
    tmp_path: Path,
    task_field: str,
) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.method == "POST"
        assert str(request.url) == SUBMIT_URL
        assert request.headers["authorization"] == "Bearer test-key"
        assert json.loads(request.content) == {
            "model_name": "kling-test-model",
            "prompt": PROMPT,
            "sound": "off",
            "mode": "std",
            "aspect_ratio": "16:9",
            "duration": "4",
        }
        return httpx.Response(
            200,
            json={"code": 0, "data": {task_field: "task-123"}},
        )

    client = make_client()
    await install_api_transport(client, handler)
    request_path = tmp_path / "request.json"
    task_path = tmp_path / "task.json"

    try:
        first = await client.submit(
            prompt=PROMPT,
            ratio="16:9",
            request_path=request_path,
            task_path=task_path,
        )
        resumed = await client.submit(
            prompt=PROMPT,
            ratio="16:9",
            request_path=request_path,
            task_path=task_path,
        )
    finally:
        await client.aclose()

    assert first == resumed == "task-123"
    assert len(calls) == 1
    assert read_json(request_path) == {
        "model_name": "kling-test-model",
        "prompt": PROMPT,
        "sound": "off",
        "mode": "std",
        "aspect_ratio": "16:9",
        "duration": "4",
    }
    task = read_json(task_path)
    assert task["status"] == "submitted"
    assert task["task_id"] == "task-123"
    assert task["route_fingerprint"] == client.route_fingerprint
    assert request_path.stat().st_mode & 0o777 == 0o600
    assert task_path.stat().st_mode & 0o777 == 0o600
    assert task_path.with_suffix(".json.lock").stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_resume_rejects_payload_drift_without_another_post(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"data": {"id": "task-123"}})

    client = make_client()
    await install_api_transport(client, handler)
    request_path = tmp_path / "request.json"
    task_path = tmp_path / "task.json"

    try:
        await client.submit(
            prompt=PROMPT,
            ratio="16:9",
            request_path=request_path,
            task_path=task_path,
        )
        with pytest.raises(T2VRequestError, match="payload differs"):
            await client.submit(
                prompt="A different prompt must create a different retry record.",
                ratio="16:9",
                request_path=request_path,
                task_path=task_path,
            )
    finally:
        await client.aclose()

    assert calls == 1


@pytest.mark.asyncio
async def test_transport_ambiguity_is_frozen_after_one_post(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("unknown submit outcome", request=request)

    client = make_client()
    await install_api_transport(client, handler)
    task_path = tmp_path / "task.json"
    kwargs = {
        "prompt": PROMPT,
        "ratio": "16:9",
        "request_path": tmp_path / "request.json",
        "task_path": task_path,
    }

    try:
        with pytest.raises(AmbiguousSubmissionError):
            await client.submit(**kwargs)
        assert read_json(task_path)["status"] == "submit_unknown"
        with pytest.raises(AmbiguousSubmissionError):
            await client.submit(**kwargs)
    finally:
        await client.aclose()

    assert calls == 1
    assert read_json(task_path)["submit_attempt"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [302, 408, 425, 500, 503])
async def test_ambiguous_http_response_is_never_reposted(
    tmp_path: Path,
    status_code: int,
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, json={"detail": "ambiguous"})

    client = make_client()
    await install_api_transport(client, handler)
    task_path = tmp_path / "task.json"
    kwargs = {
        "prompt": PROMPT,
        "ratio": "16:9",
        "request_path": tmp_path / "request.json",
        "task_path": task_path,
    }

    try:
        with pytest.raises(AmbiguousSubmissionError):
            await client.submit(**kwargs)
        with pytest.raises(AmbiguousSubmissionError):
            await client.submit(**kwargs)
    finally:
        await client.aclose()

    assert calls == 1
    assert read_json(task_path)["status"] == "submit_unknown"


@pytest.mark.asyncio
async def test_malformed_success_response_is_frozen_and_not_reposted(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            content=b"not-json",
            headers={"content-type": "text/plain"},
        )

    client = make_client()
    await install_api_transport(client, handler)
    task_path = tmp_path / "task.json"
    kwargs = {
        "prompt": PROMPT,
        "ratio": "16:9",
        "request_path": tmp_path / "request.json",
        "task_path": task_path,
    }

    try:
        with pytest.raises(AmbiguousSubmissionError):
            await client.submit(**kwargs)
        with pytest.raises(AmbiguousSubmissionError):
            await client.submit(**kwargs)
    finally:
        await client.aclose()

    assert calls == 1
    assert read_json(task_path)["status"] == "submit_unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [
        {"id": "../escape"},
        {"id": "task-123", "task_id": "different-task"},
    ],
)
async def test_unsafe_or_conflicting_submit_task_id_is_frozen(
    tmp_path: Path,
    data: dict[str, str],
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"data": data})

    client = make_client()
    await install_api_transport(client, handler)
    task_path = tmp_path / "task.json"
    kwargs = {
        "prompt": PROMPT,
        "ratio": "16:9",
        "request_path": tmp_path / "request.json",
        "task_path": task_path,
    }

    try:
        with pytest.raises(AmbiguousSubmissionError):
            await client.submit(**kwargs)
        with pytest.raises(AmbiguousSubmissionError):
            await client.submit(**kwargs)
    finally:
        await client.aclose()

    assert calls == 1
    assert read_json(task_path)["status"] == "submit_unknown"
    assert {path.name for path in tmp_path.iterdir()} == {
        "request.json",
        "task.json",
        "task.json.lock",
    }


@pytest.mark.parametrize(
    "task_id",
    [
        "",
        "../task",
        "/absolute",
        "task/child",
        "task id",
        "task?secret=1",
        "task#fragment",
    ],
)
def test_task_id_validation_rejects_dangerous_values(task_id: str) -> None:
    with pytest.raises(ValueError, match="unsafe task"):
        KlingClient._validated_task_id(task_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("task_field", ["id", "task_id"])
async def test_poll_uses_exact_url_and_parses_succeed_task_result(
    tmp_path: Path,
    task_field: str,
) -> None:
    signed_url = (
        "https://cdn.example.test/video.mp4"
        "?X-Tos-Signature=secret-signature&token=secret-token"
    )
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.method == "GET"
        assert str(request.url) == POLL_URL
        return httpx.Response(
            200,
            json={
                "data": {
                    task_field: "task-123",
                    "status": "succeed",
                    "task_result": {
                        "videos": [{"url": signed_url}],
                    },
                    "authorization": "provider-secret",
                },
            },
        )

    client = make_client()
    await install_api_transport(client, handler)
    task_path = tmp_path / "task.json"
    persist_submitted_task(client, task_path)

    try:
        result = await client.poll("task-123", task_path=task_path)
    finally:
        await client.aclose()

    persisted_text = task_path.read_text(encoding="utf-8")
    persisted = read_json(task_path)
    assert len(calls) == 1
    assert result.status == "succeed"
    assert result.video_url == signed_url
    assert result.raw["data"]["task_result"]["videos"][0]["url"] == signed_url
    assert persisted["status"] == "succeed"
    assert (
        persisted["last_query"]["data"]["task_result"]["videos"][0]["url"]
        == "[redacted-url]"
    )
    assert persisted["last_query"]["data"]["authorization"] == "[redacted-secret]"
    assert "secret-signature" not in persisted_text
    assert "secret-token" not in persisted_text
    assert "provider-secret" not in persisted_text
    assert task_path.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_poll_rejects_a_different_returned_task_id(
    tmp_path: Path,
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": "different-task",
                    "status": "succeed",
                    "task_result": {
                        "videos": [
                            {"url": "https://cdn.example.test/video.mp4"}
                        ]
                    },
                }
            },
        )

    client = make_client()
    await install_api_transport(client, handler)
    task_path = tmp_path / "task.json"
    persist_submitted_task(client, task_path)

    try:
        with pytest.raises(T2VRequestError, match="different task"):
            await client.poll("task-123", task_path=task_path)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_download_uses_a_separate_client_without_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_requests: list[httpx.Request] = []
    constructor_kwargs: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(200, content=b"offline-video-bytes")

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    client = make_client()

    def download_client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        constructor_kwargs.update(kwargs)
        return real_async_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(
        t2v_module.httpx,
        "AsyncClient",
        download_client_factory,
    )
    destination = tmp_path / "raw.mp4"

    try:
        result = await client.download(
            "https://cdn.example.test/video.mp4?signature=ephemeral",
            destination,
            attempts=1,
        )
    finally:
        await client.aclose()

    assert result == destination
    assert destination.read_bytes() == b"offline-video-bytes"
    assert len(seen_requests) == 1
    assert str(seen_requests[0].url).startswith(
        "https://cdn.example.test/video.mp4"
    )
    assert "authorization" not in seen_requests[0].headers
    assert "test-key" not in str(seen_requests[0].headers)
    assert constructor_kwargs["follow_redirects"] is False
    assert constructor_kwargs["trust_env"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://cdn.example.test/video.mp4",
        "https://user:password@cdn.example.test/video.mp4",
        "https://localhost/video.mp4",
        "https://worker.local/video.mp4",
        "https://127.0.0.1/video.mp4",
        "https://10.0.0.7/video.mp4",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/video.mp4",
    ],
)
async def test_download_blocks_credentialed_or_ssrf_urls(
    tmp_path: Path,
    url: str,
) -> None:
    client = make_client()
    try:
        with pytest.raises(T2VRequestError):
            await client.download(url, tmp_path / "never-created.mp4", attempts=1)
    finally:
        await client.aclose()

    assert not (tmp_path / "never-created.mp4").exists()


@pytest.mark.asyncio
async def test_download_blocks_redirect_to_private_address(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(
            302,
            headers={"location": "https://127.0.0.1/internal.mp4"},
        )

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    client = make_client()

    def download_client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        return real_async_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(
        t2v_module.httpx,
        "AsyncClient",
        download_client_factory,
    )

    try:
        with pytest.raises(T2VRequestError, match="non-public"):
            await client.download(
                "https://cdn.example.test/video.mp4",
                tmp_path / "never-created.mp4",
                attempts=1,
            )
    finally:
        await client.aclose()

    assert len(seen_requests) == 1
    assert "authorization" not in seen_requests[0].headers
    assert not (tmp_path / "never-created.mp4").exists()

@pytest.mark.asyncio
async def test_poll_rejects_and_persists_unknown_provider_status(
    tmp_path: Path,
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": "task-123",
                    "status": "mystery_provider_state",
                }
            },
        )

    client = make_client()
    await install_api_transport(client, handler)
    task_path = tmp_path / "task.json"
    persist_submitted_task(client, task_path)

    try:
        with pytest.raises(T2VRequestError, match="unsupported task status"):
            await client.poll("task-123", task_path=task_path)
    finally:
        await client.aclose()

    assert read_json(task_path)["status"] == "mystery_provider_state"

@pytest.mark.asyncio
async def test_poll_data_array_processing_is_active_and_continues(
    tmp_path: Path,
) -> None:
    task_path = tmp_path / "task.json"
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": [
                        {
                            "id": "task-123",
                            "status": "processing",
                            "outputs": [],
                        }
                    ],
                    "message": "SUCCEED",
                },
            )
        assert read_json(task_path)["status"] == "processing"
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": "task-123",
                    "status": "succeed",
                    "task_result": {
                        "videos": [
                            {"url": "https://cdn.example.test/final.mp4"}
                        ]
                    },
                }
            },
        )

    client = make_client()
    await install_api_transport(client, handler)
    persist_submitted_task(client, task_path)

    try:
        result = await client.poll("task-123", task_path=task_path)
    finally:
        await client.aclose()

    assert calls == 2
    assert result.status == "succeed"
    assert result.video_url == "https://cdn.example.test/final.mp4"


@pytest.mark.asyncio
async def test_poll_data_array_succeed_parses_outputs_url(
    tmp_path: Path,
) -> None:
    signed_url = (
        "https://cdn.example.test/result.mp4"
        "?signature=ephemeral-array-signature"
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": [
                    {
                        "id": "task-123",
                        "status": "succeed",
                        "outputs": [{"url": signed_url}],
                    }
                ],
                "message": "SUCCEED",
            },
        )

    client = make_client()
    await install_api_transport(client, handler)
    task_path = tmp_path / "task.json"
    persist_submitted_task(client, task_path)

    try:
        result = await client.poll("task-123", task_path=task_path)
    finally:
        await client.aclose()

    persisted_text = task_path.read_text(encoding="utf-8")
    persisted = read_json(task_path)
    assert result.status == "succeed"
    assert result.video_url == signed_url
    assert (
        persisted["last_query"]["data"][0]["outputs"][0]["url"]
        == "[redacted-url]"
    )
    assert "ephemeral-array-signature" not in persisted_text


@pytest.mark.asyncio
async def test_poll_data_array_rejects_conflicting_task_ids(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": [
                    {
                        "id": "task-123",
                        "status": "processing",
                        "outputs": [],
                    },
                    {
                        "id": "different-task",
                        "status": "processing",
                        "outputs": [],
                    },
                ],
                "message": "SUCCEED",
            },
        )

    client = make_client()
    await install_api_transport(client, handler)
    task_path = tmp_path / "task.json"
    persist_submitted_task(client, task_path)

    try:
        with pytest.raises(ValueError, match="conflicting task references"):
            await client.poll("task-123", task_path=task_path)
    finally:
        await client.aclose()

    assert calls == 1
    assert read_json(task_path)["status"] == "submitted"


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
def test_kling_requires_a_credential_free_https_endpoint(base_url: str) -> None:
    with pytest.raises(ValueError, match="T2V_BASE_URL"):
        make_client(base_url=base_url)


@pytest.mark.parametrize("model", ["", "   "])
def test_kling_rejects_an_empty_user_model(model: str) -> None:
    with pytest.raises(ValueError, match="MODEL|model"):
        make_client(model=model)


@pytest.mark.parametrize("model", ["kling-test-model", "kling-test-model-v2"])
def test_kling_payload_uses_the_user_model(model: str) -> None:
    payload = build_kling_payload(PROMPT, "16:9", model=model)
    assert payload["model_name"] == model
    descriptor = build_kling_route_descriptor(base_url=BASE_URL, model=model)
    assert descriptor["model"] == model
