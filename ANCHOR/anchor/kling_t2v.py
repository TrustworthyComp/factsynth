"""Async Kling submission, polling, and safe download."""

from __future__ import annotations

import asyncio
import email.utils
import fcntl
import hashlib
import ipaddress
import os
import random
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx

from .config import validate_api_endpoint
from .errors import AmbiguousSubmissionError, T2VRequestError, T2VTaskFailed
from .io_utils import atomic_write_json, read_json, sha256_json, utc_now


SUCCESS_STATES = {"succeeded", "succeed", "success", "completed", "complete"}
FAILURE_STATES = {
    "failed",
    "cancelled",
    "canceled",
    "expired",
    "rejected",
    "rate_limited",
}
ACTIVE_STATES = {
    "submitted",
    "created",
    "queued",
    "pending",
    "running",
    "processing",
    "in_progress",
}

KLING_PROVIDER = "kling"
KLING_NATIVE_RESOLUTION = "720p"
KLING_QUALITY = "std"
SUPPORTED_KLING_RATIOS = {"16:9", "9:16", "1:1"}
ADAPTER_VERSION = "kling-adapter-v2-std-4s-sound-off"

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_SENSITIVE_PROVIDER_KEYS = {
    "authorization",
    "api_key",
    "token",
    "secret",
    "cookie",
    "credential",
    "signature",
}


def _sanitize_provider_payload(value: Any) -> Any:
    """Return a JSON-safe provider record without secrets or signed URLs."""

    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            normalized = str(key).strip().lower()
            if normalized == "url" or normalized.endswith("_url"):
                sanitized[str(key)] = "[redacted-url]"
            elif normalized in _SENSITIVE_PROVIDER_KEYS or any(
                part in normalized for part in ("token", "secret", "signature")
            ):
                sanitized[str(key)] = "[redacted-secret]"
            else:
                sanitized[str(key)] = _sanitize_provider_payload(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_provider_payload(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_provider_payload(item) for item in value]
    if isinstance(value, str) and (
        "https://" in value.lower() or "http://" in value.lower()
    ):
        return "[redacted-url]"
    return value


def _response_diagnostics(response: httpx.Response) -> dict[str, Any]:
    return {
        "response_sha256": hashlib.sha256(response.content).hexdigest(),
        "response_content_type": response.headers.get("content-type"),
    }


def build_kling_route_descriptor(
    *,
    base_url: str,
    provider_id: str = KLING_PROVIDER,
    model: str,
    native_resolution: str = KLING_NATIVE_RESOLUTION,
    quality: str = KLING_QUALITY,
    duration_seconds: int = 4,
    generate_audio: bool = False,
) -> dict[str, Any]:
    """Build the public, secret-free provider route contract."""

    if not isinstance(model, str) or not model.strip():
        raise ValueError("T2V_MODEL is required")
    model = model.strip()
    submit_url = validate_api_endpoint(base_url, "T2V_BASE_URL")
    if provider_id != KLING_PROVIDER:
        raise ValueError(f"Unsupported T2V provider: {provider_id}")
    return {
        "provider_id": provider_id,
        "adapter_version": ADAPTER_VERSION,
        "submit_url": submit_url,
        "poll_url_template": f"{submit_url}/{{task_id}}",
        "model": model,
        "quality": quality,
        "native_resolution": native_resolution.lower(),
        "delivery_resolution": "480p",
        "duration_seconds": duration_seconds,
        "generate_audio": bool(generate_audio),
        "audio_parameter": "sound=off",
        "provider_watermark": False,
    }


def build_kling_payload(
    prompt: str,
    ratio: str,
    *,
    model: str,
    native_resolution: str = KLING_NATIVE_RESOLUTION,
    quality: str = KLING_QUALITY,
    duration_seconds: int = 4,
    generate_audio: bool = False,
    provider_watermark: bool = False,
) -> dict[str, Any]:
    """Build the Kling-compatible text-to-video request body."""

    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("A non-empty T2V prompt is required")
    if "\x00" in clean_prompt:
        raise ValueError("T2V prompt contains a NUL byte")
    if len(clean_prompt) > 2500:
        raise ValueError("Kling prompt exceeds 2500 characters")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("T2V_MODEL is required")
    model = model.strip()
    if ratio not in SUPPORTED_KLING_RATIOS:
        raise ValueError(f"Unsupported Kling ratio: {ratio}")
    if native_resolution.lower() != KLING_NATIVE_RESOLUTION:
        raise ValueError("Kling standard native resolution must remain 720p")
    if quality != KLING_QUALITY:
        raise ValueError("Kling quality must remain std")
    if duration_seconds != 4:
        raise ValueError("Kling shot duration must remain 4 seconds")
    if generate_audio:
        raise ValueError("Kling provider audio generation must remain disabled")
    if provider_watermark:
        raise ValueError("Provider watermark must remain disabled")
    return {
        "model_name": model,
        "prompt": clean_prompt,
        "sound": "off",
        "mode": quality,
        "aspect_ratio": ratio,
        "duration": str(duration_seconds),
    }


@dataclass(frozen=True)
class KlingResult:
    task_id: str = field(repr=False)
    status: str
    video_url: str = field(repr=False)
    raw: dict[str, Any] = field(repr=False)


class KlingClient:
    """Kling adapter with durable, once-only POST state."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        provider_id: str = KLING_PROVIDER,
        native_resolution: str = KLING_NATIVE_RESOLUTION,
        quality: str = KLING_QUALITY,
        duration_seconds: int = 4,
        generate_audio: bool = False,
        provider_watermark: bool = False,
        submit_concurrency: int = 3,
        poll_concurrency: int = 12,
        poll_interval_seconds: float = 5.0,
        max_poll_seconds: float = 1800.0,
        request_timeout_seconds: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("T2V_API_KEY is required")
        if provider_id != KLING_PROVIDER:
            raise ValueError(f"Unsupported T2V provider: {provider_id}")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("T2V_MODEL is required")
        model = model.strip()
        if native_resolution.lower() != KLING_NATIVE_RESOLUTION:
            raise ValueError("Kling standard native resolution must remain 720p")
        if quality != KLING_QUALITY:
            raise ValueError("Kling quality must remain std")
        if duration_seconds != 4:
            raise ValueError("Kling shot duration must remain 4 seconds")
        if generate_audio:
            raise ValueError("Kling provider audio generation must remain disabled")
        if provider_watermark:
            raise ValueError("Provider watermark must remain disabled")
        if min(submit_concurrency, poll_concurrency) <= 0:
            raise ValueError("T2V concurrency values must be positive")

        submit_url = validate_api_endpoint(base_url, "T2V_BASE_URL")

        self.model = model
        self.provider_id = provider_id
        self.native_resolution = native_resolution.lower()
        self.quality = quality
        self.duration_seconds = duration_seconds
        self.generate_audio = generate_audio
        self.provider_watermark = provider_watermark
        self.base_url = submit_url
        self.route_descriptor = build_kling_route_descriptor(
            base_url=submit_url,
            provider_id=provider_id,
            model=model,
            native_resolution=self.native_resolution,
            quality=quality,
            duration_seconds=duration_seconds,
            generate_audio=generate_audio,
        )
        self.submit_url = str(self.route_descriptor["submit_url"])
        self.poll_url_template = str(self.route_descriptor["poll_url_template"])
        self.route_fingerprint = sha256_json(self.route_descriptor)
        self.poll_interval = poll_interval_seconds
        self.max_poll_seconds = max_poll_seconds
        self.submit_sem = asyncio.Semaphore(submit_concurrency)
        self.poll_sem = asyncio.Semaphore(poll_concurrency)
        self.client = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(request_timeout_seconds, connect=20.0),
            follow_redirects=False,
            trust_env=False,
        )

    async def __aenter__(self) -> "KlingClient":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self.client.aclose()

    def safe_contract(self) -> dict[str, Any]:
        return dict(
            self.route_descriptor,
            route_fingerprint=self.route_fingerprint,
            supported_ratios=sorted(SUPPORTED_KLING_RATIOS),
        )

    def build_payload(self, prompt: str, ratio: str) -> dict[str, Any]:
        return build_kling_payload(
            prompt,
            ratio,
            model=self.model,
            native_resolution=self.native_resolution,
            quality=self.quality,
            duration_seconds=self.duration_seconds,
            generate_audio=self.generate_audio,
            provider_watermark=self.provider_watermark,
        )

    async def submit(
        self,
        *,
        prompt: str,
        ratio: str,
        request_path: Path,
        task_path: Path,
    ) -> str:
        """Issue at most one POST for this persisted task record."""

        with self._submission_lease(task_path):
            return await self._submit_locked(
                prompt=prompt,
                ratio=ratio,
                request_path=request_path,
                task_path=task_path,
            )

    async def _submit_locked(
        self,
        *,
        prompt: str,
        ratio: str,
        request_path: Path,
        task_path: Path,
    ) -> str:
        payload = self.build_payload(prompt, ratio)
        payload_hash = sha256_json(payload)

        if task_path.exists():
            os.chmod(task_path, 0o600)
            existing = read_json(task_path)
            if existing.get("route_fingerprint") != self.route_fingerprint:
                raise T2VRequestError(
                    "Existing task belongs to another or legacy provider route"
                )
            if existing.get("payload_sha256") != payload_hash:
                raise T2VRequestError("Existing task payload differs")
            if existing.get("task_id"):
                return self._validated_task_id(existing["task_id"])
            if int(existing.get("submit_attempt") or 0) >= 1:
                raise AmbiguousSubmissionError(
                    "This task record already used its single POST; reconcile before retry"
                )
            if existing.get("status") in {"submitting", "submit_unknown"}:
                raise AmbiguousSubmissionError(
                    "Existing ambiguous submission state requires reconciliation"
                )

        atomic_write_json(request_path, payload, mode=0o600)
        record: dict[str, Any] = {
            "status": "queued_local",
            "payload_sha256": payload_hash,
            "provider_id": self.provider_id,
            "adapter_version": ADAPTER_VERSION,
            "route_fingerprint": self.route_fingerprint,
            "route": self.route_descriptor,
            "started_at": utc_now(),
        }
        atomic_write_json(task_path, record, mode=0o600)

        try:
            async with self.submit_sem:
                record.update(status="submitting", submit_attempt=1, updated_at=utc_now())
                atomic_write_json(task_path, record, mode=0o600)
                response = await self.client.post(self.submit_url, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            record.update(
                status="submit_unknown",
                error=type(exc).__name__,
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise AmbiguousSubmissionError(
                "Kling POST ended ambiguously; it will not be resubmitted automatically"
            ) from exc

        if 300 <= response.status_code < 400:
            record.update(
                status="submit_unknown",
                http_status=response.status_code,
                **_response_diagnostics(response),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise AmbiguousSubmissionError(
                "Kling POST returned a redirect; automatic redirect is disabled"
            )
        if response.status_code >= 500 or response.status_code in {408, 425}:
            record.update(
                status="submit_unknown",
                http_status=response.status_code,
                **_response_diagnostics(response),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise AmbiguousSubmissionError(
                f"Kling returned ambiguous HTTP {response.status_code}; not resubmitting"
            )
        if response.status_code == 429:
            record.update(
                status="rate_limited",
                http_status=429,
                **_response_diagnostics(response),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise T2VRequestError(
                "Kling submission was rate-limited; this task record will not POST again"
            )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            record.update(
                status="failed",
                http_status=response.status_code,
                **_response_diagnostics(response),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise T2VRequestError(
                f"Kling submission failed with HTTP {response.status_code}"
            ) from exc

        try:
            body = response.json()
        except ValueError as exc:
            record.update(
                status="submit_unknown",
                http_status=response.status_code,
                **_response_diagnostics(response),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise AmbiguousSubmissionError(
                "Kling returned 2xx with an unparseable response; not resubmitting"
            ) from exc
        if not isinstance(body, dict):
            record.update(
                status="submit_unknown",
                response=_sanitize_provider_payload(body),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise AmbiguousSubmissionError(
                "Kling returned a non-object success response; not resubmitting"
            )
        provider_code = body.get("code")
        if provider_code is not None and str(provider_code) != "0":
            record.update(
                status="failed",
                response=_sanitize_provider_payload(body),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise T2VRequestError(
                f"Kling rejected submission with provider code {provider_code}"
            )

        try:
            task_id = self._submit_task_id(body)
        except (TypeError, ValueError) as exc:
            record.update(
                status="submit_unknown",
                response=_sanitize_provider_payload(body),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise AmbiguousSubmissionError(
                "Kling accepted POST but returned conflicting or unsafe task references"
            ) from exc
        if not task_id:
            record.update(
                status="submit_unknown",
                response=_sanitize_provider_payload(body),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, record, mode=0o600)
            raise AmbiguousSubmissionError(
                "Kling accepted POST but returned no id or task_id"
            )
        record.update(
            status="submitted",
            task_id=task_id,
            response=_sanitize_provider_payload(body),
            updated_at=utc_now(),
        )
        atomic_write_json(task_path, record, mode=0o600)
        return task_id

    async def poll(self, task_id: str, *, task_path: Path) -> KlingResult:
        task_id = self._validated_task_id(task_id)
        if not task_path.is_file():
            raise T2VRequestError("Kling poll requires a persisted task record")
        os.chmod(task_path, 0o600)
        persisted = read_json(task_path)
        if persisted.get("route_fingerprint") != self.route_fingerprint:
            raise T2VRequestError("Task provider route fingerprint does not match")
        if persisted.get("task_id") != task_id:
            raise T2VRequestError("Persisted task reference does not match poll request")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.max_poll_seconds
        attempt = 0
        while loop.time() < deadline:
            attempt += 1
            try:
                async with self.poll_sem:
                    response = await self.client.get(self._poll_url(task_id))
                if response.status_code == 429 or response.status_code >= 500:
                    await asyncio.sleep(self._retry_delay(response, attempt))
                    continue
                if 300 <= response.status_code < 400:
                    raise T2VRequestError(
                        "Kling poll returned a redirect; automatic redirect is disabled"
                    )
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict):
                    raise ValueError("poll response is not an object")
            except (httpx.TimeoutException, httpx.TransportError, ValueError):
                await asyncio.sleep(self._backoff(attempt))
                continue
            except httpx.HTTPStatusError as exc:
                raise T2VRequestError(
                    f"Kling query failed with HTTP {exc.response.status_code}"
                ) from exc

            provider_code = body.get("code")
            if provider_code is not None and str(provider_code) != "0":
                current = read_json(task_path)
                current.update(
                    status="failed",
                    last_query=_sanitize_provider_payload(body),
                    updated_at=utc_now(),
                )
                atomic_write_json(task_path, current, mode=0o600)
                raise T2VRequestError(
                    f"Kling query returned provider code {provider_code}"
                )

            returned_task_id = self._poll_task_id(body)
            if returned_task_id is not None and returned_task_id != task_id:
                raise T2VRequestError(
                    "Kling poll returned a different task reference"
                )
            status = self._status(body)
            current = read_json(task_path)
            current.update(
                status=status,
                last_query=_sanitize_provider_payload(body),
                updated_at=utc_now(),
            )
            atomic_write_json(task_path, current, mode=0o600)
            if status in SUCCESS_STATES:
                video_url = self._video_url(body)
                if not video_url:
                    raise T2VRequestError(
                        "Kling succeeded but returned no task_result video URL"
                    )
                return KlingResult(
                    task_id=task_id,
                    status=status,
                    video_url=video_url,
                    raw=body,
                )
            if status in FAILURE_STATES:
                raise T2VTaskFailed(f"Kling task ended as {status}")
            if status not in ACTIVE_STATES:
                raise T2VRequestError(
                    f"Kling poll returned unsupported task status: {status}"
                )
            await asyncio.sleep(
                self.poll_interval
                + random.uniform(0.0, min(1.0, self.poll_interval / 5))
            )

        raise T2VRequestError(
            f"Kling task exceeded {self.max_poll_seconds:.0f}s polling limit"
        )

    async def download(
        self,
        url: str,
        destination: Path,
        *,
        attempts: int = 5,
    ) -> Path:
        """Download without forwarding the API credential to the media host."""

        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".part")
        initial_url = self._validated_download_url(url)
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=20.0),
            follow_redirects=False,
            trust_env=False,
        ) as download_client:
            for attempt in range(1, attempts + 1):
                try:
                    current_url = initial_url
                    for redirect_index in range(6):
                        async with self.poll_sem:
                            async with download_client.stream(
                                "GET", current_url
                            ) as response:
                                if response.status_code in {301, 302, 303, 307, 308}:
                                    location = response.headers.get("location")
                                    if not location:
                                        raise T2VRequestError(
                                            "Kling download redirect has no Location"
                                        )
                                    if redirect_index == 5:
                                        raise T2VRequestError(
                                            "Kling download exceeded redirect limit"
                                        )
                                    current_url = self._validated_download_url(
                                        urljoin(current_url, location)
                                    )
                                    continue
                                response.raise_for_status()
                                with partial.open("wb") as handle:
                                    async for chunk in response.aiter_bytes(1024 * 1024):
                                        handle.write(chunk)
                                    handle.flush()
                                    os.fsync(handle.fileno())
                                break
                    if not partial.is_file() or partial.stat().st_size == 0:
                        raise OSError("Downloaded Kling video is empty")
                    os.replace(partial, destination)
                    return destination
                except (
                    httpx.TimeoutException,
                    httpx.TransportError,
                    httpx.HTTPStatusError,
                    OSError,
                ) as exc:
                    partial.unlink(missing_ok=True)
                    if attempt == attempts:
                        raise T2VRequestError(
                            f"Cannot download Kling result after {attempts} attempts"
                        ) from exc
                    await asyncio.sleep(self._backoff(attempt))
                except T2VRequestError:
                    partial.unlink(missing_ok=True)
                    raise
        raise AssertionError("unreachable")

    @classmethod
    def _submit_task_id(cls, body: Any) -> str | None:
        if not isinstance(body, dict):
            return None
        values: list[Any] = [body.get("id"), body.get("task_id")]
        for record in cls._data_records(body):
            values.extend((record.get("id"), record.get("task_id")))
        return cls._one_task_id(*values)

    @staticmethod
    def _data_records(body: dict[str, Any]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for key in ("data", "result"):
            value = body.get(key)
            if isinstance(value, dict):
                records.append(value)
            elif isinstance(value, list):
                records.extend(item for item in value if isinstance(item, dict))
        return records

    @classmethod
    def _poll_task_id(cls, body: dict[str, Any]) -> str | None:
        values: list[Any] = [body.get("id"), body.get("task_id")]
        for record in cls._data_records(body):
            values.extend((record.get("id"), record.get("task_id")))
        return cls._one_task_id(*values)

    @classmethod
    def _one_task_id(cls, *values: Any) -> str | None:
        candidates = {
            cls._validated_task_id(value)
            for value in values
            if value is not None and str(value).strip()
        }
        if len(candidates) > 1:
            raise ValueError("provider returned conflicting task references")
        return next(iter(candidates), None)

    @staticmethod
    def _validated_task_id(value: Any) -> str:
        task_id = str(value).strip()
        if not _TASK_ID_RE.fullmatch(task_id):
            raise ValueError("provider returned an unsafe task reference")
        return task_id

    def _poll_url(self, task_id: str) -> str:
        task_id = self._validated_task_id(task_id)
        return self.poll_url_template.format(task_id=quote(task_id, safe=""))

    @classmethod
    def _status(cls, body: dict[str, Any]) -> str:
        sources = [body, *cls._data_records(body)]
        for source in sources:
            status = source.get("status") or source.get("task_status")
            if status is not None and str(status).strip():
                return str(status).strip().lower().replace(" ", "_")
        return "unknown"

    @classmethod
    def _video_url(cls, body: dict[str, Any]) -> str | None:
        containers: list[dict[str, Any]] = [body, *cls._data_records(body)]
        for source in tuple(containers):
            for key in ("content", "task_result", "result", "output"):
                nested = source.get(key)
                if isinstance(nested, dict):
                    containers.append(nested)
        for container in containers:
            for key in ("videos", "outputs"):
                items = container.get(key)
                if not isinstance(items, list):
                    continue
                for item in items:
                    if isinstance(item, dict):
                        for url_key in ("url", "video_url"):
                            if item.get(url_key):
                                return str(item[url_key])
                    elif isinstance(item, str) and item.strip():
                        return item.strip()
            for url_key in ("video_url", "url"):
                if container.get(url_key):
                    return str(container[url_key])
        return None

    @staticmethod
    def _validated_download_url(value: str) -> str:
        parsed = urlsplit(str(value).strip())
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise T2VRequestError(
                "Kling result URL must be a credential-free HTTPS URL"
            )
        hostname = parsed.hostname.rstrip(".").lower()
        if (
            hostname == "localhost"
            or hostname.endswith(".localhost")
            or hostname.endswith(".local")
        ):
            raise T2VRequestError("Kling result URL points to a local host")
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            raise T2VRequestError(
                "Kling result URL points to a non-public IP address"
            )
        return parsed.geturl()

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(30.0, 1.5 * (2 ** min(attempt - 1, 5))) + random.uniform(
            0.0, 0.75
        )

    @classmethod
    def _retry_delay(cls, response: httpx.Response, attempt: int) -> float:
        raw = response.headers.get("retry-after")
        if raw:
            try:
                return min(float(raw), 120.0)
            except ValueError:
                try:
                    parsed = email.utils.parsedate_to_datetime(raw)
                    now = datetime.now(parsed.tzinfo)
                    return max(0.0, min((parsed - now).total_seconds(), 120.0))
                except (TypeError, ValueError):
                    pass
        return cls._backoff(attempt)

    @staticmethod
    @contextmanager
    def _submission_lease(task_path: Path):
        """Prevent two processes from issuing POST for one local shot."""

        lock_path = task_path.with_suffix(task_path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as handle:
            os.chmod(lock_path, 0o600)
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise AmbiguousSubmissionError(
                    "Another process is handling this Kling submission state"
                ) from exc
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


__all__ = [
    "ACTIVE_STATES",
    "ADAPTER_VERSION",
    "KLING_PROVIDER",
    "FAILURE_STATES",
    "KLING_QUALITY",
    "KLING_NATIVE_RESOLUTION",
    "SUCCESS_STATES",
    "SUPPORTED_KLING_RATIOS",
    "KlingClient",
    "KlingResult",
    "build_kling_payload",
    "build_kling_route_descriptor",
]
