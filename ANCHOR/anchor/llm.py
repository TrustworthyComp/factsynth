"""Async LangChain client for ANCHOR's Editor, Producer, and Auditor."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Literal, Sequence, TypeVar
from urllib.parse import urlsplit, urlunsplit

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, SecretStr, ValidationError

from .config import validate_api_endpoint

from .prompts import (
    audit_frame_token,
    build_auditor_user_prompt,
    build_editor_user_prompt,
    build_producer_user_prompt,
    build_revision_user_prompt,
    get_system_prompt,
)
from .schemas import (
    AuditReport,
    AuditShotEvidence,
    ClaimAnchor,
    GenerationSpec,
    ProducerOutput,
    PromptLanguage,
    validate_audit_against_anchor,
    validate_producer_against_anchor,
    validate_revision_output,
)


ModelT = TypeVar("ModelT", bound=BaseModel)
MessageContent = str | list[dict[str, Any]]
LLM_OUTPUT_CONTRACT_VERSION = "openai-chat-completions-json-schema-strict-v1"


class LLMInvocationError(RuntimeError):
    """Sanitized terminal error; upstream exception text is never exposed."""


class LLMContractError(ValueError):
    """Raised when local inputs violate an ANCHOR agent boundary."""


def normalize_openai_base_url(value: str) -> str:
    """Accept either an OpenAI base root or a concrete chat endpoint."""

    value = validate_api_endpoint(value, "GPT_BASE_URL")
    parsed = urlsplit(value)
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/responses"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")


def image_path_to_data_url(
    path: str | Path,
    *,
    max_image_bytes: int = 20 * 1024 * 1024,
    max_edge: int = 1_280,
    jpeg_quality: int = 88,
) -> str:
    """Encode a bounded, EXIF-corrected image as a JPEG data URL.

    Audit frames are already 480P; larger source frames are downscaled to reduce
    multimodal upload latency without changing their order or aspect ratio.
    """

    image_path = Path(path)
    if not image_path.is_file():
        raise LLMContractError(f"image file does not exist: {image_path}")
    size = image_path.stat().st_size
    if size <= 0 or size > max_image_bytes:
        raise LLMContractError(
            f"image size must be within 1..{max_image_bytes} bytes: {image_path}"
        )
    if max_edge < 64 or not 40 <= jpeg_quality <= 95:
        raise ValueError("invalid image encoding bounds")
    try:
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
    except (OSError, UnidentifiedImageError) as exc:
        raise LLMContractError(f"cannot decode image: {image_path}") from None
    if image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        image = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        image = image.convert("RGB")
    image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=jpeg_quality,
        optimize=True,
        progressive=True,
    )
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _image_block(path: str | Path) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {
            "url": image_path_to_data_url(path),
            "detail": "high",
        },
    }


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts).strip()
    return ""


def _balanced_json_objects(text: str) -> list[str]:
    """Extract top-level balanced JSON objects while respecting quoted braces."""

    objects: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if start is None:
            if char == "{":
                start = index
                depth = 1
                in_string = False
                escaped = False
            continue
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                objects.append(text[start : index + 1])
                start = None
    return objects


def parse_json_model(text: str, schema: type[ModelT]) -> ModelT:
    """Parse a strict model from plain JSON or a fenced/prose-wrapped object."""

    candidates: list[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    for candidate in _balanced_json_objects(stripped):
        if candidate not in candidates:
            candidates.append(candidate)
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            # JSON-mode validation preserves strict types without first coercing a
            # Python dict, which is important for enums and literal contracts.
            return schema.model_validate_json(candidate)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
    if last_error is None:
        raise LLMContractError("LLM response contained no JSON object")
    if isinstance(last_error, ValidationError):
        details = last_error.errors(include_url=False, include_context=False, include_input=False)
        hint = json.dumps(details[:12], ensure_ascii=False, separators=(",", ":"))
    else:
        hint = str(last_error)[:1000]
    raise LLMContractError(
        f"LLM response did not match the required JSON schema: {hint}"
    )


def _coerce_language(language: str) -> PromptLanguage:
    if language not in {"zh", "en"}:
        raise LLMContractError(f"unsupported prompt language: {language}")
    return language  # type: ignore[return-value]


def _http_status(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("retry-after")
        value = float(raw)
    except (AttributeError, TypeError, ValueError):
        return None
    return max(0.0, min(value, 120.0))


def _is_non_retryable(exc: Exception) -> bool:
    status = _http_status(exc)
    return status is not None and 400 <= status < 500 and status != 429


def _retry_content(
    content: MessageContent,
    attempt: int,
    validation_hint: str,
    invalid_response: str,
) -> MessageContent:
    reminder = (
        f"FORMAT_REPAIR_ATTEMPT={attempt}: Your previous response was not valid "
        "under OUTPUT_JSON_SCHEMA. Return only one corrected JSON object. Do not "
        "quote or discuss the previous response. The exact previous invalid "
        "response is included below so you can repair it instead of regenerating "
        "blindly. Preserve INPUT exactly, copy only "
        "IDs that exist in INPUT, include every required field, and make all "
        "cross-field ID/shot declarations agree exactly. Use the exact enum and "
        "numeric literals required by OUTPUT_JSON_SCHEMA. Correct this sanitized "
        "local validator error: "
        f"{validation_hint[:1200]}\n"
        "PREVIOUS_INVALID_RESPONSE_BEGIN\n"
        f"{invalid_response[:30000]}\n"
        "PREVIOUS_INVALID_RESPONSE_END"
    )
    if isinstance(content, str):
        return f"{content}\n{reminder}"
    return [*content, _text_block(reminder)]


class AnchorLLMClient:
    """Bounded-concurrency async facade over one OpenAI-compatible ChatOpenAI."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str = "gpt-5.4",
        max_concurrency: int = 8,
        timeout_seconds: float = 180.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        chat_model: Any | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("LLM API key cannot be empty")
        if not model.strip():
            raise ValueError("LLM model cannot be empty")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if timeout_seconds <= 0 or backoff_base_seconds < 0:
            raise ValueError("invalid timeout/backoff configuration")

        normalized_base_url = normalize_openai_base_url(base_url)
        self._model = chat_model or ChatOpenAI(
            model=model,
            api_key=SecretStr(api_key),
            base_url=normalized_base_url,
            timeout=timeout_seconds,
            max_retries=0,  # retries are bounded and sanitized below
            use_responses_api=False,
        )
        self._structured_models: dict[type[BaseModel], Any] = {}
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds

    @classmethod
    def from_environment(cls, **overrides: Any) -> "AnchorLLMClient":
        """Build from GPT_* variables, with OPENAI_* aliases for portability."""

        api_key = os.getenv("GPT_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        base_url = os.getenv("GPT_BASE_URL") or os.getenv("OPENAI_BASE_URL") or ""
        model = os.getenv("GPT_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-5.4"
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            **overrides,
        )

    def _structured_model(self, schema: type[ModelT]) -> Any:
        structured = self._structured_models.get(schema)
        if structured is None:
            structured = self._model.with_structured_output(
                schema,
                method="json_schema",
                strict=True,
                include_raw=True,
            )
            self._structured_models[schema] = structured
        return structured

    async def _invoke_json(
        self,
        *,
        operation: str,
        system_prompt: str,
        human_content: MessageContent,
        schema: type[ModelT],
        post_validate: Callable[[ModelT], ModelT] | None = None,
    ) -> ModelT:
        last_category = "unknown"
        last_validation_hint = ""
        content = human_content
        structured_model = self._structured_model(schema)
        for attempt in range(self._max_retries + 1):
            retry_after: float | None = None
            try:
                async with self._semaphore:
                    response = await structured_model.ainvoke(
                        [
                            SystemMessage(content=system_prompt),
                            HumanMessage(content=content),
                        ]
                    )
            except Exception as exc:  # provider exceptions vary across proxies
                last_category = "non_retryable_http" if _is_non_retryable(exc) else "transient_provider"
                if _is_non_retryable(exc):
                    raise LLMInvocationError(
                        f"{operation} failed with a non-retryable provider response"
                    ) from None
                retry_after = _retry_after_seconds(exc)
            else:
                if not isinstance(response, dict):
                    raise LLMInvocationError(
                        f"{operation} received an invalid structured-output envelope"
                    ) from None
                response_text = _response_text(response.get("raw"))
                try:
                    parsing_error = response.get("parsing_error")
                    if parsing_error is not None:
                        raise LLMContractError(
                            "LLM response did not match the required JSON schema: "
                            f"{str(parsing_error)[:1200]}"
                        )
                    result = response.get("parsed")
                    if not isinstance(result, schema):
                        raise LLMContractError(
                            "LLM structured response did not contain the required model"
                        )
                    if post_validate is not None:
                        result = post_validate(result)
                    return result
                except (LLMContractError, ValueError) as exc:
                    last_category = "invalid_json_contract"
                    last_validation_hint = str(exc)[:1200]
                    content = _retry_content(
                        human_content,
                        attempt + 1,
                        str(exc),
                        response_text,
                    )
            if attempt >= self._max_retries:
                break
            if last_category == "invalid_json_contract":
                delay = 0.2 + random.uniform(0.0, 0.2)
            elif retry_after is None:
                delay = self._backoff_base_seconds * (2**attempt)
                delay += random.uniform(0.0, max(0.05, delay * 0.25))
            else:
                delay = retry_after
            await asyncio.sleep(delay)
        validation_detail = (
            f"; validator={last_validation_hint}"
            if last_category == "invalid_json_contract" and last_validation_hint
            else ""
        )
        raise LLMInvocationError(
            f"{operation} failed after {self._max_retries + 1} attempts "
            f"({last_category}){validation_detail}"
        ) from None

    async def create_claim_anchor(
        self,
        *,
        dataset: str,
        vid: str,
        language: PromptLanguage,
        title: str,
        ocr: str | None,
        source_asr: str | None,
        frame_paths: Sequence[str | Path],
        label: Literal[0] = 0,
    ) -> ClaimAnchor:
        """Run Editor on exactly eight ordered preprocessed source frames."""

        language = _coerce_language(language)
        if label != 0:
            raise LLMContractError("ANCHOR generation accepts real-news label 0 only")
        if len(frame_paths) != 8:
            raise LLMContractError("Editor requires exactly 8 source frames")
        tokens = [f"SOURCE_FRAME_{index}" for index in range(8)]
        text = build_editor_user_prompt(
            dataset=dataset,
            vid=vid,
            title=title,
            ocr=ocr,
            source_asr=source_asr,
            frame_tokens=tokens,
            language=language,
            label=label,
        )
        blocks: list[dict[str, Any]] = [_text_block(text)]
        for token, path in zip(tokens, frame_paths, strict=True):
            blocks.extend((_text_block(f"IMAGE_TOKEN={token}"), _image_block(path)))
        return await self._invoke_json(
            operation="editor",
            system_prompt=get_system_prompt("editor", language),
            human_content=blocks,
            schema=ClaimAnchor,
        )

    async def produce_initial(
        self,
        *,
        anchor: ClaimAnchor,
        language: PromptLanguage,
        generation_spec: GenerationSpec,
    ) -> ProducerOutput:
        """Create the initial R_P + P with 2–6 native four-second shots."""

        language = _coerce_language(language)
        text = build_producer_user_prompt(
            anchor=anchor,
            generation_spec=generation_spec,
            language=language,
        )
        output = await self._invoke_json(
            operation="producer_initial",
            system_prompt=get_system_prompt("producer", language),
            human_content=text,
            schema=ProducerOutput,
            post_validate=lambda value: validate_producer_against_anchor(
                value, anchor
            ),
        )
        return output

    async def revise_production(
        self,
        *,
        anchor: ClaimAnchor,
        language: PromptLanguage,
        generation_spec: GenerationSpec,
        previous: ProducerOutput,
        audit: AuditReport,
        failed_shot_ids: Sequence[str],
    ) -> ProducerOutput:
        """Repair only auditor-designated shots and preserve every passing shot."""

        language = _coerce_language(language)
        if audit.decision != "unfaithful":
            raise LLMContractError("a faithful audit must not trigger revision")
        requested_failed = set(failed_shot_ids)
        if not requested_failed:
            raise LLMContractError(
                "orchestrator must map omissions to at least one repair shot"
            )
        if not set(audit.failed_shot_ids).issubset(requested_failed):
            raise LLMContractError(
                "repair shots must include every shot localized by the AuditReport"
            )
        previous_ids = {shot.shot_id for shot in previous.shots}
        unknown_requested = requested_failed - previous_ids
        if unknown_requested:
            raise LLMContractError(
                f"repair request contains unknown shots: {sorted(unknown_requested)}"
            )
        text = build_revision_user_prompt(
            anchor=anchor,
            generation_spec=generation_spec,
            previous=previous,
            audit=audit,
            failed_shot_ids=failed_shot_ids,
            language=language,
        )
        def validate_revision(value: ProducerOutput) -> ProducerOutput:
            validate_producer_against_anchor(value, anchor)
            return validate_revision_output(value, previous, failed_shot_ids)

        output = await self._invoke_json(
            operation="producer_revision",
            system_prompt=get_system_prompt("producer", language),
            human_content=text,
            schema=ProducerOutput,
            post_validate=validate_revision,
        )
        return output

    async def audit(
        self,
        *,
        anchor: ClaimAnchor,
        language: PromptLanguage,
        shots: Sequence[AuditShotEvidence],
    ) -> AuditReport:
        """Blind-audit ClaimAnchor against actual ordered Psi(V-hat) only."""

        language = _coerce_language(language)
        if not 2 <= len(shots) <= 6:
            raise LLMContractError("Auditor requires 2–6 ordered shots")
        actual_ids = [shot.shot_id for shot in shots]
        expected_ids = [f"S{index}" for index in range(1, len(shots) + 1)]
        if actual_ids != expected_ids:
            raise LLMContractError(
                f"Auditor shots must be ordered and named exactly {expected_ids}"
            )
        text = build_auditor_user_prompt(
            anchor=anchor,
            shots=shots,
            language=language,
        )
        blocks: list[dict[str, Any]] = [_text_block(text)]
        for shot in shots:
            for frame in shot.frames:
                token = audit_frame_token(shot.shot_id, frame.position)
                blocks.extend(
                    (_text_block(f"IMAGE_TOKEN={token}"), _image_block(frame.image_path))
                )
        valid_shots = set(actual_ids)

        def validate_audit(value: AuditReport) -> AuditReport:
            validate_audit_against_anchor(value, anchor)
            referenced_shots: set[str] = set(value.failed_shot_ids)
            for collection in (
                value.fact_checks,
                value.relation_checks,
                value.uncertainty_checks,
                value.prohibition_checks,
                value.unsupported_claims,
                value.continuity_issues,
            ):
                for item in collection:
                    referenced_shots.update(item.implicated_shot_ids)
            for instruction in value.revision_instructions:
                referenced_shots.update(instruction.target_shot_ids)
            unknown = referenced_shots - valid_shots
            if unknown:
                raise ValueError(f"audit references unknown shots: {sorted(unknown)}")
            return value

        report = await self._invoke_json(
            operation="auditor",
            system_prompt=get_system_prompt("auditor", language),
            human_content=blocks,
            schema=AuditReport,
            post_validate=validate_audit,
        )
        return report


__all__ = [
    "AnchorLLMClient",
    "LLM_OUTPUT_CONTRACT_VERSION",
    "LLMContractError",
    "LLMInvocationError",
    "image_path_to_data_url",
    "normalize_openai_base_url",
    "parse_json_model",
]
