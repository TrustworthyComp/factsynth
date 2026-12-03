from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from anchor.llm import (
    AnchorLLMClient,
    LLMContractError,
    LLMInvocationError,
    normalize_openai_base_url,
    parse_json_model,
)
from anchor.schemas import ClaimAnchor


def _anchor_json(statement: str) -> str:
    return json.dumps(
        {
            "mandatory_facts": [
                {"fact_id": "F1", "statement": statement, "exact_values": []}
            ],
            "critical_relations": [],
            "uncertain_details": [],
            "prohibited_alterations": [],
        }
    )


class _ScriptedChat:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[list[object]] = []
        self.structured_requests: list[tuple[type[object], str, bool, bool]] = []

    def with_structured_output(
        self,
        schema: type[object],
        *,
        method: str,
        strict: bool,
        include_raw: bool,
    ) -> object:
        self.structured_requests.append((schema, method, strict, include_raw))
        parent = self

        class _StructuredChat:
            async def ainvoke(self, messages: list[object]) -> object:
                parent.calls.append(messages)
                result = parent.responses.pop(0)
                if isinstance(result, BaseException):
                    raise result
                raw = SimpleNamespace(content=result)
                try:
                    parsed = parse_json_model(str(result), schema)
                except LLMContractError as exc:
                    return {
                        "raw": raw,
                        "parsed": None,
                        "parsing_error": exc,
                    }
                return {
                    "raw": raw,
                    "parsed": parsed,
                    "parsing_error": None,
                }

        return _StructuredChat()


def test_semantic_validation_error_is_returned_as_sanitized_repair_hint() -> None:
    chat = _ScriptedChat([_anchor_json("bad"), _anchor_json("good")])
    client = AnchorLLMClient(
        api_key="test-key",
        base_url="https://example.test/v1/chat/completions",
        max_retries=1,
        backoff_base_seconds=0,
        chat_model=chat,
    )

    def semantic_check(value: ClaimAnchor) -> ClaimAnchor:
        if value.mandatory_facts[0].statement == "bad":
            raise ValueError("coverage mismatch for F1")
        return value

    result = asyncio.run(
        client._invoke_json(
            operation="test",
            system_prompt="system",
            human_content="ORIGINAL_INPUT",
            schema=ClaimAnchor,
            post_validate=semantic_check,
        )
    )

    assert result.mandatory_facts[0].statement == "good"
    assert len(chat.calls) == 2
    assert chat.structured_requests == [
        (ClaimAnchor, "json_schema", True, True)
    ]
    assert chat.calls[0][0].content == "system"
    assert chat.calls[0][1].content == "ORIGINAL_INPUT"
    assert chat.calls[1][0].content == "system"
    second_content = chat.calls[1][1].content
    assert "ORIGINAL_INPUT" in second_content
    assert "FORMAT_REPAIR_ATTEMPT=1" in second_content
    assert "cross-field ID/shot declarations agree exactly" in second_content
    assert "coverage mismatch for F1" in second_content
    assert "PREVIOUS_INVALID_RESPONSE_BEGIN" in second_content
    assert _anchor_json("bad") in second_content
    assert "PREVIOUS_INVALID_RESPONSE_END" in second_content


def test_exhausted_json_repair_preserves_sanitized_validator_hint() -> None:
    chat = _ScriptedChat([_anchor_json("bad"), _anchor_json("bad")])
    client = AnchorLLMClient(
        api_key="test-key",
        base_url="https://example.test/v1",
        max_retries=1,
        backoff_base_seconds=0,
        chat_model=chat,
    )

    def semantic_check(value: ClaimAnchor) -> ClaimAnchor:
        raise ValueError("coverage mismatch for F1")

    with pytest.raises(LLMInvocationError, match="coverage mismatch for F1"):
        asyncio.run(
            client._invoke_json(
                operation="test",
                system_prompt="system",
                human_content="ORIGINAL_INPUT",
                schema=ClaimAnchor,
                post_validate=semantic_check,
            )
        )


def test_transient_provider_retry_does_not_mutate_the_original_prompt() -> None:
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    chat = _ScriptedChat(
        [httpx.ConnectError("temporary", request=request), _anchor_json("good")]
    )
    client = AnchorLLMClient(
        api_key="test-key",
        base_url="https://example.test/v1",
        max_retries=1,
        backoff_base_seconds=0,
        chat_model=chat,
    )

    result = asyncio.run(
        client._invoke_json(
            operation="test",
            system_prompt="system",
            human_content="ORIGINAL_INPUT",
            schema=ClaimAnchor,
        )
    )

    assert result.mandatory_facts[0].statement == "good"
    assert [call[1].content for call in chat.calls] == [
        "ORIGINAL_INPUT",
        "ORIGINAL_INPUT",
    ]
    assert [call[0].content for call in chat.calls] == ["system", "system"]


def test_structured_parser_error_retries_without_mutating_system_prompt() -> None:
    chat = _ScriptedChat(["not-json", _anchor_json("good")])
    client = AnchorLLMClient(
        api_key="test-key",
        base_url="https://example.test/v1",
        max_retries=1,
        backoff_base_seconds=0,
        chat_model=chat,
    )

    result = asyncio.run(
        client._invoke_json(
            operation="test",
            system_prompt="system",
            human_content="ORIGINAL_INPUT",
            schema=ClaimAnchor,
        )
    )

    assert result.mandatory_facts[0].statement == "good"
    assert [call[0].content for call in chat.calls] == ["system", "system"]
    assert "PREVIOUS_INVALID_RESPONSE_BEGIN" in chat.calls[1][1].content
    assert "not-json" in chat.calls[1][1].content


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("https://llm.example.test/custom/v1", "https://llm.example.test/custom/v1"),
        (
            "https://llm.example.test/custom/v1/chat/completions/",
            "https://llm.example.test/custom/v1",
        ),
        (
            "https://compatible.example.test:8443/v1/responses",
            "https://compatible.example.test:8443/v1",
        ),
    ],
)
def test_openai_base_url_accepts_custom_hosts_and_normalizes_operation_suffixes(
    endpoint: str, expected: str
) -> None:
    assert normalize_openai_base_url(endpoint) == expected


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        "http://llm.example.test/v1",
        "https://user:password@llm.example.test/v1",
        "https://llm.example.test/v1?api_key=secret",
        "https://llm.example.test/v1#fragment",
    ],
)
def test_openai_base_url_requires_a_credential_free_https_endpoint(endpoint: str) -> None:
    with pytest.raises(ValueError, match="GPT_BASE_URL"):
        normalize_openai_base_url(endpoint)
