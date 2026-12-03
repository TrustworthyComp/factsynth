import os
from types import SimpleNamespace
from pathlib import Path

import pytest

from anchor.asr import FasterWhisperASR, ShotTranscript
from anchor.config import Settings
from anchor.errors import MediaValidationError
from anchor.pipeline import AnchorPipeline
from anchor.prompts import AUDITOR_SYSTEM_PROMPTS, PRODUCER_SYSTEM_PROMPTS
from anchor.schemas import GenerationSpec, ShotPlan
from anchor.kling_t2v import (
    KlingClient,
    build_kling_payload,
    build_kling_route_descriptor,
)


KLING_BASE_URL = "https://api.example.test/v1/videos/text2video"

def test_default_contract_disables_provider_audio() -> None:
    settings = Settings.from_env(env={}, require_api_keys=False)
    assert settings.generate_audio is False

    spec = GenerationSpec(aspect_ratio="16:9", t2v_model="kling-test-model")
    assert spec.generate_audio is False
    assert spec.audio_required_for_acceptance is False

    payload = build_kling_payload("A visual-only news shot", "16:9", model="kling-test-model")
    assert payload["sound"] == "off"

    route = build_kling_route_descriptor(base_url=KLING_BASE_URL, model="kling-test-model")
    assert route["generate_audio"] is False
    assert route["audio_parameter"] == "sound=off"
    with pytest.raises(ValueError, match="audio generation must remain disabled"):
        build_kling_payload("A visual-only news shot", "16:9", generate_audio=True, model="kling-test-model")


def test_prompts_audit_optional_returned_audio_and_forbid_audio_only_facts() -> None:
    assert "关闭生成模型的音频生成" in PRODUCER_SYSTEM_PROMPTS["zh"]
    assert "audio_plan" in PRODUCER_SYSTEM_PROMPTS["en"]
    assert "空 ASR 是正常输入" in AUDITOR_SYSTEM_PROMPTS["zh"]
    assert "any audible audio still returned" in AUDITOR_SYSTEM_PROMPTS["en"]
    assert "audio_plan" in ShotPlan.model_json_schema()["properties"]
    assert "native_audio_plan" not in ShotPlan.model_json_schema()["properties"]


def test_generation_prompt_never_requests_audio() -> None:
    shot = SimpleNamespace(
        t2v_prompt="A visual-only reconstruction.",
        negative_constraints=["no text"],
    )
    prompt = AnchorPipeline._generation_prompt(shot)
    assert "Audio generation is disabled" in prompt
    assert "Do not request speech" in prompt


@pytest.mark.asyncio
async def test_client_accepts_disabled_audio_contract() -> None:
    client = KlingClient(
        api_key="test-key",
        base_url=KLING_BASE_URL,
        generate_audio=False,
        model="kling-test-model",
    )
    try:
        assert client.safe_contract()["generate_audio"] is False
        assert client.build_payload("A visual-only news shot", "16:9")["sound"] == "off"
    finally:
        await client.aclose()


class _ObservedAudioMedia:
    def __init__(self, result: bool | Exception) -> None:
        self.result = result

    async def has_non_silent_audio(self, _path: Path) -> bool:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _ObservedAudioASR:
    def __init__(self) -> None:
        self.calls = 0

    async def transcribe(self, _path: Path) -> ShotTranscript:
        self.calls += 1
        return ShotTranscript(
            text="unexpected provider speech",
            language="en",
            language_probability=0.99,
            segments=(),
            backend="test",
            source_video_sha256="a" * 64,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("activity", [False, True])
async def test_conditional_asr_uses_actual_returned_audio(
    tmp_path: Path, activity: bool
) -> None:
    pipeline = AnchorPipeline.__new__(AnchorPipeline)
    pipeline.media = _ObservedAudioMedia(activity)
    pipeline.asr = _ObservedAudioASR()
    sidecar = tmp_path / "asr.json"

    transcript = await pipeline._transcribe_observed_audio(
        video_path=tmp_path / "video.mp4",
        asr_path=sidecar,
        video_sha256="a" * 64,
    )

    assert pipeline.asr.calls == int(activity)
    assert transcript["status"] == ("transcribed" if activity else "skipped_silent")
    assert transcript["text"] == ("unexpected provider speech" if activity else "")


@pytest.mark.asyncio
async def test_audio_detection_error_falls_back_to_asr(tmp_path: Path) -> None:
    pipeline = AnchorPipeline.__new__(AnchorPipeline)
    pipeline.media = _ObservedAudioMedia(MediaValidationError("probe failed"))
    pipeline.asr = _ObservedAudioASR()

    transcript = await pipeline._transcribe_observed_audio(
        video_path=tmp_path / "video.mp4",
        asr_path=tmp_path / "asr.json",
        video_sha256="a" * 64,
    )

    assert pipeline.asr.calls == 1
    assert transcript["audio_activity"] == "detection_error_asr_fallback"


@pytest.mark.parametrize("endpoint", [None, "https://models.example.test"])
def test_asr_cache_configuration_respects_the_users_endpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, endpoint: str | None
) -> None:
    for name in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_DISABLE_XET", "HF_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    if endpoint is not None:
        monkeypatch.setenv("HF_ENDPOINT", endpoint)
    asr = object.__new__(FasterWhisperASR)
    asr.hf_cache_root = tmp_path / "cache"

    asr._set_cache_environment()

    assert os.environ.get("HF_ENDPOINT") == endpoint
    assert os.environ["HF_HOME"] == str(asr.hf_cache_root)
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(asr.hf_cache_root / "hub")
    assert not asr.hf_cache_root.exists()


@pytest.mark.parametrize("model", ["seedance-test-model", "kling-test-model"])
def test_generation_spec_preserves_the_user_model(model: str) -> None:
    assert GenerationSpec(aspect_ratio="16:9", t2v_model=model).t2v_model == model


def test_generation_spec_requires_a_nonempty_model() -> None:
    with pytest.raises(ValueError, match="t2v_model"):
        GenerationSpec(aspect_ratio="16:9")
    with pytest.raises(ValueError, match="t2v_model"):
        GenerationSpec(aspect_ratio="16:9", t2v_model="")
