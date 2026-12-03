from pathlib import Path

import pytest
from pydantic import ValidationError

from anchor.cli import _parser
from anchor.config import Settings, validate_api_endpoint
from anchor.media import MediaProcessor
from anchor.pipeline import AnchorPipeline


def test_defaults_do_not_point_to_the_original_server() -> None:
    settings = Settings.from_env(env={}, require_api_keys=False)
    assert settings.gpt_base_url == ""
    assert settings.t2v_base_url == ""
    assert settings.t2v_provider == ""
    assert settings.t2v_model == ""
    assert settings.datasets_root == Path("datasets")
    assert settings.factsynth_root == Path("outputs")
    assert settings.runtime_root == Path("runtime")
    assert settings.work_root == Path("outputs/work/run")
    assert _parser().parse_args(["status"]).env_file == Path(".env")


def test_paths_and_a_fresh_namespace_are_configurable(tmp_path: Path) -> None:
    settings = Settings.from_env(
        env={
            "DATASETS_ROOT": str(tmp_path / "inputs"),
            "FACTSYNTH_ROOT": str(tmp_path / "results"),
            "ANCHOR_RUNTIME_ROOT": str(tmp_path / "cache"),
            "RUN_NAMESPACE": "my-new-run",
        },
        require_api_keys=False,
    )
    assert settings.work_root == tmp_path / "results/work/my-new-run"
    assert settings.asr_cache_root == tmp_path / "cache/models/faster-whisper"
    assert settings.hf_cache_root == tmp_path / "cache/cache/huggingface"


@pytest.mark.parametrize("namespace", ["", "../outside", "a/b", "a\\b", ".hidden", "a b"])
def test_namespace_rejects_path_traversal_and_unsafe_names(namespace: str) -> None:
    with pytest.raises(ValidationError, match="RUN_NAMESPACE"):
        Settings(run_namespace=namespace)


def test_font_path_can_be_overridden(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    font = tmp_path / "font.ttf"
    monkeypatch.setenv("ANCHOR_FONT_PATH", str(font))
    assert MediaProcessor().font_path == font


@pytest.mark.parametrize(
    ("provider", "model", "quality", "resolution"),
    [
        ("seedance", "seedance-test-model", "fast", "480p"),
        ("kling", "kling-test-model", "std", "720p"),
    ],
)
@pytest.mark.parametrize(
    "endpoint",
    [
        "https://api.example.test/custom/tasks",
        "https://compatible.example.test:8443/nested/video/tasks",
    ],
)
def test_both_generators_load_their_own_user_configuration(
    provider: str, model: str, quality: str, resolution: str, endpoint: str
) -> None:
    prefix = provider.upper()
    settings = Settings.from_env(
        env={
            "GPT_API_KEY": "unit-test-llm-key",
            "GPT_BASE_URL": "https://llm.example.test/v1",
            "T2V_PROVIDER": provider,
            f"{prefix}_API_KEY": "selected-video-key",
            f"{prefix}_BASE_URL": endpoint,
            f"{prefix}_MODEL": model,
        },
    )
    assert settings.t2v_provider == provider
    assert settings.t2v_base_url == endpoint
    assert settings.t2v_model == model
    assert settings.t2v_quality == quality
    assert settings.t2v_native_resolution == resolution
    assert settings.t2v_api_key.get_secret_value() == "selected-video-key"


@pytest.mark.parametrize("provider", ["seedance", "kling"])
def test_selected_generator_configuration_takes_precedence(provider: str) -> None:
    settings = Settings.from_env(
        env={
            "GPT_API_KEY": "unit-test-llm-key",
            "GPT_BASE_URL": "https://llm.example.test/v1",
            "T2V_PROVIDER": provider,
            "SEEDANCE_API_KEY": "seedance-test-key",
            "SEEDANCE_BASE_URL": "https://seedance.example.test/tasks",
            "SEEDANCE_MODEL": "seedance-test-model",
            "KLING_API_KEY": "kling-test-key",
            "KLING_BASE_URL": "https://kling.example.test/tasks",
            "KLING_MODEL": "kling-test-model",
            "T2V_API_KEY": "shared-fallback-key",
            "T2V_BASE_URL": "https://fallback.example.test/tasks",
            "T2V_MODEL": "shared-test-model",
        },
    )
    assert settings.t2v_api_key.get_secret_value() == f"{provider}-test-key"
    assert settings.t2v_base_url == f"https://{provider}.example.test/tasks"
    assert settings.t2v_model == f"{provider}-test-model"


@pytest.mark.parametrize("provider", ["seedance", "kling"])
def test_other_generator_configuration_does_not_fill_selected_fields(provider: str) -> None:
    other = "kling" if provider == "seedance" else "seedance"
    prefix = other.upper()
    settings = Settings.from_env(
        env={
            "GPT_API_KEY": "unit-test-llm-key",
            "GPT_BASE_URL": "https://llm.example.test/v1",
            "T2V_PROVIDER": provider,
            f"{prefix}_API_KEY": "other-video-key",
            f"{prefix}_BASE_URL": "https://other.example.test/tasks",
            f"{prefix}_MODEL": f"{other}-test-model",
        },
        require_api_keys=False,
    )
    assert settings.t2v_api_key is None
    assert settings.t2v_base_url == ""
    assert settings.t2v_model == ""
    with pytest.raises(ValueError, match=provider.upper()):
        settings.require_credentials()


@pytest.mark.parametrize("missing", ["GPT_BASE_URL", "KLING_BASE_URL", "KLING_MODEL", "KLING_API_KEY"])
def test_generation_requires_explicit_endpoints_and_model(missing: str) -> None:
    env = {
        "GPT_API_KEY": "unit-test-llm-key",
        "GPT_BASE_URL": "https://llm.example.test/v1",
        "T2V_PROVIDER": "kling",
        "KLING_API_KEY": "unit-test-video-key",
        "KLING_BASE_URL": "https://api.example.test/custom/tasks",
        "KLING_MODEL": "kling-test-model",
    }
    del env[missing]
    with pytest.raises(ValueError, match=missing):
        Settings.from_env(env=env)


def test_generation_rejects_an_unselected_generator_before_creating_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def reject_client_creation(*_args: object, **_kwargs: object) -> None:
        calls.append("client")
        raise AssertionError("unselected generation must not create an API client")

    for name in ("AnchorLLMClient", "SeedanceClient", "KlingClient"):
        monkeypatch.setattr(f"anchor.pipeline.{name}", reject_client_creation)
    settings = Settings.from_env(
        env={
            "GPT_API_KEY": "unit-test-llm-key",
            "GPT_BASE_URL": "https://llm.example.test/v1",
            "SEEDANCE_API_KEY": "seedance-test-key",
            "SEEDANCE_BASE_URL": "https://seedance.example.test/tasks",
            "SEEDANCE_MODEL": "seedance-test-model",
            "KLING_API_KEY": "kling-test-key",
            "KLING_BASE_URL": "https://kling.example.test/tasks",
            "KLING_MODEL": "kling-test-model",
        },
        require_api_keys=False,
    )
    assert settings.t2v_provider == ""
    with pytest.raises(ValueError, match="T2V_PROVIDER"):
        AnchorPipeline(settings)
    assert calls == []


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        "http://api.example.test/tasks",
        "https:///tasks",
        "https://user:password@api.example.test/tasks",
        "https://api.example.test/tasks?api_key=secret",
        "https://api.example.test/tasks#fragment",
    ],
)
def test_api_endpoints_require_https_without_embedded_credentials(endpoint: str) -> None:
    with pytest.raises(ValueError, match="API endpoint"):
        validate_api_endpoint(endpoint)
