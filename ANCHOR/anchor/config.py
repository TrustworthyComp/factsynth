"""Runtime configuration for the ANCHOR pipeline.

Secrets are read from the environment into :class:`~pydantic.SecretStr` values.
They are deliberately omitted from ``safe_summary`` and therefore must never be
copied into a run state or manifest.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)


def _first(
    env: Mapping[str, str], *names: str, default: str | None = None
) -> str | None:
    for name in names:
        value = env.get(name)
        if value is not None and value.strip() != "":
            return value.strip()
    return default


def _as_bool(value: str | None, *, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"invalid boolean environment value: {value!r}")


def _as_int(value: str | None, *, default: int) -> int:
    return default if value is None else int(value)


def _as_float(value: str | None, *, default: float) -> float:
    return default if value is None else float(value)


def validate_api_endpoint(value: str, name: str = "API endpoint") -> str:
    """Validate an explicitly configured API endpoint without fixing its host."""
    endpoint = value.strip().rstrip("/")
    if not endpoint:
        raise ValueError(f"{name} is required")
    try:
        parsed = urlsplit(endpoint)
        valid = (
            parsed.scheme == "https"
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and parsed.port != 0
            and "?" not in endpoint
            and "#" not in endpoint
            and "\\" not in endpoint
            and not any(character.isspace() or ord(character) < 32 for character in endpoint)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be an HTTPS URL without credentials, query, or fragment")
    return endpoint


class Settings(BaseModel):
    """Validated application settings.

    ``from_env`` is the supported construction entry point.  API keys are
    optional at model level so read-only dataset tooling can run without
    credentials; production entry points should keep ``require_api_keys=True``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    gpt_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    gpt_base_url: str = ""
    gpt_model: str = "gpt-5.4"
    t2v_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    t2v_provider: str = ""
    t2v_base_url: str = ""
    t2v_model: str = ""
    t2v_quality: str = "std"
    run_namespace: str = "run"

    datasets_root: Path = Path("datasets")
    factsynth_root: Path = Path("outputs")
    code_root: Path = Path(".")
    runtime_root: Path = Path("runtime")

    llm_concurrency: int = 8
    t2v_concurrency: int = 3
    download_concurrency: int = 4
    ffmpeg_concurrency: int = 2
    asr_concurrency: int = 1
    sample_concurrency: int = 3

    request_timeout_seconds: float = 120.0
    t2v_poll_interval_seconds: float = 5.0
    t2v_max_poll_seconds: float = 1200.0
    max_network_attempts: int = 5
    max_audit_attempts: int = 3

    asr_model: str = "small"
    asr_device: str = "auto"
    asr_compute_type: str = "auto"
    asr_cache_root: Path = Path("runtime/models/faster-whisper")
    hf_cache_root: Path = Path("runtime/cache/huggingface")

    t2v_native_resolution: str = "720p"
    t2v_delivery_resolution: str = "480p"
    shot_duration: int = 4
    audit_frames_per_shot: int = 3
    min_shots: int = 2
    max_shots: int = 6
    generate_audio: bool = False
    provider_watermark: bool = False
    t2v_allow_new_submissions: bool = True

    @field_validator("t2v_model")
    @classmethod
    def _clean_t2v_model(cls, value: str) -> str:
        return value.strip()

    @field_validator("gpt_base_url", "t2v_base_url")
    @classmethod
    def _valid_api_endpoint(cls, value: str, info: ValidationInfo) -> str:
        return validate_api_endpoint(value, info.field_name.upper()) if value.strip() else ""

    @field_validator(
        "llm_concurrency",
        "t2v_concurrency",
        "download_concurrency",
        "ffmpeg_concurrency",
        "asr_concurrency",
        "sample_concurrency",
        "max_network_attempts",
        "max_audit_attempts",
        "shot_duration",
        "audit_frames_per_shot",
        "min_shots",
        "max_shots",
    )
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be positive")
        return value

    @field_validator(
        "request_timeout_seconds",
        "t2v_poll_interval_seconds",
        "t2v_max_poll_seconds",
    )
    @classmethod
    def _positive_float(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("value must be positive")
        return value

    @field_validator("asr_device")
    @classmethod
    def _valid_asr_device(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"auto", "cuda", "cpu"}:
            raise ValueError("ASR_DEVICE must be auto, cuda, or cpu")
        return normalized

    @field_validator("asr_compute_type")
    @classmethod
    def _valid_asr_compute_type(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"auto", "float16", "int8"}:
            raise ValueError("ASR_COMPUTE_TYPE must be auto, float16, or int8")
        return normalized

    @model_validator(mode="after")
    def _fixed_experiment_contract(self) -> "Settings":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.run_namespace):
            raise ValueError("RUN_NAMESPACE must be a safe, non-empty directory name")
        if self.gpt_model != "gpt-5.4":
            raise ValueError("GPT_MODEL must remain gpt-5.4 for this experiment")
        if self.t2v_provider == "seedance":
            if self.t2v_quality != "fast":
                raise ValueError("T2V_QUALITY must remain fast for Seedance")
            if self.t2v_native_resolution.lower() != "480p":
                raise ValueError("T2V_NATIVE_RESOLUTION must remain 480p for Seedance")
        elif self.t2v_provider == "kling":
            if self.t2v_quality != "std":
                raise ValueError("T2V_QUALITY must remain std for Kling")
            if self.t2v_native_resolution.lower() != "720p":
                raise ValueError("T2V_NATIVE_RESOLUTION must remain 720p for Kling")
        elif self.t2v_provider:
            raise ValueError("unsupported T2V_PROVIDER; choose seedance or kling")
        if self.t2v_delivery_resolution.lower() != "480p":
            raise ValueError("T2V_DELIVERY_RESOLUTION must remain 480p")
        if self.shot_duration != 4:
            raise ValueError("SHOT_DURATION must remain 4 seconds")
        if self.audit_frames_per_shot != 3:
            raise ValueError("AUDIT_FRAMES_PER_SHOT must remain 3")
        if self.asr_model != "small":
            raise ValueError("ASR_MODEL must remain faster-whisper small")
        if self.asr_compute_type != "auto":
            raise ValueError("ASR_COMPUTE_TYPE must remain auto (CUDA FP16 / CPU INT8 fallback)")
        if (self.min_shots, self.max_shots) != (2, 6):
            raise ValueError("shot count bounds must remain 2..6")
        if self.max_audit_attempts != 3:
            raise ValueError("MAX_AUDIT_ATTEMPTS must remain 3")
        if self.generate_audio:
            raise ValueError("T2V_GENERATE_AUDIO must remain disabled")
        if self.provider_watermark:
            raise ValueError(
                "provider watermark must remain disabled; watermark locally"
            )
        return self

    @property
    def work_root(self) -> Path:
        return self.factsynth_root / "work" / self.run_namespace

    @property
    def manifests_root(self) -> Path:
        return self.factsynth_root / "manifests" / self.run_namespace

    @property
    def splits_root(self) -> Path:
        return self.factsynth_root / "splits"

    @property
    def logs_root(self) -> Path:
        return self.factsynth_root / "logs"

    @property
    def watermarked_root(self) -> Path:
        return self.factsynth_root / "watermarked"

    def final_root(self, dataset: str) -> Path:
        canonical = {"fakesv": "FakeSV", "wildfake": "WildFake"}.get(
            dataset.strip().lower()
        )
        if canonical is None:
            raise ValueError(f"unsupported dataset: {dataset!r}")
        return self.factsynth_root / canonical

    def require_credentials(self) -> "Settings":
        missing: list[str] = []
        prefix = self.t2v_provider.upper() if self.t2v_provider else "T2V"
        if self.gpt_api_key is None or not self.gpt_api_key.get_secret_value().strip():
            missing.append("GPT_API_KEY")
        if self.t2v_api_key is None or not self.t2v_api_key.get_secret_value().strip():
            missing.append(f"{prefix}_API_KEY")
        if not self.t2v_provider:
            missing.append("T2V_PROVIDER")
        if not self.t2v_model:
            missing.append(f"{prefix}_MODEL")
        if not self.gpt_base_url:
            missing.append("GPT_BASE_URL")
        if not self.t2v_base_url:
            missing.append(f"{prefix}_BASE_URL")
        if missing:
            raise ValueError(
                f"missing required environment variables: {', '.join(missing)}"
            )
        return self

    def safe_summary(self) -> dict[str, object]:
        """Return a JSON-safe configuration summary with no secret fields."""

        return {
            "gpt_base_url": self.gpt_base_url,
            "gpt_model": self.gpt_model,
            "t2v_provider": self.t2v_provider,
            "t2v_base_url": self.t2v_base_url,
            "t2v_model": self.t2v_model,
            "t2v_quality": self.t2v_quality,
            "run_namespace": self.run_namespace,
            "datasets_root": str(self.datasets_root),
            "factsynth_root": str(self.factsynth_root),
            "runtime_root": str(self.runtime_root),
            "llm_concurrency": self.llm_concurrency,
            "t2v_concurrency": self.t2v_concurrency,
            "download_concurrency": self.download_concurrency,
            "ffmpeg_concurrency": self.ffmpeg_concurrency,
            "asr_concurrency": self.asr_concurrency,
            "sample_concurrency": self.sample_concurrency,
            "max_network_attempts": self.max_network_attempts,
            "max_audit_attempts": self.max_audit_attempts,
            "asr_model": self.asr_model,
            "asr_device": self.asr_device,
            "asr_compute_type": self.asr_compute_type,
            "asr_cache_root": str(self.asr_cache_root),
            "hf_cache_root": str(self.hf_cache_root),
            "t2v_native_resolution": self.t2v_native_resolution,
            "t2v_delivery_resolution": self.t2v_delivery_resolution,
            "shot_duration": self.shot_duration,
            "audit_frames_per_shot": self.audit_frames_per_shot,
            "min_shots": self.min_shots,
            "max_shots": self.max_shots,
            "generate_audio": self.generate_audio,
            "provider_watermark": self.provider_watermark,
            "t2v_allow_new_submissions": self.t2v_allow_new_submissions,
        }

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        dotenv_path: Path | str | None = None,
        require_api_keys: bool = True,
    ) -> "Settings":
        """Build settings from environment variables without logging secrets."""

        if env is None:
            candidate = (
                Path(dotenv_path)
                if dotenv_path is not None
                else Path(os.environ.get("ANCHOR_CODE_ROOT", os.environ.get("TRUEAICODE_ROOT", ".")))
                / ".env"
            )
            if candidate.is_file():
                try:
                    from dotenv import load_dotenv

                    load_dotenv(candidate, override=False)
                except ImportError:
                    # Production requirements include python-dotenv.  Dataset-only
                    # tools can still work with variables exported by the shell.
                    pass
            source: Mapping[str, str] = os.environ
        else:
            source = env

        datasets_root = Path(
            _first(
                source,
                "DATASETS_ROOT",
                "DATASET_ROOT",
                default="datasets",
            )
            or "datasets"
        )
        factsynth_root = Path(
            _first(source, "FACTSYNTH_ROOT", default="outputs")
            or "outputs"
        )
        code_root = Path(
            _first(source, "ANCHOR_CODE_ROOT", "TRUEAICODE_ROOT", "CODE_ROOT", default=".")
            or "."
        )
        runtime_root = Path(
            _first(
                source,
                "ANCHOR_RUNTIME_ROOT",
                "TRUEAICODE_RUNTIME_ROOT",
                "RUNTIME_ROOT",
                default="runtime",
            )
            or "runtime"
        )

        provider = (_first(source, "T2V_PROVIDER", default="") or "").lower()
        prefixes = [f"{provider.upper()}_", "T2V_"] if provider else ["T2V_"]
        gpt_key = _first(source, "GPT_API_KEY")
        t2v_key = _first(source, *(prefix + "API_KEY" for prefix in prefixes))
        settings = cls(
            gpt_api_key=SecretStr(gpt_key) if gpt_key else None,
            gpt_base_url=_first(source, "GPT_BASE_URL", default="") or "",
            gpt_model=_first(source, "GPT_MODEL", default="gpt-5.4") or "gpt-5.4",
            t2v_api_key=SecretStr(t2v_key) if t2v_key else None,
            t2v_provider=provider,
            t2v_base_url=_first(source, *(prefix + "BASE_URL" for prefix in prefixes), default="") or "",
            t2v_model=_first(source, *(prefix + "MODEL" for prefix in prefixes), default="") or "",
            t2v_quality=_first(
                source, *(prefix + "QUALITY" for prefix in prefixes),
                default="fast" if provider == "seedance" else "std",
            ) or ("fast" if provider == "seedance" else "std"),
            run_namespace=_first(
                source,
                "RUN_NAMESPACE",
                default="run",
            )
            or "run",
            datasets_root=datasets_root,
            factsynth_root=factsynth_root,
            code_root=code_root,
            runtime_root=runtime_root,
            llm_concurrency=_as_int(
                _first(source, "LLM_CONCURRENCY", "LLM_MAX_CONCURRENCY"), default=8
            ),
            t2v_concurrency=_as_int(
                _first(source, "T2V_CONCURRENCY", "T2V_MAX_CONCURRENCY"), default=3
            ),
            download_concurrency=_as_int(
                _first(source, "DOWNLOAD_CONCURRENCY"), default=4
            ),
            ffmpeg_concurrency=_as_int(_first(source, "FFMPEG_CONCURRENCY"), default=2),
            asr_concurrency=_as_int(_first(source, "ASR_CONCURRENCY"), default=1),
            sample_concurrency=_as_int(_first(source, "SAMPLE_CONCURRENCY"), default=3),
            request_timeout_seconds=_as_float(
                _first(source, "REQUEST_TIMEOUT_SECONDS"), default=120.0
            ),
            t2v_poll_interval_seconds=_as_float(
                _first(source, "T2V_POLL_INTERVAL_SECONDS"), default=5.0
            ),
            t2v_max_poll_seconds=_as_float(
                _first(source, "T2V_MAX_POLL_SECONDS"), default=1200.0
            ),
            max_network_attempts=_as_int(
                _first(source, "MAX_NETWORK_ATTEMPTS"), default=5
            ),
            max_audit_attempts=_as_int(_first(source, "MAX_AUDIT_ATTEMPTS"), default=3),
            asr_model=_first(source, "ASR_MODEL", default="small") or "small",
            asr_device=_first(source, "ASR_DEVICE", default="auto") or "auto",
            asr_compute_type=_first(source, "ASR_COMPUTE_TYPE", default="auto")
            or "auto",
            asr_cache_root=Path(
                _first(
                    source,
                    "ASR_CACHE_ROOT",
                    default=str(runtime_root / "models" / "faster-whisper"),
                )
                or runtime_root / "models" / "faster-whisper"
            ),
            hf_cache_root=Path(
                _first(
                    source,
                    "HF_CACHE_ROOT",
                    "HF_HOME",
                    default=str(runtime_root / "cache" / "huggingface"),
                )
                or runtime_root / "cache" / "huggingface"
            ),
            t2v_native_resolution=_first(
                source, *(prefix + "NATIVE_RESOLUTION" for prefix in prefixes),
                default="480p" if provider == "seedance" else "720p",
            ) or ("480p" if provider == "seedance" else "720p"),
            t2v_delivery_resolution=_first(
                source, "T2V_DELIVERY_RESOLUTION", "T2V_RESOLUTION", default="480p"
            )
            or "480p",
            shot_duration=_as_int(
                _first(source, "SHOT_DURATION", "T2V_DURATION_SECONDS"), default=4
            ),
            audit_frames_per_shot=_as_int(
                _first(source, "AUDIT_FRAMES_PER_SHOT"), default=3
            ),
            min_shots=_as_int(_first(source, "MIN_SHOTS"), default=2),
            max_shots=_as_int(_first(source, "MAX_SHOTS"), default=6),
            generate_audio=_as_bool(_first(source, "T2V_GENERATE_AUDIO"), default=False),
            provider_watermark=_as_bool(
                _first(source, "T2V_PROVIDER_WATERMARK", "T2V_WATERMARK"), default=False
            ),
            t2v_allow_new_submissions=_as_bool(
                _first(source, "T2V_ALLOW_NEW_SUBMISSIONS"), default=True
            ),
        )
        if require_api_keys:
            settings.require_credentials()
        return settings
