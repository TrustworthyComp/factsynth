"""Local, shot-aligned transcription of generated audio."""

from __future__ import annotations

import asyncio
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .errors import ASRError
from .io_utils import atomic_write_json, sha256_file


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class ShotTranscript:
    text: str
    language: str | None
    language_probability: float | None
    segments: tuple[TranscriptSegment, ...]
    backend: str
    source_video_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "language_probability": self.language_probability,
            "segments": [asdict(item) for item in self.segments],
            "backend": self.backend,
            "source_video_sha256": self.source_video_sha256,
        }


class FasterWhisperASR:
    """Lazily loads one multilingual faster-whisper model and serializes GPU inference."""

    def __init__(
        self,
        *,
        model_name: str = "small",
        model_root: Path = Path("runtime/models/faster-whisper"),
        hf_cache_root: Path = Path("runtime/cache/huggingface"),
        concurrency: int = 1,
        prefer_cuda: bool = True,
    ) -> None:
        self.model_name = model_name
        self.model_root = model_root
        self.hf_cache_root = hf_cache_root
        self.prefer_cuda = prefer_cuda
        self._model: Any | None = None
        self._backend: str | None = None
        self._load_lock = asyncio.Lock()
        self._inference_sem = asyncio.Semaphore(concurrency)
        self.model_root.mkdir(parents=True, exist_ok=True)
        self.hf_cache_root.mkdir(parents=True, exist_ok=True)

    async def warmup(self) -> str:
        await self._ensure_model()
        assert self._backend
        return self._backend

    async def transcribe(self, video_path: Path, output_path: Path | None = None) -> ShotTranscript:
        if not video_path.is_file():
            raise ASRError(f"Generated shot does not exist: {video_path}")
        await self._ensure_model()
        source_sha256 = await asyncio.to_thread(sha256_file, video_path)
        async with self._inference_sem:
            try:
                result = await asyncio.to_thread(self._transcribe_sync, video_path, source_sha256)
            except Exception as exc:  # CTranslate2/PyAV expose several backend exceptions.
                if self._backend == "cuda-float16" and self._is_cuda_failure(exc):
                    await self._switch_to_cpu()
                    try:
                        result = await asyncio.to_thread(
                            self._transcribe_sync, video_path, source_sha256
                        )
                    except Exception as fallback_exc:
                        raise ASRError(f"faster-whisper failed on CUDA and CPU: {video_path}") from fallback_exc
                else:
                    raise ASRError(f"faster-whisper failed: {video_path}") from exc
        if output_path:
            atomic_write_json(output_path, result.to_dict())
        return result

    async def _ensure_model(self) -> None:
        if self._model is not None:
            return
        async with self._load_lock:
            if self._model is not None:
                return
            self._set_cache_environment()
            if self.prefer_cuda:
                try:
                    self._model = await asyncio.to_thread(self._load_sync, "cuda", "float16")
                    self._backend = "cuda-float16"
                    return
                except Exception:
                    self._model = None
            try:
                self._model = await asyncio.to_thread(self._load_sync, "cpu", "int8")
                self._backend = "cpu-int8"
            except Exception as exc:
                raise ASRError(
                    "Cannot load faster-whisper. Check installed ASR dependencies and model cache access."
                ) from exc

    async def _switch_to_cpu(self) -> None:
        async with self._load_lock:
            if self._backend == "cpu-int8":
                return
            self._model = None
            try:
                self._model = await asyncio.to_thread(self._load_sync, "cpu", "int8")
                self._backend = "cpu-int8"
            except Exception as exc:
                raise ASRError("Cannot initialize faster-whisper CPU INT8 fallback") from exc

    def _load_sync(self, device: str, compute_type: str) -> Any:
        from faster_whisper import WhisperModel

        return WhisperModel(
            self.model_name,
            device=device,
            compute_type=compute_type,
            download_root=str(self.model_root),
            local_files_only=False,
        )

    def _transcribe_sync(self, video_path: Path, source_sha256: str) -> ShotTranscript:
        assert self._model is not None and self._backend is not None
        segments_iter, info = self._model.transcribe(
            str(video_path),
            beam_size=1,
            best_of=1,
            temperature=0.0,
            vad_filter=True,
            condition_on_previous_text=False,
            word_timestamps=False,
        )
        segments: list[TranscriptSegment] = []
        for item in segments_iter:
            text = str(item.text).strip()
            if text:
                segments.append(TranscriptSegment(float(item.start), float(item.end), text))
        transcript = " ".join(item.text for item in segments).strip()
        probability = getattr(info, "language_probability", None)
        return ShotTranscript(
            text=transcript,
            language=getattr(info, "language", None),
            language_probability=float(probability) if probability is not None else None,
            segments=tuple(segments),
            backend=self._backend,
            source_video_sha256=source_sha256,
        )

    def _set_cache_environment(self) -> None:
        os.environ.setdefault("HF_HOME", str(self.hf_cache_root))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(self.hf_cache_root / "hub"))
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    @staticmethod
    def _is_cuda_failure(exc: Exception) -> bool:
        category = f"{type(exc).__module__}.{type(exc).__name__} {exc}".lower()
        return any(
            token in category
            for token in (
                "cuda",
                "cudnn",
                "cublas",
                "ctranslate2",
                "out of memory",
                "driver",
            )
        )
