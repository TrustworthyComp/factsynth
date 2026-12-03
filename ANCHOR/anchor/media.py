"""Deterministic ffmpeg post-processing and generated-video audit preprocessing."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image

from .errors import MediaValidationError
from .io_utils import atomic_write_json, atomic_write_text, run_process, sha256_file


SUPPORTED_RATIOS: dict[str, tuple[int, int]] = {
    "16:9": (864, 480),
    "1:1": (480, 480),
    "9:16": (480, 864),
}
NORMALIZER_VERSION = "ffmpeg-h264-aac-480p-v2"


@dataclass(frozen=True)
class SubtitleCue:
    text: str
    start_seconds: float
    end_seconds: float
    covered_fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MediaInfo:
    path: str
    duration_seconds: float
    width: int
    height: int
    fps: float | None
    video_codec: str
    has_audio: bool
    audio_codec: str | None
    audio_duration_seconds: float | None
    audio_channels: int | None
    audio_sample_rate: int | None
    pixel_format: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditFrame:
    frame_id: str
    shot_id: str
    position: str
    timestamp_seconds: float
    path: Path

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["path"] = str(self.path)
        return value


class MediaProcessor:
    def __init__(
        self,
        *,
        ffmpeg: str = "ffmpeg",
        ffprobe: str = "ffprobe",
        concurrency: int = 4,
        font_path: Path | None = None,
    ) -> None:
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.sem = asyncio.Semaphore(concurrency)
        configured_font = os.environ.get("ANCHOR_FONT_PATH")
        self.font_path = font_path or (Path(configured_font) if configured_font else self._default_font())

    @staticmethod
    def infer_ratio(frame_path: Path) -> tuple[str, tuple[int, int]]:
        with Image.open(frame_path) as image:
            width, height = image.size
        if width <= 0 or height <= 0:
            raise MediaValidationError(f"Invalid source frame dimensions: {frame_path}")
        source = width / height
        ratio = min(
            SUPPORTED_RATIOS,
            key=lambda item: abs(math.log(source / (SUPPORTED_RATIOS[item][0] / SUPPORTED_RATIOS[item][1]))),
        )
        return ratio, SUPPORTED_RATIOS[ratio]

    async def probe(self, path: Path) -> MediaInfo:
        if not path.is_file() or path.stat().st_size == 0:
            raise MediaValidationError(f"Missing or empty media file: {path}")
        async with self.sem:
            stdout, _ = await run_process(
                [
                    self.ffprobe,
                    "-v",
                    "error",
                    "-show_streams",
                    "-show_format",
                    "-of",
                    "json",
                    str(path),
                ],
                timeout=60,
            )
        try:
            payload = json.loads(stdout)
            streams = payload.get("streams", [])
            video = next(stream for stream in streams if stream.get("codec_type") == "video")
            audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
            duration_raw = payload.get("format", {}).get("duration") or video.get("duration")
            duration = float(duration_raw)
            fps = self._parse_rate(video.get("avg_frame_rate") or video.get("r_frame_rate"))
            return MediaInfo(
                path=str(path),
                duration_seconds=duration,
                width=int(video["width"]),
                height=int(video["height"]),
                fps=fps,
                video_codec=str(video.get("codec_name", "unknown")),
                has_audio=audio is not None,
                audio_codec=str(audio.get("codec_name")) if audio else None,
                audio_duration_seconds=(
                    float(audio.get("duration") or duration) if audio else None
                ),
                audio_channels=(int(audio["channels"]) if audio and audio.get("channels") else None),
                audio_sample_rate=(
                    int(audio["sample_rate"])
                    if audio and audio.get("sample_rate")
                    else None
                ),
                pixel_format=(str(video.get("pix_fmt")) if video.get("pix_fmt") else None),
            )
        except (KeyError, StopIteration, TypeError, ValueError) as exc:
            raise MediaValidationError(f"Cannot parse ffprobe output: {path}") from exc

    async def validate_video(
        self,
        path: Path,
        *,
        require_audio: bool = True,
        expected_duration: float | None = None,
        duration_tolerance: float = 0.45,
        require_480p: bool = False,
        expected_short_edge: int | None = None,
        expected_ratio: str | None = None,
        expected_dimensions: tuple[int, int] | None = None,
        require_non_silent_audio: bool = False,
        decode: bool = True,
        report_path: Path | None = None,
    ) -> MediaInfo:
        info = await self.probe(path)
        if require_audio and not info.has_audio:
            raise MediaValidationError(f"Required audio stream is missing: {path}")
        if require_audio and info.audio_duration_seconds is not None:
            if info.audio_duration_seconds < max(0.5, info.duration_seconds - 0.5):
                raise MediaValidationError(f"Audio stream is shorter than the video: {path}")
        if expected_duration is not None and abs(info.duration_seconds - expected_duration) > duration_tolerance:
            raise MediaValidationError(
                f"Unexpected duration {info.duration_seconds:.3f}s, expected {expected_duration:.3f}s: {path}"
            )
        if require_480p:
            if expected_short_edge not in {None, 480}:
                raise ValueError(
                    "require_480p conflicts with expected_short_edge"
                )
            expected_short_edge = 480
        if expected_short_edge is not None:
            actual_short_edge = min(info.width, info.height)
            minimum_short_edge = max(1, expected_short_edge - 32)
            if actual_short_edge < minimum_short_edge:
                raise MediaValidationError(
                    f"Video is below {expected_short_edge}p-class minimum "
                    f"({info.width}x{info.height}): {path}"
                )
        if expected_ratio is not None:
            if expected_ratio not in SUPPORTED_RATIOS:
                raise ValueError(f"Unsupported expected ratio: {expected_ratio}")
            expected_value = SUPPORTED_RATIOS[expected_ratio][0] / SUPPORTED_RATIOS[expected_ratio][1]
            actual_value = info.width / info.height
            if abs(actual_value - expected_value) / expected_value > 0.04:
                raise MediaValidationError(
                    f"Unexpected aspect ratio {info.width}x{info.height}; expected {expected_ratio}: {path}"
                )
        if expected_dimensions is not None and (
            abs(info.width - expected_dimensions[0]) > 2
            or abs(info.height - expected_dimensions[1]) > 2
        ):
            raise MediaValidationError(
                f"Unexpected dimensions {info.width}x{info.height}; expected "
                f"{expected_dimensions[0]}x{expected_dimensions[1]}: {path}"
            )
        if require_non_silent_audio and not await self.has_non_silent_audio(path):
            raise MediaValidationError(f"Audio stream is silent or below threshold: {path}")
        if decode:
            async with self.sem:
                try:
                    await run_process(
                        [self.ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"],
                        timeout=max(90.0, info.duration_seconds * 8),
                    )
                except (RuntimeError, TimeoutError) as exc:
                    raise MediaValidationError(f"ffmpeg decode check failed: {path}") from exc
        if report_path:
            atomic_write_json(report_path, info.to_dict())
        return info

    async def has_non_silent_audio(self, path: Path, *, threshold_db: float = -50.0) -> bool:
        async with self.sem:
            try:
                _, stderr = await run_process(
                    [
                        self.ffmpeg,
                        "-v",
                        "info",
                        "-i",
                        str(path),
                        "-map",
                        "0:a:0",
                        "-af",
                        "volumedetect",
                        "-f",
                        "null",
                        "-",
                    ],
                    timeout=90,
                )
            except (RuntimeError, TimeoutError) as exc:
                raise MediaValidationError(
                    f"Cannot inspect audio activity: {path}"
                ) from exc
        match = re.search(
            r"max_volume:\s*(-?inf|-?\d+(?:\.\d+)?)\s*dB", stderr,
            flags=re.IGNORECASE,
        )
        if match is None:
            raise MediaValidationError(
                f"ffmpeg did not report audio activity: {path}"
            )
        value = match.group(1).lower()
        return value not in {"-inf", "inf"} and float(value) > threshold_db

    async def burn_subtitles(
        self,
        source: Path,
        destination: Path,
        cues: Sequence[SubtitleCue],
        *,
        ass_path: Path | None = None,
        target_dimensions: tuple[int, int] | None = None,
    ) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        info = await self.probe(source)
        width, height = target_dimensions or (info.width, info.height)
        filters = [
            f"scale={width}:{height}:force_original_aspect_ratio=decrease",
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black",
            "fps=24",
            "format=yuv420p",
        ]
        if cues:
            ass_path = ass_path or destination.with_suffix(".ass")
            self._write_ass(ass_path, cues, width, height)
            fonts_dir = self.font_path.parent
            filters.append(
                f"subtitles=filename={self._ffmpeg_filter_path(ass_path)}:"
                f"fontsdir={self._ffmpeg_filter_path(fonts_dir)}"
            )
        partial = destination.with_suffix(destination.suffix + ".part")
        filter_value = ",".join(filters)
        command = [
            self.ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
        ]
        if info.has_audio:
            command.extend(["-map", "0:v:0", "-map", "0:a:0"])
        else:
            # Provider audio is optional. Preserve it when present; otherwise
            # add deterministic silence so mixed shots concatenate reliably.
            command.extend(
                [
                    "-f",
                    "lavfi",
                    "-t",
                    f"{info.duration_seconds:.6f}",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-shortest",
                ]
            )
        command.extend(
            [
                "-sn",
                "-dn",
                "-vf",
                filter_value,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(partial),
            ]
        )
        async with self.sem:
            try:
                await run_process(
                    command,
                    timeout=max(120.0, info.duration_seconds * 20),
                )
                os.replace(partial, destination)
            finally:
                partial.unlink(missing_ok=True)
        return destination

    async def sample_audit_frames(
        self,
        video: Path,
        shot_id: str,
        output_dir: Path,
        *,
        mapping_path: Path | None = None,
    ) -> list[AuditFrame]:
        """Extract exactly three temporally ordered frames at 10%, 50%, and 90%."""
        info = await self.probe(video)
        output_dir.mkdir(parents=True, exist_ok=True)
        positions = (("START", 0.10), ("MIDDLE", 0.50), ("END", 0.90))

        async def extract(position: str, fraction: float) -> AuditFrame:
            timestamp = max(0.0, min(info.duration_seconds - 0.04, info.duration_seconds * fraction))
            frame_id = f"{shot_id}_{position}"
            path = output_dir / f"{frame_id}.jpg"
            partial = path.with_suffix(".jpg.part")
            async with self.sem:
                try:
                    await run_process(
                        [
                            self.ffmpeg,
                            "-y",
                            "-v",
                            "error",
                            "-ss",
                            f"{timestamp:.3f}",
                            "-i",
                            str(video),
                            "-frames:v",
                            "1",
                            "-q:v",
                            "2",
                            "-c:v",
                            "mjpeg",
                            "-f",
                            "image2",
                            str(partial),
                        ],
                        timeout=60,
                    )
                    os.replace(partial, path)
                finally:
                    partial.unlink(missing_ok=True)
            return AuditFrame(frame_id, shot_id, position, round(timestamp, 3), path)

        frames = list(await asyncio.gather(*(extract(position, fraction) for position, fraction in positions)))
        if mapping_path:
            source_sha256 = await asyncio.to_thread(sha256_file, video)
            atomic_write_json(
                mapping_path,
                {
                    "source_video_sha256": source_sha256,
                    "frames": [frame.to_dict() for frame in frames],
                },
            )
        return frames

    async def assemble(self, shots: Sequence[Path], destination: Path, *, list_path: Path | None = None) -> Path:
        if not 2 <= len(shots) <= 6:
            raise MediaValidationError(f"Assembly requires 2-6 shots, got {len(shots)}")
        infos = [
            await self.validate_video(shot, require_audio=True, expected_duration=4.0, decode=False)
            for shot in shots
        ]
        media_specs = {
            (
                info.width,
                info.height,
                round(info.fps or 0.0, 3),
                info.video_codec,
                info.pixel_format,
                info.audio_codec,
                info.audio_sample_rate,
                info.audio_channels,
            )
            for info in infos
        }
        if len(media_specs) != 1:
            raise MediaValidationError(
                f"Shots are not normalized before concat: {sorted(map(str, media_specs))}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        list_path = list_path or destination.with_suffix(".concat.txt")
        lines = [f"file '{self._concat_path(path)}'" for path in shots]
        atomic_write_text(list_path, "\n".join(lines) + "\n")
        partial = destination.with_suffix(destination.suffix + ".part")
        async with self.sem:
            try:
                await run_process(
                    [
                        self.ffmpeg,
                        "-y",
                        "-v",
                        "error",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(list_path),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "18",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-ar",
                        "48000",
                        "-ac",
                        "2",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-f",
                        "mp4",
                        str(partial),
                    ],
                    timeout=600,
                )
                os.replace(partial, destination)
            finally:
                partial.unlink(missing_ok=True)
        await self.validate_video(destination, require_audio=True, decode=True)
        return destination

    async def add_watermark(self, source: Path, destination: Path, *, text: str = "AI-GENERATED") -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".part")
        font = str(self.font_path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        escaped_text = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        drawtext = (
            f"drawtext=fontfile='{font}':text='{escaped_text}':"
            "fontcolor=white@0.70:fontsize=h/28:box=1:boxcolor=black@0.35:boxborderw=8:"
            "x=w-tw-20:y=h-th-20"
        )
        info = await self.probe(source)
        async with self.sem:
            try:
                await run_process(
                    [
                        self.ffmpeg,
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(source),
                        "-vf",
                        drawtext,
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "18",
                        "-c:a",
                        "copy",
                        "-movflags",
                        "+faststart",
                        "-f",
                        "mp4",
                        str(partial),
                    ],
                    timeout=max(180.0, info.duration_seconds * 20),
                )
                os.replace(partial, destination)
            finally:
                partial.unlink(missing_ok=True)
        await self.validate_video(destination, require_audio=True, decode=True)
        return destination

    @staticmethod
    def _parse_rate(value: str | None) -> float | None:
        if not value or value == "0/0":
            return None
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            if float(denominator) == 0:
                return None
            return float(numerator) / float(denominator)
        return float(value)

    @staticmethod
    def _atomic_copy(source: Path, destination: Path) -> None:
        partial = destination.with_suffix(destination.suffix + ".part")
        try:
            shutil.copy2(source, partial)
            with partial.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(partial, destination)
        finally:
            partial.unlink(missing_ok=True)

    def _write_ass(self, path: Path, cues: Sequence[SubtitleCue], width: int, height: int) -> None:
        font_name = (
            "Noto Sans CJK SC"
            if self.font_path and "NotoSansCJK" in self.font_path.name
            else "DejaVu Sans"
        )
        size = max(18, round(height * 0.055))
        header = (
            "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
            f"PlayResX: {width}\nPlayResY: {height}\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Default,{font_name},{size},&H00FFFFFF,&H000000FF,&H00101010,&H80000000,"
            "0,0,0,0,100,100,0,0,1,2,1,2,24,24,24,1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )
        events: list[str] = []
        for cue in cues:
            if not cue.text.strip():
                continue
            start = max(0.0, float(cue.start_seconds))
            end = max(start + 0.05, min(4.0, float(cue.end_seconds)))
            text = self._ass_text(cue.text)
            events.append(f"Dialogue: 0,{self._ass_time(start)},{self._ass_time(end)},Default,,0,0,0,,{text}")
        atomic_write_text(path, header + "\n".join(events) + "\n")

    @staticmethod
    def _ass_time(seconds: float) -> str:
        centiseconds = round(seconds * 100)
        hours, remainder = divmod(centiseconds, 360000)
        minutes, remainder = divmod(remainder, 6000)
        whole_seconds, cs = divmod(remainder, 100)
        return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{cs:02d}"

    @staticmethod
    def _ass_text(value: str) -> str:
        return (
            value.strip()
            .replace("\\", "\\\\")
            .replace("{", "\\{")
            .replace("}", "\\}")
            .replace("\r\n", "\\N")
            .replace("\n", "\\N")
        )

    @staticmethod
    def _ffmpeg_filter_path(path: Path) -> str:
        return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")

    @staticmethod
    def _concat_path(path: Path) -> str:
        return str(path.resolve()).replace("'", "'\\''")

    @staticmethod
    def _default_font() -> Path:
        candidates = (
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        )
        return next((path for path in candidates if path.exists()), candidates[-1])
