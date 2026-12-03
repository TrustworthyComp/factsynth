import shutil
from pathlib import Path

import pytest

from anchor.errors import MediaValidationError
from anchor.io_utils import run_process
from anchor.media import MediaProcessor, SubtitleCue


pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dimensions", "ratio"),
    [
        ("864x496", "16:9"),
        ("496x864", "9:16"),
        ("640x640", "1:1"),
    ],
)
async def test_seedance_480p_provider_dimensions_are_accepted(
    tmp_path: Path,
    dimensions: str,
    ratio: str,
) -> None:
    raw = tmp_path / f"seedance_{dimensions}.mp4"
    await run_process(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s={dimensions}:r=24:d=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(raw),
        ],
        timeout=120,
    )

    media = MediaProcessor(concurrency=2)
    info = await media.validate_video(
        raw,
        require_audio=False,
        expected_duration=4.0,
        expected_short_edge=480,
        expected_ratio=ratio,
        decode=True,
    )

    assert (info.width, info.height) in {(864, 496), (496, 864), (640, 640)}
    with pytest.raises(MediaValidationError, match="below 720p-class minimum"):
        await media.validate_video(
            raw,
            require_audio=False,
            expected_short_edge=720,
            expected_ratio=ratio,
            decode=False,
        )


@pytest.mark.asyncio
async def test_raw_720p_normalizes_to_480p_with_audio_and_audit_outputs(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw_720p.mp4"
    await run_process(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=1280x720:r=24:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=4",
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(raw),
        ],
        timeout=120,
    )

    media = MediaProcessor(concurrency=2)
    raw_info = await media.validate_video(
        raw,
        require_audio=True,
        expected_duration=4.0,
        expected_short_edge=720,
        expected_ratio="16:9",
        expected_dimensions=(1280, 720),
        require_non_silent_audio=True,
        decode=True,
        report_path=tmp_path / "raw.media.json",
    )
    assert raw_info.width == 1280
    assert raw_info.height == 720
    assert raw_info.has_audio
    assert raw_info.audio_sample_rate == 44100

    larger_info = await media.validate_video(
        raw,
        require_audio=True,
        expected_short_edge=480,
        decode=False,
    )
    assert (larger_info.width, larger_info.height) == (1280, 720)

    final = tmp_path / "final_480p.mp4"
    subtitles = tmp_path / "subtitles.ass"
    await media.burn_subtitles(
        raw,
        final,
        [SubtitleCue("事实字幕测试", 0.2, 3.8, ("F1",))],
        ass_path=subtitles,
        target_dimensions=(864, 480),
    )
    assert subtitles.is_file()

    final_info = await media.validate_video(
        final,
        require_audio=True,
        expected_duration=4.0,
        require_480p=True,
        expected_ratio="16:9",
        expected_dimensions=(864, 480),
        require_non_silent_audio=True,
        decode=True,
        report_path=tmp_path / "final.media.json",
    )
    assert final_info.width == 864
    assert final_info.height == 480
    assert final_info.has_audio
    assert final_info.audio_codec == "aac"
    assert final_info.audio_sample_rate == 48000
    assert final_info.audio_channels == 2

    frames = await media.sample_audit_frames(
        final,
        "S1",
        tmp_path / "frames",
        mapping_path=tmp_path / "frames" / "mapping.json",
    )
    assert [frame.position for frame in frames] == [
        "START",
        "MIDDLE",
        "END",
    ]
    assert len(frames) == 3
    assert all(frame.path.is_file() for frame in frames)

    assembled = tmp_path / "assembled.mp4"
    await media.assemble([final, final], assembled)
    assembled_info = await media.validate_video(
        assembled,
        require_audio=True,
        expected_duration=8.0,
        duration_tolerance=0.5,
        require_480p=True,
        expected_dimensions=(864, 480),
        require_non_silent_audio=True,
    )
    assert assembled_info.has_audio
    assert assembled_info.audio_sample_rate == 48000

    watermarked = tmp_path / "watermarked.mp4"
    await media.add_watermark(assembled, watermarked)
    watermarked_info = await media.validate_video(
        watermarked,
        require_audio=True,
        expected_duration=8.0,
        duration_tolerance=0.5,
        require_480p=True,
        expected_dimensions=(864, 480),
        require_non_silent_audio=True,
    )
    assert watermarked_info.has_audio


@pytest.mark.asyncio
async def test_raw_without_audio_is_accepted_and_normalized_with_silence(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw_without_audio.mp4"
    await run_process(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=864x480:r=24:d=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(raw),
        ],
        timeout=120,
    )

    media = MediaProcessor(concurrency=2)
    raw_info = await media.validate_video(
        raw,
        require_audio=False,
        expected_duration=4.0,
        require_480p=True,
        expected_ratio="16:9",
        expected_dimensions=(864, 480),
        decode=True,
    )
    assert not raw_info.has_audio

    normalized = tmp_path / "normalized_with_silence.mp4"
    await media.burn_subtitles(
        raw,
        normalized,
        [],
        target_dimensions=(864, 480),
    )
    normalized_info = await media.validate_video(
        normalized,
        require_audio=True,
        expected_duration=4.0,
        require_480p=True,
        expected_ratio="16:9",
        expected_dimensions=(864, 480),
        decode=True,
    )
    assert normalized_info.has_audio
    assert not await media.has_non_silent_audio(normalized)

    assembled = tmp_path / "assembled_silent.mp4"
    await media.assemble([normalized, normalized], assembled)
    assembled_info = await media.validate_video(
        assembled,
        require_audio=True,
        expected_duration=8.0,
        duration_tolerance=0.5,
        require_480p=True,
        expected_dimensions=(864, 480),
        decode=True,
    )
    assert assembled_info.has_audio
