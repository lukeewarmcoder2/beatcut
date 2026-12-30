from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from beatcut.models import RenderConfig, SolvedTimeline, TimelineClip

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]


class FFmpegError(RuntimeError):
    """Raised when an FFmpeg subprocess exits with a non-zero status."""


def _validate_media_path(path: Path, *, must_exist: bool) -> Path:
    """Resolve and reject paths susceptible to flag or concat-list injection."""
    raw = str(path)
    if any(ch in raw for ch in ("\x00", "\n", "\r")) or raw.startswith("-"):
        raise ValueError(f"Unsafe media path rejected: {raw!r}")

    resolved = path.expanduser().resolve(strict=must_exist)
    resolved_str = str(resolved)
    if resolved_str.startswith("-"):
        raise ValueError(f"Leading-dash media path rejected: {resolved_str!r}")
    if must_exist and not resolved.is_file():
        raise ValueError(f"Media path is not a regular file: {resolved}")
    return resolved


def _format_concat_entry(segment_path: Path) -> str:
    """Safely format a path for FFmpeg's concat demuxer list."""
    escaped = str(segment_path).replace("'", r"'\''")
    return f"file '{escaped}'"


def _build_segment_command(
    clip: TimelineClip,
    output_path: Path,
    config: RenderConfig,
) -> list[str]:
    """Build a standardized per-segment FFmpeg encode command."""
    src_path = _validate_media_path(clip.source_path, must_exist=True)

    filters: list[str] = [
        f"fps={config.fps}",
        (
            f"scale={config.width}:{config.height}"
            ":force_original_aspect_ratio=decrease"
        ),
        (
            f"pad={config.width}:{config.height}"
            ":(ow-iw)/2:(oh-ih)/2:color=black"
        ),
        "setsar=1",
    ]

    if clip.fill_mode == "loop":
        loop_frames = min(32767, max(1, math.ceil(clip.source_duration * config.fps) + 16))
        filters.append(f"loop=loop=-1:size={loop_frames}:start=0")
        filters.append(f"setpts=N/({config.fps}*TB)")
    elif clip.fill_mode == "freeze":
        pad_dur = max(0.0, clip.target_duration - clip.source_duration) + 0.1
        filters.append(f"tpad=stop_mode=clone:stop_duration={pad_dur:.6f}")
    else:
        filters.append("tpad=stop_mode=clone:stop_duration=0.100000")

    vf_chain = ",".join(filters)

    return [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{clip.source_start:.6f}",
        "-t",
        f"{clip.source_duration:.6f}",
        "-i",
        str(src_path),
        "-an",
        "-vf",
        vf_chain,
        "-t",
        f"{clip.target_duration:.6f}",
        "-c:v",
        "libx264",
        "-preset",
        config.preset,
        "-crf",
        str(config.crf),
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-fps_mode",
        "cfr",
        "-r",
        str(config.fps),
        "-video_track_timescale",
        "90000",
        str(output_path),
    ]


def _build_concat_command(
    concat_list_path: Path,
    audio_path: Path,
    total_duration: float,
    output_path: Path,
    config: RenderConfig,
) -> list[str]:
    """Stream-copy encoded segments via concat demuxer and mux the master audio track."""
    return [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        config.audio_bitrate,
        "-t",
        f"{total_duration:.6f}",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


async def _run_ffmpeg(cmd: Sequence[str], context: str) -> None:
    """Execute FFmpeg without a shell and terminate cleanly on cancellation."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr_bytes = await proc.communicate()
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                proc.kill()
                await proc.wait()
        raise

    if proc.returncode != 0:
        err_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise FFmpegError(f"FFmpeg failed during {context} (exit {proc.returncode}): {err_text}")


async def render_timeline(
    timeline: SolvedTimeline,
    output_path: Path,
    config: RenderConfig,
    progress_cb: ProgressCallback | None = None,
) -> Path:
    """Render a solved timeline to an MP4 using bounded parallel segment encodes."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg binary not found on PATH.")
    if not timeline.clips:
        raise ValueError("Cannot render an empty timeline.")

    audio_path = _validate_media_path(timeline.audio_path, must_exist=True)
    final_out = _validate_media_path(output_path, must_exist=False)
    final_out.parent.mkdir(parents=True, exist_ok=True)

    ordered_clips = sorted(timeline.clips, key=lambda c: c.index)
    total_clips = len(ordered_clips)

    staged_out = final_out.with_name(f".{final_out.stem}.tmp.{os.getpid()}.mp4")
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None

    if config.keep_temp:
        work_dir = Path(tempfile.mkdtemp(prefix="beatcut_work_")).resolve()
        logger.info("Keeping temporary render artifacts in %s", work_dir)
    else:
        temp_dir_obj = tempfile.TemporaryDirectory(prefix="beatcut_work_")
        work_dir = Path(temp_dir_obj.name).resolve()

    try:
        semaphore = asyncio.Semaphore(config.max_concurrent_jobs)
        completed = 0
        segment_paths: list[Path] = [
            work_dir / f"seg_{clip.index:05d}.mp4" for clip in ordered_clips
        ]

        async def _encode_one(clip: TimelineClip, dest: Path) -> None:
            nonlocal completed
            cmd = _build_segment_command(clip, dest, config)
            async with semaphore:
                await _run_ffmpeg(cmd, context=f"segment {clip.index} ({clip.source_path.name})")
            completed += 1
            if progress_cb is not None:
                progress_cb(completed, total_clips)

        tasks = [
            asyncio.create_task(_encode_one(clip, seg_path))
            for clip, seg_path in zip(ordered_clips, segment_paths, strict=True)
        ]

        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        concat_list = work_dir / "concat_list.txt"
        concat_body = "\n".join(_format_concat_entry(p) for p in segment_paths) + "\n"
        concat_list.write_text(concat_body, encoding="utf-8")

        concat_cmd = _build_concat_command(
            concat_list_path=concat_list,
            audio_path=audio_path,
            total_duration=timeline.total_duration,
            output_path=staged_out,
            config=config,
        )
        await _run_ffmpeg(concat_cmd, context="concat demuxer and audio mux")
        os.replace(staged_out, final_out)
        return final_out
    except BaseException:
        with contextlib.suppress(OSError):
            if staged_out.exists():
                staged_out.unlink()
        raise
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()
