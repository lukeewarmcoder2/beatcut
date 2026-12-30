from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest


def _require_ffmpeg_tools() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are required for integration fixtures.")


def _run_ffmpeg_lavfi(args: list[str]) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed generating synthetic test clip: {proc.stderr.strip()}")


@pytest.fixture(scope="session")
def synthetic_click_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a deterministic 4.0s 120-BPM WAV click track with alternating accent intensity."""
    out_dir = tmp_path_factory.mktemp("audio")
    wav_path = out_dir / "clicks_120bpm.wav"

    sr = 22050
    duration_sec = 4.0
    total_samples = int(sr * duration_sec)
    signal = np.zeros(total_samples, dtype=np.float32)

    click_len = int(sr * 0.06)
    t_click = np.arange(click_len, dtype=np.float32) / sr
    base_click = np.sin(2.0 * np.pi * 1000.0 * t_click) * np.exp(-55.0 * t_click)

    beat_times = np.arange(0.0, duration_sec, 0.5)
    for idx, beat_t in enumerate(beat_times):
        start = int(beat_t * sr)
        end = min(start + click_len, total_samples)
        amp = 0.95 if idx % 2 == 0 else 0.25
        signal[start:end] += amp * base_click[: end - start]

    pcm16 = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    return wav_path


@pytest.fixture(scope="session")
def synthetic_footage_dir(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Generate synthetic lavfi clips for motion, aspect ratio, and corruption tests."""
    _require_ffmpeg_tools()
    footage_dir = tmp_path_factory.mktemp("footage")

    static_clip = footage_dir / "01_static.mp4"
    _run_ffmpeg_lavfi(
        [
            "-f", "lavfi", "-i", "color=c=navy:s=320x240:r=30:d=3.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            str(static_clip),
        ]
    )

    motion_clip = footage_dir / "02_high_motion.mp4"
    _run_ffmpeg_lavfi(
        [
            "-f", "lavfi", "-i", "testsrc2=s=320x240:r=30:d=3.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            str(motion_clip),
        ]
    )

    multi_scene_clip = footage_dir / "03_portrait_multiscene.mp4"
    _run_ffmpeg_lavfi(
        [
            "-f", "lavfi", "-i", "color=c=crimson:s=240x320:r=30:d=1.5",
            "-f", "lavfi", "-i", "testsrc2=s=240x320:r=30:d=1.5",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            str(multi_scene_clip),
        ]
    )

    short_clip = footage_dir / "04_short.mp4"
    _run_ffmpeg_lavfi(
        [
            "-f", "lavfi", "-i", "smptebars=s=320x240:r=30:d=0.4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            str(short_clip),
        ]
    )

    corrupt_clip = footage_dir / "05_corrupt.mp4"
    corrupt_clip.write_bytes(b"NOT_A_VALID_MP4_CONTAINER_HEADER_0000")

    return {
        "dir": footage_dir,
        "static": static_clip,
        "motion": motion_clip,
        "multi_scene": multi_scene_clip,
        "short": short_clip,
        "corrupt": corrupt_clip,
    }
