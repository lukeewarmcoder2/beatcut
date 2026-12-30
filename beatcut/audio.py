from __future__ import annotations

import itertools
from pathlib import Path

import librosa
import numpy as np
from numpy.typing import NDArray

from beatcut.models import CutInterval, MatchingConfig

ALLOWED_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}


def _validate_audio_path(audio_path: Path) -> Path:
    """Resolve and validate the audio path before passing to decoders."""
    raw = str(audio_path)
    if any(ch in raw for ch in ("\x00", "\n", "\r")) or raw.startswith("-"):
        raise ValueError(f"Unsafe audio path rejected: {raw!r}")
    resolved = audio_path.expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"Audio path is not a regular file: {resolved}")
    if resolved.suffix.lower() not in ALLOWED_AUDIO_EXTS:
        raise ValueError(f"Unsupported audio extension: {resolved.suffix}")
    return resolved


def _enforce_duration_bounds(
    timestamps: NDArray[np.float64],
    total_duration: float,
    min_dur: float,
    max_dur: float,
) -> NDArray[np.float64]:
    """Merge micro-intervals (< min_dur) and subdivide overly long ones (> max_dur)."""
    pts = np.unique(np.clip(timestamps, 0.0, total_duration))
    if pts.size == 0 or pts[0] > 0.0:
        pts = np.insert(pts, 0, 0.0)
    if pts[-1] < total_duration:
        pts = np.append(pts, total_duration)

    filtered: list[float] = [float(pts[0])]
    for t in pts[1:-1]:
        if (float(t) - filtered[-1]) >= min_dur:
            filtered.append(float(t))

    if len(filtered) > 1 and (total_duration - filtered[-1]) < min_dur:
        filtered[-1] = total_duration
    else:
        filtered.append(total_duration)

    bounded: list[float] = [filtered[0]]
    for end_t in filtered[1:]:
        start_t = bounded[-1]
        gap = end_t - start_t
        if gap > max_dur:
            n_chunks = int(np.ceil(gap / max_dur))
            sub_pts = np.linspace(start_t, end_t, n_chunks + 1)[1:]
            bounded.extend(sub_pts.tolist())
        else:
            bounded.append(end_t)

    return np.asarray(bounded, dtype=np.float64)


def analyze_audio(
    audio_path: Path,
    config: MatchingConfig,
    sr: int = 22050,
    hop_length: int = 512,
) -> list[CutInterval]:
    """Extract beat-aligned cut intervals and normalized onset energy."""
    validated_path = _validate_audio_path(audio_path)

    y, sample_rate = librosa.load(str(validated_path), sr=sr, mono=True)
    if y.size == 0:
        raise ValueError("Audio file contains no samples.")

    total_duration = float(librosa.get_duration(y=y, sr=sample_rate))
    onset_env: NDArray[np.float32] = librosa.onset.onset_strength(
        y=y, sr=sample_rate, hop_length=hop_length
    )

    _, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sample_rate, hop_length=hop_length
    )
    if beat_frames.size == 0:
        raw_times = np.arange(0.0, total_duration, config.max_cut_duration, dtype=np.float64)
    else:
        raw_times = librosa.frames_to_time(beat_frames, sr=sample_rate, hop_length=hop_length)

    cut_points = _enforce_duration_bounds(
        raw_times,
        total_duration=total_duration,
        min_dur=config.min_cut_duration,
        max_dur=config.max_cut_duration,
    )

    if not config.use_beat_intensity:
        return [
            CutInterval(start=float(s), end=float(e), energy=0.5)
            for s, e in itertools.pairwise(cut_points)
        ]

    frame_indices = librosa.time_to_frames(cut_points, sr=sample_rate, hop_length=hop_length)
    frame_indices = np.clip(frame_indices, 0, max(onset_env.size - 1, 0))

    raw_energies = np.empty(cut_points.size - 1, dtype=np.float64)
    for i, (f_start, f_end) in enumerate(itertools.pairwise(frame_indices)):
        window = onset_env[f_start : max(f_end, f_start + 1)]
        raw_energies[i] = 0.6 * float(np.max(window)) + 0.4 * float(np.mean(window))

    p95 = float(np.percentile(raw_energies, 95)) if raw_energies.size > 0 else 1.0
    e_min = float(np.min(raw_energies)) if raw_energies.size > 0 else 0.0
    denom = max(p95 - e_min, 1e-6)
    norm_energies = np.clip((raw_energies - e_min) / denom, 0.0, 1.0)

    return [
        CutInterval(start=float(s), end=float(e), energy=float(en))
        for s, e, en in zip(cut_points[:-1], cut_points[1:], norm_energies, strict=True)
    ]
