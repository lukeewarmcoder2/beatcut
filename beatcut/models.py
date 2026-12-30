from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

SubWindowStrategy = Literal["peak_motion", "start", "center"]
FillMode = Literal["trim", "loop", "freeze"]
RelaxationTier = Literal[
    "strict",
    "relaxed_cooldown",
    "relaxed_semantic",
    "relaxed_duration",
]
X264Preset = Literal[
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
]

_BITRATE_RE = re.compile(r"^\d+[kKmM]?$")


@dataclass(frozen=True)
class IndexingConfig:
    """Parameters governing scene detection, sampling, and optional CLIP extraction."""

    scene_threshold: float = 27.0
    min_scene_len_sec: float = 0.5
    sample_fps: float = 2.0
    resize_width: int = 320
    hash_chunk_bytes: int = 65536  # 64 KiB for head/middle/tail fast hash
    max_workers: int | None = None

    enable_semantic: bool = False
    embedding_model: str = "ViT-B-32"
    embedding_pretrained: str = "laion2b_s34b_b79k"
    embedding_batch_size: int = 32

    def __post_init__(self) -> None:
        if self.scene_threshold <= 0:
            raise ValueError("scene_threshold must be positive.")
        if self.min_scene_len_sec <= 0 or self.sample_fps <= 0:
            raise ValueError("min_scene_len_sec and sample_fps must be positive.")
        if self.resize_width < 32 or self.hash_chunk_bytes < 1024:
            raise ValueError("resize_width must be >= 32 and hash_chunk_bytes >= 1024.")

    def params_hash(self) -> str:
        """Deterministic cache invalidation hash for non-semantic indexing parameters."""
        payload = {
            "scene_threshold": round(self.scene_threshold, 4),
            "min_scene_len_sec": round(self.min_scene_len_sec, 4),
            "sample_fps": round(self.sample_fps, 4),
            "resize_width": self.resize_width,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    @property
    def embedding_model_id(self) -> str:
        return f"{self.embedding_model}:{self.embedding_pretrained}"


@dataclass(frozen=True)
class MatchingConfig:
    """Source-of-truth solver configuration and selectable matching criteria."""

    use_motion_energy: bool = True
    use_beat_intensity: bool = True
    use_semantic_filter: bool = False
    semantic_query: str | None = None

    # Composite weights (renormalized over active criteria at solve time)
    motion_weight: float = 0.5
    semantic_weight: float = 0.5
    semantic_threshold: float = 0.22

    # Pacing & temporal constraints
    min_cut_duration: float = 0.35
    max_cut_duration: float = 4.0
    reuse_cooldown: int = 3
    sub_window_strategy: SubWindowStrategy = "peak_motion"
    normalization_percentile: float = 95.0

    def __post_init__(self) -> None:
        if self.use_semantic_filter and not (self.semantic_query and self.semantic_query.strip()):
            raise ValueError("semantic_query must be non-empty when use_semantic_filter=True.")
        if self.min_cut_duration <= 0 or self.max_cut_duration < self.min_cut_duration:
            raise ValueError("Invalid cut duration bounds.")
        if self.motion_weight < 0 or self.semantic_weight < 0:
            raise ValueError("Weights must be non-negative.")
        if self.reuse_cooldown < 0:
            raise ValueError("reuse_cooldown must be >= 0.")
        if not (50.0 <= self.normalization_percentile <= 100.0):
            raise ValueError("normalization_percentile must be in [50.0, 100.0].")


@dataclass(frozen=True)
class RenderConfig:
    """Output encoding and concurrency settings for the FFmpeg renderer."""

    width: int = 1920
    height: int = 1080
    fps: int = 30
    crf: int = 20
    preset: X264Preset = "veryfast"
    audio_bitrate: str = "192k"
    max_concurrent_jobs: int = 4
    keep_temp: bool = False

    def __post_init__(self) -> None:
        # yuv420p requires positive even dimensions
        if self.width <= 0 or self.height <= 0 or self.width % 2 != 0 or self.height % 2 != 0:
            raise ValueError("width and height must be positive even integers.")
        if self.fps <= 0 or self.fps > 240:
            raise ValueError("fps must be in (0, 240].")
        if not (0 <= self.crf <= 51):
            raise ValueError("crf must be in [0, 51].")
        if not _BITRATE_RE.match(self.audio_bitrate):
            raise ValueError(f"Invalid audio_bitrate format: {self.audio_bitrate!r}")
        if self.max_concurrent_jobs < 1:
            raise ValueError("max_concurrent_jobs must be >= 1.")


@dataclass(frozen=True)
class CutInterval:
    """A single rhythmic slot derived from the audio track."""

    start: float
    end: float
    energy: float  # Normalized [0.0, 1.0]

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class VideoMetadata:
    """Stream metadata extracted via ffprobe."""

    file_path: Path
    file_hash: str
    file_size: int
    mtime: float
    duration: float
    fps: float
    width: int
    height: int
    rotation: int
    is_vfr: bool


@dataclass(frozen=True)
class VideoSegment:
    """An indexed scene segment storing raw scores for solve-time normalization."""

    file_path: Path
    file_hash: str
    start: float
    end: float
    raw_motion_score: float
    raw_sharpness_score: float
    peak_offset_sec: float  # Offset from `start` where motion peaks
    embedding: bytes | None = field(default=None, repr=False)
    embedding_model: str | None = None
    embedding_dim: int | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    def embedding_array(self) -> NDArray[np.float32] | None:
        """Zero-copy float32 view of the cached CLIP embedding."""
        if self.embedding is None or self.embedding_dim is None:
            return None
        arr = np.frombuffer(self.embedding, dtype=np.float32)
        if arr.size != self.embedding_dim:
            raise ValueError(
                f"Corrupt embedding buffer: expected {self.embedding_dim} floats, got {arr.size}."
            )
        return arr


@dataclass(frozen=True)
class IndexReport:
    """Summary returned after indexing a footage directory."""

    segments: list[VideoSegment]
    skipped_files: dict[Path, str]
    cache_hits: int
    cache_misses: int


@dataclass(frozen=True)
class TimelineClip:
    """A single solved edit decision mapping a source sub-window to an audio slot."""

    index: int
    timeline_start: float
    timeline_end: float
    source_path: Path
    source_hash: str
    source_start: float
    source_end: float
    fill_mode: FillMode
    relaxation_tier: RelaxationTier
    composite_score: float
    interval_energy: float
    norm_motion: float
    semantic_similarity: float | None = None

    @property
    def target_duration(self) -> float:
        return self.timeline_end - self.timeline_start

    @property
    def source_duration(self) -> float:
        return self.source_end - self.source_start


@dataclass(frozen=True)
class SolvedTimeline:
    """Complete, serializable timeline output ready for dry-run inspection or FFmpeg render."""

    schema_version: int
    audio_path: Path
    total_duration: float
    clips: list[TimelineClip]
    relaxation_counts: dict[RelaxationTier, int]
