from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scenedetect import ContentDetector, SceneManager, open_video

from beatcut.models import IndexingConfig, IndexReport, VideoMetadata, VideoSegment

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
CLIP_KEYFRAME_SIZE = (224, 224)


@dataclass(frozen=True)
class _RawSegmentDraft:
    """Worker-process output prior to optional batched CLIP embedding."""

    start: float
    end: float
    raw_motion_score: float
    raw_sharpness_score: float
    peak_offset_sec: float
    keyframe_rgb: NDArray[np.uint8] | None


@dataclass(frozen=True)
class _WorkerFileResult:
    """Serializable per-file result returned from ProcessPoolExecutor."""

    file_path: Path
    metadata: VideoMetadata | None
    drafts: list[_RawSegmentDraft]
    error: str | None = None


def compute_fast_file_hash(file_path: Path, chunk_bytes: int = 65536) -> tuple[str, int, float]:
    """Compute SHA-256 over file size + head, middle, and tail chunks.

    Returns (hex_digest, file_size, mtime).
    """
    stat = file_path.stat()
    file_size = stat.st_size
    mtime = stat.st_mtime

    hasher = hashlib.sha256()
    hasher.update(file_size.to_bytes(8, byteorder="big", signed=False))

    with file_path.open("rb") as fh:
        if file_size <= chunk_bytes * 3:
            hasher.update(fh.read())
        else:
            hasher.update(fh.read(chunk_bytes))
            mid_offset = max((file_size // 2) - (chunk_bytes // 2), 0)
            fh.seek(mid_offset)
            hasher.update(fh.read(chunk_bytes))
            fh.seek(max(file_size - chunk_bytes, 0))
            hasher.update(fh.read(chunk_bytes))

    return hasher.hexdigest(), file_size, mtime


def _parse_fraction(raw: str) -> float:
    """Safely parse ffprobe rational strings like '30000/1001'."""
    if not raw:
        return 0.0
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return num / den if den != 0.0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def _extract_rotation(video_stream: dict[str, Any]) -> int:
    """Read display rotation from tags or Display Matrix side data."""
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except (TypeError, ValueError):
            pass

    for side_data in video_stream.get("side_data_list") or []:
        if "rotation" in side_data:
            try:
                return int(float(side_data["rotation"])) % 360
            except (TypeError, ValueError):
                pass
    return 0


def probe_video(file_path: Path, file_hash: str, file_size: int, mtime: float) -> VideoMetadata:
    """Inspect video stream metadata via ffprobe without shell invocation."""
    raw = str(file_path)
    if any(ch in raw for ch in ("\x00", "\n", "\r")) or raw.startswith("-"):
        raise ValueError(f"Unsafe video path rejected: {raw!r}")
    resolved = file_path.resolve(strict=True)
    if not resolved.is_absolute() or str(resolved).startswith("-"):
        raise ValueError(f"Unsafe video path rejected: {resolved}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "v:0",
        "-i",
        str(resolved),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise ValueError("No video stream found.")

    vstream = streams[0]
    fmt = payload.get("format") or {}

    duration_raw = vstream.get("duration") or fmt.get("duration")
    duration = float(duration_raw) if duration_raw is not None else 0.0
    if duration <= 0.0:
        raise ValueError("Video duration is missing or zero.")

    avg_fps = _parse_fraction(str(vstream.get("avg_frame_rate", "0/1")))
    real_fps = _parse_fraction(str(vstream.get("r_frame_rate", "0/1")))
    fps = avg_fps if avg_fps > 0.0 else real_fps
    if fps <= 0.0:
        raise ValueError("Could not determine valid FPS.")

    is_vfr = (
        avg_fps > 0.0
        and real_fps > 0.0
        and (abs(avg_fps - real_fps) / max(avg_fps, real_fps)) > 0.05
    )

    width = int(vstream.get("width", 0))
    height = int(vstream.get("height", 0))
    if width <= 0 or height <= 0:
        raise ValueError("Invalid video dimensions.")

    return VideoMetadata(
        file_path=resolved,
        file_hash=file_hash,
        file_size=file_size,
        mtime=mtime,
        duration=duration,
        fps=fps,
        width=width,
        height=height,
        rotation=_extract_rotation(vstream),
        is_vfr=is_vfr,
    )


def _detect_scenes(
    file_path: Path,
    duration: float,
    fps: float,
    config: IndexingConfig,
) -> list[tuple[float, float]]:
    """Run PySceneDetect ContentDetector; fall back to full clip if no cuts occur."""
    video = open_video(str(file_path))
    manager = SceneManager()
    min_scene_frames = max(1, round(config.min_scene_len_sec * fps))
    manager.add_detector(
        ContentDetector(threshold=config.scene_threshold, min_scene_len=min_scene_frames)
    )
    manager.detect_scenes(video=video, show_progress=False)
    scene_list = manager.get_scene_list()

    if not scene_list:
        return [(0.0, duration)]

    bounds: list[tuple[float, float]] = []
    for start_tc, end_tc in scene_list:
        s = float(start_tc.get_seconds())
        e = min(float(end_tc.get_seconds()), duration)
        if e > s:
            bounds.append((s, e))

    return bounds or [(0.0, duration)]


def _extract_segment_features(
    file_path: Path,
    scenes: Sequence[tuple[float, float]],
    fps: float,
    config: IndexingConfig,
) -> list[_RawSegmentDraft]:
    """Single-pass sequential scan computing raw motion, sharpness, and peak keyframes."""
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {file_path}")

    try:
        frame_stride = max(1, round(fps / config.sample_fps))
        scene_idx = 0
        num_scenes = len(scenes)

        motion_vals: list[list[float]] = [[] for _ in range(num_scenes)]
        sharp_vals: list[list[float]] = [[] for _ in range(num_scenes)]
        peak_motion: list[float] = [-1.0] * num_scenes
        peak_offset: list[float] = [0.0] * num_scenes
        keyframes: list[NDArray[np.uint8] | None] = [None] * num_scenes

        prev_gray: NDArray[np.float32] | None = None
        prev_scene_idx = -1
        frame_num = 0

        while cap.grab():
            if frame_num % frame_stride != 0:
                frame_num += 1
                continue

            ts = frame_num / fps
            while scene_idx < num_scenes - 1 and ts >= scenes[scene_idx][1]:
                scene_idx += 1

            s_start, s_end = scenes[scene_idx]
            if ts < s_start or ts > s_end:
                frame_num += 1
                continue

            ok, frame_bgr = cap.retrieve()
            if not ok or frame_bgr is None:
                frame_num += 1
                continue

            h, w = frame_bgr.shape[:2]
            scale = config.resize_width / float(w)
            resized_bgr = cv2.resize(
                frame_bgr,
                (config.resize_width, max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            gray_u8 = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
            gray_f32 = gray_u8.astype(np.float32)

            sharpness = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
            sharp_vals[scene_idx].append(sharpness)

            if prev_gray is not None and prev_scene_idx == scene_idx:
                motion = float(np.mean(np.abs(gray_f32 - prev_gray)))
            else:
                motion = 0.0

            motion_vals[scene_idx].append(motion)

            if motion > peak_motion[scene_idx]:
                peak_motion[scene_idx] = motion
                peak_offset[scene_idx] = max(0.0, ts - s_start)
                if config.enable_semantic:
                    kf_rgb = cv2.cvtColor(
                        cv2.resize(frame_bgr, CLIP_KEYFRAME_SIZE, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB,
                    )
                    keyframes[scene_idx] = np.asarray(kf_rgb, dtype=np.uint8)

            prev_gray = gray_f32
            prev_scene_idx = scene_idx
            frame_num += 1

        drafts: list[_RawSegmentDraft] = []
        for idx, (s_start, s_end) in enumerate(scenes):
            m_list = motion_vals[idx]
            s_list = sharp_vals[idx]
            effective_m = m_list[1:] if len(m_list) > 1 else m_list
            raw_motion = float(np.mean(effective_m)) if effective_m else 0.0
            raw_sharp = float(np.mean(s_list)) if s_list else 0.0
            offset = peak_offset[idx] if peak_motion[idx] >= 0.0 else (s_end - s_start) * 0.5

            drafts.append(
                _RawSegmentDraft(
                    start=s_start,
                    end=s_end,
                    raw_motion_score=raw_motion,
                    raw_sharpness_score=raw_sharp,
                    peak_offset_sec=offset,
                    keyframe_rgb=keyframes[idx],
                )
            )
        return drafts
    finally:
        cap.release()


def _index_single_file_worker(
    file_path: Path,
    file_hash: str,
    file_size: int,
    mtime: float,
    config: IndexingConfig,
) -> _WorkerFileResult:
    """Top-level picklable worker executed inside ProcessPoolExecutor."""
    try:
        meta = probe_video(file_path, file_hash, file_size, mtime)
        scenes = _detect_scenes(meta.file_path, meta.duration, meta.fps, config)
        drafts = _extract_segment_features(meta.file_path, scenes, meta.fps, config)
        return _WorkerFileResult(file_path=file_path, metadata=meta, drafts=drafts)
    except Exception as exc:
        return _WorkerFileResult(file_path=file_path, metadata=None, drafts=[], error=str(exc))


class ClipEmbedder:
    """Lazy-loaded OpenCLIP image encoder running batched inference on main process."""

    def __init__(self, model_name: str, pretrained: str) -> None:
        try:
            import open_clip
            import torch
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Semantic indexing requires optional dependencies. "
                'Install with: pip install "beatcut[semantic]"'
            ) from exc

        self._torch = torch
        self._pil_image = Image
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self._device
        )
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self.model_id = f"{model_name}:{pretrained}"

    def encode_keyframes(
        self,
        frames_rgb: Sequence[NDArray[np.uint8]],
        batch_size: int = 32,
    ) -> list[tuple[bytes, int]]:
        """Encode RGB keyframes into L2-normalized float32 byte buffers."""
        if not frames_rgb:
            return []

        results: list[tuple[bytes, int]] = []
        with self._torch.inference_mode():
            for i in range(0, len(frames_rgb), batch_size):
                batch = frames_rgb[i : i + batch_size]
                tensors = self._torch.stack(
                    [self._preprocess(self._pil_image.fromarray(img)) for img in batch]
                ).to(self._device)
                feats = self._model.encode_image(tensors)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                feats_np: NDArray[np.float32] = feats.cpu().numpy().astype(np.float32)

                for row in feats_np:
                    results.append((row.tobytes(), int(row.shape[0])))

        return results


class SegmentCache:
    """SQLite persistence layer with foreign keys, schema versioning, and param invalidation."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path.expanduser().resolve()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    file_hash TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    mtime REAL NOT NULL,
                    duration REAL NOT NULL,
                    fps REAL NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    rotation INTEGER NOT NULL,
                    is_vfr INTEGER NOT NULL,
                    params_hash TEXT NOT NULL,
                    schema_version INTEGER NOT NULL,
                    indexed_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_hash TEXT NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    raw_motion_score REAL NOT NULL,
                    raw_sharpness_score REAL NOT NULL,
                    peak_offset_sec REAL NOT NULL,
                    embedding BLOB,
                    embedding_model TEXT,
                    embedding_dim INTEGER,
                    FOREIGN KEY (file_hash) REFERENCES files(file_hash) ON DELETE CASCADE
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_segments_file_hash ON segments(file_hash);"
            )

    def get_valid_segments(
        self,
        file_hash: str,
        current_path: Path,
        params_hash: str,
        required_embedding_model: str | None,
    ) -> list[VideoSegment] | None:
        """Return cached segments if schema, params, and optional embedding model match."""
        row = self._conn.execute(
            """
            SELECT params_hash, schema_version
            FROM files
            WHERE file_hash = ?
            """,
            (file_hash,),
        ).fetchone()

        if row is None:
            return None
        if row["params_hash"] != params_hash or row["schema_version"] != SCHEMA_VERSION:
            return None

        seg_rows = self._conn.execute(
            """
            SELECT start_sec, end_sec, raw_motion_score, raw_sharpness_score,
                   peak_offset_sec, embedding, embedding_model, embedding_dim
            FROM segments
            WHERE file_hash = ?
            ORDER BY start_sec ASC
            """,
            (file_hash,),
        ).fetchall()

        if not seg_rows:
            return None

        if required_embedding_model is not None:
            for r in seg_rows:
                if r["embedding"] is None or r["embedding_model"] != required_embedding_model:
                    return None

        return [
            VideoSegment(
                file_path=current_path,
                file_hash=file_hash,
                start=float(r["start_sec"]),
                end=float(r["end_sec"]),
                raw_motion_score=float(r["raw_motion_score"]),
                raw_sharpness_score=float(r["raw_sharpness_score"]),
                peak_offset_sec=float(r["peak_offset_sec"]),
                embedding=r["embedding"],
                embedding_model=r["embedding_model"],
                embedding_dim=r["embedding_dim"],
            )
            for r in seg_rows
        ]

    def upsert_file_segments(
        self,
        metadata: VideoMetadata,
        params_hash: str,
        segments: Sequence[VideoSegment],
    ) -> None:
        """Atomically replace a file's metadata and segments (cascades stale rows)."""
        with self._conn:
            self._conn.execute("DELETE FROM files WHERE file_hash = ?;", (metadata.file_hash,))
            self._conn.execute(
                """
                INSERT INTO files (
                    file_hash, file_path, file_size, mtime, duration, fps,
                    width, height, rotation, is_vfr, params_hash, schema_version, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    metadata.file_hash,
                    str(metadata.file_path),
                    metadata.file_size,
                    metadata.mtime,
                    metadata.duration,
                    metadata.fps,
                    metadata.width,
                    metadata.height,
                    metadata.rotation,
                    int(metadata.is_vfr),
                    params_hash,
                    SCHEMA_VERSION,
                    time.time(),
                ),
            )
            self._conn.executemany(
                """
                INSERT INTO segments (
                    file_hash, start_sec, end_sec, raw_motion_score, raw_sharpness_score,
                    peak_offset_sec, embedding, embedding_model, embedding_dim
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        metadata.file_hash,
                        seg.start,
                        seg.end,
                        seg.raw_motion_score,
                        seg.raw_sharpness_score,
                        seg.peak_offset_sec,
                        seg.embedding,
                        seg.embedding_model,
                        seg.embedding_dim,
                    )
                    for seg in segments
                ],
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SegmentCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _discover_videos(footage_dir: Path, recursive: bool) -> list[Path]:
    root = footage_dir.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Footage path is not a directory: {root}")

    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        p.resolve()
        for p in iterator
        if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTS
    )


def index_directory(
    footage_dir: Path,
    cache_db_path: Path,
    config: IndexingConfig,
    recursive: bool = True,
) -> IndexReport:
    """Index all supported video clips in a directory using SQLite caching and multiprocessing."""
    video_paths = _discover_videos(footage_dir, recursive=recursive)
    params_hash = config.params_hash()
    required_model = config.embedding_model_id if config.enable_semantic else None

    all_segments: list[VideoSegment] = []
    skipped_files: dict[Path, str] = {}
    pending_jobs: list[tuple[Path, str, int, float]] = []
    cache_hits = 0

    with SegmentCache(cache_db_path) as cache:
        for path in video_paths:
            try:
                fhash, fsize, mtime = compute_fast_file_hash(path, config.hash_chunk_bytes)
            except OSError as exc:
                skipped_files[path] = f"I/O error during hashing: {exc}"
                logger.warning("Skipping %s: %s", path, exc)
                continue

            cached = cache.get_valid_segments(
                file_hash=fhash,
                current_path=path,
                params_hash=params_hash,
                required_embedding_model=required_model,
            )
            if cached is not None:
                all_segments.extend(cached)
                cache_hits += 1
            else:
                pending_jobs.append((path, fhash, fsize, mtime))

        if not pending_jobs:
            return IndexReport(
                segments=all_segments,
                skipped_files=skipped_files,
                cache_hits=cache_hits,
                cache_misses=0,
            )

        embedder: ClipEmbedder | None = (
            ClipEmbedder(config.embedding_model, config.embedding_pretrained)
            if config.enable_semantic
            else None
        )

        worker_results: list[_WorkerFileResult] = []
        max_workers = config.max_workers or min(os.cpu_count() or 1, len(pending_jobs))

        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_index_single_file_worker, p, h, sz, mt, config): p
                for p, h, sz, mt in pending_jobs
            }
            for fut in as_completed(futures):
                res = fut.result()
                if res.error is not None or res.metadata is None:
                    err_msg = res.error or "Unknown indexing error"
                    skipped_files[res.file_path] = err_msg
                    logger.warning(
                        "Skipping corrupted/unreadable file %s: %s", res.file_path, err_msg
                    )
                else:
                    worker_results.append(res)

        for res in worker_results:
            assert res.metadata is not None
            embedded_pairs: list[tuple[bytes, int] | None] = [None] * len(res.drafts)

            if embedder is not None:
                valid_indices: list[int] = []
                valid_keyframes: list[NDArray[np.uint8]] = []
                for i, d in enumerate(res.drafts):
                    if d.keyframe_rgb is not None:
                        valid_indices.append(i)
                        valid_keyframes.append(d.keyframe_rgb)
                if valid_keyframes:
                    encoded = embedder.encode_keyframes(
                        valid_keyframes,
                        batch_size=config.embedding_batch_size,
                    )
                    for idx, emb_pair in zip(valid_indices, encoded, strict=True):
                        embedded_pairs[idx] = emb_pair

            built_segments: list[VideoSegment] = []
            for draft, opt_emb in zip(res.drafts, embedded_pairs, strict=True):
                emb_bytes, emb_dim = opt_emb if opt_emb is not None else (None, None)
                built_segments.append(
                    VideoSegment(
                        file_path=res.metadata.file_path,
                        file_hash=res.metadata.file_hash,
                        start=draft.start,
                        end=draft.end,
                        raw_motion_score=draft.raw_motion_score,
                        raw_sharpness_score=draft.raw_sharpness_score,
                        peak_offset_sec=draft.peak_offset_sec,
                        embedding=emb_bytes,
                        embedding_model=(
                            embedder.model_id
                            if emb_bytes is not None and embedder is not None
                            else None
                        ),
                        embedding_dim=emb_dim,
                    )
                )

            cache.upsert_file_segments(res.metadata, params_hash, built_segments)
            all_segments.extend(built_segments)

    return IndexReport(
        segments=all_segments,
        skipped_files=skipped_files,
        cache_hits=cache_hits,
        cache_misses=len(pending_jobs),
    )
