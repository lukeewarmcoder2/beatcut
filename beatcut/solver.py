from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from beatcut.models import (
    CutInterval,
    FillMode,
    MatchingConfig,
    RelaxationTier,
    SolvedTimeline,
    SubWindowStrategy,
    TimelineClip,
    VideoSegment,
)

TIMELINE_SCHEMA_VERSION = 1
QueryEncoder = Callable[[str], NDArray[np.float32]]


def create_openclip_text_encoder(
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
) -> QueryEncoder:
    """Lazy-load an OpenCLIP text encoder for semantic query vectors."""
    try:
        import open_clip
        import torch
    except ImportError as exc:
        raise ImportError(
            "Semantic filtering requires optional dependencies. "
            'Install with: pip install "beatcut[semantic]"'
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()

    def _encode(text: str) -> NDArray[np.float32]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Semantic query cannot be empty.")
        with torch.inference_mode():
            tokens = tokenizer([cleaned]).to(device)
            feats = model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return cast(NDArray[np.float32], feats[0].cpu().numpy().astype(np.float32))

    return _encode


def _percentile_normalize(
    values: NDArray[np.float64],
    percentile: float,
) -> NDArray[np.float64]:
    """Normalize raw feature scores to [0, 1] using a pool-wide upper percentile cap."""
    if values.size == 0:
        return values.copy()
    v_min = float(np.min(values))
    v_cap = float(np.percentile(values, percentile))
    denom = v_cap - v_min
    if denom <= 1e-9:
        return np.full(values.shape, 0.5, dtype=np.float64)
    return np.clip((values - v_min) / denom, 0.0, 1.0)


def _compute_semantic_similarities(
    segments: Sequence[VideoSegment],
    query_vec: NDArray[np.float32],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Vectorized cosine similarity between query embedding and all valid segment embeddings."""
    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    if q.size == 0 or not np.all(np.isfinite(q)):
        raise ValueError("Query embedding must be a non-empty finite vector.")
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-12:
        raise ValueError("Query embedding has zero norm.")
    q_unit = q / q_norm

    n = len(segments)
    sims = np.full(n, -1.0, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=np.bool_)

    valid_indices: list[int] = []
    valid_vectors: list[NDArray[np.float32]] = []

    for idx, seg in enumerate(segments):
        arr = seg.embedding_array()
        if arr is None:
            continue
        if arr.size != q_unit.size:
            raise ValueError(
                f"Embedding dimension mismatch for {seg.file_path}: "
                f"segment has {arr.size}, query has {q_unit.size}. Re-index with matching model."
            )
        valid_indices.append(idx)
        valid_vectors.append(arr)

    if not valid_indices:
        raise ValueError(
            "use_semantic_filter=True but no segments contain cached embeddings. "
            "Re-run indexing with enable_semantic=True."
        )

    matrix = np.vstack(valid_vectors).astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit_matrix = matrix / safe_norms

    dot_products = (unit_matrix @ q_unit).astype(np.float64)
    sims[valid_indices] = np.clip(dot_products, -1.0, 1.0)
    valid_mask[valid_indices] = True
    return sims, valid_mask


def _resolve_active_weights(config: MatchingConfig) -> tuple[float, float]:
    """Renormalize active visual/semantic weights to sum to 1.0."""
    visual_active = config.use_motion_energy or config.use_beat_intensity
    semantic_active = config.use_semantic_filter

    w_vis = config.motion_weight if visual_active else 0.0
    w_sem = config.semantic_weight if semantic_active else 0.0
    total = w_vis + w_sem

    if total <= 1e-9:
        if visual_active and semantic_active:
            return 0.5, 0.5
        if visual_active:
            return 1.0, 0.0
        if semantic_active:
            return 0.0, 1.0
        return 0.0, 0.0

    return w_vis / total, w_sem / total


def _score_candidates(
    interval_energy: float,
    norm_motion: NDArray[np.float64],
    norm_sharpness: NDArray[np.float64],
    semantic_sims: NDArray[np.float64] | None,
    config: MatchingConfig,
    w_visual: float,
    w_semantic: float,
) -> NDArray[np.float64]:
    """Compute vectorized composite scores in [0, 1] across all candidate segments.

    Visual term matrix:
      - motion=True,  beat=True  -> 1.0 - |norm_motion - interval_energy|
      - motion=True,  beat=False -> norm_motion (prefers high-action shots)
      - motion=False, beat=True  -> 1.0 - |norm_sharpness - interval_energy|
      - motion=False, beat=False -> 0.0 (falls back to semantic or sharpness tie-breaker)
    """
    n = norm_motion.size
    score = np.zeros(n, dtype=np.float64)

    if w_visual > 0.0:
        if config.use_motion_energy and config.use_beat_intensity:
            visual_term = 1.0 - np.abs(norm_motion - interval_energy)
        elif config.use_motion_energy:
            visual_term = norm_motion
        else:
            visual_term = 1.0 - np.abs(norm_sharpness - interval_energy)
        score += w_visual * visual_term

    if w_semantic > 0.0 and semantic_sims is not None:
        sem_term = np.clip(semantic_sims, 0.0, 1.0)
        score += w_semantic * sem_term

    if w_visual == 0.0 and w_semantic == 0.0:
        score = norm_sharpness.copy()

    return score + (1e-6 * norm_sharpness)


def _select_sub_window(
    segment: VideoSegment,
    target_duration: float,
    strategy: SubWindowStrategy,
) -> tuple[float, float, FillMode]:
    """Trim a target-length window from a segment, or flag loop/freeze if too short."""
    seg_dur = segment.duration
    if seg_dur >= target_duration:
        if strategy == "start":
            src_start = segment.start
        elif strategy == "center":
            src_start = segment.start + (seg_dur - target_duration) * 0.5
        else:  # "peak_motion"
            peak_abs = segment.start + segment.peak_offset_sec
            ideal_start = peak_abs - (target_duration * 0.5)
            src_start = float(
                np.clip(ideal_start, segment.start, segment.end - target_duration)
            )
        src_end = min(src_start + target_duration, segment.end)
        return src_start, src_end, "trim"

    deficit = target_duration - seg_dur
    fill_mode: FillMode = "freeze" if (deficit <= 0.25 or seg_dur < 0.5) else "loop"
    return segment.start, segment.end, fill_mode


def _pick_best_index(
    scores: NDArray[np.float64],
    mask: NDArray[np.bool_],
    last_seg_idx: int,
) -> int | None:
    """Return index of highest-scoring masked candidate, avoiding back-to-back exact repeats."""
    if not np.any(mask):
        return None

    effective_mask = mask
    if last_seg_idx >= 0 and mask[last_seg_idx] and int(np.count_nonzero(mask)) > 1:
        effective_mask = mask.copy()
        effective_mask[last_seg_idx] = False

    masked_scores = np.where(effective_mask, scores, -np.inf)
    return int(np.argmax(masked_scores))


def solve_timeline(
    audio_path: Path,
    intervals: Sequence[CutInterval],
    segments: Sequence[VideoSegment],
    config: MatchingConfig,
    query_embedding: NDArray[np.float32] | None = None,
    query_encoder: QueryEncoder | None = None,
) -> SolvedTimeline:
    """Greedy per-interval solver mapping audio beats to indexed video segments."""
    if not intervals:
        raise ValueError("Cannot solve timeline: intervals list is empty.")
    if not segments:
        raise ValueError("Cannot solve timeline: no indexed video segments available.")

    raw_audio = str(audio_path)
    if raw_audio.startswith("-") or any(ch in raw_audio for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"Unsafe audio path rejected: {raw_audio!r}")
    resolved_audio = audio_path.expanduser().resolve()

    n = len(segments)
    durations = np.fromiter((s.duration for s in segments), dtype=np.float64, count=n)
    raw_motion = np.fromiter((s.raw_motion_score for s in segments), dtype=np.float64, count=n)
    raw_sharpness = np.fromiter(
        (s.raw_sharpness_score for s in segments), dtype=np.float64, count=n
    )

    norm_motion = _percentile_normalize(raw_motion, config.normalization_percentile)
    norm_sharpness = _percentile_normalize(raw_sharpness, config.normalization_percentile)

    hash_to_id: dict[str, int] = {}
    file_ids = np.empty(n, dtype=np.int64)
    for idx, seg in enumerate(segments):
        fid = hash_to_id.get(seg.file_hash)
        if fid is None:
            fid = len(hash_to_id)
            hash_to_id[seg.file_hash] = fid
        file_ids[idx] = fid

    semantic_sims: NDArray[np.float64] | None = None
    semantic_pass_mask = np.ones(n, dtype=np.bool_)

    if config.use_semantic_filter:
        if query_embedding is None:
            if query_encoder is None:
                raise ValueError(
                    "Provide either query_embedding or query_encoder when use_semantic_filter=True."
                )
            assert config.semantic_query is not None
            query_embedding = query_encoder(config.semantic_query)

        semantic_sims, sem_valid = _compute_semantic_similarities(segments, query_embedding)
        semantic_pass_mask = sem_valid & (semantic_sims >= config.semantic_threshold)

    w_visual, w_semantic = _resolve_active_weights(config)
    recent_files: deque[int] = deque(maxlen=config.reuse_cooldown)
    last_seg_idx = -1

    clips: list[TimelineClip] = []
    relaxation_counts: dict[RelaxationTier, int] = {
        "strict": 0,
        "relaxed_cooldown": 0,
        "relaxed_semantic": 0,
        "relaxed_duration": 0,
    }

    for cut_idx, interval in enumerate(intervals):
        target_dur = interval.duration
        if target_dur <= 0.0:
            raise ValueError(f"Interval {cut_idx} has non-positive duration: {target_dur}")

        base_scores = _score_candidates(
            interval_energy=interval.energy,
            norm_motion=norm_motion,
            norm_sharpness=norm_sharpness,
            semantic_sims=semantic_sims,
            config=config,
            w_visual=w_visual,
            w_semantic=w_semantic,
        )

        dur_ok = durations >= target_dur
        if recent_files:
            recent_arr = np.fromiter(recent_files, dtype=np.int64, count=len(recent_files))
            cooldown_ok = ~np.isin(file_ids, recent_arr)
        else:
            cooldown_ok = np.ones(n, dtype=np.bool_)

        chosen_idx: int | None = None
        tier: RelaxationTier = "strict"

        chosen_idx = _pick_best_index(
            base_scores, cooldown_ok & semantic_pass_mask & dur_ok, last_seg_idx
        )
        if chosen_idx is None:
            tier = "relaxed_cooldown"
            chosen_idx = _pick_best_index(base_scores, semantic_pass_mask & dur_ok, last_seg_idx)
        if chosen_idx is None:
            tier = "relaxed_semantic"
            chosen_idx = _pick_best_index(base_scores, dur_ok, last_seg_idx)
        if chosen_idx is None:
            tier = "relaxed_duration"
            coverage = np.minimum(durations / target_dur, 1.0)
            relaxed_scores = base_scores * (0.5 + 0.5 * coverage)
            chosen_idx = _pick_best_index(relaxed_scores, durations > 0.0, last_seg_idx)

        if chosen_idx is None:
            raise RuntimeError("No valid video segments with positive duration found.")

        seg = segments[chosen_idx]
        src_start, src_end, fill_mode = _select_sub_window(
            seg, target_dur, config.sub_window_strategy
        )

        relaxation_counts[tier] += 1
        if config.reuse_cooldown > 0:
            recent_files.append(int(file_ids[chosen_idx]))
        last_seg_idx = chosen_idx

        clips.append(
            TimelineClip(
                index=cut_idx,
                timeline_start=interval.start,
                timeline_end=interval.end,
                source_path=seg.file_path,
                source_hash=seg.file_hash,
                source_start=src_start,
                source_end=src_end,
                fill_mode=fill_mode,
                relaxation_tier=tier,
                composite_score=float(base_scores[chosen_idx]),
                interval_energy=float(interval.energy),
                norm_motion=float(norm_motion[chosen_idx]),
                semantic_similarity=(
                    float(semantic_sims[chosen_idx]) if semantic_sims is not None else None
                ),
            )
        )

    total_duration = float(intervals[-1].end - intervals[0].start)
    return SolvedTimeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        audio_path=resolved_audio,
        total_duration=total_duration,
        clips=clips,
        relaxation_counts=relaxation_counts,
    )


def save_timeline_json(timeline: SolvedTimeline, output_path: Path) -> Path:
    """Serialize a solved timeline to deterministic JSON for --dry-run inspection or caching."""
    dest = output_path.expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "schema_version": timeline.schema_version,
        "audio_path": str(timeline.audio_path),
        "total_duration": round(timeline.total_duration, 6),
        "relaxation_counts": dict(timeline.relaxation_counts),
        "clips": [
            {
                "index": c.index,
                "timeline_start": round(c.timeline_start, 6),
                "timeline_end": round(c.timeline_end, 6),
                "source_path": str(c.source_path),
                "source_hash": c.source_hash,
                "source_start": round(c.source_start, 6),
                "source_end": round(c.source_end, 6),
                "fill_mode": c.fill_mode,
                "relaxation_tier": c.relaxation_tier,
                "composite_score": round(c.composite_score, 6),
                "interval_energy": round(c.interval_energy, 6),
                "norm_motion": round(c.norm_motion, 6),
                "semantic_similarity": (
                    round(c.semantic_similarity, 6)
                    if c.semantic_similarity is not None
                    else None
                ),
            }
            for c in timeline.clips
        ],
    }
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


def _require_finite(val: Any, field_name: str) -> float:
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Timeline field '{field_name}' must be finite, got {val!r}.")
    return num


def _validate_raw_path(raw_str: str, field_name: str) -> Path:
    if (
        not raw_str
        or raw_str.startswith("-")
        or any(ch in raw_str for ch in ("\x00", "\n", "\r"))
    ):
        raise ValueError(f"Unsafe {field_name} in timeline JSON: {raw_str!r}")
    resolved = Path(raw_str).expanduser().resolve()
    if str(resolved).startswith("-"):
        raise ValueError(f"Unsafe {field_name} in timeline JSON: {resolved}")
    return resolved


def load_timeline_json(input_path: Path) -> SolvedTimeline:
    """Deserialize and validate a timeline JSON file before passing it to the renderer."""
    src = input_path.expanduser().resolve(strict=True)
    raw = json.loads(src.read_text(encoding="utf-8"))

    version = int(raw.get("schema_version", -1))
    if version != TIMELINE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported timeline schema_version {version} (expected {TIMELINE_SCHEMA_VERSION})."
        )

    audio_path = _validate_raw_path(str(raw.get("audio_path", "")), "audio_path")

    valid_fill_modes = {"trim", "loop", "freeze"}
    valid_tiers = {"strict", "relaxed_cooldown", "relaxed_semantic", "relaxed_duration"}

    clips: list[TimelineClip] = []
    for item in raw.get("clips", []):
        source_path = _validate_raw_path(str(item.get("source_path", "")), "source_path")

        t_start = _require_finite(item["timeline_start"], "timeline_start")
        t_end = _require_finite(item["timeline_end"], "timeline_end")
        s_start = _require_finite(item["source_start"], "source_start")
        s_end = _require_finite(item["source_end"], "source_end")

        if t_start < 0.0 or t_end <= t_start:
            raise ValueError(f"Invalid timeline bounds [{t_start}, {t_end}].")
        if s_start < 0.0 or s_end <= s_start:
            raise ValueError(f"Invalid source bounds [{s_start}, {s_end}].")

        fill_mode = str(item["fill_mode"])
        tier = str(item["relaxation_tier"])
        if fill_mode not in valid_fill_modes:
            raise ValueError(f"Invalid fill_mode: {fill_mode}")
        if tier not in valid_tiers:
            raise ValueError(f"Invalid relaxation_tier: {tier}")

        sim_raw = item.get("semantic_similarity")
        sim_val = _require_finite(sim_raw, "semantic_similarity") if sim_raw is not None else None

        clips.append(
            TimelineClip(
                index=int(item["index"]),
                timeline_start=t_start,
                timeline_end=t_end,
                source_path=source_path,
                source_hash=str(item["source_hash"]),
                source_start=s_start,
                source_end=s_end,
                fill_mode=cast(FillMode, fill_mode),
                relaxation_tier=cast(RelaxationTier, tier),
                composite_score=_require_finite(item["composite_score"], "composite_score"),
                interval_energy=_require_finite(item["interval_energy"], "interval_energy"),
                norm_motion=_require_finite(item["norm_motion"], "norm_motion"),
                semantic_similarity=sim_val,
            )
        )

    if not clips:
        raise ValueError("Timeline JSON contains no clips.")

    raw_counts = raw.get("relaxation_counts") or {}
    relaxation_counts: dict[RelaxationTier, int] = {
        "strict": int(raw_counts.get("strict", 0)),
        "relaxed_cooldown": int(raw_counts.get("relaxed_cooldown", 0)),
        "relaxed_semantic": int(raw_counts.get("relaxed_semantic", 0)),
        "relaxed_duration": int(raw_counts.get("relaxed_duration", 0)),
    }

    return SolvedTimeline(
        schema_version=version,
        audio_path=audio_path,
        total_duration=_require_finite(raw["total_duration"], "total_duration"),
        clips=clips,
        relaxation_counts=relaxation_counts,
    )
