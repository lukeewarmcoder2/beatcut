from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from beatcut.audio import analyze_audio
from beatcut.indexer import index_directory
from beatcut.models import (
    IndexingConfig,
    IndexReport,
    MatchingConfig,
    RenderConfig,
    SolvedTimeline,
)
from beatcut.renderer import ProgressCallback, render_timeline
from beatcut.solver import (
    QueryEncoder,
    create_openclip_text_encoder,
    save_timeline_json,
    solve_timeline,
)


@dataclass(frozen=True)
class PipelineResult:
    """Structured output for programmatic library callers."""

    index_report: IndexReport
    timeline: SolvedTimeline
    timeline_json_path: Path | None
    output_video_path: Path | None


async def run_pipeline(
    audio_path: Path,
    footage_dir: Path,
    cache_db_path: Path,
    indexing_config: IndexingConfig,
    matching_config: MatchingConfig,
    render_config: RenderConfig,
    output_video_path: Path | None = None,
    timeline_json_path: Path | None = None,
    dry_run: bool = False,
    recursive: bool = True,
    query_encoder: QueryEncoder | None = None,
    progress_cb: ProgressCallback | None = None,
) -> PipelineResult:
    """Execute the full BeatCut pipeline (Audio -> Index -> Solve -> Optional Render)."""
    if not dry_run and output_video_path is None:
        raise ValueError("output_video_path is required unless dry_run=True.")

    effective_index_cfg = indexing_config
    if matching_config.use_semantic_filter and not indexing_config.enable_semantic:
        effective_index_cfg = IndexingConfig(
            scene_threshold=indexing_config.scene_threshold,
            min_scene_len_sec=indexing_config.min_scene_len_sec,
            sample_fps=indexing_config.sample_fps,
            resize_width=indexing_config.resize_width,
            hash_chunk_bytes=indexing_config.hash_chunk_bytes,
            max_workers=indexing_config.max_workers,
            enable_semantic=True,
            embedding_model=indexing_config.embedding_model,
            embedding_pretrained=indexing_config.embedding_pretrained,
            embedding_batch_size=indexing_config.embedding_batch_size,
        )

    intervals = analyze_audio(audio_path, matching_config)
    index_report = index_directory(
        footage_dir=footage_dir,
        cache_db_path=cache_db_path,
        config=effective_index_cfg,
        recursive=recursive,
    )

    encoder = query_encoder
    if matching_config.use_semantic_filter and encoder is None:
        encoder = create_openclip_text_encoder(
            model_name=effective_index_cfg.embedding_model,
            pretrained=effective_index_cfg.embedding_pretrained,
        )

    timeline = solve_timeline(
        audio_path=audio_path,
        intervals=intervals,
        segments=index_report.segments,
        config=matching_config,
        query_encoder=encoder,
    )

    saved_json: Path | None = None
    if timeline_json_path is not None:
        saved_json = save_timeline_json(timeline, timeline_json_path)

    rendered_video: Path | None = None
    if not dry_run and output_video_path is not None:
        rendered_video = await render_timeline(
            timeline=timeline,
            output_path=output_video_path,
            config=render_config,
            progress_cb=progress_cb,
        )

    return PipelineResult(
        index_report=index_report,
        timeline=timeline,
        timeline_json_path=saved_json,
        output_video_path=rendered_video,
    )
