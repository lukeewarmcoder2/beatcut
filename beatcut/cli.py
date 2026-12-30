from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Annotated, cast

import typer

from beatcut.models import (
    IndexingConfig,
    MatchingConfig,
    RenderConfig,
    SubWindowStrategy,
    X264Preset,
)
from beatcut.pipeline import run_pipeline
from beatcut.renderer import render_timeline
from beatcut.solver import load_timeline_json

app = typer.Typer(
    name="beatcut",
    help="Beat-synced automated video rough-cut engine.",
    no_args_is_help=True,
)

DEFAULT_CACHE_DB = Path(".beatcut_cache.sqlite3")
VALID_SUB_WINDOWS = {"peak_motion", "start", "center"}
VALID_PRESETS = {
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
}


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _parse_resolution(res: str) -> tuple[int, int]:
    parts = res.lower().split("x")
    if len(parts) != 2:
        raise typer.BadParameter("Resolution must use WxH format (e.g., 1920x1080 or 1080x1920).")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise typer.BadParameter("Resolution dimensions must be integers.") from exc


def _validate_preset(preset: str) -> X264Preset:
    if preset not in VALID_PRESETS:
        raise typer.BadParameter(f"Invalid x264 preset: {preset}")
    return cast(X264Preset, preset)


@app.command("build")
def build_cmd(
    audio: Annotated[Path, typer.Option("--audio", "-a", help="Path to target audio track.")],
    footage: Annotated[
        Path, typer.Option("--footage", "-f", help="Directory containing raw clips.")
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Destination MP4 path (optional with --dry-run)."),
    ] = None,
    cache_db: Annotated[
        Path,
        typer.Option("--cache-db", help="SQLite cache database path."),
    ] = DEFAULT_CACHE_DB,
    motion: Annotated[
        bool, typer.Option("--motion/--no-motion", help="Match clips using motion energy.")
    ] = True,
    beat_intensity: Annotated[
        bool,
        typer.Option(
            "--beat-intensity/--no-beat-intensity",
            help="Scale cut selection to audio onset intensity.",
        ),
    ] = True,
    semantic: Annotated[
        str | None,
        typer.Option("--semantic", "-s", help="Enable CLIP semantic filtering with a text query."),
    ] = None,
    motion_weight: Annotated[float, typer.Option("--motion-weight")] = 0.5,
    semantic_weight: Annotated[float, typer.Option("--semantic-weight")] = 0.5,
    semantic_threshold: Annotated[float, typer.Option("--semantic-threshold")] = 0.22,
    min_cut: Annotated[float, typer.Option("--min-cut", help="Minimum cut duration (s).")] = 0.35,
    max_cut: Annotated[float, typer.Option("--max-cut", help="Maximum cut duration (s).")] = 4.0,
    cooldown: Annotated[int, typer.Option("--cooldown", help="Cuts before reusing a clip.")] = 3,
    sub_window: Annotated[
        str,
        typer.Option("--sub-window", help="Trim strategy: peak_motion, start, or center."),
    ] = "peak_motion",
    resolution: Annotated[str, typer.Option("--resolution", "-r")] = "1920x1080",
    fps: Annotated[int, typer.Option("--fps")] = 30,
    crf: Annotated[int, typer.Option("--crf")] = 20,
    preset: Annotated[str, typer.Option("--preset")] = "veryfast",
    jobs: Annotated[int, typer.Option("--jobs", "-j", help="Concurrent FFmpeg encodes.")] = 4,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Solve timeline without rendering video.")
    ] = False,
    timeline_out: Annotated[
        Path | None,
        typer.Option("--timeline-out", help="Write solved timeline JSON to this path."),
    ] = None,
    keep_temp: Annotated[bool, typer.Option("--keep-temp")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Analyze audio, index footage, solve timeline, and render a beat-synced MP4."""
    _configure_logging(verbose)
    width, height = _parse_resolution(resolution)

    if sub_window not in VALID_SUB_WINDOWS:
        raise typer.BadParameter("sub-window must be one of: peak_motion, start, center.")
    validated_preset = _validate_preset(preset)

    if dry_run and timeline_out is None:
        timeline_out = Path("timeline.json")

    try:
        idx_cfg = IndexingConfig(enable_semantic=semantic is not None)
        match_cfg = MatchingConfig(
            use_motion_energy=motion,
            use_beat_intensity=beat_intensity,
            use_semantic_filter=semantic is not None,
            semantic_query=semantic,
            motion_weight=motion_weight,
            semantic_weight=semantic_weight,
            semantic_threshold=semantic_threshold,
            min_cut_duration=min_cut,
            max_cut_duration=max_cut,
            reuse_cooldown=cooldown,
            sub_window_strategy=cast(SubWindowStrategy, sub_window),
        )
        render_cfg = RenderConfig(
            width=width,
            height=height,
            fps=fps,
            crf=crf,
            preset=validated_preset,
            max_concurrent_jobs=jobs,
            keep_temp=keep_temp,
        )
    except ValueError as exc:
        typer.secho(f"Configuration error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    def _on_progress(done: int, total: int) -> None:
        typer.echo(f"Encoded segment {done}/{total}", err=True)

    try:
        result = asyncio.run(
            run_pipeline(
                audio_path=audio,
                footage_dir=footage,
                cache_db_path=cache_db,
                indexing_config=idx_cfg,
                matching_config=match_cfg,
                render_config=render_cfg,
                output_video_path=output,
                timeline_json_path=timeline_out,
                dry_run=dry_run,
                progress_cb=_on_progress,
            )
        )
    except Exception as exc:
        typer.secho(f"Pipeline error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Indexed {len(result.index_report.segments)} segments "
        f"(hits={result.index_report.cache_hits}, misses={result.index_report.cache_misses}, "
        f"skipped={len(result.index_report.skipped_files)})."
    )
    typer.echo(
        f"Solved {len(result.timeline.clips)} cuts "
        f"({result.timeline.total_duration:.2f}s) | relaxations={result.timeline.relaxation_counts}"
    )
    if result.timeline_json_path is not None:
        typer.echo(f"Timeline JSON: {result.timeline_json_path}")
    if result.output_video_path is not None:
        typer.echo(f"Rendered MP4:  {result.output_video_path}")


@app.command("render")
def render_cmd(
    timeline_json: Annotated[
        Path, typer.Option("--timeline", "-t", help="Path to a solved timeline JSON file.")
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="Destination MP4 path.")],
    resolution: Annotated[str, typer.Option("--resolution", "-r")] = "1920x1080",
    fps: Annotated[int, typer.Option("--fps")] = 30,
    crf: Annotated[int, typer.Option("--crf")] = 20,
    preset: Annotated[str, typer.Option("--preset")] = "veryfast",
    jobs: Annotated[int, typer.Option("--jobs", "-j")] = 4,
    keep_temp: Annotated[bool, typer.Option("--keep-temp")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Render an MP4 directly from a previously saved or hand-edited timeline JSON."""
    _configure_logging(verbose)
    width, height = _parse_resolution(resolution)
    validated_preset = _validate_preset(preset)

    try:
        timeline = load_timeline_json(timeline_json)
        render_cfg = RenderConfig(
            width=width,
            height=height,
            fps=fps,
            crf=crf,
            preset=validated_preset,
            max_concurrent_jobs=jobs,
            keep_temp=keep_temp,
        )
        out = asyncio.run(
            render_timeline(
                timeline=timeline,
                output_path=output,
                config=render_cfg,
                progress_cb=lambda d, tot: typer.echo(f"Encoded segment {d}/{tot}", err=True),
            )
        )
    except Exception as exc:
        typer.secho(f"Render error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Rendered MP4: {out}")


if __name__ == "__main__":
    app()
