from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from beatcut.audio import analyze_audio
from beatcut.indexer import compute_fast_file_hash, index_directory
from beatcut.models import (
    CutInterval,
    IndexingConfig,
    MatchingConfig,
    RenderConfig,
    VideoSegment,
)
from beatcut.pipeline import run_pipeline
from beatcut.solver import load_timeline_json, save_timeline_json, solve_timeline


def _probe_json(video_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            "-i", str(video_path.resolve()),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    result: dict[str, Any] = json.loads(proc.stdout)
    return result


def test_audio_analysis_respects_bounds_and_intensity_toggle(synthetic_click_wav: Path) -> None:
    cfg_on = MatchingConfig(
        use_beat_intensity=True, min_cut_duration=0.35, max_cut_duration=1.5
    )
    intervals_on = analyze_audio(synthetic_click_wav, cfg_on)

    assert len(intervals_on) >= 3
    assert intervals_on[0].start == pytest.approx(0.0, abs=1e-4)
    assert intervals_on[-1].end == pytest.approx(4.0, abs=0.05)
    for iv in intervals_on:
        assert iv.duration >= cfg_on.min_cut_duration - 1e-6
        assert iv.duration <= cfg_on.max_cut_duration + 1e-6
        assert 0.0 <= iv.energy <= 1.0

    cfg_off = MatchingConfig(
        use_beat_intensity=False, min_cut_duration=0.35, max_cut_duration=1.5
    )
    intervals_off = analyze_audio(synthetic_click_wav, cfg_off)
    assert len(intervals_off) == len(intervals_on)
    assert all(iv.energy == pytest.approx(0.5) for iv in intervals_off)


def test_indexer_caching_invalidation_and_corrupt_isolation(
    synthetic_footage_dir: dict[str, Path],
    tmp_path: Path,
) -> None:
    cache_db = tmp_path / "cache.sqlite3"
    idx_cfg = IndexingConfig(sample_fps=5.0, max_workers=2)

    report1 = index_directory(synthetic_footage_dir["dir"], cache_db, idx_cfg)
    assert report1.cache_hits == 0
    assert report1.cache_misses == 5
    assert synthetic_footage_dir["corrupt"].resolve() in report1.skipped_files
    assert len(report1.segments) >= 5

    static_scores = [
        s.raw_motion_score
        for s in report1.segments
        if s.file_path == synthetic_footage_dir["static"].resolve()
    ]
    motion_scores = [
        s.raw_motion_score
        for s in report1.segments
        if s.file_path == synthetic_footage_dir["motion"].resolve()
    ]
    assert max(motion_scores) > max(static_scores)

    report2 = index_directory(synthetic_footage_dir["dir"], cache_db, idx_cfg)
    assert report2.cache_hits == 4
    assert report2.cache_misses == 1

    changed_cfg = IndexingConfig(scene_threshold=35.0, sample_fps=5.0, max_workers=2)
    report3 = index_directory(synthetic_footage_dir["dir"], cache_db, changed_cfg)
    assert report3.cache_hits == 0
    assert report3.cache_misses == 5


def test_solver_criteria_toggles_semantic_injection_and_relaxation(tmp_path: Path) -> None:
    """Unit-test Stage 3 without FFmpeg or PyTorch using synthetic segments and embeddings."""
    audio_stub = tmp_path / "track.wav"
    audio_stub.write_bytes(b"")

    def _unit_bytes(vec: list[float]) -> bytes:
        arr = np.asarray(vec, dtype=np.float32)
        arr = arr / np.linalg.norm(arr)
        return arr.tobytes()

    clip_a = tmp_path / "a_calm_car.mp4"
    clip_b = tmp_path / "b_fast_city.mp4"
    clip_c = tmp_path / "c_short_car.mp4"

    segments = [
        VideoSegment(
            file_path=clip_a,
            file_hash="hash_a",
            start=0.0,
            end=5.0,
            raw_motion_score=2.0,
            raw_sharpness_score=50.0,
            peak_offset_sec=2.5,
            embedding=_unit_bytes([1.0, 0.0, 0.0, 0.0]),
            embedding_model="test:v1",
            embedding_dim=4,
        ),
        VideoSegment(
            file_path=clip_b,
            file_hash="hash_b",
            start=0.0,
            end=5.0,
            raw_motion_score=40.0,
            raw_sharpness_score=150.0,
            peak_offset_sec=1.0,
            embedding=_unit_bytes([0.0, 1.0, 0.0, 0.0]),
            embedding_model="test:v1",
            embedding_dim=4,
        ),
        VideoSegment(
            file_path=clip_c,
            file_hash="hash_c",
            start=0.0,
            end=0.4,
            raw_motion_score=15.0,
            raw_sharpness_score=90.0,
            peak_offset_sec=0.2,
            embedding=_unit_bytes([0.95, 0.31, 0.0, 0.0]),
            embedding_model="test:v1",
            embedding_dim=4,
        ),
    ]

    intervals = [
        CutInterval(start=0.0, end=1.0, energy=0.95),
        CutInterval(start=1.0, end=2.0, energy=0.10),
    ]

    sem_cfg = MatchingConfig(
        use_motion_energy=False,
        use_beat_intensity=False,
        use_semantic_filter=True,
        semantic_query="car",
        semantic_threshold=0.8,
        reuse_cooldown=2,
    )
    query_vec = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    tl_sem = solve_timeline(audio_stub, intervals, segments, sem_cfg, query_embedding=query_vec)

    assert tl_sem.clips[0].source_hash == "hash_a"
    assert tl_sem.clips[0].relaxation_tier == "strict"
    assert tl_sem.clips[1].source_hash == "hash_a"
    assert tl_sem.clips[1].relaxation_tier == "relaxed_cooldown"

    short_only = [segments[2]]
    tl_short = solve_timeline(
        audio_stub,
        [CutInterval(start=0.0, end=1.2, energy=0.5)],
        short_only,
        MatchingConfig(use_motion_energy=True, use_beat_intensity=True),
    )
    assert tl_short.clips[0].relaxation_tier == "relaxed_duration"
    assert tl_short.clips[0].fill_mode == "freeze"

    json_path = tmp_path / "timeline.json"
    save_timeline_json(tl_sem, json_path)
    loaded = load_timeline_json(json_path)
    assert loaded.total_duration == pytest.approx(tl_sem.total_duration)
    assert len(loaded.clips) == len(tl_sem.clips)
    assert loaded.clips[0].source_hash == tl_sem.clips[0].source_hash


def test_security_and_corrupt_embedding_guards(tmp_path: Path) -> None:
    malicious_json = tmp_path / "bad_timeline.json"
    malicious_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "audio_path": str(tmp_path / "ok.wav"),
                "total_duration": 1.0,
                "relaxation_counts": {},
                "clips": [
                    {
                        "index": 0,
                        "timeline_start": 0.0,
                        "timeline_end": 1.0,
                        "source_path": "-malicious_flag.mp4",
                        "source_hash": "h",
                        "source_start": 0.0,
                        "source_end": 1.0,
                        "fill_mode": "trim",
                        "relaxation_tier": "strict",
                        "composite_score": 0.5,
                        "interval_energy": 0.5,
                        "norm_motion": 0.5,
                        "semantic_similarity": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe source_path"):
        load_timeline_json(malicious_json)

    bad_seg = VideoSegment(
        file_path=tmp_path / "x.mp4",
        file_hash="hx",
        start=0.0,
        end=1.0,
        raw_motion_score=1.0,
        raw_sharpness_score=1.0,
        peak_offset_sec=0.5,
        embedding=b"\x00\x01\x02\x03",
        embedding_model="test:v1",
        embedding_dim=4,
    )
    with pytest.raises(ValueError, match="Corrupt embedding buffer"):
        bad_seg.embedding_array()

    big_file = tmp_path / "large.bin"
    payload = bytearray(256 * 1024)
    big_file.write_bytes(payload)
    h1, _, _ = compute_fast_file_hash(big_file, chunk_bytes=4096)
    payload[128 * 1024] = 0xFF
    big_file.write_bytes(payload)
    h2, _, _ = compute_fast_file_hash(big_file, chunk_bytes=4096)
    assert h1 != h2


async def test_end_to_end_pipeline_renders_valid_mp4(
    synthetic_click_wav: Path,
    synthetic_footage_dir: dict[str, Path],
    tmp_path: Path,
) -> None:
    cache_db = tmp_path / "e2e_cache.sqlite3"
    timeline_json = tmp_path / "e2e_timeline.json"
    output_mp4 = tmp_path / "rough_cut.mp4"

    result = await run_pipeline(
        audio_path=synthetic_click_wav,
        footage_dir=synthetic_footage_dir["dir"],
        cache_db_path=cache_db,
        indexing_config=IndexingConfig(sample_fps=5.0, max_workers=2),
        matching_config=MatchingConfig(
            use_motion_energy=True,
            use_beat_intensity=True,
            min_cut_duration=0.4,
            max_cut_duration=1.5,
            reuse_cooldown=2,
        ),
        render_config=RenderConfig(
            width=640,
            height=360,
            fps=30,
            preset="ultrafast",
            max_concurrent_jobs=2,
        ),
        output_video_path=output_mp4,
        timeline_json_path=timeline_json,
        dry_run=False,
    )

    assert result.output_video_path is not None and result.output_video_path.is_file()
    assert result.timeline_json_path is not None and result.timeline_json_path.is_file()

    meta = _probe_json(output_mp4)
    streams = meta["streams"]
    video_streams = [s for s in streams if s["codec_type"] == "video"]
    audio_streams = [s for s in streams if s["codec_type"] == "audio"]

    assert len(video_streams) == 1
    assert len(audio_streams) == 1
    assert int(video_streams[0]["width"]) == 640
    assert int(video_streams[0]["height"]) == 360
    assert video_streams[0]["avg_frame_rate"] == "30/1"

    out_duration = float(meta["format"]["duration"])
    assert out_duration == pytest.approx(result.timeline.total_duration, abs=0.15)
