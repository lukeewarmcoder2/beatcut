# BeatCut

Beat-synced automated video rough-cut engine with toggleable **motion energy**, **beat intensity**, and optional **CLIP semantic filtering**.

## Installation

System prerequisites: `ffmpeg` and `ffprobe` on your `PATH`.

```bash
# Core install (audio analysis, scene indexing, motion/beat solver, MP4 renderer)
pip install -e ".[dev]"

# Optional: enable CLIP semantic filtering
pip install -e ".[semantic,dev]"
```

## Quick Start (CLI)

```bash
# 1. Dry-run: analyze beats, index footage (cached in SQLite), write timeline.json
beatcut build \
  --audio track.mp3 \
  --footage ./raw_clips \
  --dry-run \
  --timeline-out timeline.json

# 2. Full render (1080x1920 vertical Reel, motion + beat intensity)
beatcut build \
  --audio track.mp3 \
  --footage ./raw_clips \
  --output rough_cut.mp4 \
  --resolution 1080x1920 \
  --fps 30

# 3. With semantic filtering (requires beatcut[semantic])
beatcut build \
  --audio track.mp3 \
  --footage ./raw_clips \
  --output cars_cut.mp4 \
  --semantic "sports car driving at night" \
  --motion-weight 0.4 \
  --semantic-weight 0.6

# 4. Re-render directly from a saved or hand-edited timeline JSON
beatcut render --timeline timeline.json --output final_cut.mp4
```

## Verification

```bash
ruff check beatcut tests
mypy beatcut
pytest
```
