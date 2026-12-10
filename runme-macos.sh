#!/usr/bin/env bash
# Run Gameplay Clipper on a video (macOS / Linux).
# Usage: ./runme-macos.sh "/path/to/gameplay.mp4" [--clips N] [--analyze-only] [--no-transcribe]
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -lt 1 ]; then
  echo "Usage: $0 /path/to/video.mp4 [--clips N] [--analyze-only] [--no-transcribe]" >&2
  exit 1
fi
VIDEO="$1"; shift
CLIPS=5; ANALYZE=""; TRANSCRIBE="--transcribe"
while [ $# -gt 0 ]; do
  case "$1" in
    --clips) CLIPS="$2"; shift 2 ;;
    --analyze-only) ANALYZE="--analyze-only"; shift ;;
    --no-transcribe) TRANSCRIBE=""; shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

[ -f "$VIDEO" ] || { echo "Video not found: $VIDEO" >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo "FFmpeg not found. Install with: brew install ffmpeg" >&2; exit 1; }
command -v python3 >/dev/null || { echo "Python 3 not found. Install with: brew install python@3.11" >&2; exit 1; }

if [ ! -x .venv/bin/python ]; then
  echo "Creating virtual environment (first run only)..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  # The lock file is Windows-tested, so macOS installs the unpinned requirements.
  .venv/bin/python -m pip install -r requirements.txt faster-whisper requests
fi

STEM="$(basename "${VIDEO%.*}")"
OUT="runs/${STEM}-$(date +%Y%m%d-%H%M%S)"

# shellcheck disable=SC2086
.venv/bin/python -u clipper_v02.py "$VIDEO" --out "$OUT" --clips "$CLIPS" $TRANSCRIBE $ANALYZE
echo "Done. Output: $OUT"
command -v open >/dev/null && open "$OUT" || true
