#!/usr/bin/env bash
# Downloads a public-domain demo video (U.S. Navy, "Venipuncture & Intravenous Therapy Demo", Wikimedia Commons)
# and cuts the IV cannulation part into an H.264 MP4, like a phone recording, at data/samples/iv-cannulation-demo.mp4.
# Use it with samples/checklists/iv-cannulation-arm-trainer.md.
#
#   scripts/get-sample-video.sh                  # 09:45 to the end (about 5.5 minutes)
#   START=05:00 END=15:21 scripts/get-sample-video.sh   # the whole IV part (slower to analyse)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT/data/samples"
ORIGINAL="$OUT_DIR/iv-demo-original.webm"
CUT="$OUT_DIR/iv-cannulation-demo.mp4"
SOURCE_URL="https://commons.wikimedia.org/wiki/Special:FilePath/Venipuncture_%26_Intravenous_Therapy_Demo.webm"
START="${START:-09:45}"
END="${END:-}"

command -v ffmpeg >/dev/null 2>&1 || { echo "ffmpeg is needed (macOS: brew install ffmpeg)."; exit 1; }
mkdir -p "$OUT_DIR"

if [ ! -s "$ORIGINAL" ]; then
  echo "==> Downloading the original (about 100 MB, public domain) from Wikimedia Commons"
  curl -fL --retry 3 -A "skill-video-assessment/0.1 (sample download)" -o "$ORIGINAL.part" "$SOURCE_URL"
  mv "$ORIGINAL.part" "$ORIGINAL"
fi

echo "==> Cutting $START to ${END:-the end} into $CUT"
range=(-ss "$START")
if [ -n "$END" ]; then
  range+=(-to "$END")
fi
ffmpeg -v error -y "${range[@]}" -i "$ORIGINAL" \
  -vf "scale=-2:720,fps=30" -c:v libx264 -preset veryfast -crf 24 -pix_fmt yuv420p \
  -c:a aac -b:a 128k -ac 2 -movflags +faststart "$CUT"

echo "==> Done: $CUT"
echo "Source: https://commons.wikimedia.org/wiki/File:Venipuncture_%26_Intravenous_Therapy_Demo.webm (public domain)"
