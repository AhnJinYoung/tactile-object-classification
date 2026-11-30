#!/usr/bin/env bash
# Copy the small files of a run (no checkpoints) for the report page and `python -m tacfind.report.progress`.
#   SSH=ssh SCP=scp bash scripts/fetch_live.sh <ssh-alias> '<remote runs dir>/*_<run name>' <local dir>
# The newest matching run directory is used. Files: metrics.jsonl, summary.json, config.yaml, git.txt, figures/curves.png,
# and the newest three-view video as latest.mp4 when it is under 3 MB.
set -euo pipefail
host=$1 pattern=$2 dest=$3
SSH=${SSH:-ssh} SCP=${SCP:-scp}
run=$($SSH "$host" "ls -td $pattern | head -1")
video=$($SSH "$host" "ls -t $run/videos/*.mp4 2>/dev/null | grep -v _field | head -1; true")
mkdir -p "$dest"
$SCP -q "$host:$run/metrics.jsonl" "$host:$run/summary.json" "$host:$run/config.yaml" "$dest/"
$SCP -q "$host:$run/figures/curves.png" "$dest/" || true
$SCP -q "$host:$run/git.txt" "$dest/" || true
if [ -n "$video" ] && [ "$($SSH "$host" "stat -c %s $video")" -lt 3000000 ]; then
  $SCP -q "$host:$video" "$dest/latest.mp4"
fi
echo "fetched $(basename "$run") into $dest"
