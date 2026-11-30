#!/usr/bin/env bash
# Fetch the small files of several live runs for `python -m tacfind.report.compare` (one fetch_live.sh per run).
#   SSH=ssh SCP=scp bash scripts/fetch_runs.sh <ssh-alias> '<remote runs dir>' <local dir> <name> [<name> ...]
# The newest '<remote runs dir>/*_<name>' run of each name goes to <local dir>/<name>.
set -euo pipefail
host=$1 runs=$2 dest=$3
shift 3
for name in "$@"; do
  for try in 1 2 3; do
    bash "$(dirname "$0")/fetch_live.sh" "$host" "$runs/*_$name" "$dest/$name" && break
    sleep 10
  done
done
