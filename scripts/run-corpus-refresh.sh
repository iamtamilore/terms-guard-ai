#!/usr/bin/env bash
# Run the TermsGuard corpus refresh only when the last successful publication
# is at least seven days old. The daily cron entry calls this script; the
# freshness gate is what makes the interval exactly seven days across month
# boundaries.
set -euo pipefail

ROOT="/home/newtazer/terms-guard-space"
STATE="$HOME/.local/state/termsguard-corpus/runs"
MIN_AGE_SECONDS=$((7 * 24 * 60 * 60))

latest_completed() {
  find "$STATE" -mindepth 2 -maxdepth 2 -name manifest.json -type f -print0 2>/dev/null \
    | xargs -0 -r grep -l '"status": "published"' \
    | sort \
    | tail -n 1 \
    | xargs -r stat -c '%Y'
}

last_epoch="$(latest_completed || true)"
now_epoch="$(date +%s)"
if [[ -n "$last_epoch" && $((now_epoch - last_epoch)) -lt $MIN_AGE_SECONDS ]]; then
  age_hours=$(( (now_epoch - last_epoch) / 3600 ))
  echo "corpus refresh not due; last successful publication was ${age_hours}h ago"
  exit 0
fi

cd "$ROOT"
exec python3 corpus/refresh.py --publish
