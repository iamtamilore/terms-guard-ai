#!/usr/bin/env bash
# Install the daily-gated seven-day TermsGuard corpus refresh and register it
# with the machine cron ledger.
set -euo pipefail

ROOT="/home/newtazer/terms-guard-space"
RUNNER="$HOME/.local/bin/cron-run.sh"
LEDGER="$HOME/.local/bin/cron-ledger.py"
ACTION="${1:-show}"

usage() { echo "usage: $0 [show|enable|disable]"; }
case "$ACTION" in show|enable|disable) ;; *) usage; exit 64 ;; esac

CURRENT="$(crontab -l 2>/dev/null || true)"
CLEAN="$(printf '%s\n' "$CURRENT" | awk '
  /# BEGIN corpus-update/ {skip=1; next}
  /# END corpus-update/ {skip=0; next}
  !skip {print}
')"
BLOCK="# BEGIN corpus-update
20 6 * * * $RUNNER corpus_update $ROOT/scripts/run-corpus-refresh.sh
# END corpus-update"

if [[ "$ACTION" == "show" ]]; then
  printf '%s\n' "$BLOCK"
  exit 0
fi

if [[ "$ACTION" == "enable" ]]; then
  printf '%s\n%s\n' "$CLEAN" "$BLOCK" | crontab -
  "$LEDGER" register corpus_update "daily 06:20, seven-day freshness gate" 36 || true
  echo "enabled corpus_update"
else
  printf '%s\n' "$CLEAN" | crontab -
  echo "disabled corpus_update"
fi
