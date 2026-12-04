#!/usr/bin/env bash
# Keeps the database on a separate branch ("omi-data") that is force-pushed as a
# single commit. The main branch history stays small no matter how big the
# database grows. Usage: scripts/data_branch.sh pull|push
set -euo pipefail
BRANCH="${OMI_DATA_BRANCH:-omi-data}"
REMOTE_URL="https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"

case "${1:-}" in
  pull)
    mkdir -p data exports
    if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
      git fetch --depth=1 origin "$BRANCH"
      git show "origin/$BRANCH:omi.sqlite" > data/omi.sqlite
      echo "Restored database from branch $BRANCH ($(du -h data/omi.sqlite | cut -f1))"
    else
      echo "Branch $BRANCH does not exist yet; starting with an empty database"
    fi
    ;;
  push)
    if [ ! -f data/omi.sqlite ]; then
      echo "No database to save"; exit 0
    fi
    tmp="$(mktemp -d)"
    cp data/omi.sqlite "$tmp/"
    if [ -f exports/omi_history.xlsx ]; then cp exports/omi_history.xlsx "$tmp/"; fi
    cat > "$tmp/README.md" <<EOF
Data snapshot written by the OMI workflow at $(date -u +%Y-%m-%dT%H:%M:%SZ).
- omi.sqlite: full database (runs, candidates, outcomes, follow-ups)
- omi_history.xlsx: Excel export (download it from this branch)
EOF
    cd "$tmp"
    git init -q -b "$BRANCH"
    git config user.name "omi-bot"
    git config user.email "omi-bot@users.noreply.github.com"
    git add -A
    git commit -qm "data snapshot $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    git push -q -f "$REMOTE_URL" "$BRANCH"
    echo "Saved database to branch $BRANCH"
    ;;
  *)
    echo "usage: $0 pull|push" >&2; exit 2 ;;
esac
