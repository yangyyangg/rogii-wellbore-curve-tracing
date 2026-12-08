#!/bin/sh
# Bulk-download the two public dataset archives, retrying every 5 min while Kaggle rate-limits (HTTP 429).
cd "$(dirname "$0")/.." || exit 1
for ds in asimandia/rogii-wellbore-test asimandia/rogii-wellbore-train; do
  n=0
  until uv run kaggle datasets download "$ds" -p data/archive >> data/archive/download.log 2>&1 && ls data/archive/"${ds#*/}".zip >/dev/null 2>&1; do
    n=$((n + 1)); [ $n -ge 36 ] && { echo "giving up on $ds" >> data/archive/download.log; exit 1; }
    echo "retry $n for $ds at $(date)" >> data/archive/download.log; sleep 300
  done
  echo "done $ds at $(date)" >> data/archive/download.log
done
