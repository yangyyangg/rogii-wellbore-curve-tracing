#!/bin/sh
# Wait for the train archive, extract it, then train the first model. Logs to runs/chain.log.
cd "$(dirname "$0")/.." || exit 1
LOG=runs/chain.log
until grep -aqE "done asimandia/rogii-wellbore-train|giving up" data/archive/download.log; do sleep 60; done
grep -aq "giving up" data/archive/download.log && { echo "download failed" >> $LOG; exit 1; }
echo "extract start $(date)" >> $LOG
uv run python -I src/extract.py data/archive/rogii-wellbore-train.zip data/train >> $LOG 2>&1 || { echo "extract failed" >> $LOG; exit 1; }
echo "extract done $(date)" >> $LOG
cd src && uv run python train.py --out ../runs/r34_e8 --steps 12000 --workers 4 >> ../$LOG 2>&1
echo "train exit $? $(date)" >> ../$LOG
