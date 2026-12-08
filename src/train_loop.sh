#!/bin/sh
# Run training, resuming after a crash (up to 5 restarts). Usage: sh train_loop.sh <out> <steps> [extra args]
OUT=$1; STEPS=$2; shift 2
for k in 1 2 3 4 5; do
  uv run python train.py --out "$OUT" --steps "$STEPS" --workers 4 --resume "$@" && break
  echo "crash $k, restarting $(date)"; sleep 20
done
echo "train_loop done $(date)"
