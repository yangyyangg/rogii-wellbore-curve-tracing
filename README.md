# ROGII Wellbore curves recognition

Code for the Kaggle competition `rogii-2-wellbore-curve-tracing`: trace the log curves drawn on scanned well-log images.
Dropped on 2026-12-08. Best public leaderboard score: **0.6048** (rank 151 of 262 on 2026-12-03).

## Approach

1. **Model.** A U-Net with a ResNet-34 encoder (`src/train.py`) outputs a curve probability map and an 8-dimensional
   per-pixel embedding. The embedding is trained with a discriminative loss so that pixels of the same curve lie close together.
2. **Tracer.** A numba row-run tracker (`src/tracker_nb.py`) follows curves row by row. Annotated curves never go upward, so
   each curve is tracked as x as a function of y. Within a row, gaps of up to `BRIDGE` px are joined when the embeddings agree.
   For `GHOST` rows, a branch run that touches a curve already traced cannot start a new track.
3. **Learned curve filter.** A HistGradientBoosting classifier (`src/curve_filter.py`, features in `src/curve_feats.py`)
   drops traced curves that are likely spurious. Its labels come from the metric's own per-window matching.

Validation Curve-PQ on part `b12`:

| model | 79 wells, no filter | 79 wells, with filter | public LB |
|---|---|---|---|
| r34_ft1 | 0.461 | 0.593 (60 wells) | 0.5622 |
| r34_ft2 | 0.522 | 0.600 | **0.6048** |

`r34_ft2` was fine-tuned from `r34_ft1` with 1-bit and palette TIFF wells repeated so that their share of training
matches the test set (37.6%; `train.py --odd_rep 0`).

## What we found

- tifffile returns 1-bit and palette TIFFs raw. `common.read_image` converts them; before that fix the model scored 0 on these wells, which are 38% of test.
- Most of the loss came from tracing, not detection: one curve broke into dozens of tracks. `BRIDGE` and `GHOST` fixed most of that.
- The metric rejects any curve piece longer than 2M px. `tracker_nb` splits pieces at `MAX_PIECE_LEN`.

## Reproduce

```
uv sync
# data: Kaggle datasets asimandia/rogii-wellbore-train and -test, extracted to data/ (see src/bulk_download.sh, src/extract.py)
cd src
sh train_loop.sh ../runs/r34_ft2 8000 --init ../runs/r34_ft1/model.pt --lr 2e-4 --odd_rep 0
python infer.py --model ../runs/r34_ft2/model.pt --test --out ../submissions/ft2_filter --emb_w 150 \
  --p '{"P_MIN":180,"P_DELTA":45,"GHOST":10,"BRIDGE":64}' --filter ../runs/curve_filter_ft2.pkl --cut 0.3 --cache ../runs/test_cache_ft2
```

Model checkpoints and both submission zips are attached to the release `models-v1`. Put each checkpoint back as
`runs/<name>/model.pt`. The two learned filters this repo ships are `runs/curve_filter_ft*.pkl`.

Not included, under competition rule 4b (no publishing of competition data):
- the competition data;
- EDA images of the scans;
- curves extracted from the training masks;
- the filter training sets;
- the host's baseline notebook, which includes the post-processing that `src/eval_gt_pp.py` compares against.

The per-well prediction caches (about 40 GB) are also not included. They can be regenerated with `infer.py --save_prob`.
