"""Show GT curves, the predicted probability map and the traced curves for one window of a saved prediction.
Usage: python viz_npz.py <npz> <part> <out.png> [y0] [h] [settings json as in tune_pp]"""
import json, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import tracker_nb as T
from common import TRAIN, image_path, read_image

path, part, out = sys.argv[1], sys.argv[2], sys.argv[3]
wid = os.path.basename(path)[:-4]
cfg = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {"p": {"P_MIN": 210}}
with np.load(path) as f:
    d = {k: f[k] for k in f.files}
X = read_image(image_path(wid, part)); H, W = d["prob"].shape
gt = json.loads(pd.read_csv(f"{TRAIN}/train_curves_{part}.csv", dtype={"id": str}).set_index("id").loc[wid, "curves"])
ys_gt = [p[1] for c in gt for p in c if p is not None]
y0 = int(sys.argv[4]) if len(sys.argv) > 4 and int(sys.argv[4]) >= 0 else int(np.median(ys_gt)) - 400
h = int(sys.argv[5]) if len(sys.argv) > 5 and int(sys.argv[5]) > 0 else 800; y1 = min(H, y0 + h)
thr = cfg.get("thr", 128); keep = d["prob"][d["ys"], d["xs"]] >= thr
pred = T.trace_pixels(H, d["ys"][keep], d["xs"][keep], d["emb"][keep].astype(np.float32), X, p=dict(T.P_EMB, **cfg.get("p", {})),
                      tau=cfg.get("tau", 1.5), emb_w=cfg.get("emb_w", 300.0), prob=d["prob"][d["ys"][keep], d["xs"][keep]])


def draw(ax, curves, title):
    ax.imshow(X[y0:y1], extent=(0, W, y1, y0), alpha=0.35); n = 0
    for k, c in enumerate(curves):
        seg, hit = [], False
        for p in c + [None]:
            if p is None:
                if seg:
                    a = np.array(seg, float); m = (a[:, 1] >= y0) & (a[:, 1] <= y1)
                    if m.any():
                        ax.plot(a[m, 0], a[m, 1], lw=1, color=plt.cm.tab20(k % 20)); hit = True
                seg = []
            else:
                seg.append(p)
        n += hit
    ax.set_title(f"{title}: {n} curves"); ax.set_ylim(y1, y0)


fig, ax = plt.subplots(1, 3, figsize=(24, 24 * (y1 - y0) / W / 3 + 1), sharey=True)
draw(ax[0], gt, "GT"); ax[1].imshow(d["prob"][y0:y1], extent=(0, W, y1, y0), cmap="magma"); ax[1].set_title("prob")
draw(ax[2], pred, "traced"); plt.tight_layout(); plt.savefig(out, dpi=60); print(wid, y0, y1, W)
