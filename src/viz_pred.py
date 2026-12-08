"""Overlay predicted curves (one colour each) on a window of a scan, next to the GT curves.
Usage: python viz_pred.py <well> <part> <y0> <h> <out.png> <module:function>"""
import importlib, json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import TRAIN, image_path, mask_path, read_image, read_mask

wid, part, y0, h, out, fn = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
X = read_image(image_path(wid, part)); M = read_mask(mask_path(wid, part)); H, W = M.shape; y1 = min(H, y0 + h)
mod, f = fn.split(":"); pred = getattr(importlib.import_module(mod), f)(M > 0, X)
gt = json.loads(pd.read_csv(f"{TRAIN}/train_curves_{part}.csv", dtype={"id": str}).set_index("id").loc[wid, "curves"])

def draw(ax, curves, title):
    ax.imshow(X[y0:y1], extent=(0, W, y1, y0), alpha=0.3); n = 0
    for k, c in enumerate(curves):
        seg, hit = [], False
        for p in c + [None]:
            if p is None:
                if seg:
                    a = np.array(seg, float); m = (a[:, 1] >= y0) & (a[:, 1] <= y1)
                    if m.any(): ax.plot(a[m, 0], a[m, 1], lw=1, color=plt.cm.tab20(k % 20)); hit = True
                seg = []
            else: seg.append(p)
        n += hit
    ax.set_title(f"{title}: {n} curves in window"); ax.set_ylim(y1, y0)

fig, ax = plt.subplots(1, 2, figsize=(16, 16 * (y1 - y0) / W / 2 + 1), sharey=True)
draw(ax[0], gt, "GT"); draw(ax[1], pred, fn); plt.tight_layout(); plt.savefig(out, dpi=70)
