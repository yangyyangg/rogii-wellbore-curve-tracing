"""Render a window of a well: scan, annotated curves (one colour each) and zone rectangles, side by side."""
import json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

csv, img_dir, wid, y0, h, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
row = pd.read_csv(csv, dtype={"id": str}).set_index("id").loc[wid]
im = Image.open(f"{img_dir}/{wid}.tif"); W, H = im.size
y1 = min(H, y0 + h); crop = np.asarray(im.crop((0, y0, W, y1)).convert("RGB"))
fig, ax = plt.subplots(1, 2, figsize=(14, 14 * h / W / 2 + 1), sharey=True)
ax[0].imshow(crop, extent=(0, W, y1, y0)); ax[1].imshow(crop, extent=(0, W, y1, y0), alpha=0.35)
for k, c in enumerate(json.loads(row["curves"])):
    seg = []
    for p in c + [None]:
        if p is None:
            if seg:
                a = np.array(seg); m = (a[:, 1] >= y0 - 50) & (a[:, 1] <= y1 + 50)
                if m.any(): ax[1].plot(a[m, 0], a[m, 1], lw=1, color=plt.cm.tab20(k % 20))
            seg = []
        else: seg.append(p)
for z in json.loads(row["zone"]):
    ax[1].add_patch(plt.Rectangle((z[0], z[1]), z[2] - z[0], z[3] - z[1], fill=False, ec="red", lw=1.5, ls="--"))
ax[1].set_ylim(y1, y0); ax[0].set_title(f"{wid} {W}x{H} rows {y0}-{y1}"); ax[1].set_title(f"{len(json.loads(row['curves']))} curves + zone")
plt.tight_layout(); plt.savefig(out, dpi=80)
print(W, H)
