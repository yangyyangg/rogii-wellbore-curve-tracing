"""Per-well coverage of GT curves by the predicted mask, and predicted ink far from any GT curve, inside the zone.
Usage: python diag_cover.py <npz dir> <part> [n] [thr]"""
import glob, json, os, sys
import numpy as np, pandas as pd, cv2
from common import TRAIN, mask_path, read_mask, zones_of, zone_mask

src, part = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 15; thr = int(sys.argv[4]) if len(sys.argv) > 4 else 128
zones = zones_of([part]); rows = []
for f in sorted(glob.glob(os.path.join(src, "*.npz")))[:n]:
    wid = os.path.basename(f)[:-4]
    with np.load(f) as z:
        prob = z["prob"]
    inst = read_mask(mask_path(wid, part)); H, W = inst.shape
    Z = zone_mask(zones[wid], 0, 0, H, W) > 0
    pm = (prob >= thr) & Z; gm = (inst > 0) & Z
    k = np.ones((9, 9), np.uint8)                                   # 4 px tolerance
    near_p = cv2.dilate(pm.astype(np.uint8), k) > 0; near_g = cv2.dilate(gm.astype(np.uint8), k) > 0
    rec = (gm & near_p).sum() / max(1, gm.sum()); prec = (pm & near_g).sum() / max(1, pm.sum())
    # per GT curve recall
    ids = np.unique(inst[gm]); cr = [((inst == i) & Z & near_p).sum() / max(1, ((inst == i) & Z).sum()) for i in ids]
    rows.append((wid, len(ids), rec, prec, np.mean(np.array(cr) > 0.8), gm.sum(), pm.sum()))
    print(f"{wid} curves {len(ids):3d} pix recall {rec:.3f} prec {prec:.3f} curves>80% covered {rows[-1][4]:.2f} gt_px {gm.sum()} pred_px {pm.sum()}", flush=True)
D = np.array([r[2:5] for r in rows]); print("mean recall %.3f precision %.3f curves covered %.3f" % tuple(D.mean(0)))
