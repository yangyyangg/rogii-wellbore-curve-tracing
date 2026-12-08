"""Per-curve features of traced curves (for a learned keep/drop filter) and, on labelled wells, whether each curve lies
on an annotated curve (share of its in-zone pixels within 4 px of the GT)."""
import json

import numpy as np
import cv2

TOL = 4


def _raster(curve, H, W, val=1, img=None):
    m = np.zeros((H, W), np.uint8) if img is None else img; seg = []
    for p in curve + [None]:
        if p is None:
            if len(seg) > 1:
                cv2.polylines(m, [np.array(seg, np.int32)], False, val, 1)
            seg = []
        else:
            seg.append(p)
    return m


def _pixels(curve, H, W):
    """(ys, xs) of the 1-px raster of a curve, computed on its bounding box only."""
    pts = np.array([p for p in curve if p is not None]); x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8); seg = []
    for p in curve + [None]:
        if p is None:
            if len(seg) > 1:
                cv2.polylines(m, [np.array(seg, np.int32) - [x0, y0]], False, 1, 1)
            seg = []
        else:
            seg.append(p)
    ys, xs = np.nonzero(m)
    return ys + y0, xs + x0


def features(curves, prob, W):
    """DataFrame-ready dict of columns, one row per curve."""
    H = prob.shape[0]; n = len(curves)
    cover = np.zeros((H, W), np.uint16)                                 # how many curves pass each pixel (dilated)
    pix = []
    for c in curves:
        ys, xs = _pixels(c, H, W); ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H); ys, xs = ys[ok], xs[ok]; pix.append((ys, xs))
    k = np.ones((2 * TOL + 1, 2 * TOL + 1), np.uint8)
    for ys, xs in pix:
        if len(ys) == 0:
            continue
        y0, y1 = max(0, ys.min() - TOL), min(H, ys.max() + TOL + 1); x0, x1 = max(0, xs.min() - TOL), min(W, xs.max() + TOL + 1)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8); m[ys - y0, xs - x0] = 1
        cover[y0:y1, x0:x1] += cv2.dilate(m, k)
    lens = np.array([len(p[0]) for p in pix], float); rank = np.argsort(np.argsort(-lens)) / max(1, n - 1)
    F = {k: np.zeros(n) for k in ["span", "npix", "path_per_row", "fill", "pieces", "p_mean", "p_q10", "p_q50", "p_low",
                                  "x_rel", "x_std_rel", "overlap", "len_rank", "n_curves", "well_p90"]}
    well_p90 = np.percentile(prob[prob > 0], 90) if (prob > 0).any() else 0
    for i, (c, (ys, xs)) in enumerate(zip(curves, pix)):
        if len(ys) == 0:
            continue
        span = ys.max() - ys.min() + 1; pv = prob[ys, xs].astype(float)
        F["span"][i] = np.log1p(span); F["npix"][i] = np.log1p(len(ys)); F["path_per_row"][i] = len(ys) / span
        F["fill"][i] = len(np.unique(ys)) / span; F["pieces"][i] = sum(p is None for p in c) + 1
        F["p_mean"][i] = pv.mean(); F["p_q10"][i] = np.percentile(pv, 10); F["p_q50"][i] = np.median(pv); F["p_low"][i] = (pv < 128).mean()
        F["x_rel"][i] = xs.mean() / W; F["x_std_rel"][i] = xs.std() / W
        F["overlap"][i] = (cover[ys, xs] > 1).mean(); F["len_rank"][i] = rank[i]; F["n_curves"][i] = n; F["well_p90"][i] = well_p90
    return F


def labels(curves, gt, zone_m, H, W):
    """Share of each curve's in-zone pixels within TOL px of a GT curve (NaN if the curve has no in-zone pixel)."""
    g = np.zeros((H, W), np.uint8)
    for c in gt:
        _raster(c, H, W, 1, g)
    near = cv2.dilate(g, np.ones((2 * TOL + 1, 2 * TOL + 1), np.uint8)) > 0
    out = np.full(len(curves), np.nan)
    for i, c in enumerate(curves):
        ys, xs = _pixels(c, H, W); ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H); ys, xs = ys[ok], xs[ok]
        z = zone_m[ys, xs]
        if z.sum() >= 50:
            out[i] = near[ys[z], xs[z]].mean()
    return out


def window_labels(gt_json, pred_curves, zone):
    """Per predicted curve: (windows it appears in, windows where the metric pairs it), with the metric's own
    window clipping and one-to-one matching."""
    import math, sys
    from scipy.optimize import linear_sum_assignment
    from common import DATA
    sys.path.insert(0, f"{DATA}/tools"); import metric as M
    G_all = M._Parts(M._parse_curves(gt_json, ValueError, "gt"))
    P_all = M._Parts(M._parse_curves(json.dumps(pred_curves), ValueError, "pred"))
    zone = np.asarray(zone, float); n = len(pred_curves); present = np.zeros(n); paired = np.zeros(n)
    for ya in np.arange(math.floor(zone[:, 1].min() / M.WINDOW) * M.WINDOW, zone[:, 3].max(), M.WINDOW):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + M.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        cand = np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())) if len(P_all.curves) else []
        P, idx = [], []
        for i in cand:
            c = M._prepare_sampled([P_all.curves[i]], zc)
            if c is not None:
                P.append(c); idx.append(i)
        if not P:
            continue
        F = np.zeros((len(P), len(G)))
        for a in range(len(P)):
            for b in range(len(G)):
                pa, gb = P[a].bbox, G[b].bbox
                if pa[0] <= gb[2] + M.TAU and pa[2] >= gb[0] - M.TAU and pa[1] <= gb[3] + M.TAU and pa[3] >= gb[1] - M.TAU:
                    f = M._pair_f(P[a], G[b]); F[a, b] = f if f >= M.PAIR_F_MIN else 0.0
        r, c = linear_sum_assignment(-F)
        for a in idx:
            present[a] += 1
        for a, b in zip(r, c):
            if F[a, b] >= M.PAIR_F_MIN:
                paired[idx[a]] += 1
    return present, paired
