"""Predict curve probability maps with a trained model, trace curves, then score a validation batch or write a submission.

GPU work (row bands of the full width, with overlap) runs in the main process; tracing runs in a worker pool.
Usage:
  python infer.py --model runs/r34/model.pt --val b12 [--n 60]          -> local Curve-PQ
  python infer.py --model runs/r34/model.pt --test --out submissions/x  -> submission.csv.zip
"""
import argparse, json, os, sys, time, zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from common import DATA, TRAIN, available_wells, image_path, read_image, test_path
from train import build

BAND, OVER = 1024, 64


@torch.no_grad()
def predict(net, img, dev="cuda", flip=False, thr=128):
    """Curve probability 0..255 for an (H, W, 3) image, computed on full-width row bands, plus the embedding
    of every pixel with probability >= thr, as (ys, xs, emb) sorted by row then column."""
    H, W, _ = img.shape; Wp = (W + 31) // 32 * 32; out = np.zeros((H, W), np.uint8); YS, XS, EM = [], [], []
    for y in range(0, H, BAND):
        y0, y1 = max(0, y - OVER), min(H, y + BAND + OVER); h = y1 - y0; hp = (h + 31) // 32 * 32
        t = torch.full((1, 3, hp, Wp), 1.0, device=dev)
        t[0, :, :h, :W] = torch.from_numpy(img[y0:y1]).to(dev).permute(2, 0, 1).float() / 255
        with torch.autocast("cuda", dtype=torch.float16):
            full = net((t - 0.5) / 0.25).float(); o = full[:, :1]
            if flip:
                o = (o + net(((t - 0.5) / 0.25).flip(3))[:, :1].float().flip(3)) / 2
        pt = (torch.sigmoid(o[0, 0, :h, :W]) * 255).round().byte()
        core = slice(y - y0, y - y0 + min(BAND, H - y))
        out[y:min(H, y + BAND)] = pt[core].cpu().numpy()
        if full.shape[1] > 1:
            ys, xs = torch.nonzero(pt[core] >= thr, as_tuple=True)
            EM.append(full[0, 1:, :h, :W][:, core][:, ys, xs].t().half().cpu().numpy())
            YS.append((ys + y).int().cpu().numpy()); XS.append(xs.int().cpu().numpy())
    if not YS:
        return out, None
    return out, (np.concatenate(YS), np.concatenate(XS), np.concatenate(EM))


_FILTER = {}


def keep_curves(curves, prob, W, filt, cut):
    """Drop traced curves that the learned filter (curve_filter.py fit) scores below cut."""
    if not filt or not curves:
        return curves
    import pickle
    import pandas as pd
    from curve_feats import features
    if filt not in _FILTER:
        _FILTER[filt] = pickle.load(open(filt, "rb"))
    m = _FILTER[filt]; q = m["model"].predict_proba(pd.DataFrame(features(curves, prob, W))[m["feats"]])[:, 1]
    return [c for c, v in zip(curves, q) if v >= cut]


def post(args):
    path, prob_path, thr, tau, emb_w, over, filt, cut, cache_path = args
    import tracker_nb as T
    with np.load(prob_path) as f:
        d = {k: f[k] for k in f.files}
    os.remove(prob_path); img = read_image(path)
    if "emb" in d and emb_w > 0:
        curves = T.trace_pixels(img.shape[0], d["ys"], d["xs"], d["emb"].astype(np.float32), img, p=dict(T.P_EMB, **over),
                                tau=tau, emb_w=emb_w, prob=d["prob"][d["ys"], d["xs"]])
    else:
        curves = T.trace(d["prob"] >= thr, img, p=dict(T.P, **over))
    curves = keep_curves(curves, d["prob"], img.shape[1], filt, cut)
    out = json.dumps(curves, separators=(",", ":"))
    if cache_path:                                               # a finished well survives a killed run
        with open(cache_path + ".tmp", "w") as f:
            f.write(out)
        os.replace(cache_path + ".tmp", cache_path)
        return None                                              # the main process reads the cache, not a big string
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--val"); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--test", action="store_true"); ap.add_argument("--out", default="submissions/sub")
    ap.add_argument("--thr", type=int, default=128); ap.add_argument("--flip", action="store_true")
    ap.add_argument("--procs", type=int, default=3); ap.add_argument("--save_prob", default="")
    ap.add_argument("--tau", type=float, default=1.5); ap.add_argument("--emb_w", type=float, default=300.0)
    ap.add_argument("--filter", default="", help="learned curve filter (curve_filter.py fit)"); ap.add_argument("--cut", type=float, default=0.2)
    ap.add_argument("--cache", default="", help="directory of finished wells (<id>.json); a rerun skips them")
    ap.add_argument("--ids", default="", help="file with one validation well id per line (instead of a random sample)")
    ap.add_argument("--p", default="{}", help="tracker parameter overrides as JSON, e.g. '{\"P_MIN\": 210}'")
    a = ap.parse_args(); over = json.loads(a.p)
    pool = Pool(a.procs)                                         # workers start before CUDA is touched
    ck = torch.load(a.model, map_location="cuda")
    net = build(ck["encoder"], ck["emb"], None).cuda().eval(); net.load_state_dict(ck["state"])
    if a.val:
        ids = available_wells([a.val])["id"].tolist(); ids = list(pd.Series(ids).sample(min(a.n, len(ids)), random_state=0))
        if a.ids:
            ids = [l.strip() for l in open(a.ids) if l.strip()]
        paths = [image_path(i, a.val) for i in ids]
    else:
        ids = pd.read_csv(f"{DATA}/tools/sample_submission.csv", dtype={"id": str})["id"].tolist(); paths = [test_path(i) for i in ids]
    tmp = os.path.join(DATA, "..", "runs", "tmp_prob"); os.makedirs(tmp, exist_ok=True)
    t0 = time.time(); jobs = []; done = {}
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)
        for i in ids:
            cp = os.path.join(a.cache, f"{i}.json")
            if os.path.exists(cp):
                done[i] = None
        print(f"cached wells: {len(done)}", flush=True)
    for k, (i, p) in enumerate(zip(ids, paths)):
        if i in done:
            continue
        prob, pe = predict(net, read_image(p), flip=a.flip, thr=a.thr); pp = os.path.join(tmp, f"{i}.npz")
        arrs = dict(prob=prob) if pe is None else dict(prob=prob, ys=pe[0], xs=pe[1], emb=pe[2])
        np.savez(pp, **arrs)
        if a.save_prob:
            os.makedirs(a.save_prob, exist_ok=True); np.savez(os.path.join(a.save_prob, f"{i}.npz"), **arrs)
        cp = os.path.join(a.cache, f"{i}.json") if a.cache else ""
        jobs.append((i, pool.apply_async(post, ((p, pp, a.thr, a.tau, a.emb_w, over, a.filter, a.cut, cp),))))
        if (k + 1) % 20 == 0:
            print(f"  predicted {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res = dict(done); res.update({i: j.get() for i, j in jobs})

    def curves_of(i):
        return res[i] if res.get(i) is not None else open(os.path.join(a.cache, f"{i}.json")).read()
    print(f"traced {len(res)} wells in {time.time() - t0:.0f}s", flush=True)
    if a.val:
        sys.path.insert(0, f"{DATA}/tools"); import metric
        sol = pd.read_csv(f"{TRAIN}/train_curves_{a.val}.csv", dtype={"id": str}); sol = sol[sol["id"].isin(ids)].reset_index(drop=True)
        sol["Usage"] = "Public"; sub = pd.DataFrame({"id": sol["id"], "curves": [curves_of(i) for i in sol["id"]]})
        per = metric.score_per_well(sol, sub, "id"); v = [s for s in per.values() if s is not None]
        print(f"VAL {a.val} {len(v)} wells: Curve-PQ {np.mean(v):.4f}")
    else:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with zipfile.ZipFile(a.out + ".csv.zip", "w", zipfile.ZIP_DEFLATED) as z, z.open("submission.csv", "w") as f:
            f.write(b"id,curves\n")                               # streamed: one well in memory at a time
            for i in ids:
                f.write(f'{i},"{curves_of(i) if i in res else "[]"}"\n'.encode())
        print("wrote", a.out + ".csv.zip", f"{os.path.getsize(a.out + '.csv.zip') / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
