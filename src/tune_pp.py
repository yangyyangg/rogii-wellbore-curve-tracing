"""Re-trace saved predictions (infer.py --save_prob DIR) under several post-processing settings and score each.
Usage: python tune_pp.py <dir> <part> "<name>=<json settings>" ...
settings: {"mode": "mask"|"emb", "thr": 128, "tau": 1.5, "emb_w": 300, "p": {tracker overrides}}"""
import glob, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import DATA, TRAIN, image_path, read_image


def run(args):
    path, part, cfg = args
    import tracker_nb as T
    wid = os.path.basename(path)[:-4]
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    img = read_image(image_path(wid, part)); thr = cfg.get("thr", 128)
    if cfg.get("mode", "emb") == "emb" and "emb" in d:
        keep = d["prob"][d["ys"], d["xs"]] >= thr
        p = dict(T.P_EMB, **cfg.get("p", {}))
        c = T.trace_pixels(img.shape[0], d["ys"][keep], d["xs"][keep], d["emb"][keep].astype(np.float32), img, p=p,
                           tau=cfg.get("tau", 1.5), emb_w=cfg.get("emb_w", 300.0), prob=d["prob"][d["ys"][keep], d["xs"][keep]])
    else:
        c = T.trace(d["prob"] >= thr, img, p=dict(T.P, **cfg.get("p", {})))
    return wid, json.dumps(c, separators=(",", ":"))


if __name__ == "__main__":
    src, part = sys.argv[1], sys.argv[2]
    sys.path.insert(0, f"{DATA}/tools"); import metric
    files = sorted(glob.glob(os.path.join(src, "*.npz"))); ids = [os.path.basename(f)[:-4] for f in files]
    sol = pd.read_csv(f"{TRAIN}/train_curves_{part}.csv", dtype={"id": str}); sol = sol[sol["id"].isin(ids)].reset_index(drop=True)
    sol["Usage"] = "Public"
    with Pool(int(os.environ.get("PROCS", 3))) as pool:
        for spec in sys.argv[3:]:
            name, cfg = spec.split("=", 1); cfg = json.loads(cfg); t = time.time()
            res = dict(pool.map(run, [(f, part, cfg) for f in files]))
            sub = pd.DataFrame({"id": sol["id"], "curves": [res[i] for i in sol["id"]]})
            det = {k: v for k, v in metric.score_per_well(sol, sub, "id", details=True).items() if v is not None}
            D = np.array([v[:4] for v in det.values()], float)
            if os.environ.get("DUMP"):
                pd.DataFrame(D, index=list(det.keys()), columns=["score", "pairs", "missed", "spurious"]).to_csv(f"{os.environ['DUMP']}_{name}.csv")
            print(f"{name:>14}: {D[:, 0].mean():.4f} | pairs {D[:, 1].mean():.2f} missed {D[:, 2].mean():.2f} "
                  f"spurious {D[:, 3].mean():.2f} ({time.time() - t:.0f}s)", flush=True)
