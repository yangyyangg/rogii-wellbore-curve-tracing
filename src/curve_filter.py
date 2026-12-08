"""Learned keep/drop filter for traced curves.

  build: trace saved predictions (infer.py --save_prob) with a tracer config, save per-curve features + labels + curves
         python curve_filter.py build <npz dir> <part> <out.pkl> '<settings json as in tune_pp>'
  cv:    group-k-fold by well: fit a classifier, drop curves below a probability cut, score with the metric
         python curve_filter.py cv <out.pkl> <part>
  fit:   fit on all rows and save the model
         python curve_filter.py fit <out.pkl> <model.pkl>
"""
import glob, json, os, pickle, sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import DATA, TRAIN, image_path, read_image, zones_of

FEATS = ["span", "npix", "path_per_row", "fill", "pieces", "p_mean", "p_q10", "p_q50", "p_low", "x_rel", "x_std_rel",
         "overlap", "len_rank", "n_curves", "well_p90"]


def trace_saved(path, part, cfg):
    import tracker_nb as T
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    img = read_image(image_path(os.path.basename(path)[:-4], part)); thr = cfg.get("thr", 128)
    keep = d["prob"][d["ys"], d["xs"]] >= thr
    c = T.trace_pixels(img.shape[0], d["ys"][keep], d["xs"][keep], d["emb"][keep].astype(np.float32), img,
                       p=dict(T.P_EMB, **cfg.get("p", {})), tau=cfg.get("tau", 1.5), emb_w=cfg.get("emb_w", 300.0),
                       prob=d["prob"][d["ys"][keep], d["xs"][keep]])
    return c, d["prob"], img.shape[1]


def _build_one(args):
    path, part, cfg, gt, zone = args
    from curve_feats import features, window_labels
    wid = os.path.basename(path)[:-4]
    c, prob, W = trace_saved(path, part, cfg)
    if not c:
        return wid, c, None
    f = pd.DataFrame(features(c, prob, W)); H = prob.shape[0]
    if gt is not None:
        pres, pair = window_labels(gt, c, json.loads(zone)); f["present"] = pres; f["paired"] = pair
        f["y"] = np.where(pres > 0, pair / np.maximum(pres, 1), np.nan)
    f["well"] = wid; f["k"] = np.arange(len(c))
    return wid, c, f


def score(sol, curves_by_well):
    sys.path.insert(0, f"{DATA}/tools"); import metric
    sub = pd.DataFrame({"id": sol["id"], "curves": [json.dumps(curves_by_well.get(i, [])) for i in sol["id"]]})
    det = {k: v for k, v in metric.score_per_well(sol, sub, "id", details=True).items() if v is not None}
    D = np.array([v[:4] for v in det.values()], float)
    return D.mean(0)


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40)


def main():
    mode = sys.argv[1]
    if mode == "build":
        src, part, out, cfg = sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5])
        files = sorted(glob.glob(os.path.join(src, "*.npz"))); ids = [os.path.basename(f)[:-4] for f in files]
        sol = pd.read_csv(f"{TRAIN}/train_curves_{part}.csv", dtype={"id": str}).set_index("id")
        jobs = [(f, part, cfg, sol.loc[i, "curves"], json.dumps(zones_of([part])[i])) for f, i in zip(files, ids)]
        with Pool(int(os.environ.get("PROCS", 3))) as pool:
            res = pool.map(_build_one, jobs)
        curves = {w: c for w, c, _ in res}; df = pd.concat([f for _, _, f in res if f is not None], ignore_index=True)
        pickle.dump({"curves": curves, "df": df, "cfg": cfg}, open(out, "wb"))
        print(f"{len(df)} curves from {len(curves)} wells; labelled {df['y'].notna().sum()}, on GT (>=0.5) {(df['y'] >= 0.5).mean():.3f}")
    elif mode == "cv":
        D = pickle.load(open(sys.argv[2], "rb")); part = sys.argv[3]; df = D["df"]; curves = D["curves"]
        sol = pd.read_csv(f"{TRAIN}/train_curves_{part}.csv", dtype={"id": str}); sol = sol[sol["id"].isin(list(curves))].reset_index(drop=True)
        sol["Usage"] = "Public"
        wells = np.array(sorted(curves)); rng = np.random.default_rng(0); fold = dict(zip(wells, rng.integers(0, 5, len(wells))))
        df["fold"] = df["well"].map(fold); df["q"] = np.nan
        for k in range(5):
            tr = df[(df["fold"] != k) & df["y"].notna()]; te = df["fold"] == k
            m = model().fit(tr[FEATS], (tr["y"] >= 0.5).astype(int)); df.loc[te, "q"] = m.predict_proba(df.loc[te, FEATS])[:, 1]
        lab = df["y"].notna()
        from sklearn.metrics import roc_auc_score
        print(f"AUC (curves with in-zone pixels): {roc_auc_score(df.loc[lab, 'y'] >= 0.5, df.loc[lab, 'q']):.3f}")
        base = score(sol, curves); print(f"no filter: {base[0]:.4f} | pairs {base[1]:.2f} missed {base[2]:.2f} spurious {base[3]:.2f}")
        for cut in [float(x) for x in os.environ.get("CUTS", "0.2,0.3,0.4,0.5,0.6").split(",")]:
            keep = {w: [c[k] for k in g.loc[g["q"] >= cut, "k"]] for w, g in df.groupby("well") for c in [curves[w]]}
            s = score(sol, keep); print(f"cut {cut:.1f}: {s[0]:.4f} | pairs {s[1]:.2f} missed {s[2]:.2f} spurious {s[3]:.2f}", flush=True)
    elif mode == "fit":
        D = pickle.load(open(sys.argv[2], "rb")); df = D["df"]; tr = df[df["y"].notna()]
        m = model().fit(tr[FEATS], (tr["y"] >= 0.5).astype(int)); pickle.dump({"model": m, "feats": FEATS, "cfg": D["cfg"]}, open(sys.argv[3], "wb"))
        print("saved", sys.argv[3])


if __name__ == "__main__":
    main()
