"""Post-processing ceiling: run a curve extractor on the GROUND-TRUTH mask (as a perfect probability map) and score it.
Usage: python eval_gt_pp.py <module:function> [n_wells]   (function(mask_bool, image_rgb) -> list of curves)"""
import importlib, json, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import TRAIN, DATA, available_wells, image_path, mask_path, read_image, read_mask
sys.path.insert(0, f"{DATA}/tools"); import metric

def run(args):
    fn_name, wid = args
    mod, fn = fn_name.split(":"); f = getattr(importlib.import_module(mod), fn)
    M = read_mask(mask_path(wid, "b12")); M = M if fn.endswith("_inst") else M > 0; X = read_image(image_path(wid, "b12"))
    return wid, json.dumps(f(M, X), separators=(",", ":"))

if __name__ == "__main__":
    fn_name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    ids = available_wells(["b12"])["id"].tolist()[:n]
    t = time.time()
    with Pool(3) as p: res = dict(p.map(run, [(fn_name, i) for i in ids]))
    sol = pd.read_csv(f"{TRAIN}/train_curves_b12.csv", dtype={"id": str}); sol = sol[sol["id"].isin(ids)].reset_index(drop=True); sol["Usage"] = "Public"
    sub = pd.DataFrame({"id": sol["id"], "curves": [res[i] for i in sol["id"]]})
    det = metric.score_per_well(sol, sub, "id", details=True); det = {k: d for k, d in det.items() if d is not None}
    per = {k: d[0] for k, d in det.items()}; D = np.array([d[:4] for d in det.values()], float)
    print(f"{fn_name}: {len(D)} wells, score {D[:, 0].mean():.4f} | per window: pairs {D[:, 1].mean():.2f} "
          f"missed {D[:, 2].mean():.2f} spurious {D[:, 3].mean():.2f}  ({time.time() - t:.0f}s)")
    sub.to_csv(f"{DATA}/../runs/gtpp_{fn_name.replace(':', '_')}_sub.csv", index=False)
    pd.Series(per).to_csv(f"{DATA}/../runs/gtpp_{fn_name.replace(':', '_')}.csv")
