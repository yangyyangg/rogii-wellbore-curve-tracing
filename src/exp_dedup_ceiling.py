"""Ceiling test: perfect GT curves, but any curve that coincides (within 4 px on >= FRAC of its rows) with an
already-kept curve is dropped. Score vs full GT shows how much a pipeline that cannot output overlapping duplicates loses."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2]); import metric

def rows_of(c):
    d = {}; xs, ys = [], []
    for p in c + [None]:
        if p is None:
            if len(ys) >= 2:
                yy = np.arange(int(np.ceil(ys[0])), int(np.floor(ys[-1])) + 1, 2); d.update(zip(yy.tolist(), np.interp(yy, ys, xs).tolist()))
            xs, ys = [], []
        else: xs.append(p[0]); ys.append(p[1])
    return d

sol = pd.read_csv(sys.argv[1], dtype={"id": str}).sample(int(sys.argv[3]), random_state=0).reset_index(drop=True); sol["Usage"] = "Public"
for FRAC in (0.5, 0.8):
    out = []
    for cs in sol["curves"]:
        cs = json.loads(cs); keep, kept_rows = [], []
        for c in sorted(cs, key=lambda c: -sum(p is not None for p in c)):
            d = rows_of(c); dup = False
            for k in kept_rows:
                sh = d.keys() & k.keys()
                if len(sh) >= 0.5 * len(d) and np.mean([abs(d[y] - k[y]) <= 4 for y in sh]) >= FRAC: dup = True; break
            if not dup: keep.append(c); kept_rows.append(d)
        out.append(json.dumps(keep))
    print(f"FRAC={FRAC}: dedup-GT score {metric.score(sol, pd.DataFrame({'id': sol['id'], 'curves': out}), 'id'):.4f}", flush=True)
