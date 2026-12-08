"""EDA of annotated curves: counts, zone geometry, curve length, gaps, and how often curves are multi-valued in y."""
import json, sys
import numpy as np, pandas as pd

df = pd.read_csv(sys.argv[1], dtype={"id": str})
man = pd.read_csv(sys.argv[2], dtype={"id": str})
print("manifest:", man["part"].value_counts().sort_index().to_dict())
print("wells in csv:", len(df))
rows = []
for _, r in df.iterrows():
    cs = json.loads(r["curves"]); zs = json.loads(r["zone"])
    npts = [sum(p is not None for p in c) for c in cs]
    ngap = [sum(p is None for p in c) for c in cs]
    yspan, backtrack = [], []
    for c in cs:
        pts = np.array([p for p in c if p is not None], float)
        if len(pts) < 2: continue
        yspan.append(pts[:, 1].max() - pts[:, 1].min())
        dy = np.diff(pts[:, 1]); backtrack.append((dy < 0).mean())
    zw = [z[2] - z[0] for z in zs]; zh = [z[3] - z[1] for z in zs]
    rows.append(dict(id=r["id"], ncurves=len(cs), nzones=len(zs), zone_w=np.mean(zw) if zw else 0,
                     zone_h=np.max(zh) if zh else 0, pts=sum(npts), gaps=sum(ngap),
                     yspan_med=np.median(yspan) if yspan else 0, backtrack=np.mean(backtrack) if backtrack else 0))
s = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(s.describe(percentiles=[.1, .5, .9]).T.round(2))
print("wells with 0 curves:", (s.ncurves == 0).sum())
print("example zone:", df.iloc[0]["zone"][:300])
