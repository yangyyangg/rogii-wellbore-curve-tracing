"""How often do two annotated curves coincide (within 4 px) over most of a 1600-row window?
For each curve, x is interpolated per row (curves are monotone in y); a pair 'coincides' in a window when >=50 % of shared rows are within 4 px."""
import json, sys
import numpy as np, pandas as pd

df = pd.read_csv(sys.argv[1], dtype={"id": str}).sample(150, random_state=0)
WIN = 1600; tot_pairs = tot_coinc = tot_win = win_with = 0; curves_in_win = []
for _, r in df.iterrows():
    segs = []                                     # per curve: dict row -> x, from piecewise-linear interpolation (gaps not bridged)
    for c in json.loads(r["curves"]):
        xs, ys = [], []; d = {}
        for p in c + [None]:
            if p is None:
                if len(ys) >= 2:
                    yy = np.arange(int(np.ceil(ys[0])), int(np.floor(ys[-1])) + 1); xx = np.interp(yy, ys, xs)
                    d.update(zip(yy.tolist(), xx.tolist()))
                xs, ys = [], []
            else: xs.append(p[0]); ys.append(p[1])
        if d: segs.append(d)
    if not segs: continue
    ymax = max(max(d) for d in segs)
    for w0 in range(0, ymax + 1, WIN):
        act = []
        for d in segs:
            ks = [y for y in range(w0, w0 + WIN, 4) if y in d]
            if len(ks) >= 12: act.append({y: d[y] for y in ks})
        if not act: continue
        tot_win += 1; curves_in_win.append(len(act)); found = False
        for i in range(len(act)):
            for j in range(i + 1, len(act)):
                sh = act[i].keys() & act[j].keys()
                if len(sh) < 12: continue
                tot_pairs += 1
                close = np.mean([abs(act[i][y] - act[j][y]) <= 4 for y in sh])
                if close >= 0.5: tot_coinc += 1; found = True
        win_with += found
print(f"windows {tot_win}, curves/window mean {np.mean(curves_in_win):.1f} median {np.median(curves_in_win):.0f} p90 {np.percentile(curves_in_win, 90):.0f}")
print(f"co-occurring pairs {tot_pairs}, coincident pairs {tot_coinc} ({tot_coinc / max(1, tot_pairs):.2%}); windows with a coincident pair {win_with / tot_win:.2%}")
