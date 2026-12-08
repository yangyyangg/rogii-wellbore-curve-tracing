"""Row-by-row curve tracker for a binary curve mask.

Annotated curves never go upward, so each curve is traced top to bottom. Every row is cut into runs (intervals of
mask pixels). A track follows one run per row:
  * runs connected (8-neighbourhood) to the track's previous run are its candidates;
  * several tracks may share one run (crossing or coincident curves); when the run splits again the tracks of the
    group are assigned to the new runs by Hungarian matching on extrapolated position and colour;
  * a track without a connected run pauses; a new run near its extrapolated position (similar colour, within
    GAP rows) resumes it, otherwise the run starts a new track.
Each track becomes a polyline; wide runs (horizontal stretches) contribute their entry and exit points.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import approximate_polygon

P = dict(GAP=60, GAP_DX=10, GAP_DX_SLOPE=0.15, COL_MAX=90, COL_W=0.15, MIN_ROWS=25, MIN_LEN=50, NULL_GAP=40,
         VEL_A=0.3, MAX_CURVES=300)


def row_runs(mask):
    """Start/end (inclusive) of the runs of every row: (row_ptr, starts, ends) in CSR layout."""
    H, W = mask.shape
    m = np.zeros((H, W + 2), np.int8); m[:, 1:-1] = mask
    d = np.diff(m, axis=1)
    ys, s = np.nonzero(d == 1); _, e = np.nonzero(d == -1)
    ptr = np.zeros(H + 1, np.int64); np.add.at(ptr, ys + 1, 1); ptr = np.cumsum(ptr)
    return ptr, s, e - 1


class Track:
    __slots__ = ("rows", "runs", "x", "vx", "col", "last", "alive", "n", "gaps")

    def __init__(s, y, a, b, col):
        s.rows = [y]; s.runs = [(a, b)]; s.x = (a + b) / 2; s.vx = 0.0; s.col = col; s.last = y; s.alive = True
        s.n = 1; s.gaps = []

    def push(s, y, a, b, col, va):
        cx = (a + b) / 2
        if b - a <= 6:                                   # a narrow run: update velocity from the centre
            dy = max(1, y - s.last); s.vx = (1 - va) * s.vx + va * (cx - s.x) / dy
        s.x = min(max(s.x + s.vx * max(1, y - s.last), a), b) if b - a > 6 else cx
        if col is not None:
            s.col = 0.9 * s.col + 0.1 * col
        if y - s.last > 1:
            s.gaps.append(len(s.rows))
        s.rows.append(y); s.runs.append((a, b)); s.last = y; s.n += 1

    def predict(s, y):
        return s.x + s.vx * (y - s.last)


def polyline(t, null_gap):
    """Points of a track; a horizontal (wide) run adds its entry and exit points, a long pause becomes a null."""
    rows, runs = t.rows, t.runs; pts = []; gaps = set(t.gaps)
    n = len(rows); cx = [(int(a) + int(b)) / 2 for a, b in runs]; runs = [(int(a), int(b)) for a, b in runs]
    for i in range(n):
        y = rows[i]; a, b = runs[i]
        if i in gaps and rows[i] - rows[i - 1] > null_gap:
            pts.append(None)
        if b - a <= 6:
            pts.append([cx[i], y]); continue
        prev_x = pts[-1][0] if pts and pts[-1] is not None else cx[i]
        nxt = cx[i + 1] if i + 1 < n else cx[i]
        xin, xout = min(max(prev_x, a), b), min(max(nxt, a), b)
        far = a if abs(a - xin) + abs(a - xout) > abs(b - xin) + abs(b - xout) else b   # the spike tip, if any
        if abs(far - xin) > 6 and abs(far - xout) > 6:
            pts += [[xin, y], [far, y], [xout, y]]
        else:
            pts += [[xin, y], [xout, y]]
    out, seg = [], []
    for p in pts + [None]:                                   # simplify each continuous piece
        if p is None:
            if len(seg) >= 2:
                if out: out.append(None)
                out += np.rint(approximate_polygon(np.array(seg, float), 0.8)).astype(int).tolist()
            seg = []
        else:
            seg.append(p)
    return out


def trace(mask, image=None, p=P):
    H, W = mask.shape
    ptr, S, E = row_runs(mask)
    RC = None
    if image is not None:                                    # colour of every run: the pixel at its centre (vectorised)
        ry = np.repeat(np.arange(H), np.diff(ptr)); RC = image[ry, (S + E) // 2].astype(np.float32)
    tracks = []; active = []                                  # active: tracks seen in the previous row
    paused = []
    for y in range(H):
        i0, i1 = ptr[y], ptr[y + 1]
        if i0 == i1:
            paused += active; active = []
            continue
        rs, re_ = S[i0:i1], E[i0:i1]
        cols = None if RC is None else RC[i0:i1]
        # connectivity between active tracks (their last run) and this row's runs
        owner = [[] for _ in rs]
        if active:
            la = np.array([t.runs[-1][0] for t in active]); lb = np.array([t.runs[-1][1] for t in active])
            for k, (a, b) in enumerate(zip(rs, re_)):
                hit = np.flatnonzero((la <= b + 1) & (lb >= a - 1))
                owner[k] = hit.tolist()
        runs_of = {}
        for k, hs in enumerate(owner):
            for h in hs:
                runs_of.setdefault(h, []).append(k)
        # group tracks that reach a common set of runs (connected components of the bipartite graph)
        assign = {}                                           # track index -> run index
        seen_t = set()
        for h0 in range(len(active)):
            if h0 in seen_t or h0 not in runs_of:
                continue
            ts, rk = {h0}, set(runs_of[h0]); stack = list(rk)
            while stack:
                k = stack.pop()
                for h in owner[k]:
                    if h not in ts:
                        ts.add(h)
                        for k2 in runs_of.get(h, []):
                            if k2 not in rk:
                                rk.add(k2); stack.append(k2)
            seen_t |= ts; ts, rk = sorted(ts), sorted(rk)
            if len(rk) == 1:
                for h in ts:
                    assign[h] = rk[0]
                continue
            # cost: distance between extrapolated position and run, plus colour difference
            C = np.zeros((len(ts), len(rk)))
            for i, h in enumerate(ts):
                t = active[h]; px = t.predict(y)
                for j, k in enumerate(rk):
                    a, b = rs[k], re_[k]; d = 0 if a <= px <= b else min(abs(px - a), abs(px - b))
                    c = 0 if cols is None else np.linalg.norm(cols[k] - t.col)
                    C[i, j] = d + p["COL_W"] * c + (0 if k in runs_of[h] else 1e3)
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] < 1e3:
                    assign[ts[i]] = rk[j]
            for i, h in enumerate(ts):                        # more tracks than runs: the rest share their best run
                if h not in assign:
                    j = int(np.argmin(C[i])); assign[h] = rk[j] if C[i, j] < 1e3 else None
        new_active = []; used = set()
        for h, t in enumerate(active):
            k = assign.get(h)
            if k is None:
                paused.append(t); continue
            t.push(y, rs[k], re_[k], None if cols is None else cols[k], p["VEL_A"]); new_active.append(t); used.add(k)
        # runs nobody continued: resume a paused track or start a new one
        paused = [t for t in paused if y - t.last <= p["GAP"]]
        for k in range(len(rs)):
            if k in used:
                continue
            a, b = rs[k], re_[k]; best, bc = None, 1e9
            for t in paused:
                g = y - t.last; px = t.predict(y); d = 0 if a <= px <= b else min(abs(px - a), abs(px - b))
                if d > p["GAP_DX"] + p["GAP_DX_SLOPE"] * g:
                    continue
                c = 0 if cols is None else np.linalg.norm(cols[k] - t.col)
                if c > p["COL_MAX"]:
                    continue
                cost = d + 0.05 * g + p["COL_W"] * c
                if cost < bc:
                    best, bc = t, cost
            if best is not None:
                paused.remove(best); best.push(y, a, b, None if cols is None else cols[k], p["VEL_A"]); new_active.append(best)
            else:
                t = Track(y, a, b, np.zeros(3) if cols is None else cols[k]); tracks.append(t); new_active.append(t)
        active = new_active
    out = []
    for t in sorted(tracks, key=lambda t: -t.n):
        if t.rows[-1] - t.rows[0] < p["MIN_ROWS"] and t.n < p["MIN_LEN"]:
            continue
        pl = polyline(t, p["NULL_GAP"])
        if sum(q is not None for q in pl) >= 2:
            out.append(pl)
        if len(out) >= p["MAX_CURVES"]:
            break
    return out


def curves_from_mask(mask, image):
    return trace(mask, image)


def curves_from_inst(inst, image):
    """Oracle separation: trace each instance id of a GT mask on its own, join its pieces top to bottom."""
    out = []
    for k in np.unique(inst):
        if k == 0:
            continue
        rows = np.flatnonzero((inst == k).any(1))
        y0, y1 = rows[0], rows[-1] + 1; sub = inst[y0:y1] == k
        pieces = trace(sub, image[y0:y1])
        pieces = sorted(pieces, key=lambda c: next(p[1] for p in c if p is not None))
        cur = []
        for c in pieces:
            if cur: cur.append(None)
            cur += [None if p is None else [p[0], p[1] + int(y0)] for p in c]
        if cur: out.append(cur)
    return out[:300]
