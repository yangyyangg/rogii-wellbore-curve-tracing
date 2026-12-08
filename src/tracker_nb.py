"""Row-by-row curve tracker (numba port of tracker.py; same algorithm, flat arrays instead of Python objects).

Annotated curves never go upward, so curves are traced top to bottom. Each row is cut into runs of mask pixels.
A track follows one run per row; several tracks may share a run (crossing / coincident curves) and are re-assigned
by extrapolated position and colour when the run splits. A track without a connected run pauses and can be resumed
by a run near its extrapolated position within GAP rows; otherwise a run starts a new track.
"""
import numpy as np
from numba import njit
import cv2

P = dict(GAP=1600, GAP_DX=12.0, GAP_DX_SLOPE=0.03, COL_MAX=90.0, COL_W=0.15, MIN_ROWS=25, MIN_LEN=50, NULL_GAP=40,
         VEL_A=0.3, MAX_CURVES=300, WIDE=6, SIMPLIFY=0.8, ABSORB=40, SHARE_MAX=150, COL_SAME=60.0, VEL_H=8, COL_PAD=3, TWIN=4, JUMP_G=20, JUMP_DX=150.0, JUMP_COL=40.0)


def row_runs(mask, lab=None):
    """Runs of every row in CSR layout. With a label map, a run also ends where the label changes."""
    H, W = mask.shape
    if lab is None:
        m = np.zeros((H, W + 2), np.int8); m[:, 1:-1] = mask
        d = np.diff(m, axis=1)
        ys, s = np.nonzero(d == 1); _, e = np.nonzero(d == -1)
    else:
        m = np.zeros((H, W + 2), np.int32); m[:, 1:-1] = np.where(mask, lab.astype(np.int32) + 1, 0)
        ys, s = np.nonzero((m[:, 1:-1] != 0) & (m[:, 1:-1] != m[:, :-2]))
        _, e = np.nonzero((m[:, 1:-1] != 0) & (m[:, 1:-1] != m[:, 2:])); e = e + 1
    ptr = np.zeros(H + 1, np.int64); np.add.at(ptr, ys + 1, 1)
    return np.cumsum(ptr), s.astype(np.int64), (e - 1).astype(np.int64)


@njit(cache=True)
def runs_from_pixels(ys, xs, emb, H, tau, bridge=0):
    """Runs from curve pixels sorted by (row, col): a run ends at a horizontal gap wider than `bridge` pixels or where
    the embedding of two neighbouring pixels differs by more than tau. Returns CSR runs, the mean embedding of each
    run and the run of every pixel."""
    n = len(ys); D = emb.shape[1]
    S = np.empty(n, np.int64); E = np.empty(n, np.int64); F = np.zeros((n, D)); cnt = np.zeros(n)
    ry = np.empty(n, np.int64); rid = np.empty(n, np.int64); m = -1
    for i in range(n):
        new = True
        if i > 0 and ys[i] == ys[i - 1] and xs[i] - xs[i - 1] - 1 <= bridge:
            d = 0.0
            for j in range(D):
                d += (emb[i, j] - emb[i - 1, j]) ** 2
            new = np.sqrt(d) > tau
        if new:
            m += 1; S[m] = xs[i]; ry[m] = ys[i]
        E[m] = xs[i]; rid[i] = m
        for j in range(D):
            F[m, j] += emb[i, j]
        cnt[m] += 1
    m += 1
    for k in range(m):
        for j in range(D):
            F[k, j] /= cnt[k]
    ptr = np.zeros(H + 1, np.int64)
    for k in range(m):
        ptr[ry[k] + 1] += 1
    for y in range(H):
        ptr[y + 1] += ptr[y]
    return ptr, S[:m], E[:m], F[:m], rid


@njit(cache=True)
def run_colours(img, ry, S, E, pad):
    """Colour of each run: the darkest pixel (sum of RGB) within pad px of the run, i.e. the ink nearest to it."""
    n = len(S); W = img.shape[1]; out = np.empty((n, 3))
    for i in range(n):
        y = ry[i]; a = max(0, S[i] - pad); b = min(W - 1, E[i] + pad); best = 1 << 30; bx = a
        for x in range(a, b + 1):
            v = int(img[y, x, 0]) + int(img[y, x, 1]) + int(img[y, x, 2])
            if v < best:
                best = v; bx = x
        for ch in range(3):
            out[i, ch] = img[y, bx, ch]
    return out


@njit(cache=True)
def _find(par, i):
    while par[i] != i:
        par[i] = par[par[i]]; i = par[i]
    return i


@njit(cache=True)
def _track(ptr, S, E, RC, GAP, GAP_DX, GAP_DX_SLOPE, COL_MAX, COL_W, VEL_A, WIDE, ABSORB, SHARE_MAX, COL_SAME, VEL_H, TWIN, JUMP_G, JUMP_DX, JUMP_COL, CON_MAX, GHOST):
    H = len(ptr) - 1; nr = len(S); T = nr + 1
    t_x = np.zeros(T); t_vx = np.zeros(T); NF = RC.shape[1]; t_col = np.zeros((T, NF)); t_last = np.zeros(T, np.int64)
    t_a = np.zeros(T, np.int64); t_b = np.zeros(T, np.int64); t_n = np.zeros(T, np.int64)
    t_share = np.zeros(T, np.int64)
    nt = 0
    cap = nr * 2 + 16; pr_t = np.empty(cap, np.int64); pr_r = np.empty(cap, np.int64); npair = 0
    active = np.empty(T, np.int64); na = 0; nact = np.empty(T, np.int64)
    paused = np.empty(T, np.int64); npz = 0
    g_S = np.empty(0, np.int64); g_E = np.empty(0, np.int64); g_n = np.empty(0, np.int64)   # branch runs of the previous row
    for y in range(H):
        i0 = ptr[y]; i1 = ptr[y + 1]; R = i1 - i0
        if R == 0:
            for q in range(na):
                paused[npz] = active[q]; npz += 1
            na = 0; g_S = np.empty(0, np.int64); g_E = np.empty(0, np.int64); g_n = np.empty(0, np.int64)
            continue
        A = na
        # bipartite connectivity: track q (last run) touches run k (8-neighbourhood)
        con = np.zeros((A, R), np.bool_)
        par = np.arange(A + R)
        for q in range(A):
            h = active[q]
            for k in range(R):
                a = S[i0 + k]; b = E[i0 + k]
                if t_a[h] <= b + 1 and t_b[h] >= a - 1:
                    cdd = 0.0
                    for ch in range(NF):
                        cdd += (RC[i0 + k, ch] - t_col[h, ch]) ** 2
                    if np.sqrt(cdd) > CON_MAX:
                        continue                           # touching, but clearly another curve
                    con[q, k] = True
                    ra = _find(par, q); rb = _find(par, A + k)
                    if ra != rb:
                        par[ra] = rb
        assign = np.full(A, -1, np.int64)
        comp = np.empty(A + R, np.int64)
        for i in range(A + R):
            comp[i] = _find(par, i)
        done = np.zeros(A + R, np.bool_)
        for q0 in range(A):
            c = comp[q0]
            if done[c]:
                continue
            done[c] = True
            qs = [q for q in range(A) if comp[q] == c]
            ks = [k for k in range(R) if comp[A + k] == c]
            if len(ks) == 0:
                continue
            if len(ks) == 1:
                for q in qs:
                    assign[q] = ks[0]
                continue
            # cost of track q -> run k: distance of extrapolated x to the run + colour difference
            nq = len(qs); nk = len(ks); C = np.full((nq, nk), 1e9)
            for i in range(nq):
                h = active[qs[i]]; px = t_x[h] + t_vx[h] * (y - t_last[h])
                for j in range(nk):
                    k = ks[j]
                    if not con[qs[i], k]:
                        continue
                    a = S[i0 + k]; b = E[i0 + k]
                    d = 0.0 if (a <= px and px <= b) else min(abs(px - a), abs(px - b))
                    cd = 0.0
                    for ch in range(NF):
                        cd += (RC[i0 + k, ch] - t_col[h, ch]) ** 2
                    C[i, j] = d + COL_W * np.sqrt(cd)
            # greedy one-to-one on increasing cost (groups are small), then leftovers share their best run
            usedq = np.zeros(nq, np.bool_); usedk = np.zeros(nk, np.bool_)
            order = np.argsort(C.ravel())
            for o in order:
                i = o // nk; j = o % nk
                if C[i, j] >= 1e9:
                    break
                if usedq[i] or usedk[j]:
                    continue
                usedq[i] = True; usedk[j] = True; assign[qs[i]] = ks[j]
            for i in range(nq):
                if not usedq[i]:
                    j = np.argmin(C[i])
                    if C[i, j] < 1e9:
                        assign[qs[i]] = ks[j]
        used = np.zeros(R, np.bool_); nn = 0
        senior = np.full(R, -1, np.int64)                  # the longest track on each run
        for q in range(A):
            k = assign[q]
            if k >= 0 and (senior[k] < 0 or t_n[active[q]] > t_n[senior[k]]):
                senior[k] = active[q]
        for q in range(A):
            h = active[q]; k = assign[q]
            if k < 0:
                paused[npz] = h; npz += 1
                continue
            sn = senior[k]
            if sn != h:                                    # sharing a run with a longer track
                cd = 0.0
                for ch in range(NF):
                    cd += (t_col[h, ch] - t_col[sn, ch]) ** 2
                t_share[h] += 1
                if t_n[h] < ABSORB or (t_share[h] > SHARE_MAX and np.sqrt(cd) < COL_SAME):
                    continue                               # absorbed: a duplicate of the senior track ends here
            else:
                t_share[h] = 0
            r = i0 + k; a = S[r]; b = E[r]; cx = (a + b) / 2.0
            dy = max(1, y - t_last[h])
            if b - a <= WIDE:
                t_vx[h] = (1 - VEL_A) * t_vx[h] + VEL_A * (cx - t_x[h]) / dy; t_x[h] = cx
            else:
                t_x[h] = min(max(t_x[h] + t_vx[h] * dy, a), b)
            for ch in range(NF):
                t_col[h, ch] = 0.9 * t_col[h, ch] + 0.1 * RC[r, ch]
            t_last[h] = y; t_a[h] = a; t_b[h] = b; t_n[h] += 1
            if npair == cap:
                cap *= 2; pr_t = np.concatenate((pr_t, np.empty(cap - npair, np.int64))); pr_r = np.concatenate((pr_r, np.empty(cap - npair, np.int64)))
            pr_t[npair] = h; pr_r[npair] = r; npair += 1
            nact[nn] = h; nn += 1; used[k] = True
        # drop paused tracks beyond the gap
        m = 0
        for i in range(npz):
            if y - t_last[paused[i]] <= GAP:
                paused[m] = paused[i]; m += 1
        npz = m
        nS = np.empty(R, np.int64); nE = np.empty(R, np.int64); nN = np.empty(R, np.int64); ng = 0
        for k in range(R):
            if used[k]:
                continue
            r = i0 + k; a = S[r]; b = E[r]; best = -1; bc = 1e18; bi = -1
            twin = False
            for k2 in range(R):
                if used[k2] and S[i0 + k2] - TWIN <= b and E[i0 + k2] + TWIN >= a:
                    twin = True; break
            if twin:
                continue                                   # a side-run of a curve already traced in this row
            # a branch: touches the previous run of a traced curve, or continues such a branch (the other side of an
            # ink spike); it may start a track only once it has lasted GHOST rows
            gl = 0
            for q in range(A):
                if con[q, k]:
                    gl = 1; break
            for i in range(len(g_S)):
                if g_S[i] <= b + 1 and g_E[i] >= a - 1 and g_n[i] + 1 > gl:
                    gl = g_n[i] + 1
            if gl > 0 and gl <= GHOST:
                nS[ng] = a; nE[ng] = b; nN[ng] = gl; ng += 1
                continue
            for i in range(npz):
                h = paused[i]; g = y - t_last[h]; px = t_x[h] + t_vx[h] * min(g, VEL_H)
                d = 0.0 if (a <= px and px <= b) else min(abs(px - a), abs(px - b))
                cd = 0.0
                for ch in range(NF):
                    cd += (RC[r, ch] - t_col[h, ch]) ** 2
                cd = np.sqrt(cd)
                if cd > COL_MAX:
                    continue
                # a short gap with very similar features may jump further (a fast horizontal move)
                lim = GAP_DX + GAP_DX_SLOPE * g
                if g <= JUMP_G and cd < JUMP_COL:
                    lim = max(lim, JUMP_DX)
                if d > lim:
                    continue
                cost = d + 0.05 * g + COL_W * cd
                if cost < bc:
                    bc = cost; best = h; bi = i
            if best >= 0:
                paused[bi] = paused[npz - 1]; npz -= 1; h = best
            else:
                h = nt; nt += 1; t_x[h] = (a + b) / 2.0; t_vx[h] = 0.0
                for ch in range(NF):
                    t_col[h, ch] = RC[r, ch]
                t_n[h] = 0; t_share[h] = 0
            cx = (a + b) / 2.0
            if b - a <= WIDE:
                t_x[h] = cx
            for ch in range(NF):
                t_col[h, ch] = 0.9 * t_col[h, ch] + 0.1 * RC[r, ch]
            t_last[h] = y; t_a[h] = a; t_b[h] = b; t_n[h] += 1
            if npair == cap:
                cap *= 2; pr_t = np.concatenate((pr_t, np.empty(cap - npair, np.int64))); pr_r = np.concatenate((pr_r, np.empty(cap - npair, np.int64)))
            pr_t[npair] = h; pr_r[npair] = r; npair += 1
            nact[nn] = h; nn += 1
        for i in range(nn):
            active[i] = nact[i]
        na = nn; g_S = nS[:ng].copy(); g_E = nE[:ng].copy(); g_n = nN[:ng].copy()
    return pr_t[:npair], pr_r[:npair], t_n[:nt]


@njit(cache=True)
def _points(rows, A, B, NULL_GAP, WIDE):
    """Polyline points of one track (rows increasing); NaN marks a long pause."""
    n = len(rows); out = np.empty((4 * n + 4, 2)); m = 0; px = -1.0
    for i in range(n):
        y = rows[i]; a = A[i]; b = B[i]; cx = (a + b) / 2.0
        if i > 0 and y - rows[i - 1] > NULL_GAP:
            out[m, 0] = np.nan; out[m, 1] = np.nan; m += 1; px = -1.0
        if b - a <= WIDE:
            out[m, 0] = cx; out[m, 1] = y; m += 1; px = cx
            continue
        pin = cx if px < 0 else px
        nxt = (A[i + 1] + B[i + 1]) / 2.0 if i + 1 < n else cx
        xin = min(max(pin, a), b); xout = min(max(nxt, a), b)
        far = a if abs(a - xin) + abs(a - xout) > abs(b - xin) + abs(b - xout) else b
        out[m, 0] = xin; out[m, 1] = y; m += 1
        if abs(far - xin) > WIDE and abs(far - xout) > WIDE:
            out[m, 0] = far; out[m, 1] = y; m += 1
        out[m, 0] = xout; out[m, 1] = y; m += 1; px = xout
    return out[:m]


def trace_pixels(H, ys, xs, emb, image, p=None, tau=1.5, emb_w=None, prob=None):
    """Trace from curve pixels (sorted by row, col) with per-pixel embeddings (N, D)."""
    p = P_EMB if p is None else p; emb_w = EMB_SCALE if emb_w is None else emb_w
    ptr, S, E, F, rid = runs_from_pixels(ys.astype(np.int64), xs.astype(np.int64), emb.astype(np.float64), H, tau, p.get("BRIDGE", 0))
    if len(S) == 0:
        return []
    ry = np.repeat(np.arange(H), np.diff(ptr))
    RC = run_colours(image, ry, S, E, p["COL_PAD"]) if image is not None else np.zeros((len(S), 3))
    RP = None
    if prob is not None:                                   # mean probability of the pixels of each run
        RP = np.bincount(rid, weights=prob.astype(np.float64), minlength=len(S)) / np.bincount(rid, minlength=len(S))
    return _finish(ptr, S, E, ry, np.concatenate([RC, emb_w * F], 1), p, RP)


def trace(mask, image=None, p=P, lab=None, feat_fn=None):
    """mask: bool curve map; image: RGB scan (run colour = a feature); lab: optional label map that splits runs;
    feat_fn(rows, cols) -> (n, F) extra features of the runs (e.g. embeddings), compared like colours."""
    ptr, S, E = row_runs(mask, lab)
    if len(S) == 0:
        return []
    ry = np.repeat(np.arange(mask.shape[0]), np.diff(ptr)); cxi = (S + E) // 2
    RC = run_colours(image, ry, S, E, p["COL_PAD"]) if image is not None else np.zeros((len(S), 3))
    if feat_fn is not None:
        RC = np.concatenate([RC, feat_fn(ry, cxi).astype(np.float64)], 1)
    return _finish(ptr, S, E, ry, RC, p)


def _finish(ptr, S, E, ry, RC, p, RP=None):
    pt, prr, tn = _track(ptr, S, E, RC, p["GAP"], p["GAP_DX"], p["GAP_DX_SLOPE"], p["COL_MAX"], p["COL_W"], p["VEL_A"], p["WIDE"],
                         p["ABSORB"], p["SHARE_MAX"], p["COL_SAME"], p["VEL_H"], p["TWIN"], p["JUMP_G"], p["JUMP_DX"], p["JUMP_COL"], p["CON_MAX"], p.get("GHOST", 0))
    o = np.argsort(pt, kind="stable"); pt, prr = pt[o], prr[o]
    st = np.flatnonzero(np.r_[True, pt[1:] != pt[:-1]]); en = np.r_[st[1:], len(pt)]
    tr = [prr[s:e] for s, e in zip(st, en)]
    if p.get("STITCH", True):
        tr = _stitch(tr, S, E, ry, RC, p)
    cand = []; p_min = p.get("P_MIN", 0)
    if RP is not None and p.get("P_DELTA") is not None and len(RP):   # relative to this well's confident runs
        p_min = min(p_min, np.percentile(RP, 90) - p["P_DELTA"])
    for r in tr:
        rows = ry[r]
        if rows[-1] - rows[0] < p["MIN_ROWS"] and len(r) < p["MIN_LEN"]:
            continue
        if RP is not None and RP[r].mean() < p_min:
            continue
        cand.append((len(r), r, rows))
    cand.sort(key=lambda t: -t[0])
    if p.get("DEDUP", True):
        cand = _dedup(cand, S, E, RC, p)
    out = []; budget = p.get("MAX_POINTS", 4_900_000)
    for _, r, rows in cand[:p["MAX_CURVES"]]:
        pts = _points(rows, S[r], E[r], p["NULL_GAP"], p["WIDE"])
        cut = np.flatnonzero(np.isnan(pts[:, 0])); cur = []
        for seg in np.split(pts, cut):
            seg = seg[~np.isnan(seg[:, 0])]
            if len(seg) < 2:
                continue
            q = np.rint(cv2.approxPolyDP(seg.astype(np.float32).reshape(-1, 1, 2), p["SIMPLIFY"], False).reshape(-1, 2)).astype(int)
            q = q[np.r_[True, np.any(q[1:] != q[:-1], axis=1)]]          # drop repeated points after rounding
            if len(q) < 2:                                               # every piece keeps at least two points
                continue
            cs = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]   # metric limit: 2M px of length per piece
            cuts = [0]
            while cs[-1] - cs[cuts[-1]] > MAX_PIECE_LEN:
                j = int(np.searchsorted(cs, cs[cuts[-1]] + MAX_PIECE_LEN, "right")) - 1
                cuts.append(max(j, cuts[-1] + 1))
            for a, b in zip(cuts, cuts[1:] + [len(q) - 1]):
                if b <= a:
                    continue
                if cur:
                    cur.append(None)
                cur += q[a:b + 1].tolist()
        if len(cur) >= 2:
            n_pts = len(cur) - cur.count(None)
            if budget - n_pts < 0:                                       # metric limit: 5M points per well
                continue
            budget -= n_pts; out.append(cur)
    return out


def _ends(r, S, E, ry, RC, k):
    """(y, x, feature) at the start and at the end of a track, from its first / last k runs."""
    cx = (S[r] + E[r]) / 2.0
    return (ry[r[0]], cx[:k].mean(), RC[r[:k]].mean(0)), (ry[r[-1]], cx[-k:].mean(), RC[r[-k:]].mean(0))


def _stitch(tr, S, E, ry, RC, p):
    """Join the end of a track to the start of another one below it (near in x, similar features); greedy by cost,
    each end used once. Overlapping rows of the lower piece are trimmed."""
    n = len(tr)
    if n < 2:
        return tr
    K = p["STITCH_K"]; ends = [_ends(r, S, E, ry, RC, K) for r in tr]
    y0 = np.array([e[0][0] for e in ends]); x0 = np.array([e[0][1] for e in ends]); f0 = np.stack([e[0][2] for e in ends])
    y1 = np.array([e[1][0] for e in ends]); x1 = np.array([e[1][1] for e in ends]); f1 = np.stack([e[1][2] for e in ends])
    cands = []
    for a in range(n):
        g = y0 - y1[a]
        ok = (g >= -p["STITCH_OVL"]) & (g <= p["STITCH_G"]); ok[a] = False
        b = np.flatnonzero(ok)
        if len(b) == 0:
            continue
        dx = np.abs(x0[b] - x1[a]); fd = np.linalg.norm(f0[b] - f1[a], axis=1); gg = np.maximum(g[b], 0)
        m = (dx <= p["STITCH_DX"] + p["GAP_DX_SLOPE"] * gg) & (fd <= p["STITCH_COL"]) & (y1[b] > y1[a])
        for j in np.flatnonzero(m):
            cands.append((dx[j] + 0.02 * gg[j] + p["COL_W"] * fd[j], a, int(b[j])))
    cands.sort()
    nxt = np.full(n, -1); prv = np.full(n, -1)
    for _, a, b in cands:
        if nxt[a] < 0 and prv[b] < 0:
            nxt[a] = b; prv[b] = a
    out = []
    for a in range(n):
        if prv[a] >= 0:
            continue
        parts = [tr[a]]; last = ry[tr[a][-1]]; c = nxt[a]
        while c >= 0:
            r = tr[c]; r = r[ry[r] > last]
            if len(r):
                parts.append(r); last = ry[r[-1]]
            c = nxt[c]
        out.append(np.concatenate(parts))
    return out


def _dedup(cand, S, E, RC, p):
    """Drop a track whose rows lie mostly within TAU px of a longer kept track with similar features."""
    kept = []; info = []
    for item in cand:
        n, r, rows = item; cx = (S[r] + E[r]) / 2.0; f = RC[r].mean(0); dup = False
        if n >= 2:
            cov = np.zeros(len(rows), bool)
            for (kr, kcx, kf) in info:
                if kr[0] > rows[-1] or kr[-1] < rows[0] or np.linalg.norm(kf - f) > p["COL_SAME"]:
                    continue
                i = np.clip(np.searchsorted(kr, rows), 0, len(kr) - 1)
                cov |= (kr[i] == rows) & (np.abs(kcx[i] - cx) <= p["DUP_PX"])
            dup = cov.mean() >= p["DUP_FRAC"]
        if not dup:
            kept.append(item)
            o = np.argsort(rows, kind="stable"); info.append((rows[o], cx[o], f))
    return kept


P.update(CON_MAX=1e9, STITCH_K=20, STITCH_OVL=5, STITCH_G=400, STITCH_DX=12.0, STITCH_COL=60.0, DUP_PX=4.0, DUP_FRAC=0.8)


# gates for feature vectors [RGB | EMB_SCALE * embedding]: curves ~3 apart in embedding space become ~900 apart,
# beyond any colour jump (<= 441), so the gates below separate curves while tolerating colour noise
P_EMB = dict(P, CON_MAX=600.0, COL_MAX=600.0, COL_SAME=300.0, STITCH_COL=300.0, JUMP_COL=300.0)
EMB_SCALE = 300.0
MAX_PIECE_LEN = 1_900_000.0                                   # metric: at most 2M px of polyline length per piece


def curves_from_mask(mask, image):
    return trace(mask, image)


def curves_oracle_inst(inst, image):
    """Perfect-separation ceiling: runs split by GT instance id and a strong per-instance feature (distance
    between curves ~850, above the CON_MAX gate, so touching curves never take each other's runs)."""
    rng = np.random.default_rng(0); tab = rng.normal(size=(int(inst.max()) + 1, 4)) * 300
    return trace(inst > 0, image, p=P_EMB, lab=inst, feat_fn=lambda r, c: tab[inst[r, c]])
