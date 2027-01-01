"""Wing membranes: geometry, skin weights and painted textures.

Usage: python wings.py [geo] [tex]      (default: both)
Writes $DRAGON_OUT/membrane.npz and $DRAGON_OUT/tex/membrane_{color,normal,data}.png
(DRAGON_OUT defaults to /tmp/bl/out).

Everything is worked out in the flat bind plane (x, z) of the right wing. The left wing
is its mirror image and shares the UVs.
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree
from skimage.draw import polygon2mask

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig

OUT = os.environ.get('DRAGON_OUT', '/tmp/bl/out')
BONES = rig.bones()
NAMES = list(BONES.keys())
IDX = {n: i for i, n in enumerate(NAMES)}

# UV window in bind space: u follows z (span), v follows x (front of the wing at v = 0)
X1, X0 = 1.60, -3.55
Z0, Z1 = 0.05, 8.35

def uv_of(p):
    return np.stack([(p[:, 2] - Z0) / (Z1 - Z0), (X1 - p[:, 0]) / (X1 - X0)], 1)

# ------------------------------------------------------------------ outline and bone lines
def resample(pts, h):
    pts = np.asarray(pts, float)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.ceil(np.linalg.norm((b - a)[[0, 2]]) / h)))
        for i in range(1, n + 1):
            out.append(a + (b - a) * i / n)
    return np.array(out)

def finger(f):
    return np.array([BONES[f'wf{f}a_R'][1]] + [BONES[f'wf{f}{c}_R'][2] for c in 'abc'], float)

def scallop(a, b, centre, depth, seed, n=40):
    """Free edge between two finger tips, pulled in toward the wrist like a hanging cloth."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    t = np.linspace(0, 1, n)
    base = a + (b - a) * t[:, None]
    inward = centre - (a + b) / 2
    inward[1] = 0
    inward /= np.linalg.norm(inward)
    prof = (4 * t * (1 - t)) ** .72                       # steep by the bones, flat mid span
    skew = 1 + .22 * (rng.random() - .5) * np.cos(np.pi * t)
    wob = sum(rng.normal() * np.sin(np.pi * k * t + rng.random() * 6) / k ** 1.1 for k in range(2, 8))
    wob *= .035 * np.sin(np.pi * t) ** .6
    return base + inward * (L * depth * (prof * skew + wob))[:, None]

def layout(h):
    S, E, W = (np.array(v, float) for v in (rig.SHO, rig.ELB, rig.WRI))
    F = [finger(i) for i in range(1, 5)]
    flank = np.array(rig.FLANK, float)
    flank[:, 2] -= .10                                     # bury the root in the body
    flank[:, 1] -= .01
    neck = np.array(rig.LEAD_NECK, float) - [0, 0, .08]
    c = np.array([.9, .5, 3.2])
    t = np.linspace(0, 1, 30)[:, None]
    lead = neck + (W + [.02, 0, .03] - neck) * t
    lead[:, 0] -= (.34 * (4 * t * (1 - t)) ** .8)[:, 0]    # taut concave leading edge
    lines = {
        'arm': resample([S, E, W], h), 'flank': resample(flank, h),
        'root': resample([neck, flank[0]], h),
        'knuck': resample([W] + [f[0] for f in F], h * .6),
    }
    for i, f in enumerate(F):
        lines[f'f{i+1}'] = resample(f, h)
    edges = {
        'e12': scallop(F[0][-1], F[1][-1], c, .17, 3),
        'e23': scallop(F[1][-1], F[2][-1], c, .15, 8),
        'e34': scallop(F[2][-1], F[3][-1], c, .15, 21),
        'e4b': scallop(F[3][-1], flank[-1], np.array([.3, .5, 1.7]), .16, 5),
        'lead': lead,
    }
    edges = {k: resample(v, h) for k, v in edges.items()}
    poly = np.concatenate([edges['lead'][:-1], [W], [F[0][0]], lines['f1'][1:], edges['e12'][1:],
                           edges['e23'][1:], edges['e34'][1:], edges['e4b'][1:],
                           lines['flank'][::-1][1:], lines['root'][::-1][1:-1]])
    return lines, edges, poly

def inside(poly, q):
    """Even-odd test for points q (n,2) in polygon poly (m,2)."""
    r = np.zeros(len(q), bool)
    a = poly; b = np.roll(poly, -1, 0)
    for (ax, az), (bx, bz) in zip(a, b):
        m = (az > q[:, 1]) != (bz > q[:, 1])
        if m.any():
            r[m] ^= q[m, 0] < (bx - ax) * (q[m, 1] - az) / (bz - az) + ax
    return r

# ------------------------------------------------------------------ geometry
def chain_weights(names, pts, soft=.22):
    """Weights along a polyline of bones with soft joints. pts: (n,3) points on the line."""
    segs = [(np.array(BONES[n][1], float), np.array(BONES[n][2], float)) for n in names]
    L = np.array([np.linalg.norm(b - a) for a, b in segs]); cum = np.r_[0, np.cumsum(L)]
    D, S = [], []
    for k, (a, b) in enumerate(segs):
        t = np.clip(((pts - a) @ (b - a)) / L[k] ** 2, 0, 1)
        D.append(np.linalg.norm(pts - (a + t[:, None] * (b - a)), axis=1)); S.append(cum[k] + t * L[k])
    D, S = np.array(D), np.array(S)
    s = S[D.argmin(0), np.arange(len(pts))]
    w = np.ones((len(pts), len(names)))
    for k in range(len(names) - 1):
        r = soft * min(L[k], L[k + 1])
        x = np.clip((s - (cum[k + 1] - r)) / (2 * r), 0, 1); x = x * x * (3 - 2 * x)
        w[:, :k + 1] *= (1 - x)[:, None]; w[:, k + 1:] *= x[:, None]
    return w / w.sum(1, keepdims=True)

def torso_weights(p):
    """Body-side attachment, blended by x, with a little pull from the thigh."""
    cs = {'neck1': 1.38, 'chest': .85, 'spine2': .30, 'spine1': -.30, 'hips': -1.0, 'tail1': -1.55, 'tail2': -2.1}
    W = np.zeros((len(p), len(NAMES)))
    xs = np.array(list(cs.values())); ids = [IDX[n] for n in cs]
    for i, x in enumerate(p[:, 0]):
        k = np.clip(np.searchsorted(-xs, -x) - 1, 0, len(xs) - 2)
        t = np.clip((xs[k] - x) / (xs[k] - xs[k + 1]), 0, 1); t = t * t * (3 - 2 * t)
        W[i, ids[k]] = 1 - t; W[i, ids[k + 1]] = t
    th = .22 * np.exp(-((p[:, 0] + 1.05) / .28) ** 2)
    W *= (1 - th)[:, None]; W[:, IDX['thigh_R']] += th
    return W

def cot_laplacian(P, T):
    n = len(P); I, J, V = [], [], []
    for k in range(3):
        i, j, o = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        a, b = P[i] - P[o], P[j] - P[o]
        cot = np.einsum('ij,ij->i', a, b) / np.maximum(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), 1e-9)
        cot = np.maximum(cot, .02) / 2
        I += [i, j]; J += [j, i]; V += [cot, cot]
    A = sparse.coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)).tocsr()
    return sparse.diags(np.asarray(A.sum(1)).ravel()) - A

def solve_fixed(L, fixed, val, rhs=None):
    n = L.shape[0]; free = np.setdiff1d(np.arange(n), fixed)
    R = -L[free][:, fixed] @ val
    if rhs is not None: R = R + rhs[free]
    X = np.zeros((n,) + val.shape[1:]); X[fixed] = val
    X[free] = splu(L[free][:, free].tocsc()).solve(np.asarray(R))
    return X

def build_half(h=.068):
    lines, edges, poly = layout(h)
    P2 = poly[:, [0, 2]]
    fixed_pts = np.concatenate(list(lines.values())); edge_pts = np.concatenate(list(edges.values()))
    hard = np.concatenate([fixed_pts, edge_pts])
    _, keep = np.unique(np.round(hard[:, [0, 2]], 3), axis=0, return_index=True)
    hard = hard[np.sort(keep)]
    # thin out hard points that crowd each other (around the wrist)
    tree = cKDTree(hard[:, [0, 2]]); alive = np.ones(len(hard), bool)
    for i in range(len(hard)):
        if alive[i]:
            for j in tree.query_ball_point(hard[i, [0, 2]], h * .33):
                if j > i: alive[j] = False
    hard = hard[alive]
    gx = np.arange(X0, X1, h * .866); gz = np.arange(0, Z1, h)
    G = np.array([(x, z + (i % 2) * h / 2) for i, x in enumerate(gx) for z in gz])
    G = G[inside(P2, G)]
    d, _ = cKDTree(hard[:, [0, 2]]).query(G)
    G = G[d > h * .62]
    Q = np.concatenate([hard[:, [0, 2]], G])
    T = Delaunay(Q).simplices
    c = Q[T].mean(1); T = T[inside(P2, c)]
    a = np.cross(np.c_[Q[T[:, 1]] - Q[T[:, 0]], np.zeros(len(T))], np.c_[Q[T[:, 2]] - Q[T[:, 0]], np.zeros(len(T))])[:, 2]
    T = T[np.abs(a) > 1e-6]; a = a[np.abs(a) > 1e-6]
    T[a > 0] = T[a > 0][:, [0, 2, 1]]                       # wind so that the normal is +y
    used = np.unique(T); m = -np.ones(len(Q), int); m[used] = np.arange(len(used)); Q = Q[used]; T = m[T]
    n = len(Q)
    L = cot_laplacian(Q, T)

    # classify constraint vertices
    def on(line):
        t = cKDTree(resample(line, h * .1)[:, [0, 2]]); dd, _ = t.query(Q); return np.where(dd < h * .12)[0]
    yline = lambda line, ids: resample(line, h * .1)[cKDTree(resample(line, h * .1)[:, [0, 2]]).query(Q[ids])[1], 1]
    W = np.zeros((n, len(NAMES))); Y = np.zeros(n); fixed = np.zeros(n, bool)
    def put(ids, w_full, y):
        new = ids[~fixed[ids]]; sel = ~fixed[ids]
        W[new] = w_full[sel]; Y[new] = y[sel]; fixed[new] = True
    for key, chain in [('arm', ['whum_R', 'wfore_R', 'whand_R'])] + \
                      [(f'f{i}', ['whand_R'] + [f'wf{i}{c}_R' for c in 'abc']) for i in range(1, 5)] + \
                      [('knuck', ['whand_R'])]:
        ids = on(lines[key]); y = yline(lines[key], ids)
        p3 = np.c_[Q[ids, 0], y, Q[ids, 1]]
        w = np.zeros((len(ids), len(NAMES))); cw = chain_weights(chain, p3) if len(chain) > 1 else np.ones((len(ids), 1))
        w[:, [IDX[c] for c in chain]] = cw
        if key == 'arm':                                   # ease the shoulder into the chest
            k = np.clip((Q[ids, 1] - .34) / .35, 0, 1); k = k * k * (3 - 2 * k)
            w *= (.35 + .65 * k)[:, None]; w[:, IDX['wshoulder_R']] += .65 * (1 - k)
        put(ids, w, y)
    for key in ('flank', 'root'):
        ids = on(lines[key]); y = yline(lines[key], ids)
        put(ids, torso_weights(np.c_[Q[ids, 0], y, Q[ids, 1]]), y)
    fx = np.where(fixed)[0]
    W = solve_fixed(L, fx, W[fx]); Y = solve_fixed(L, fx, Y[fx])
    # relax a little so there is no crease where a panel meets its bone
    Dg = sparse.diags(1 / L.diagonal()); Sm = sparse.identity(n) - .5 * Dg @ L
    for _ in range(3): W = Sm @ W
    W = np.clip(W, 0, None)

    # billow: a loaded membrane (Poisson), zero on the bones and body, free at the trailing edge
    area = np.zeros(n); ta = .5 * np.abs(np.cross(np.c_[Q[T[:, 1]] - Q[T[:, 0]], np.zeros(len(T))], np.c_[Q[T[:, 2]] - Q[T[:, 0]], np.zeros(len(T))])[:, 2])
    for k in range(3): np.add.at(area, T[:, k], ta / 3)
    bil = solve_fixed(L, fx, np.zeros(len(fx)), area)
    # normalise panel by panel so that small panels also fill with air
    pan = np.zeros(n, int); A = -L.copy(); A.setdiag(0); A = A.tocsr()
    free = np.where(~fixed)[0]
    ncomp, lab = sparse.csgraph.connected_components(A[free][:, free], directed=False)
    for c in range(ncomp):
        ids = free[lab == c]; bil[ids] /= bil[ids].max(); pan[ids] = c + 1
    span = {c: None for c in range(ncomp)}
    bil = np.sqrt(np.clip(bil, 0, 1)) * np.clip(bil, 0, 1) ** .15
    for _ in range(4): bil = Sm @ bil
    bil[fixed] *= .25

    # edge: 0 at the wing root and bones' base, 1 on the free trailing edge
    te = np.concatenate([edges[k] for k in ('e12', 'e23', 'e34', 'e4b')])[:, [0, 2]]
    dt, _ = cKDTree(resample(np.c_[te[:, 0], 0 * te[:, 0], te[:, 1]], .01)[:, [0, 2]]).query(Q)
    df, _ = cKDTree(Q[fx]).query(Q)
    edge = np.clip(1 - dt / 1.6, 0, 1) ** 1.5 * np.clip(df / .35, 0, 1)
    le, _ = cKDTree(edges['lead'][:, [0, 2]]).query(Q)
    edge = np.maximum(edge, .35 * np.clip(1 - le / .35, 0, 1) * np.clip(df / .3, 0, 1) * (Q[:, 1] < 3.1))

    # a touch of built-in camber so the sheet is never perfectly flat
    Y = Y + .035 * bil
    return Q, Y, T, W, bil, edge, dt

def vertex_normals(P, T):
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.zeros_like(P)
    for k in range(3): np.add.at(N, T[:, k], fn)
    return N / np.linalg.norm(N, axis=1, keepdims=True)

def gradient(Q, T, f):
    """Per-vertex gradient of a scalar in the (x, z) plane."""
    a, b, c = Q[T[:, 0]], Q[T[:, 1]], Q[T[:, 2]]
    e1, e2 = b - a, c - a; det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    d1, d2 = f[T[:, 1]] - f[T[:, 0]], f[T[:, 2]] - f[T[:, 0]]
    g = np.stack([(d1 * e2[:, 1] - d2 * e1[:, 1]), (-d1 * e2[:, 0] + d2 * e1[:, 0])], 1) / det[:, None]
    G = np.zeros((len(Q), 2)); w = np.zeros(len(Q)); ar = np.abs(det)
    for k in range(3): np.add.at(G, T[:, k], g * ar[:, None]); np.add.at(w, T[:, k], ar)
    return G / w[:, None]

def geo():
    Q, Y, T, W, bil, edge, dt = build_half()
    P = np.c_[Q[:, 0], Y, Q[:, 1]]; N = vertex_normals(P, T)
    G = gradient(Q, T, bil); bg = np.c_[G[:, 0], 0 * G[:, 0], G[:, 1]]
    def top4(W):
        J = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, J, 1)
        # fade the 4th influence out instead of cutting it, so truncation never shows as a crease
        fifth = np.sort(W, 1)[:, -5]; w = np.clip(w - fifth[:, None], 0, None)
        return J.astype(np.uint16), (w / w.sum(1, keepdims=True)).astype(np.float32)
    J, w = top4(W)
    swap = np.array([IDX[n[:-2] + '_L'] if n.endswith('_R') else IDX[n] for n in NAMES], np.uint16)
    m = np.array([1, 1, -1.])
    n = len(P); uv = uv_of(P)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f'{OUT}/membrane.npz',
             pos=np.r_[P, P * m].astype(np.float32), nrm=np.r_[N, N * m].astype(np.float32),
             uv=np.r_[uv, uv].astype(np.float32), tri=np.r_[T, T[:, [0, 2, 1]] + n].astype(np.uint32),
             joints=np.r_[J, swap[J]], weights=np.r_[w, w],
             billow=np.r_[bil, bil].astype(np.float32), edge=np.r_[edge, edge].astype(np.float32),
             bgrad=np.r_[bg, bg * m].astype(np.float32), names=np.array(NAMES))
    print('verts/wing', n, 'tris/wing', len(T), 'max influences kept err', float((1 - np.sort(W, 1)[:, -4:].sum(1)).max()))

# ------------------------------------------------------------------ painting
PX = 4096 / (Z1 - Z0)                                      # canvas pixels per unit (square pixels)
CW, CH = 4096, int(round((X1 - X0) * PX))
TEX = 2048

class Noise:
    """Smooth value noise sampled at arbitrary coordinates."""
    def __init__(s, seed): s.g = np.random.default_rng(seed).random((256, 256), np.float32)
    def __call__(s, a, b):
        ia, ib = np.floor(a), np.floor(b); fa, fb = a - ia, b - ib
        fa = fa * fa * (3 - 2 * fa); fb = fb * fb * (3 - 2 * fb)
        ia = ia.astype(np.int32) & 255; ib = ib.astype(np.int32) & 255; ja = (ia + 1) & 255; jb = (ib + 1) & 255
        g = s.g
        return (g[ia, ib] * (1 - fb) + g[ia, jb] * fb) * (1 - fa) + (g[ja, ib] * (1 - fb) + g[ja, jb] * fb) * fa
    def fbm(s, a, b, o=4, gain=.5):
        v = 0; w = 1; t = 0
        for k in range(o):
            v = v + w * s(a * 2 ** k + 17.3 * k, b * 2 ** k + 9.1 * k); t += w; w *= gain
        return v / t

def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def to_px(p):                                              # (x, z) -> canvas (col, row)
    p = np.asarray(p, float); return np.stack([(p[..., 1] - Z0) * PX, (X1 - p[..., 0]) * PX], -1)

def grow_veins(lines, sdf_in, d_bone, rng):
    """Blood vessels: trees that leave the bones, wander toward the free edge, fork and taper."""
    segs = []                                              # (points, widths)
    c = np.array([.95, 3.2])
    def samp(f, p):
        q = to_px(p).astype(int); return f[np.clip(q[1], 0, CH - 1), np.clip(q[0], 0, CW - 1)]
    def outward(p):
        if p[1] > 3.2: v = p - c
        else: v = np.array([-1., .12 * np.sin(p[1] * 2)])
        return v / (np.linalg.norm(v) + 1e-6)
    stack = []
    def seed(line, spacing, w0, sides):
        P = resample(line, .01)[:, [0, 2]]; n = int(len(P) * .01 / spacing)
        for k in range(1, n + 1):
            i = int(np.clip((k + rng.uniform(-.4, .4)) * spacing / .01, 2, len(P) - 4))
            t = P[i + 1] - P[i - 1]; t /= np.linalg.norm(t); nrm = np.array([-t[1], t[0]])
            for sg in sides:
                if rng.random() < .22: continue
                a = np.deg2rad(rng.uniform(25, 62)); d = t * np.cos(a) + sg * nrm * np.sin(a)
                stack.append((P[i].copy(), d, w0 * rng.uniform(.55, 1.15) * (1 - .45 * i / len(P)), 0, .0))
    for i in range(1, 5): seed(lines[f'f{i}'], .42, .0105, (-1, 1))
    A = lines['arm']; seed(A, .40, .0120, (-1, 1))
    seed(lines['flank'], .45, .0110, (-1, 1))
    rot = lambda v, a: np.array([v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a)])
    while stack:
        p, d, w, lvl, _ = stack.pop()
        pts, ws = [p.copy()], [w]; L = 0.; step = .016; side = 1
        o = outward(p); off = np.arctan2(o[0] * d[1] - o[1] * d[0], o @ d)   # heading relative to the free edge
        keep = off * rng.uniform(.25, .7); wig = vel = 0.
        life = rng.uniform(1.0, 2.6) * (w / .010) ** .55
        amp = .16 + .05 * lvl
        while L < life and w > .0010:
            vel = .93 * vel + rng.normal() * .045 - .035 * wig; wig = np.clip(wig + vel * .5, -4 * amp, 4 * amp)
            off += (keep - off) * .018
            d = rot(outward(p), off + wig * .8)
            p = p + d * step; L += step; w *= 1 - .0085 * (1 + .3 * lvl)
            if samp(sdf_in, p) < .015 or (L > .12 and samp(d_bone, p) < .012): break
            pts.append(p.copy()); ws.append(w)
            if L > .06 and rng.random() < .046 and lvl < 5 and w > .0014:
                side = -side if rng.random() < .75 else side
                r = rng.uniform(.42, .8)
                stack.append((p.copy(), rot(d, side * np.deg2rad(rng.uniform(26, 62))), w * r, lvl + 1, 0.))
                w *= (1 - r ** 3) ** (1 / 3) * .5 + .5; keep -= side * .10
        if len(pts) > 3: segs.append((np.array(pts), np.array(ws)))
    return segs

def draw_lines(segs, gain=1.):
    """Anti-aliased strokes; thin strokes fade rather than vanish. Returns 0..1 mask."""
    im = Image.new('L', (CW * 2, CH * 2)); dr = ImageDraw.Draw(im)
    for P, w in segs:
        q = to_px(P) * 2
        for k in range(0, len(q) - 1):
            wp = w[k] * PX * 2 * 2; a = int(255 * min(1, .28 + wp / 9) * gain)
            e = min(len(q) - 1, k + 2)
            dr.line([tuple(q[k]), tuple(q[e])], fill=a, width=max(2, int(round(wp))))
    return np.asarray(im.resize((CW, CH), Image.BOX), np.float32) / 255

def paint():
    rng = np.random.default_rng(11)
    lines, edges, poly = layout(.03)
    poly2 = poly[:, [0, 2]]
    rc = to_px(poly2)
    mask = polygon2mask((CH, CW), rc[:, ::-1])
    d_in = ndi.distance_transform_edt(mask).astype(np.float32) / PX
    d_out = ndi.distance_transform_edt(~mask).astype(np.float32) / PX
    def dist(ls):
        im = Image.new('L', (CW, CH)); dr = ImageDraw.Draw(im)
        for l in ls: dr.line([tuple(v) for v in to_px(np.asarray(l)[:, [0, 2]])], fill=255, width=1)
        return ndi.distance_transform_edt(np.asarray(im) == 0).astype(np.float32) / PX
    fing = [lines[f'f{i}'] for i in range(1, 5)]
    d_f, d_arm, d_fl = dist(fing), dist([lines['arm'], lines['knuck']]), dist([lines['flank'], lines['root']])
    d_bone = np.minimum(np.minimum(d_f, d_arm), d_fl)
    te = [edges[k] for k in ('e12', 'e23', 'e34', 'e4b')]
    d_te = dist(te); d_le = dist([edges['lead']])
    rows, cols = np.mgrid[0:CH, 0:CW].astype(np.float32)
    x = X1 - rows / PX; z = Z0 + cols / PX
    del rows, cols
    n1, n2, n3, n4 = Noise(1), Noise(2), Noise(3), Noise(4)
    warp = (n1.fbm(x * 1.3, z * 1.3, 3) - .5) * .5; warp2 = (n2.fbm(x * 1.4 + 7, z * 1.4, 3) - .5) * .5

    # --- two local axes: s runs away from the wrist (down the fingers), t across the panels
    r = np.hypot(x - .95, z - 3.2); th = np.arctan2(z - 3.2, .95 - x)
    hand = z > 3.2
    s = np.where(hand, r, .95 - x + 5); t = np.where(hand, th * 2.3, (z - 3.2) * .9)

    # crepe folds that run down the panel and gather toward the joints
    fold = n1(t * 15 + warp * 5, s * .9 + 3) * .55 + n2(t * 31 + warp2 * 8, s * 1.6) * .30 + n3(t * 64 + warp * 14, s * 2.6) * .15
    fold = 1 - np.abs(2 * fold - 1)                         # sharp-crested
    gather = .16 + .9 * np.exp(-r / .75) + .45 * np.exp(-d_f / .16) + .6 * np.exp(-d_arm / .28)
    E = np.array(rig.ELB); re = np.hypot(x - E[0], z - E[2]); te_ = np.arctan2(z - E[2], x - E[0])
    el = 1 - np.abs(2 * (n4(te_ * 7 + 20 + warp * 4, re * 1.4) * .6 + n1(te_ * 15 + 40, re * 2.5) * .4) - 1)
    fl = 1 - np.abs(2 * (n2(x * 9 + warp * 6, z * .9) * .6 + n3(x * 21 + warp2 * 9, z * 1.5) * .4) - 1)
    patch = .45 + 1.1 * n3.fbm(x * .9 + 3, z * .9, 2)
    wr = fold * gather * patch + el * .9 * np.exp(-re / .55) + fl * .85 * np.exp(-d_fl / .55)

    # elastin bundles: long faint cords strung across the panels
    fib = n3(s * 17 + t * 1.6 + warp * 9 + warp2 * 5, t * 1.5 + 5) * .6 + n4(s * 39 + t * 2.6 + warp * 15 + warp2 * 9, t * 2.9) * .4
    fib = np.clip((1 - np.abs(2 * fib - 1) - .72) / .28, 0, 1) ** 1.4
    fib *= ss(.02, .2, d_bone) * ss(.34, .66, n1.fbm(x * 1.6, z * 1.6 + 9, 3))

    # skin cells
    cell = .019
    m = int((X1 - X0) * (Z1 - Z0) / cell ** 2)
    pts = np.c_[rng.uniform(X0, X1, m), rng.uniform(Z0, Z1, m)]
    sel = mask | (d_out < .06)
    q = np.c_[(x + warp * .2)[sel], (z + warp2 * .2)[sel]]
    dd, _ = cKDTree(pts).query(q, k=2, workers=-1)
    micro = np.zeros_like(x); micro[sel] = np.clip((dd[:, 1] - dd[:, 0]) / cell, 0, 1)
    micro = np.minimum(micro * 2.2, 1)

    # vessels
    vs = grow_veins(lines, d_in, d_bone, rng)
    vein = ndi.gaussian_filter(draw_lines(vs), .8)
    big = ndi.gaussian_filter(draw_lines([v for v in vs if v[1][0] > .0055]), 2.6)
    soft = ndi.gaussian_filter(vein, 7)

    # scars, healed tears, nicks
    scars = []; tears = []; holes = np.zeros_like(x)
    inside_pts = lambda: (rng.uniform(X0, X1), rng.uniform(.8, 7.6))
    while len(scars) < 13:
        p = np.array(inside_pts()); qx = to_px(p).astype(int)
        if not (0 <= qx[1] < CH) or d_in[qx[1], qx[0]] < .25: continue
        a = rng.uniform(0, 6.3); pts_ = [p]; n = int(rng.uniform(8, 34))
        for _ in range(n):
            a += rng.normal() * .10; pts_.append(pts_[-1] + .016 * np.array([np.cos(a), np.sin(a)]))
        scars.append((np.array(pts_), .0065 * np.sin(np.linspace(.15, 3.0, n + 1)) * rng.uniform(.4, 1)))
    allte = np.concatenate(te)[:, [0, 2]]
    slit = []
    for k in np.linspace(.07, .95, 8):
        i = int(np.clip((k + rng.uniform(-.04, .04)) * len(allte), 3, len(allte) - 4)); p = allte[i]
        o = np.array([.9, 3.2]) - p if p[1] > 3.4 else np.array([1., .15]); a = np.arctan2(o[1], o[0]) + rng.normal() * .3
        ln = rng.uniform(.07, .30); m_ = int(ln / .01); pts_ = [p - .05 * np.array([np.cos(a), np.sin(a)])]
        for _ in range(m_ + 5): a += rng.normal() * .07; pts_.append(pts_[-1] + .01 * np.array([np.cos(a), np.sin(a)]))
        pts_ = np.array(pts_); u = np.linspace(0, 1, len(pts_))
        slit.append((pts_, .5 * rng.uniform(.10, .22) * ln * (1 - u) ** 1.2 + .0015))
        # the scar carries on past the end of the tear
        q_ = [pts_[-1]]
        for _ in range(int(rng.uniform(6, 22))): a += rng.normal() * .1; q_.append(q_[-1] + .014 * np.array([np.cos(a), np.sin(a)]))
        tears.append((np.array(q_), np.linspace(.006, .0015, len(q_))))
    sl = draw_lines(slit) > .2
    for _ in range(9):
        p = allte[rng.integers(10, len(allte) - 10)] + np.array([rng.uniform(.12, .9), rng.normal() * .2])
        rr = rng.uniform(.010, .030); aa = rng.uniform(0, 3.1); ex = rng.uniform(1, 2.2)
        u_ = (x - p[0]) * np.cos(aa) + (z - p[1]) * np.sin(aa); v_ = -(x - p[0]) * np.sin(aa) + (z - p[1]) * np.cos(aa)
        sl |= np.hypot(u_ / ex, v_) + (n2(x * 60, z * 60) - .5) * .012 < rr
    d_sl = ((ndi.distance_transform_edt(~sl) - ndi.distance_transform_edt(sl)) / PX).astype(np.float32)
    fray = .004 + .030 * np.clip(n1.fbm(x * 5, z * 5, 4, .62) - .42, 0, 1) * 2.2 + .008 * n4(x * 42, z * 42)
    cut = np.minimum(np.where(mask, d_te, -d_te) - fray, d_sl)   # signed distance to the torn free edge
    cut = np.where(mask | (d_te > .2), cut, np.minimum(cut, -d_out))
    cut = np.where(~mask & (d_te > .06), .05, cut)               # other borders sit under bone or body
    cut = np.where((d_le < .05) & ~mask, .05, cut)
    alpha = np.clip(.5 + cut * PX / 3.0, 0, 1)
    rim = np.exp(-np.clip(cut, 0, 9) / .011) * (d_te < 2); rimw = np.exp(-np.clip(cut, 0, 9) / .05) * (d_te < 2)
    scar = np.maximum(ndi.gaussian_filter(draw_lines(scars), 1.2), ndi.gaussian_filter(draw_lines(tears), 1.0))
    scar = np.clip(scar * 1.2, 0, 1)
    pucker = np.exp(-np.abs(d_sl) / .05)

    # --- relief, in world units
    bed = np.exp(-(d_f / .075) ** 2) * .016 + np.exp(-(d_arm / .16) ** 2) * .03 + np.exp(-(d_fl / .2) ** 2) * .03
    h = wr * .0125 + fib * .0026 * (1 - .5 * np.clip(wr, 0, 1)) + micro * .00085 * (.6 + .8 * np.exp(-d_bone / .2)) \
        + vein * .0011 + ndi.gaussian_filter(big, 2) * .0042 + scar * .0022 + rim * .0035 + bed \
        + (n2.fbm(x * 3.1, z * 3.1, 3) - .5) * .016 + pucker * (n3(x * 30, z * 30) - .5) * .008
    h = ndi.gaussian_filter(h, .7)
    gy, gx = np.gradient(h, 1 / PX)                        # d/drow = -d/dx, d/dcol = d/dz
    ratio = (Z1 - Z0) / (X1 - X0)                          # undo the uneven UV scale (three's derivative frame)
    nx, ny, nz = -gx * ratio, gy, np.ones_like(h)          # green points up the image (glTF)
    # broad then fine occlusion from the same relief
    ao = 1 - np.clip((ndi.gaussian_filter(h, 9) - h) * 95, 0, .55) - np.clip((ndi.gaussian_filter(h, 2.5) - h) * 120, 0, .25)
    ao *= 1 - .30 * np.exp(-((d_f - .055) / .05).clip(0) ** 2) - .25 * np.exp(-d_fl / .15)

    # --- thickness: 1 = thin and see-through
    thin = .50 + .52 * ss(.05, .75, np.minimum(d_bone, .8)) * (.55 + .45 * n4.fbm(x * 1.2, z * 1.2, 3) * 1.6)
    pig = n1.fbm(x * 2.3 + warp * 2 + 4, z * 2.3 + warp2 * 2, 5, .6)
    fleck = ss(.56, .72, n2.fbm(x * 9 + 2, z * 9, 4, .6))
    thin = thin * (1 - .27 * ss(.42, .7, pig)) * (1 - .14 * fleck)
    trans = thin * (1 - .62 * np.clip(vein * 1.25, 0, 1)) * (1 - .20 * soft) * (1 - .16 * fib) * (1 - .22 * np.clip(wr * .9, 0, 1)) * (.90 + .10 * micro)
    trans *= ss(.0, .11, d_f) * .8 + .2
    trans *= ss(.02, .22, np.minimum(d_arm, d_fl)) * .85 + .15
    trans = np.clip(trans * (1 - .35 * rim) * (1 - .25 * scar), .02, 1)

    # --- colour (sRGB values, mixed by eye)
    C = lambda *v: np.array(v, np.float32) / 255
    def mix(a, b, w): return a + (b - a) * w[..., None]
    col = mix(C(66, 58, 54), C(92, 71, 63), np.clip(thin * 1.15 - .15, 0, 1))     # charcoal umber to oxblood
    col = mix(col, C(47, 41, 40), .75 * ss(.44, .74, pig))
    col = mix(col, C(40, 34, 33), .42 * fleck)
    col = mix(col, C(110, 93, 80), .36 * ss(.52, .78, n3.fbm(x * 1.7 + 9, z * 1.7, 4)))
    col = mix(col, C(43, 37, 36), .55 * np.exp(-d_f / .07) + .55 * np.exp(-d_arm / .16) + .6 * np.exp(-d_fl / .22))
    col = mix(col, C(56, 31, 30), np.clip(.42 * vein + .20 * soft, 0, 1))
    col = mix(col, C(118, 99, 86), .11 * fib)
    col = mix(col, C(146, 117, 100), .62 * scar)
    col = mix(col, C(128, 96, 82), .55 * rim * (.5 + n2(x * 12, z * 12)) + .0 * rimw)
    col = mix(col, C(38, 32, 31), .28 * rimw * (1 - rim))
    col *= (.86 + .17 * micro + .10 * (np.clip(wr, 0, 1.2) - .4))[..., None] * (.55 + .45 * np.clip(ao, 0, 1))[..., None]
    col *= (1 + (n4.fbm(x * 30, z * 30, 2) - .5) * .16)[..., None]

    rough = .60 + .14 * (1 - micro) + .10 * (pig - .5) - .08 * np.clip(wr, 0, 1) - .12 * scar - .05 * vein + .08 * fleck
    rough += (n2.fbm(x * 5, z * 5, 3) - .5) * .18

    def down(a, lo=0., hi=1.):
        a8 = np.clip(a, lo, hi).astype(np.float32)
        return np.asarray(Image.fromarray(a8).resize((TEX, TEX), Image.LANCZOS))
    u8 = lambda a: np.clip(a * 255 + .5, 0, 255).astype(np.uint8)
    # bleed the painted skin outward so mipmaps never pick up empty texels
    idx = ndi.distance_transform_edt(~sel, return_distances=False, return_indices=True)
    def fill(a): return a[idx[0], idx[1]]
    nl = np.sqrt(nx ** 2 + ny ** 2 + 1)
    os.makedirs(f'{OUT}/tex', exist_ok=True)
    Image.fromarray(np.dstack([u8(down(fill(col[..., i]))) for i in range(3)] + [u8(down(alpha))]), 'RGBA').save(f'{OUT}/tex/membrane_color.png')
    N = np.dstack([down(fill(v / nl), -1, 1) for v in (nx, ny, nz)]); N /= np.linalg.norm(N, axis=2, keepdims=True)
    Image.fromarray(u8(N * .5 + .5)).save(f'{OUT}/tex/membrane_normal.png')
    Image.fromarray(np.dstack([u8(down(fill(v))) for v in (ao, rough, trans)])).save(f'{OUT}/tex/membrane_data.png')
    print('painted', len(vs), 'vessels')

if __name__ == '__main__':
    what = sys.argv[1:] or ['geo', 'tex']
    if 'geo' in what: geo()
    if 'tex' in what: paint()
