"""Bakes the dragon's PBR skin textures.

bake(body_npz_path, sdf_func, out_dir, size=2048)

Only the right half of the body (z >= 0) is baked, because the left half shares
its UVs. Every covered texel gets a bind-pose position and normal, and colour,
relief and roughness are then evaluated from that 3D position: irregular
polygon scales grown from sites on the surface, rows of keeled scutes along the
back, broad belly plates, joint wrinkles, scars and pigment.

Images use the glTF layout: v = 0 is the top row, +Y (green) points up the image.
"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig

F = np.float32
WORKERS = os.cpu_count() or 4


# ------------------------------------------------------------------ helpers
def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def unit(v):
    return v / np.maximum(np.sqrt((v * v).sum(-1, keepdims=True)), 1e-9)


def dot(a, b):
    return (a * b).sum(-1)


def pmap(fn, *arrays, chunk=120_000):
    """Run fn over row chunks in threads and join the results."""
    n = len(arrays[0])
    cuts = range(0, n, chunk)
    with ThreadPoolExecutor(WORKERS) as ex:
        parts = list(ex.map(lambda s: fn(*(a[s:s + chunk] for a in arrays)), cuts))
    if isinstance(parts[0], tuple):
        return tuple(np.concatenate(p) for p in zip(*parts))
    return np.concatenate(parts)


def _hash(ix, iy, iz, seed):
    with np.errstate(over='ignore'):
        h = (ix.astype(np.uint32) * np.uint32(374761393) + iy.astype(np.uint32) * np.uint32(668265263)
             + iz.astype(np.uint32) * np.uint32(2147483647) + np.uint32(seed * 974711 + 12345))
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h ^= h >> np.uint32(16)
        h *= np.uint32(2246822519)
        return h ^ (h >> np.uint32(13))


_GR = unit(np.random.default_rng(5).normal(size=(256, 3))).astype(F)


def _noise(P, seed):
    i = np.floor(P).astype(np.int32)
    f = (P - i).astype(F)
    u = f * f * f * (f * (f * 6 - 15) + 10)
    out = 0
    for dx in (0, 1):
        wx = u[:, 0] if dx else 1 - u[:, 0]
        for dy in (0, 1):
            wy = u[:, 1] if dy else 1 - u[:, 1]
            for dz in (0, 1):
                wz = u[:, 2] if dz else 1 - u[:, 2]
                g = _GR[_hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed) & np.uint32(255)]
                out = out + wx * wy * wz * (g[:, 0] * (f[:, 0] - dx) + g[:, 1] * (f[:, 1] - dy) + g[:, 2] * (f[:, 2] - dz))
    return out * 1.6


def noise(P, freq, seed=0, octaves=1, gain=.5):
    """Gradient noise in about -1..1. freq may be a scalar or one value per axis."""
    def run(p):
        q = p * np.asarray(freq, F)
        a, s, tot = 1., 0, 0
        for o in range(octaves):
            s = s + a * _noise(q * (2 ** o) + 17.3 * o, seed + o * 31)
            tot += a
            a *= gain
        return (s / tot ** .7).astype(F)
    return pmap(run, P.astype(F))


# ------------------------------------------------------------------ raster
def rasterise(uv, tri, size):
    """Texel centres covered by the atlas: (row, col, triangle, barycentrics)."""
    p = uv * size - .5
    a, b, c = (p[tri[:, k]] for k in range(3))
    lo = np.clip(np.ceil(np.minimum(np.minimum(a, b), c) - .01), 0, size - 1).astype(int)
    hi = np.clip(np.floor(np.maximum(np.maximum(a, b), c) + .01), 0, size - 1).astype(int)
    w, h = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0), np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    n = w * h * (np.abs(det) > 1e-9)
    order = np.cumsum(n)
    R, C, T, W = [], [], [], []
    start = 0
    while start < len(tri):
        base = order[start - 1] if start else 0
        end = max(start + 1, int(np.searchsorted(order, base + 4_000_000)))
        ids = np.repeat(np.arange(start, end), n[start:end])
        if len(ids):
            k = np.arange(len(ids)) - np.repeat(np.cumsum(n[start:end]) - n[start:end], n[start:end])
            x, y = lo[ids, 0] + k % w[ids], lo[ids, 1] + k // w[ids]
            A, B, Cc, D = a[ids], b[ids], c[ids], det[ids]
            w1 = ((x - A[:, 0]) * (Cc[:, 1] - A[:, 1]) - (y - A[:, 1]) * (Cc[:, 0] - A[:, 0])) / D
            w2 = ((B[:, 0] - A[:, 0]) * (y - A[:, 1]) - (B[:, 1] - A[:, 1]) * (x - A[:, 0])) / D
            ok = (w1 > -1e-3) & (w2 > -1e-3) & (w1 + w2 < 1.001)
            R.append(y[ok]); C.append(x[ok]); T.append(ids[ok])
            W.append(np.stack([1 - w1[ok] - w2[ok], w1[ok], w2[ok]], 1).astype(F))
        start = end
    R, C, T, W = map(np.concatenate, (R, C, T, W))
    _, first = np.unique(R.astype(np.int64) * size + C, return_index=True)
    return R[first], C[first], T[first], W[first]


class Atlas:
    """Texels of one raster size, with scatter-and-dilate."""
    def __init__(self, pos, nrm, uv, tri, size):
        self.size = size
        self.r, self.c, self.t, self.w = rasterise(uv, tri, size)
        m = np.ones((size, size), bool)
        m[self.r, self.c] = False
        self.far, idx = distance_transform_edt(m, return_indices=True)
        lut = np.zeros((size, size), np.int32)
        lut[self.r, self.c] = np.arange(len(self.r))
        self.fill = lut[idx[0], idx[1]]
        self.tri = tri
        self.P = self.interp(pos)
        self.N = unit(self.interp(nrm))

    def interp(self, attr):
        return np.einsum('ij,ijk->ik', self.w, attr[self.tri[self.t]].astype(F)).astype(F)

    def image(self, v, flat=None):
        """Scatter texel values, bleeding past the islands; `flat` fills the unused space beyond that."""
        out = v[self.fill]
        if flat is not None:
            t = sstep(10, 24, self.far * 2048 / self.size)
            out = mix(out, np.asarray(flat, F), t[..., None])
        return out


def uv_gradients(pos, uv, tri):
    """Smoothed per-vertex surface gradients of image x and image up."""
    e1, e2 = pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]]
    n = np.cross(e1, e2)
    nn = np.maximum(dot(n, n), 1e-18)[:, None]
    g1, g2 = np.cross(e2, n) / nn, np.cross(n, e1) / nn
    d1, d2 = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
    gu = d1[:, :1] * g1 + d2[:, :1] * g2
    gv = -(d1[:, 1:] * g1 + d2[:, 1:] * g2)
    area = np.sqrt(nn)
    U, V, A = np.zeros_like(pos), np.zeros_like(pos), np.zeros((len(pos), 1))
    for k in range(3):
        np.add.at(U, tri[:, k], gu * area)
        np.add.at(V, tri[:, k], gv * area)
        np.add.at(A, tri[:, k], area)
    return U / np.maximum(A, 1e-12), V / np.maximum(A, 1e-12)


# ------------------------------------------------------------------ anatomy
_BONES = {n: (np.array(h, F), np.array(t, F)) for n, (p, h, t) in rig._C.items()}
_NAMES = list(_BONES)
_AXIS = np.array(sorted([(t[0], t[1]) for n, (p, h, t) in rig._C.items()
                         if n.startswith(('tail', 'neck', 'spine', 'chest')) or n == 'hips'] + [(4.35, .30)]), F)
# Typical half thickness around each bone, so thin limbs win over the big torso next to them.
_GIRTH = dict(hips=.45, spine1=.5, spine2=.55, chest=.6, neck1=.45, neck2=.36, neck3=.3, neck4=.27, neck5=.24, head=.2,
              jaw=.1, thigh_R=.24, shin_R=.13, foot_R=.09, uparm_R=.16, loarm_R=.1, hand_R=.08, wshoulder_R=.2,
              whum_R=.15, wfore_R=.1, whand_R=.09, wthumb_R=.05)
JOINTS = [  # (bone whose head is the joint, radius, strength)
    ('shin_R', .26, 1.), ('foot_R', .2, 1.), ('loarm_R', .2, 1.), ('hand_R', .15, .9), ('thigh_R', .42, .7),
    ('uparm_R', .36, .8), ('wfore_R', .28, .9), ('whand_R', .22, .8), ('whum_R', .36, .8)]
JOINTS += [(f'wf{i}{j}_R', .1, .7) for i in '1234' for j in 'bc']


class Body:
    """Where each point is on the animal: limb, flow direction, back/belly and scale size."""
    def __init__(self, P, N):
        n = len(P)
        D = np.empty((n, len(_NAMES)), F)
        flow = np.empty((len(_NAMES), 3), F)
        for i, nm in enumerate(_NAMES):
            a, b = _BONES[nm]
            ab = b - a
            girth = .035 if nm[:2] == 'wf' and nm[2].isdigit() else _GIRTH.get(nm, .42 * (1 - int(nm[4:]) / 13) + .02 if nm.startswith('tail') else .05)
            def dist(p):
                t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
                q = p - a - t[:, None] * ab
                return np.sqrt((q * q).sum(1)) / girth
            D[:, i] = pmap(dist, P)
            forward = nm in ('hips', 'spine1', 'spine2', 'chest', 'head', 'jaw') or nm.startswith('neck')
            flow[i] = unit(-ab if forward else ab)
        W = 1 / (D + .15) ** 7
        W /= W.sum(1, keepdims=True)
        f = W @ flow
        f -= dot(f, N)[:, None] * N
        bad = dot(f, f) < 1e-4
        f[bad] = np.cross(N[bad], [0, 0, 1])
        self.flow = unit(f).astype(F)
        self.side = np.cross(N, self.flow).astype(F)

        def part(*keys):
            return W[:, [i for i, q in enumerate(_NAMES) if q.startswith(keys)]].sum(1)
        x, y, z = P.T
        self.head = np.maximum(part('head', 'jaw'), sstep(3.2, 3.42, x))
        self.wing = part('w') * (1 - self.head)
        self.hind = part('thigh', 'shin', 'foot', 'htoe')
        self.fore = part('uparm', 'loarm', 'hand', 'ftoe')
        self.toes = part('htoe', 'ftoe', 'foot', 'hand', 'wthumb')
        self.shank = part('shin', 'loarm')
        self.axial = np.clip(1 - self.wing - self.hind - self.fore, 0, 1)
        self.neck = part('neck')
        self.tail = part('tail')
        ay = np.interp(x, _AXIS[:, 0], _AXIS[:, 1])
        self.rad = np.hypot(y - ay, z)
        self.ang = np.arctan2(np.abs(z), y - ay)          # 0 = spine, pi = belly midline
        self.taper = np.interp(x, [-7.1, -5, -3, -1.2, .8, 1.6, 2.9, 3.3], [.16, .34, .62, .95, 1, .8, .6, .5])
        # Arc length from the spine and from the belly midline
        self.cb, self.cv = self.ang * self.rad, (np.pi - self.ang) * self.rad
        up = sstep(1.15, .75, self.ang) * sstep(.05, .45, N[:, 1])
        trunk = sstep(.55, .85, self.axial)
        self.back = up * trunk * sstep(3.35, 3.15, x)
        half = np.interp(x, [-5, -2, -1, .6, 1.3, 2.9, 3.35], [.05, .15, .26, .36, .3, .15, .1])
        self.belly_edge = half - self.cv                   # > 0 inside the belly plates
        self.belly = sstep(-.05, -.02, self.belly_edge) * trunk * sstep(-.1, -.4, N[:, 1]) * sstep(3.3, 3.1, x) * sstep(-4.8, -4.2, x)
        self.under = sstep(1.5, 2.5, self.ang) * self.axial
        j = np.zeros(n, F)
        for nm, rad, s in JOINTS:
            j = np.maximum(j, s * np.exp(-((P - _BONES[nm][0]) ** 2).sum(1) / (rad * rad)))
        self.joint = j
        # Target scale diameter
        flank = .05 * np.clip(self.taper, .3, 1)
        s = flank
        s = mix(s, .026 * np.clip(self.taper + .2, .5, 1), self.under * .75)
        s = mix(s, .042, self.hind)
        s = mix(s, .034, self.fore)
        s = mix(s, .024, np.clip(self.wing * 1.2, 0, 1))
        s = mix(s, .022, np.clip(j * 1.1, 0, 1) * (1 - self.axial * .5))
        s = mix(s, .02, np.clip(self.toes * 1.3, 0, 1))
        front = np.clip(-dot(N, np.cross(self.side, [0, 0, 1.]).astype(F)), 0, 1)
        s = mix(s, .055, self.shank * sstep(.3, .8, np.maximum(front, N[:, 0])) * (1 - j))
        face = np.interp(x, [3.3, 3.5, 3.8, 4.3], [.021, .0155, .0155, .019])
        face = mix(face, .027, sstep(.55, .9, N[:, 1]) * sstep(3.35, 3.5, x))       # plates on top of the skull
        face = mix(face, .011, np.exp(-((P - EYE) ** 2).sum(1) / .11 ** 2))
        # Patches of coarser and finer scales
        vary = np.clip(1 + .3 * noise(P, 3.4, 90, 2), .76, 1.3)
        self.size = (mix(s, face, self.head) * mix(vary, 1, .5 * self.head)).astype(F)
        self.stretch = mix(1.25, 1.0, np.clip(self.head + j, 0, 1)).astype(F)


EYE = np.array([3.735, .535, .16], F)     # surface point over the eye, see sculpt.EYE
_PITCH = .1


def _pitch(x):
    return _PITCH * np.interp(x, [-7.1, -5, -3, -1.2, .8, 1.6, 2.9, 3.3], [.2, .4, .68, 1, 1.05, .9, .68, .6])


def grow_sites(pos, nrm, tri, seed=3):
    """Scale centres: relaxed variable-density points, plus rows of scutes along the back."""
    rng = np.random.default_rng(seed)
    a, b, c = (pos[tri[:, k]] for k in range(3))
    area = .5 * np.sqrt((np.cross(b - a, c - a) ** 2).sum(1))

    def scatter(n, p):
        t = rng.choice(len(tri), n, p=p / p.sum())
        u = rng.random((n, 2))
        u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
        w = np.stack([1 - u.sum(1), u[:, 0], u[:, 1]], 1)
        P = np.einsum('ij,ijk->ik', w, pos[tri[t]])
        N = unit(np.einsum('ij,ijk->ik', w, nrm[tri[t]]))
        return P.astype(F), N.astype(F)

    P, N = scatter(1_500_000, area)
    B = Body(P, N)
    dens = 1 / B.size ** 2
    count = int(area.sum() * dens.mean() / .87)
    keep = rng.random(len(P)) < dens / np.quantile(dens, .995)
    S, SN = P[keep], N[keep]
    sites = S[rng.choice(len(S), count, replace=False)]
    for _ in range(3):
        _, own = cKDTree(sites).query(S, workers=-1)
        cnt = np.bincount(own, minlength=len(sites))
        ok = cnt > 0
        m = np.stack([np.bincount(own, S[:, k], len(sites)) for k in range(3)], 1)[ok] / cnt[ok, None]
        sites = m.astype(F)
    _, near = cKDTree(S).query(sites, workers=-1)
    sites, sn = S[near], SN[near]
    sb = Body(sites, sn)
    keep = sb.back < .5
    sites, sn = sites[keep], sn[keep]

    # Rows of scutes
    d = B.back > .4
    Q, QN, cb = P[d], N[d], B.cb[d]
    xs = np.linspace(-7.1, 3.4, 4000)
    along = np.concatenate([[0], np.cumsum(np.diff(xs) / (1.12 * _pitch(xs[1:])))])
    gi, gj = np.meshgrid(np.arange(int(along[-1]) + 1), np.arange(9), indexing='ij')
    gi, gj = gi.ravel(), gj.ravel()
    s = gi + .5 * (gj % 2) + rng.normal(0, .15, len(gi))
    l = gj + .5 + rng.normal(0, .13, len(gi)) * (gj > 0)
    dist, k = cKDTree(np.stack([np.interp(Q[:, 0], xs, along), cb / _pitch(Q[:, 0])], 1)).query(np.stack([s, l], 1))
    k = k[dist < .12]
    sites, sn = np.concatenate([sites, Q[k]]), np.concatenate([sn, QN[k]])
    # Drop small scales squeezed in between scutes
    b = Body(sites, sn)
    b.size = np.where(b.back > .4, _pitch(sites[:, 0]), b.size).astype(F)
    dd, _ = cKDTree(sites).query(sites, k=2)
    good = (dd[:, 1] > .45 * b.size) | (np.arange(len(sites)) >= len(sites) - len(k))
    sites, sn, size = sites[good], sn[good], b.size[good]
    flow, stretch, scute = b.flow[good], b.stretch[good], b.back[good] > .4
    rnd = rng.random((len(sites), 4)).astype(F)
    # Mirror the sites next to the midline so cells meet the left half cleanly
    m = (sites[:, 2] < .16) & (sites[:, 2] > 1e-4)
    f = np.array([1, 1, -1], F)
    return dict(P=np.r_[sites, sites[m] * f], N=np.r_[sn, sn[m] * f], flow=np.r_[flow, flow[m] * f],
                size=np.r_[size, size[m]], stretch=np.r_[stretch, stretch[m]], scute=np.r_[scute, scute[m]],
                rnd=np.r_[rnd, rnd[m]])


def cells(P, N, sites, k=9):
    """For each point: edge distance and position inside its scale."""
    tree = cKDTree(sites['P'])

    def run(p, n):
        _, idx = tree.query(p, k=k)
        fl = sites['flow'][idx[:, 0]]
        fl = unit(fl - dot(fl, n)[:, None] * n)
        sd = np.cross(n, fl)
        st = sites['stretch'][idx[:, 0]][:, None]
        o = sites['P'][idx] - p[:, None]
        # Cell-plane coordinates of every neighbouring site, the point is the origin
        q = np.stack([np.einsum('ijk,ik->ij', o, fl) / st, np.einsum('ijk,ik->ij', o, sd) * st], -1)
        off = np.abs(np.einsum('ijk,ik->ij', o, n))      # ignore sites on the far side of thin parts
        d = (q * q).sum(-1) + 9 * off * off + 1e3 * (np.einsum('ijk,ik->ij', sites['N'][idx], n) < -.2)
        o1 = d.argmin(1)
        r = np.arange(len(p))
        q1 = q[r, o1][:, None]
        v = q - q1
        L = np.sqrt((v * v).sum(-1)) + 1e-9
        e = .5 * L - (-q1 * v).sum(-1) / L
        e[r, o1] = 9
        e[d > 500] = 9
        own = idx[r, o1]
        kk = 14 / sites['size'][own][:, None]
        e = -np.log(np.exp(-kk * np.clip(e, -.01, .6 * sites['size'][own][:, None])).sum(1)) / kk[:, 0]
        return e.astype(F), own, (-q1[:, 0, 0]).astype(F), (-q1[:, 0, 1]).astype(F)
    return pmap(run, P, N, chunk=60_000)


# ------------------------------------------------------------------ surface
SCARS = [  # (start, end, half width) on the right side, snapped to the surface
    ((.75, .1, .6), (.15, -.25, .62), .011), ((.62, .0, .6), (.2, -.32, .6), .008),
    ((2.2, .35, .3), (1.85, .05, .34), .009),
    ((-2.1, .05, .36), (-2.5, .2, .3), .009), ((-.75, -.5, .6), (-.95, -.25, .55), .009)]


def relief_and_colour(P, N, ao, convex, sites):
    B = Body(P, N)
    x, y, z = P.T
    # Warp the lookup a little so scale borders are never ruler-straight
    fq = np.clip(.75 / B.size, 12, 52)[:, None]
    wp = np.stack([noise(P * fq, 1, 80 + k, 2) for k in range(3)], 1)
    wp -= dot(wp, N)[:, None] * N
    e, own, od, ot = cells(P + wp * (B.size * .13)[:, None], N, sites)
    size, scute, rnd = sites['size'][own], sites['scute'][own], sites['rnd'][own]

    # ---- belly plates, as one more family of cells
    pitch = .105 * np.clip(B.taper, .3, 1)
    xs = np.linspace(-7.2, 4.6, 6000)
    cum = np.concatenate([[0], np.cumsum(np.diff(xs) / (.105 * np.clip(np.interp(
        xs[1:], [-7.1, -5, -3, -1.2, .8, 1.6, 2.9, 3.3], [.16, .34, .62, .95, 1, .8, .6, .5]), .3, 1)))])
    wob = noise(P, 5, 71, 2) * .018
    pc = np.interp(x + B.cv ** 2 * .5 + wob, xs, cum)
    pid = np.floor(pc).astype(int)
    fr = pc - pid
    prnd = np.random.default_rng(8).random((400, 4)).astype(F)[np.clip(pid + 20, 0, 399)]
    B.belly_edge = B.belly_edge + (prnd[:, 3] - .5) * .05 * B.taper + .008 * noise(P, 26, 72)
    B.belly = np.where(B.belly > .02, sstep(-.004, .004, B.belly_edge), 0)
    # Each row is split sideways like a crocodile's belly, with one plate across the midline
    lc = (B.cv + .5 * wob) / (.15 * B.taper) - .45 - .5 * prnd[:, 0]
    lf = lc - np.floor(lc)
    lat = np.where(lc < 0, -lc, np.minimum(lf, 1 - lf)) * .15 * B.taper
    lid = np.maximum(np.floor(lc).astype(int) + 1, 0)
    prnd = np.random.default_rng(9).random((400 * 12, 4)).astype(F)[np.clip(pid + 20, 0, 399) * 12 + np.minimum(lid, 11)]
    ee = np.stack([fr * pitch, (1 - fr) * pitch, B.belly_edge, lat], 1)
    ep = -np.log(np.exp(-110 * np.clip(ee, -.05, .8)).sum(1)) / 110
    plate = B.belly > .5
    rnd = np.where(plate[:, None], prnd, rnd)
    e = np.where(plate, np.maximum(ep, 0), np.minimum(e, np.maximum(-B.belly_edge, 0) + (B.belly < .02)))
    size = np.where(plate, pitch * .8, size)
    od = np.where(plate, (.5 - fr) * pitch, od)
    scute = scute & ~plate

    # ---- relief
    joint = np.clip(B.joint, 0, 1)
    groove = np.clip(e / (.5 * size), 0, 1)
    gw = mix(.75, 1.35, sstep(-.5, .5, wp[:, 0]))
    lip = np.clip(e / (np.minimum(.13 * size + .0007, .010) * gw), 0, 1)      # narrow crease between scales
    dome = 1 - (1 - groove) ** 2
    amp = size * mix(.075, .11, rnd[:, 0]) * np.where(plate, .55, 1) * (1 - .35 * joint)
    h = amp * (.62 * sstep(0, 1, lip) + .38 * dome + .5 * np.clip(od / size, -.5, .5) * lip)
    keel = scute * np.exp(-(np.abs(ot) / (.13 * size)) ** 1.3) * sstep(-.55, .35, od / size) * lip
    h += keel * size * .17 * mix(.6, 1.15, rnd[:, 1])
    # Small keels on flank scales, fading in toward the back
    k2 = (~scute & ~plate) * sstep(1.9, 1.1, B.ang) * B.axial * (1 - B.head)
    h += k2 * np.exp(-(np.abs(ot) / (.12 * size)) ** 1.4) * lip * size * .05
    # Head plates are lumpier
    h += B.head * amp * .45 * (rnd[:, 2] - .5) * lip

    wr = np.zeros(len(P), F)                                        # joint and neck folds
    wn = noise(P, 3.2, 31, 2)
    for nm, rad, s in JOINTS:
        J, tl = _BONES[nm]
        ax = unit(tl - J)
        m = s * np.exp(-((P - J) ** 2).sum(1) / (rad * rad)) * (1 - B.head)
        g = m > .06
        t = (P[g] - J) @ ax
        q = np.stack([t * 15 / (rad / .25) + 1.5 * wn[g], *((P[g] - J - t[:, None] * ax) * 2.6).T[:2]], 1)
        f = 1 - np.abs(noise(q, 1, 41 + int(rad * 100), 2)) * 2.4
        wr[g] = np.maximum(wr[g], np.clip(f, 0, 1) ** 2 * sstep(.06, .5, m[g]))
    g = B.neck * sstep(.7, 1.5, B.ang) * (1 - plate) + .6 * B.under * (1 - plate) * (1 - B.head)
    q = np.stack([x * 7 + 1.2 * wn, y * 1.5, z * 1.5], 1)
    wr = np.maximum(wr, np.clip(1 - np.abs(noise(q, 1, 55, 2)) * 2.6, 0, 1) ** 2 * g * .9)
    re = np.sqrt(((P - EYE) ** 2).sum(1))
    h -= wr * .008 * (.55 + .45 * sstep(-.4, .4, wn))

    fine = noise(P, 62, 61, 2)
    crack = np.clip(1 - np.abs(noise(P, 42, 62, 2)) * 5, 0, 1) ** 2   # hairline cracks across scales
    big = sstep(.02, .06, size)
    # The face is seen closest, so it also gets pits and hair-fine skin lines
    pit = noise(P, 150, 64, 2) * B.head
    line = np.clip(1 - np.abs(noise(P, 95, 65, 2)) * 4, 0, 1) ** 2 * B.head
    lump = noise(P, 48, 66, 2)
    h += pit * .00045 - line * lip * .0007 + lump * .0011 * mix(.5, 1, B.head)
    h -= crack * lip * (.0006 + .0017 * big) * mix(.4, 1, rnd[:, 3])
    h += fine * .0007 * (.6 + big)
    h += noise(P, 9, 63, 2) * .004 * (1 - B.head)

    scar = np.zeros(len(P), F)
    skin_tree = cKDTree(P[::7])
    for a, b, w in SCARS:
        t = np.linspace(0, 1, 120)[:, None]
        path = np.array(a) * (1 - t) + np.array(b) * t
        path = P[::7][skin_tree.query(path)[1]]
        path = np.stack([np.convolve(np.pad(path[:, k], 8, 'edge'), np.ones(17) / 17, 'valid') for k in range(3)], 1)
        d, near = cKDTree(path).query(P, workers=-1, distance_upper_bound=.05)
        t = np.minimum(near, 119) / 119
        d = np.minimum(d, 1) + .005 * wn
        scar = np.maximum(scar, sstep(w * 1.1, w * .2, d / (.35 + .65 * np.sin(np.pi * np.clip(t, .05, .95)))))
    scar *= sstep(-.45, .25, noise(P, 14, 85, 2))
    h = h * (1 - .6 * scar) - scar * .003 * (1 + lump)

    # ---- pigment, in sRGB
    c3 = lambda *v: np.array(v, F)
    lo = noise(P, 1.1, 1, 3)
    mid = noise(P, 4.2, 2, 3)
    band = noise(P, (2.6, .9, .9), 3, 2)
    hi = noise(P, 15, 4, 2)
    dorsal = np.clip(sstep(1.75, .55, B.ang + .35 * mid + .2 * lo), 0, 1)
    col = mix(c3(.385, .275, .225), c3(.315, .258, .222), sstep(-.4, .5, mid)[:, None])
    col = mix(col, c3(.455, .360, .282), (sstep(.1, .8, band) * .6)[:, None])
    col = mix(col, c3(.215, .186, .168), (sstep(.05, .65, -band + .3 * hi) * .7)[:, None])
    backc = mix(c3(.205, .182, .166), c3(.292, .250, .212), sstep(-.3, .7, mid + .5 * hi)[:, None])
    bellyc = mix(c3(.520, .460, .388), c3(.430, .372, .315), sstep(-.3, .6, mid)[:, None])
    limb = np.clip(B.hind + B.fore + B.wing, 0, 1)
    under = np.clip(sstep(1.75, 2.45, B.ang + .25 * mid) * B.axial + .55 * limb * sstep(-.1, -.8, N[:, 1]), 0, 1)
    col = mix(col, bellyc, under[:, None])
    col = mix(col, backc, (dorsal * np.clip(B.axial + .2, 0, 1))[:, None])
    dark = np.clip(.75 * B.toes + .45 * B.shank + .5 * B.wing * sstep(-.3, .6, N[:, 1]) + sstep(-3.5, -6.8, x), 0, 1)
    col = mix(col, c3(.200, .178, .164), (dark * .8)[:, None])
    # Face: dark bridge and brow, warmer cheek, pale jaw line
    snout = B.head * sstep(.25, .8, N[:, 1] + .3 * mid)
    col = mix(col, c3(.225, .194, .174), (snout * .85)[:, None])
    jawl = B.head * sstep(0, -.7, N[:, 1] + .25 * hi) * sstep(.36, .2, y)
    col = mix(col, c3(.500, .425, .345), (jawl * .75)[:, None])
    col = mix(col, c3(.165, .142, .132), (np.exp(-(re / .10) ** 2) * B.head * .75)[:, None])
    # Each scale carries its own tint
    tint = (rnd[:, 1] - .5) * mix(.24, .32, B.axial) + .10 * (rnd[:, 2] > .93) - .14 * (rnd[:, 3] > .92)
    tint = np.where(plate, tint * .45, tint * mix(1, .55, B.head))
    tint = tint + .13 * noise(P, 27, 84, 3) + .05 * lump + .06 * pit - .08 * line
    col = col * (1 + tint[:, None])
    col = col * (1 + (rnd[:, 2:3] - .5) * c3(.10, 0, -.12) * mix(1, .6, B.head)[:, None])
    # Darker toward the front of a scale, rubbed pale on raised edges and keels
    col = col * (1 + .22 * np.clip(od / size, -.5, .5) * lip)[:, None]
    wear = np.clip(keel * .8 + lip * (1 - sstep(.18, .5, groove)) * .45 * (od > 0) + .6 * convex, 0, 1) * sstep(-.35, .5, hi + .4 * mid)
    col = mix(col, col * 1.28 + .045, (wear * .7)[:, None])
    crease = np.maximum(1 - sstep(0, .9, lip), wr * .8)
    dust = sstep(-.05, .55, lo + .6 * hi + .25) * (1 - .6 * B.head)
    cc = mix(col * mix(.46, .54, B.head)[:, None], c3(.400, .355, .300) * .8, (dust * .55)[:, None])
    col = mix(col, cc, (crease * .8)[:, None])
    col = mix(col, c3(.440, .392, .335), (dust * .16 * sstep(.9, .5, ao))[:, None])
    col = col * (1 - .22 * crack * big)[:, None] * (1 + .07 * fine)[:, None]
    col = mix(col, c3(.455, .345, .300), (scar * .34)[:, None])
    col = col * mix(.72, 1, sstep(.1, .75, ao))[:, None]
    lips = B.head * sstep(.9, .35, ao) * sstep(.45, .1, y)
    col = mix(col, c3(.270, .175, .160), (lips * .45)[:, None])

    # ---- roughness
    rough = .60 + .10 * hi + .07 * fine + .10 * (rnd[:, 0] - .5)
    rough = rough - .10 * dome * lip - .05 * keel + .05 * B.under
    rough = mix(rough, .88, crease * .8)
    rough += dust * .10 - .10 * wear
    rough = mix(rough, .44, np.exp(-(re / .085) ** 2) * B.head * .8)
    rough = mix(rough, .42, np.clip(lips, 0, 1) * .8)
    rough = mix(rough, .48, scar * .7)
    micro = 1 - .55 * crease
    return h.astype(F), np.clip(col, 0, 1), np.clip(rough, .38, .95), micro



def sdf_probes(P, N, sdf):
    """Macro normal from the sculpt, occlusion and edge convexity."""
    T = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], F)
    f = lambda p: pmap(lambda q: np.asarray(sdf(q), F), p.astype(F), chunk=50_000)

    def grad(p, e):
        return unit(sum(t * f(p + t * e)[:, None] for t in T))
    d = f(P)
    Q = P - N * np.clip(d, -.03, .03)[:, None]
    G = grad(Q, .0035)
    G = np.where((dot(G, N) > .25)[:, None], G, N)
    base = f(Q)
    occ, tot = 0, 0
    for dist, w in ((.025, .8), (.06, 1.), (.14, 1.), (.32, .8), (.7, .5)):
        occ = occ + w * np.clip((f(Q + G * dist) - base) / dist, 0, 1)
        tot += w
    ao = np.clip(occ / tot, 0, 1) ** 1.25
    convex = np.clip(1 - (base - f(Q - G * .035)) / .035, 0, 1)
    return G.astype(F), ao.astype(F), (convex * .8).astype(F)


def save(path, a):
    Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(path, compress_level=4)


def bake(body_npz_path, sdf_func, out_dir, size=2048, extras=True, log=print):
    import time
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(body_npz_path)
    pos, nrm, uv, tri = (np.asarray(d[k], np.float64 if k != 'tri' else np.int64) for k in ('pos', 'nrm', 'uv', 'tri'))
    tri = tri.reshape(-1, 3)
    tri = tri[pos[tri][:, :, 2].mean(1) >= 0]
    gu, gv = uv_gradients(pos, uv, tri)

    half = Atlas(pos, nrm, uv, tri, size // 2)
    Nh, ao, convex = sdf_probes(half.P, half.N, sdf_func)
    log(f'sculpt probes {time.time() - t0:.0f}s')
    full = Atlas(pos, nrm, uv, tri, size)

    def up(v):
        img = half.image(v)
        at = [(full.r + .5) / 2 - .5, (full.c + .5) / 2 - .5]
        ch = img[..., None] if img.ndim == 2 else img
        o = np.stack([map_coordinates(ch[..., k], at, order=1, mode='nearest') for k in range(ch.shape[2])], 1)
        return o[:, 0] if img.ndim == 2 else o
    Nh, ao, convex = unit(up(Nh)), up(ao), up(convex)

    sites = grow_sites(pos, nrm, tri)
    log(f'{len(sites["P"])} scales, {len(full.r)} texels {time.time() - t0:.0f}s')
    h, col, rough, micro = relief_and_colour(full.P, Nh, ao, convex, sites)
    log(f'surface {time.time() - t0:.0f}s')

    # Height gradient in the surface, from the image-space derivative
    H = full.image(h)
    hr, hc = np.gradient(H)
    U, V = full.interp(gu), full.interp(gv)
    g = (hc[full.r, full.c][:, None] * U - hr[full.r, full.c][:, None] * V) * size
    g -= dot(g, Nh)[:, None] * Nh
    gl = np.sqrt(dot(g, g))[:, None]
    g *= np.minimum(1, 1.6 / np.maximum(gl, 1e-6))
    n = unit(Nh - g)
    # Express in three.js's uv-derivative frame: (grad u, grad up, N) with a shared scale
    N = full.N
    U -= dot(U, N)[:, None] * N
    V -= dot(V, N)[:, None] * N
    s = np.sqrt(np.maximum(dot(U, U), dot(V, V)))[:, None]
    U, V = U / s, V / s
    uu, vv, cross = dot(U, U), dot(V, V), dot(U, V)
    nu, nv = dot(n, U), dot(n, V)
    det = np.maximum(uu * vv - cross ** 2, 1e-4)
    m = unit(np.stack([(nu * vv - nv * cross) / det, (nv * uu - nu * cross) / det, np.maximum(dot(n, N), .08)], 1))

    save(f'{out_dir}/body_color.png', full.image(col, col.mean(0)))
    save(f'{out_dir}/body_normal.png', full.image(m * .5 + .5, (.5, .5, 1)))
    # Small-scale occlusion in the creases as well as the sculpted one
    save(f'{out_dir}/body_orm.png', full.image(np.stack([ao * mix(.62, 1, micro), rough, np.zeros_like(ao)], 1), (1, .65, 0)))
    if extras:
        bake_keratin(out_dir)
        bake_eye(out_dir)
        bake_micro(out_dir)
    log(f'done {time.time() - t0:.0f}s')


# ------------------------------------------------------------------ small textures
def _grid(size):
    v, u = np.meshgrid((np.arange(size) + .5) / size, (np.arange(size) + .5) / size, indexing='ij')
    return u.ravel().astype(F), v.ravel().astype(F)


def _ring(u, v, r, along=1.):
    a = v * 2 * np.pi
    return np.stack([u * along, np.cos(a) * r, np.sin(a) * r], 1).astype(F)


def _normal(h, size, strength):
    """Tiling in rows and columns. h is in texels."""
    hr = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * .5
    hc = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * .5
    return unit(np.stack([-hc * strength, hr * strength, np.ones_like(h)], -1)) * .5 + .5


def bake_keratin(out_dir, size=512):
    """Horn and claw in the top 3/4 of the image (v 0-.75), tooth enamel in the bottom strip (v .78-1).

    u runs base to tip. v around the horn wraps inside the horn part.
    """
    u, v = _grid(size)
    horn = v < .765
    w = np.where(horn, v / .75, (v - .78) / .22)
    c3 = lambda *q: np.array(q, F)
    fib = noise(_ring(u, w, 9, 2.2), 1, 11, 3)
    fib2 = noise(_ring(u, w, 26, 4), 1, 12, 2)
    warp = noise(_ring(u, w, .9, 3), 1, 13, 2)
    blot = noise(_ring(u, w, 1.4, 5), 1, 14, 3)
    rp = (u ** .85) * 24 + warp * .9
    ring = (.5 + .5 * np.cos(2 * np.pi * rp)) ** 3 * sstep(.8, .1, u)
    chip = sstep(.42, .62, noise(_ring(u, w, 2.6, 15), 1, 15, 2)) * (.3 + .7 * sstep(.5, 1, u))
    split = np.clip(1 - np.abs(noise(_ring(u, w, 4.5, 1.1), 1, 16, 2)) * 9, 0, 1) * sstep(.1, .5, blot + .2)
    h = fib * 1.5 + fib2 * .8 - ring * 2.2 - chip * 3.2 - split * 3.5
    col = mix(c3(.118, .100, .088), c3(.235, .196, .160), sstep(-.5, .7, blot)[:, None])
    col = mix(col, c3(.470, .415, .335), (sstep(.45, 1.02, u + .12 * fib) * .8)[:, None])
    col = col * (1 + .22 * fib + .14 * fib2)[:, None]
    col = mix(col, c3(.300, .255, .205), (chip * .6)[:, None])
    col = mix(col, c3(.075, .062, .055), np.clip(split * .8 + ring * .45, 0, 1)[:, None])
    col = mix(col, c3(.160, .118, .098), (sstep(.1, 0, u) * .8)[:, None])
    r = .50 + .12 * blot + .08 * fib + .2 * chip + .2 * ring - .14 * sstep(.6, 1, u)
    # Enamel: stained near the gum, ivory at the tip, faint vertical cracks
    tc = mix(c3(.420, .320, .205), c3(.735, .670, .545), sstep(.02, .55, u + .12 * blot)[:, None])
    tcr = np.clip(1 - np.abs(noise(_ring(u, w, 2.5, 1.5), 1, 17, 2)) * 12, 0, 1)
    tc = tc * (1 + .06 * fib - .22 * tcr)[:, None]
    col = np.where(horn[:, None], col, tc)
    h = np.where(horn, h, fib * .25 - tcr * .8)
    r = np.where(horn, r, .30 + .12 * sstep(.4, 0, u) + .05 * blot)
    sh = (size, size)
    ao = np.where(horn, 1 - .45 * np.clip(ring + split + .5 * chip, 0, 1), 1 - .3 * tcr)
    save(f'{out_dir}/keratin_color.png', col.reshape(*sh, 3))
    save(f'{out_dir}/keratin_normal.png', _normal(h.reshape(sh), size, .55))
    save(f'{out_dir}/keratin_orm.png', np.stack([ao, np.clip(r, .25, .92), 0 * r], 1).reshape(*sh, 3))


def bake_eye(out_dir, size=512):
    """Reptile iris centred at uv (.5, .5), iris radius .36, vertical slit along v."""
    u, v = _grid(size)
    dx, dy = u - .5, v - .5
    r = np.hypot(dx, dy) / .36
    a = np.arctan2(dy, dx)
    c3 = lambda *q: np.array(q, F)
    ca, sa = np.cos(a), np.sin(a)
    def radial(fa, fr, seed, o=3):
        return noise(np.stack([ca * fa, sa * fa, r * fr], 1), 1, seed, o)
    fib = radial(16, 2.2, 21) + .6 * radial(34, 3.5, 22, 2)
    patch = radial(2.2, 3, 23)
    col = mix(c3(.62, .42, .13), c3(.40, .35, .13), sstep(.25, .85, r + .18 * patch)[:, None])
    col = mix(col, c3(.78, .60, .24), (sstep(.55, .2, r + .1 * fib) * .6)[:, None])
    col = col * np.clip(1 + .42 * fib, .35, 1.7)[:, None]
    col = mix(col, c3(.20, .11, .045), (sstep(.3, .8, patch + .3 * fib) * .5)[:, None])
    col = mix(col, c3(.045, .03, .02), (sstep(.80, 1.0, r + .03 * fib))[:, None])
    sclera = c3(.17, .125, .095) * (1 + .25 * patch)[:, None]
    col = mix(col, sclera, sstep(1.02, 1.18, r)[:, None])
    # Slit: a pointed lens with a slightly ragged rim
    open_ = np.sqrt(np.clip(1 - (dy / .31) ** 2, 0, 1))
    rag = noise(np.stack([dy, 0 * dy, np.sign(dx)], 1), 34, 24, 2)
    edge = (np.abs(dx) - .062 * open_ ** 1.5 * (1 + .07 * rag)) / .012 + 9 * (np.abs(dy) > .312)
    col = mix(c3(.006, .005, .005), col, sstep(-.5, .9, edge)[:, None])
    save(f'{out_dir}/eye_color.png', col.reshape(size, size, 3))


def bake_micro(out_dir, size=512, count=2600):
    """Tiling skin detail: pebbled cells, pores and hairline cracks."""
    rng = np.random.default_rng(4)
    p = rng.random((count, 2))
    u, v = _grid(size)
    q = np.stack([u, v], 1).astype(np.float64)
    for _ in range(2):
        o = cKDTree(p, boxsize=1).query(q, workers=-1)[1]
        rel = (q - p[o] + .5) % 1 - .5
        n = np.maximum(np.bincount(o, minlength=count), 1)
        p = (p + np.stack([np.bincount(o, rel[:, k], count) / n for k in range(2)], 1)) % 1
    d, o = cKDTree(p, boxsize=1).query(q, k=2, workers=-1)
    gap = np.clip((d[:, 1] - d[:, 0]) * np.sqrt(count), 0, 1)
    tor = lambda f, r: np.stack([np.cos(u * 2 * np.pi) * r, np.sin(u * 2 * np.pi) * r, np.cos(v * 2 * np.pi) * r + 9], 1) * f
    tor2 = lambda f, r: np.stack([np.sin(v * 2 * np.pi) * r, np.cos(u * 2 * np.pi) * r, np.sin(u * 2 * np.pi) * r + 5], 1) * f
    n1 = noise(tor(1, 5), 1, 51, 3) + noise(tor2(1, 5), 1, 52, 3)
    ck = np.clip(1 - np.abs(noise(tor(1, 3), 1, 53, 3) + noise(tor2(1, 3), 1, 54, 3)) * 7, 0, 1) ** 2
    h = 2.6 * sstep(0, .5, gap) * (.7 + .6 * rng.random(count)[o[:, 0]]) + .9 * n1 - 2.2 * ck
    save(f'{out_dir}/micro_normal.png', _normal(h.reshape(size, size), size, .6))


if __name__ == '__main__':
    import sculpt
    bake(sys.argv[1], sculpt.sdf, sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2048)
