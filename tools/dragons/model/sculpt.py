"""Sculpts the dragon's body as a signed distance field and turns it into a
rigged, unwrapped mesh. See rig.py for the skeleton and axes.

  python sculpt.py build            -> /tmp/bl/out/{body,keratin,mouth,eyes}.npz, meta.json
  from sculpt import sdf            -> signed distance for baking normals and AO
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig

OUT = os.environ.get('DRAGON_OUT', '/tmp/bl/out')
F = np.float32
V = lambda *a: np.array(a, dtype=np.float64)

# ------------------------------------------------------------------ primitives
# Every primitive takes broadcastable x, y, z arrays and returns a distance.

def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25

def smax(a, b, k): return -smin(-a, -b, k)

class Cone:
    """Round cone from a to b. `flat`=(normal, f) squashes it to f along normal."""
    def __init__(s, a, b, ra, rb, flat=None):
        s.a, s.b, s.ra, s.rb, s.flat = V(*a), V(*b), ra, rb, None
        if flat:
            n = V(*flat[0]); s.flat = (n / np.linalg.norm(n), 1 / flat[1] - 1)
        r = max(ra, rb)
        s.lo, s.hi = np.minimum(s.a, s.b) - r, np.maximum(s.a, s.b) + r
    def __call__(s, x, y, z):
        px, py, pz = x - F(s.a[0]), y - F(s.a[1]), z - F(s.a[2])
        ab = s.b - s.a
        if s.flat:
            n, g = s.flat
            q = (px * F(n[0]) + py * F(n[1]) + pz * F(n[2])) * F(g)
            px, py, pz = px + q * F(n[0]), py + q * F(n[1]), pz + q * F(n[2])
            ab = ab + n * (ab @ n) * g
        L = max(ab @ ab, 1e-9)
        t = np.clip((px * F(ab[0]) + py * F(ab[1]) + pz * F(ab[2])) / F(L), 0, 1)
        dx, dy, dz = px - t * F(ab[0]), py - t * F(ab[1]), pz - t * F(ab[2])
        l = np.sqrt(dx * dx + dy * dy + dz * dz) + F(1e-7)
        d = l - (F(s.ra) + F(s.rb - s.ra) * t)
        if s.flat:
            un = (dx * F(n[0]) + dy * F(n[1]) + dz * F(n[2])) / l
            d = d / np.sqrt(1 + un * un * F((1 + g) ** 2 - 1))
        return d

class Chain:
    """Several round cones joined end to end, so a blend sees them as one form."""
    def __init__(s, pts, rs, flat=None):
        pts, rs = smooth_path(pts, rs)
        s.c = [Cone(pts[i], pts[i + 1], rs[i], rs[i + 1], flat) for i in range(len(pts) - 1)]
        s.lo, s.hi = np.min([c.lo for c in s.c], 0), np.max([c.hi for c in s.c], 0)
    def __call__(s, x, y, z):
        d = s.c[0](x, y, z)
        for c in s.c[1:]: d = np.minimum(d, c(x, y, z))
        return d

def smooth_path(pts, rs, n=5):
    """Round off the corners of a path with a centripetal spline."""
    if len(pts) < 3: return pts, rs
    from scipy.interpolate import CubicSpline, PchipInterpolator
    P = np.array(pts, float); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** .5)]
    t = np.unique(np.concatenate([np.linspace(u[i], u[i + 1], n + 1) for i in range(len(u) - 1)]))
    return [tuple(q) for q in CubicSpline(u, P)(t)], list(PchipInterpolator(u, rs)(t))

class Ell:
    """Ellipsoid, optionally rotated by euler degrees (about z, then y, then x)."""
    def __init__(s, c, r, rot=(0, 0, 0)):
        s.c, s.r = V(*c), V(*r)
        az, ay, ax = np.radians(rot)
        cz, sz, cy, sy, cx, sx = np.cos(az), np.sin(az), np.cos(ay), np.sin(ay), np.cos(ax), np.sin(ax)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        s.R = (Rx @ Ry @ Rz).T
        e = np.abs((Rx @ Ry @ Rz) * s.r).sum(1)
        s.lo, s.hi = s.c - e, s.c + e
    def __call__(s, x, y, z):
        p = [x - F(s.c[0]), y - F(s.c[1]), z - F(s.c[2])]
        q = [p[0] * F(s.R[i, 0]) + p[1] * F(s.R[i, 1]) + p[2] * F(s.R[i, 2]) for i in range(3)]
        k0 = np.sqrt(sum((q[i] / F(s.r[i])) ** 2 for i in range(3))) + F(1e-6)
        k1 = np.sqrt(sum((q[i] / F(s.r[i] ** 2)) ** 2 for i in range(3))) + F(1e-6)
        return k0 * (k0 - 1) / k1

def curve(xs, ys):
    from scipy.interpolate import PchipInterpolator
    f = PchipInterpolator(xs, ys)
    g = np.linspace(xs[0], xs[-1], 2048); v = f(g).astype(F)
    return lambda x: np.interp(np.asarray(x).ravel(), g, v).astype(F).reshape(np.shape(x))

class Loft:
    """Body of varying superelliptic section along x.
    rows: x, top, bottom, half width, height of widest point, top exponent, bottom exponent"""
    def __init__(s, rows, cap=True):
        A = np.array(rows, float); s.A = A
        s.f = [curve(A[:, 0], A[:, i]) for i in range(1, 7)]
        s.x0, s.x1 = A[0, 0], A[-1, 0]
        s.lo = V(s.x0, A[:, 2].min(), 0); s.hi = V(s.x1, A[:, 1].max(), A[:, 3].max())
    def __call__(s, x, y, z):
        xc = np.clip(x, F(s.x0), F(s.x1))
        top, bot, w, cy, nt, nb = [f(xc) for f in s.f]
        dy = y - cy; up = dy > 0
        h = np.maximum(np.where(up, top - cy, cy - bot), F(1e-3)); n = np.where(up, nt, nb)
        a, b = np.abs(dy) / h, np.abs(z) / w
        q = (a ** n + b ** n + F(1e-9)) ** (1 / n)
        r = np.sqrt(dy * dy + z * z)
        m = np.minimum(h, w)
        d = np.where(q > .25, r * (1 - 1 / np.maximum(q, F(.25))), (q - 1) * m)
        ex = np.maximum(F(s.x0) - x, x - F(s.x1))
        return np.minimum(np.maximum(d, ex), 0) + np.sqrt(np.maximum(d, 0) ** 2 + np.maximum(ex, 0) ** 2)

# ------------------------------------------------------------------ the recipe
# Steps are (op, target, primitive, k, label); op is add / sub / merge.
STEPS = []
def add(p, k, label=None, to='main'): STEPS.append(('add', to, p, k, label))
def sub(p, k, to='main'): STEPS.append(('sub', to, p, k, None))
def merge(src, k, to='main'): STEPS.append(('merge', to, src, k, None))
def chain(pts, rs, k, label, to='main', flat=None):
    add(Chain(pts, rs, flat), k, label, to)
def mix(a, b, t): return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))
def off(p, *d): return tuple(p[i] + (d[i] if d else 0) for i in range(3))

TRUNK = [  # x, top, bottom, half width, widest y, n top, n bottom
    (-7.10, .012, -.012, .010, 0, 2, 2), (-7.05, .026, -.026, .022, 0, 2, 2), (-6.0, .070, -.072, .056, 0, 2, 2),
    (-5.0, .118, -.125, .096, -.01, 1.9, 2), (-4.0, .180, -.190, .148, -.01, 1.85, 2.1), (-3.0, .262, -.268, .210, -.02, 1.8, 2.2),
    (-2.2, .345, -.345, .275, -.03, 1.8, 2.2), (-1.6, .415, -.400, .320, -.03, 1.85, 2.2), (-1.1, .470, -.420, .350, 0, 1.9, 2.2),
    (-.6, .485, -.400, .360, .03, 1.9, 2.1), (-.2, .505, -.490, .405, 0, 1.9, 2.0), (.3, .550, -.650, .465, -.04, 1.9, 1.85),
    (.75, .580, -.740, .450, -.04, 1.9, 1.7), (1.05, .560, -.610, .375, 0, 1.9, 1.75), (1.3, .520, -.390, .300, .06, 1.9, 1.9),
    (1.6, .490, -.215, .240, .12, 1.9, 2), (2.05, .500, -.050, .195, .20, 1.9, 2), (2.5, .545, .070, .170, .28, 1.9, 2),
    (2.92, .600, .140, .165, .36, 1.9, 2), (3.25, .630, .190, .180, .40, 2.1, 2), (3.40, .600, .230, .17, .42, 2.2, 2)]

def recipe():
    add(Loft(TRUNK), 0, 'axis')
    # --- neck: paired cables of muscle over a deep throat
    for a, b, c, r in [((3.34, .560, .075), (2.3, .435, .075), (1.05, .44, .16), (.055, .078, .140)),
                       ((3.34, .46, .140), (2.45, .33, .118), (1.15, .18, .27), (.055, .080, .145)),
                       ((3.36, .33, .125), (2.35, .15, .095), (1.20, -.12, .20), (.050, .078, .145)),
                       ((3.30, .245, .040), (2.30, .035, .030), (1.25, -.30, .05), (.045, .065, .120))]:
        m1, m2 = mix(a, b, .5), mix(b, c, .5)
        chain([a, off(m1, 0, -.012, 0), b, off(m2, 0, -.02, .0), c],
              [r[0], (r[0] + r[1]) / 2, r[1], (r[1] + r[2]) / 2 * .97, r[2]], .10, 'axis')
    chain([(3.1, .34, .09), (2.5, .24, .105), (1.9, .135, .145), (1.25, .03, .225)], [.07, .085, .115, .155], .08, 'axis')
    # --- torso: spinal erectors, ribcage, breastbone, abdomen, tail-pulling muscle
    chain([(1.0, .46, .13), (.2, .46, .14), (-.7, .42, .13), (-1.7, .34, .12), (-3.2, .19, .07)], [.12, .12, .115, .10, .055], .05, 'axis')
    chain([(-1.05, -.10, .30), (-1.7, -.10, .21), (-2.5, -.08, .155), (-3.6, -.05, .10)], [.20, .185, .14, .075], .06, 'axis')
    chain([(1.18, -.44, 0), (.8, -.69, 0), (.3, -.62, 0)], [.10, .085, .06], .08, 'axis')
    # --- pectorals
    add(Cone((.92, -.55, .10), (.86, -.22, .38), .19, .15), .05, 'axis')
    add(Cone((.62, -.60, .09), (.72, -.24, .42), .17, .12), .05, 'axis')
    # --- hind leg
    K, A, B = (-.55, -.84, .54), (-1.18, -1.42, .52), (-.98, -1.92, .54)
    add(Ell((-1.12, .06, .30), (.40, .30, .165), (12, 0, 0)), .07, 'axis')
    chain([(-.86, .05, .36), (-.66, -.42, .505), (-.52, -.76, .55)], [0.188, 0.211, 0.108], .045, 'thigh_R')
    chain([(-1.08, .0, .38), (-.90, -.42, .51), (-.62, -.80, .565)], [0.217, 0.188, 0.080], .035, 'thigh_R')
    chain([(-1.32, -.06, .33), (-1.10, -.46, .46), (-.74, -.82, .53)], [0.194, 0.165, 0.074], .035, 'thigh_R')
    chain([(-1.0, -.25, .24), (-.84, -.55, .40), (-.62, -.80, .48)], [0.182, 0.137, 0.068], .04, 'thigh_R')
    add(Ell(off(K, .045, .0, .0), (.085, .11, .085), (40, 0, 0)), .04, 'thigh_R')
    chain([off(K, .02, -.06, 0), (-.86, -1.17, .525), A], [0.110, 0.079, 0.064], .03, 'shin_R')
    chain([(-.63, -.80, .565), (-.90, -1.02, .585), (-1.13, -1.29, .535)], [0.081, 0.114, 0.035], .025, 'shin_R')
    chain([(-.68, -.80, .50), (-.93, -1.00, .49), (-1.16, -1.28, .51)], [0.081, 0.102, 0.032], .025, 'shin_R')
    chain([(-1.10, -1.22, .525), (-1.245, -1.385, .522)], [0.032, 0.039], .02, 'shin_R')
    add(Ell(off(A, -.045, .01, 0), (.068, .062, .062)), .025, 'foot_R')
    for s in (-1, 1): add(Ell(off(A, .01, .0, s * .05), (.045, .045, .028)), .02, 'foot_R')
    chain([A, mix(A, B, .5), B], [.060, .054, .066], .02, 'foot_R', flat=((0, 0, 1), 1.15))
    add(Ell(off(B, .01, -.055, 0), (.10, .055, .095)), .03, 'foot_R')
    def toes(pre, base, kn):
        for i in range(3):
            _, h, t = rig._C[f'{pre}{i + 1}_R']
            s = (i - 1)
            # knuckled toe: arches up at the first joint, grips down at the tip
            j1 = off(mix(h, t, .34), 0, .035, 0); j2 = off(mix(h, t, .70), 0, .018, 0)
            chain([h, j1, j2, t], [.052 * kn, .043 * kn, .038 * kn, .030 * kn], .014, f'{pre}{i + 1}_R')
            for j, r in ((j1, .049), (j2, .043)): add(Ell(off(j, 0, .006, 0), (r * kn * 1.05, r * kn, r * kn * 1.02)), .018, f'{pre}{i + 1}_R')
            for u, r in ((.20, .040), (.52, .038), (.88, .034)):
                add(Ell(off(mix(h, t, u), 0, -.022 * kn, 0), (r * 1.5 * kn, r * kn, r * 1.15 * kn)), .012, f'{pre}{i + 1}_R')
            # extensor tendon over the instep
            up = (base[0], base[1], base[2] + s * .025)
            chain([off(up, .045, .02, 0), off(h, .035, .055, 0), off(j1, 0, .035, 0)], [.014, .017, .013], .016, 'foot_R' if pre == 'htoe' else 'hand_R')
    toes('htoe', A, 1.12)
    chain([off(B, -.06, .10, -.05), off(B, -.15, -.01, -.085), off(B, -.20, -.07, -.095)], [.035, .034, .024], .02, 'foot_R')
    # --- foreleg
    S, E, W = (.86, -.32, .36), (.44, -.92, .52), (.80, -1.48, .50)
    add(Cone((.98, .22, .36), (.90, -.28, .44), .15, .15, flat=((0, 0, 1), .75)), .05, 'axis')
    chain([(1.00, -.05, .44), (.84, -.42, .525), (.58, -.80, .56)], [0.149, 0.144, 0.063], .035, 'uparm_R')
    chain([(.66, -.10, .43), (.52, -.48, .52), (.40, -.86, .53)], [0.172, 0.155, 0.075], .035, 'uparm_R')
    chain([(.94, -.42, .38), (.76, -.66, .46), (.56, -.90, .50)], [0.138, 0.109, 0.063], .03, 'uparm_R')
    add(Ell((.385, -.925, .525), (.065, .070, .062)), .03, 'uparm_R')
    chain([(.47, -.95, .55), (.58, -1.13, .565), (.77, -1.42, .525)], [0.088, 0.096, 0.042], .025, 'loarm_R')
    chain([(.49, -.97, .48), (.57, -1.15, .465), (.76, -1.42, .485)], [0.084, 0.091, 0.040], .025, 'loarm_R')
    chain([(.56, -.92, .52), (.70, -1.14, .52), (.83, -1.44, .505)], [0.082, 0.075, 0.042], .025, 'loarm_R')
    chain([E, W], [0.082, 0.061], .02, 'loarm_R')
    add(Ell(off(W, .0, 0, 0), (.060, .055, .068)), .025, 'hand_R')
    add(Ell(off(W, -.055, .01, .0), (.030, .035, .035)), .02, 'hand_R')
    chain([W, (.95, -1.72, .51)], [.050, .060], .02, 'hand_R', flat=((0, 0, 1), 1.2))
    add(Ell((.95, -1.765, .51), (.085, .045, .085)), .025, 'hand_R')
    toes('ftoe', W, .92)
    chain([(.88, -1.62, .46), (.84, -1.72, .40), (.86, -1.80, .375)], [.034, .032, .022], .02, 'hand_R')
    # --- wing root: muscles lie over the back like a blanket
    SH, EL, WR = rig.SHO, rig.ELB, rig.WRI
    chain([(.05, .42, .16), (.34, .47, .34), (.38, .48, .70)], [.15, .15, .075], .05, 'axis', flat=((0, 1, 0), .8))
    chain([(-.45, .28, .28), (.05, .36, .40), (.26, .46, .78)], [.11, .125, .06], .05, 'axis', flat=((0, 1, .3), .8))
    chain([(1.02, .42, .20), (.72, .47, .36), (.42, .50, .86)], [.13, .15, .07], .045, 'axis')
    chain([(.98, .05, .38), (.72, .25, .46), (.42, .43, .82)], [.15, .14, .065], .045, 'axis')
    chain([SH, (.30, .47, .95), EL], [.13, .085, .068], .04, 'whum_R')
    chain([(.56, .44, .52), (.38, .51, .88), (.10, .52, 1.42)], [.085, .098, .045], .028, 'whum_R')
    chain([(.40, .42, .50), (.17, .46, .95), (-.02, .50, 1.44)], [.085, .088, .042], .028, 'whum_R')
    chain([(.48, .36, .54), (.30, .41, .92), (.07, .46, 1.42)], [.07, .070, .035], .025, 'whum_R')
    add(Ell(off(EL, -.02, 0, .01), (.090, .078, .085)), .03, 'whum_R')
    add(Ell(off(EL, -.085, -.005, -.01), (.050, .045, .050)), .025, 'whum_R')
    fore = lambda t, *d: off(mix(EL, WR, t), *d)
    chain([EL, fore(.5), WR], [.068, .050, .056], .02, 'wfore_R')
    chain([fore(.02, .05, .03, 0), fore(.24, .055, .035, -.02), fore(.62, .03, .022, -.01), fore(.93, .02, .02, 0)], [.060, .082, .036, .020], .022, 'wfore_R')
    chain([fore(.03, -.03, -.02, .03), fore(.22, -.045, -.025, .03), fore(.55, -.03, -.01, .02), fore(.93, -.02, 0, .01)], [.055, .070, .034, .018], .022, 'wfore_R')
    chain([fore(.05, .0, .05, .0), fore(.28, .0, .055, .0), fore(.7, .0, .035, 0)], [.045, .050, .018], .018, 'wfore_R')
    add(Ell(WR, (.085, .068, .080), (-30, 0, 0)), .025, 'whand_R')
    add(Ell(off(WR, .05, .02, -.05), (.045, .042, .045)), .02, 'whand_R')
    add(Ell(off(WR, -.05, .01, .06), (.050, .045, .050)), .02, 'whand_R')
    for f in range(4):
        _, h, t = rig._C[f'wf{f + 1}a_R']
        d = V(*t) - V(*h); d /= np.linalg.norm(d)
        chain([mix(WR, h, .3), h, tuple(V(*h) + d * .30)], [.05, .052, FR[0]], .022, 'whand_R')
    TH = rig._C['wthumb_R']
    chain([TH[1], off(mix(TH[1], TH[2], .55), .0, .035, 0), TH[2]], [.052, .038, .030], .025, 'wthumb_R')
    add(Ell(off(mix(TH[1], TH[2], .55), 0, .037, 0), (.046, .042, .044)), .015, 'wthumb_R')
    head()

FR = (.046, .036, .024, .011)   # finger radius at base, first knuckle, second knuckle, tip
EYE, EYE_R = (3.735, .535, .142), .047
HINGE = (3.44, .30, 0)

UPPER = [  # skull and upper jaw
    (3.20, .610, .300, .150, .44, 2.3, 2.2), (3.32, .640, .285, .190, .43, 2.8, 2.3), (3.45, .645, .300, .222, .42, 3.2, 2.5),
    (3.60, .632, .312, .212, .41, 3.2, 2.8), (3.74, .600, .310, .178, .40, 3.0, 3.0), (3.88, .545, .306, .150, .385, 2.7, 3.2),
    (4.02, .505, .312, .130, .380, 2.5, 3.2), (4.15, .480, .304, .121, .375, 2.5, 3.2), (4.27, .468, .292, .122, .370, 2.5, 3.0),
    (4.335, .445, .290, .104, .365, 2.3, 2.6), (4.375, .415, .302, .078, .360, 2.1, 2.2), (4.397, .385, .322, .048, .356, 2, 2), (4.404, .362, .346, .012, .354, 2, 2)]
def jawline(x):  # the bind-pose jaw hangs open from the hinge
    return .262 - (x - 3.5) * .126
LOWER = []
for x, dt, db, w in [(3.30, .02, .060, .110), (3.42, .035, .100, .185), (3.55, .016, .118, .190), (3.70, .008, .105, .163), (3.88, .002, .088, .134),
                     (4.04, -.002, .076, .115), (4.16, .004, .070, .106), (4.255, .006, .066, .094), (4.315, -.004, .050, .060), (4.332, -.018, .034, .020)]:
    LOWER.append((x, jawline(x) + dt, jawline(x) - db, w, jawline(x) - db * .35, 3.0, 2.2))

def head():
    # upper skull is its own field so the jaws only meet at the cheek
    H = 'skull'
    add(Loft(UPPER), 0, 'head', H)
    # brow: a hard overhanging shelf, angry without being a cartoon frown
    chain([(3.44, .598, .150), (3.60, .606, .172), (3.74, .583, .168), (3.85, .532, .118), (3.95, .495, .080)], [.038, .040, .036, .026, .012], .045, 'head', H)
    chain([(3.58, .612, .188), (3.70, .600, .190), (3.79, .560, .158), (3.85, .525, .125)], [.012, .018, .014, .005], .026, 'head', H)
    # cheekbone and the plane below the eye
    chain([(3.38, .440, .205), (3.54, .438, .222), (3.72, .435, .186), (3.92, .408, .142)], [.040, .038, .030, .018], .045, 'head', H)
    add(Ell((3.44, .385, .195), (.125, .105, .060), (0, 8, 0)), .03, 'head', H)
    add(Ell((3.40, .530, .165), (.105, .085, .062)), .03, 'head', H)
    # twin ridges along the muzzle, and the snout's nasal mound
    chain([(3.80, .565, .085), (3.98, .515, .070), (4.16, .480, .058), (4.27, .466, .058)], [.022, .020, .018, .020], .035, 'head', H)
    add(Ell((4.285, .435, .072), (.060, .040, .038), (-12, 10, 0)), .022, 'head', H)
    # upper lip: a rolled edge with a crocodile's wave
    lip = [(3.50, .318, .208), (3.62, .306, .203), (3.74, .302, .174), (3.86, .312, .148), (3.98, .309, .132), (4.10, .296, .123), (4.21, .292, .121), (4.31, .292, .110), (4.368, .305, .070), (4.392, .318, .0)]
    chain(lip, [.024, .023, .022, .021, .020, .021, .021, .020, .019, .018], .022, 'head', H)
    chain([off(p, -.004, .040, -.014) for p in lip[:-1]], [.036, .036, .036, .034, .032, .032, .032, .030, .024], .05, 'head', H)
    chain([(3.40, .375, .190), (3.58, .368, .186), (3.78, .362, .152), (3.95, .362, .122)], [.040, .042, .034, .026], .05, 'head', H)
    # swellings over the tooth roots
    for x, z, r in [(4.25, .116, .024), (4.05, .123, .021), (3.93, .136, .019), (3.80, .158, .020)]:
        add(Ell((x, .332, z), (r * 1.5, r * 1.6, r * .8)), .03, 'head', H)
    # hollows: in front of the eye, behind it, and along the muzzle
    sub(Ell((3.93, .462, .196), (.150, .040, .050), (-14, 14, 0)), .06, H)
    sub(Ell((3.56, .525, .252), (.070, .040, .040), (-10, 0, 0)), .03, H)
    sub(Ell((3.52, .690, .060), (.150, .050, .050)), .05, H)
    # eye: socket, lids, aperture
    e = EYE
    sub(Ell(off(e, .010, -.012, .070), (.080, .034, .034), (-12, 14, 0)), .05, H)
    add(Ell(off(e, .060, -.012, .004), (.075, .044, .034), (-20, 12, 0)), .06, 'head', H)
    add(Ell(off(e, -.052, -.004, .012), (.060, .036, .032), (-8, 0, 0)), .05, 'head', H)
    add(Ell(e, (EYE_R + .008,) * 3), .035, 'head', H)
    # the upper lid is a heavy, nearly straight fold sloping down toward the snout
    chain([off(e, -.072, .030, .024), off(e, -.030, .034, .042), off(e, .020, .018, .049), off(e, .066, -.016, .034)], [.012, .016, .015, .009], .026, 'head', H)
    chain([off(e, -.066, -.004, .026), off(e, -.022, -.032, .040), off(e, .022, -.036, .041), off(e, .062, -.020, .032)], [.009, .010, .010, .008], .026, 'head', H)
    chain([off(e, -.080, -.030, .028), off(e, -.02, -.062, .040), off(e, .055, -.055, .034)], [.007, .010, .006], .022, 'head', H)
    sub(Ell(off(e, .002, -.006, .050), (.049, .0195, .050), (-20, 8, 0)), .006, H)
    sub(Ell(e, (EYE_R + .001,) * 3), .002, H)
    chain([(3.64, .598, .190), (3.74, .576, .193), (3.83, .535, .150), (3.90, .500, .105)], [.012, .016, .011, .004], .035, 'head', H)
    # nostril: a slanted comma, opening forward and out
    sub(Cone((4.305, .440, .098), (4.262, .434, .088), .0125, .009), .010, H)
    sub(Cone((4.318, .434, .108), (4.300, .438, .080), .0120, .012), .016, H)
    chain([(4.325, .456, .090), (4.285, .466, .092), (4.245, .448, .096)], [.009, .010, .007], .008, 'head', H)
    # horn bosses
    add(Cone((3.42, .600, .120), (3.325, .645, .148), .066, .058), .045, 'head', H)
    add(Cone((3.38, .505, .180), (3.305, .520, .214), .040, .026), .03, 'head', H)
    # roof of the mouth
    sub(Loft([(3.52, .325, .18, .120, .26, 2.2, 2), (3.70, .362, .18, .128, .26, 2.2, 2), (3.95, .368, .18, .088, .26, 2.2, 2), (4.20, .350, .18, .078, .26, 2.2, 2), (4.315, .318, .18, .045, .26, 2, 2)]), .012, H)
    # --- lower jaw
    J = 'jaw'
    add(Loft(LOWER), 0, 'jaw', J)
    jl = [(3.47, .186), (3.56, .184), (3.70, .160), (3.88, .131), (4.04, .113), (4.16, .104), (4.25, .092), (4.305, .060), (4.325, 0)]
    wave = [.0, .005, .006, -.004, -.004, .008, .010, .006, .004]
    chain([(x, jawline(x) + .002 + w, z) for (x, z), w in zip(jl, wave)], [.022, .022, .021, .020, .020, .020, .020, .019, .018], .036, 'jaw', J)
    chain([(3.46, .195, .165), (3.68, .140, .135), (3.94, .125, .100), (4.18, .116, .070)], [.045, .036, .028, .022], .06, 'jaw', J)
    add(Ell((4.20, jawline(4.20) - .052, 0), (.085, .028, .055), (-7, 0, 0)), .02, 'jaw', J)
    add(Ell((3.45, .220, .182), (.120, .085, .056), (-15, 8, 0)), .04, 'jaw', J)
    sub(Loft([(3.50, jawline(3.50) + .10, jawline(3.5) - .020, .110, jawline(3.5) + .04, 2, 2.2), (3.72, jawline(3.72) + .10, jawline(3.72) - .040, .118, jawline(3.72) + .04, 2, 2.2),
              (4.02, jawline(4.02) + .10, jawline(4.02) - .032, .080, jawline(4.02) + .04, 2, 2.2), (4.18, jawline(4.18) + .10, jawline(4.18) - .026, .068, jawline(4.18) + .04, 2, 2.2),
              (4.27, jawline(4.27) + .08, jawline(4.27) - .010, .040, jawline(4.27) + .03, 2, 2)]), .012, J)
    # cheek: a fold of skin bridging the corner of the mouth
    merge(J, .010, H)
    add(Cone((3.475, .330, .178), (3.480, .228, .168), .046, .046, flat=((0, 0, 1), .62)), .035, 'jaw', H)
    add(Cone((3.535, .300, .178), (3.525, .262, .172), .022, .022, flat=((0, 0, 1), .5)), .025, 'jaw', H)
    add(Ell((3.36, .300, .140), (.130, .130, .078), (-20, 0, 0)), .04, 'head', H)
    add(Ell((3.50, .185, .050), (.20, .050, .075), (-6, 0, 0)), .03, 'jaw', H)
    merge(H, .045)

recipe()

def noise3(x, y, z, f, s=0):
    """Cheap smooth noise from a few incommensurate waves, about -1..1."""
    x, y, z = x * F(f), y * F(f), z * F(f)
    return (np.sin(x * 1.7 + y * .9 + s) * np.cos(z * 1.3 - y * 1.1 + 2 * s) + np.sin(y * 2.3 - x * .7 + z * .8 + 3 * s) * np.cos(x * 1.9 + z * 1.7 + s)) * F(.5)

def bump(v, c, w): return np.exp(-((v - F(c)) / F(w)) ** 2)
def ss(v, a, b):
    t = np.clip((v - F(a)) / F(b - a), 0, 1); return t * t * (3 - 2 * t)

def secondary(x, y, z):
    """Secondary forms: ribs, skin folds, vertebrae, wrinkles at the joints. Positive pushes out."""
    az = np.abs(z); o = np.zeros(np.broadcast(x, y, z).shape, F)
    # ribs, slanting back as they descend
    m = ss(x, -.55, -.1) * (1 - ss(x, .55, .9)) * ss(az, .24, .36) * (1 - ss(az, .56, .66)) * ss(y, -.58, -.3) * (1 - ss(y, .10, .30))
    o += m * F(.008) * (F(.7) + F(.5) * noise3(x, y, az, 2.1, 3)) * np.sin((x - y * F(.42)) * F(2 * np.pi / .19) + F(.8) * noise3(x, y, az, 1.7, 6))
    # throat and neck folds: uneven, broken up, strongest under the jaw and where the neck meets the chest
    low = 1 - ss(y - (x - 1.15) * F(.17), -.14, .22)
    m = ss(x, 1.05, 1.5) * (1 - ss(x, 3.15, 3.35)) * (F(.25) + F(.75) * low)
    w1 = noise3(x, y, az, 2.6, 1); w2 = noise3(x, y, az, 5.5, 4)
    ph = (x + y * F(.45)) * F(2 * np.pi / .21) + w1 * F(3.2) + w2 * F(1.2)
    o -= m * F(.010) * (F(.55) + F(.45) * w2) * np.maximum(np.sin(ph), 0) ** 4
    # loose skin in front of the thigh and behind the elbow
    for c, r, d in (((-.45, -.30, .42), .26, (.5, .86)), ((.52, -.20, .48), .22, (.8, .6))):
        m = np.exp(-(((x - F(c[0])) ** 2 + (y - F(c[1])) ** 2 + (az - F(c[2])) ** 2) / F(r * r)))
        o -= m * F(.009) * np.maximum(np.sin((x * F(d[0]) + y * F(d[1])) * F(2 * np.pi / .085) + noise3(x, y, az, 6, 1) * F(1.5)), 0) ** 2
    # joint wrinkles: knee, ankle, elbow, wrist, wing elbow
    for c, r, n, w in (((-.5, -.84, .54), .15, (.4, -.9, 0), .045), ((-1.12, -1.42, .52), .11, (-.3, -.95, 0), .032), ((.50, -.92, .52), .13, (-.2, -.98, 0), .040),
                       ((.84, -1.50, .50), .09, (.3, -.95, 0), .028), ((.06, .5, 1.56), .15, (.2, 0, .98), .045), ((1.02, .52, 3.05), .13, (.5, 0, .86), .036)):
        m = np.exp(-(((x - F(c[0])) ** 2 + (y - F(c[1])) ** 2 + (az - F(c[2])) ** 2) / F(r * r)))
        o -= m * F(.0055) * np.maximum(np.sin((x * F(n[0]) + y * F(n[1]) + az * F(n[2])) * F(2 * np.pi / w) + noise3(x, y, az, 9, 2)), 0) ** 2
    # face: crow's feet round the eye, creases running back from the mouth
    m = np.exp(-(((x - F(3.60)) ** 2 + (y - F(.50)) ** 2) / F(.075 ** 2))) * ss(az, .12, .17)
    o -= m * F(.004) * np.maximum(np.sin(np.arctan2(y - F(EYE[1]), x - F(EYE[0])) * F(19)), 0) ** 2
    m = np.exp(-(((x - F(3.40)) ** 2 + (y - F(.27)) ** 2) / F(.10 ** 2))) * ss(az, .10, .16)
    o -= m * F(.006) * np.maximum(np.sin((x * F(.95) + y * F(.30)) * F(2 * np.pi / .066) + noise3(x, y, az, 9) * F(1.2)), 0) ** 2
    # broad unevenness so nothing reads as a perfect tube
    hd = ss(x, 3.1, 3.4)
    o += F(.006) * noise3(x, y, az, 4.3, 5) * (1 - hd) * (1 - ss(az, 1.5, 3)) + F(.0020) * noise3(x, y, az, 17, 7)
    o += hd * (F(.0035) * noise3(x, y, az, 11, 2) + F(.0022) * noise3(x, y, az, 27, 9)) * (1 - np.exp(-((x - F(EYE[0])) ** 2 + (y - F(EYE[1])) ** 2) / F(.07 ** 2)))
    return o

def evaluate(x, y, z, boxes, fingers=False, detail=True, far=.35):
    """boxes(lo, hi) yields an index that selects points inside that box."""
    shape = np.broadcast(x, y, z).shape
    acc = {'main': np.full(shape, F(far))}
    for op, to, p, k, _ in STEPS:
        if op == 'merge':
            acc[to] = smin(acc[to], acc.pop(p), F(k)) if to in acc else acc.pop(p); continue
        if to not in acc: acc[to] = np.full(shape, F(far))
        g = k + (.03 if op == 'sub' else .12)
        sel = boxes(p.lo - g, p.hi + g)
        if sel is None: continue
        ix, px, py, pz = sel
        d, a = p(px, py, pz), acc[to][ix]
        acc[to][ix] = smin(a, d, F(k)) if op == 'add' else smax(a, -d, F(k))
    d = acc['main']
    if fingers:
        for c in finger_cones():
            sel = boxes(c.lo - .06, c.hi + .06)
            if sel is not None: d[sel[0]] = np.minimum(d[sel[0]], c(*sel[1:]))
    if detail:
        near = np.abs(d) < F(.06)
        X, Y, Z = (np.broadcast_to(a, shape)[near] for a in (x, y, z))
        d[near] -= secondary(X, Y, Z)
    return d

def finger_cones():
    global _FC
    if '_FC' not in globals():
        _FC = []
        for f in range(4):
            P, R, _ = finger_path(f)
            for i in range(0, len(P) - 1, 2):
                j = min(i + 2, len(P) - 1)
                _FC.append(Cone(P[i], P[j], R[i], R[j]))
    return _FC

def sdf(P, detail=True, chunk=400000):
    """Signed distance at (n,3) points. Either side of the body; the wing fingers are included."""
    P = np.asarray(P, F); out = np.empty(len(P), F)
    for s in range(0, len(P), chunk):
        x, y, z = P[s:s + chunk].T; z = np.abs(z)
        def boxes(lo, hi):
            m = np.flatnonzero((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1]) & (z > lo[2]) & (z < hi[2]))
            return (m, x[m], y[m], z[m]) if len(m) else None
        out[s:s + chunk] = evaluate(x, y, z, boxes, True, detail)
    return out

def gradient(P, h=.002, detail=True):
    P = np.asarray(P, F); g = np.empty_like(P)
    for i in range(3):
        e = np.zeros(3, F); e[i] = h
        g[:, i] = sdf(P + e, detail) - sdf(P - e, detail)
    return g / (2 * h)

def finger_path(f):
    """Dense centre line, radius and arc fraction of one wing finger, with knuckles."""
    from scipy.interpolate import CubicSpline
    segs = [rig._C[f'wf{f + 1}{j}_R'] for j in 'abc']
    K = np.array([segs[0][1], segs[0][2], segs[1][2], segs[2][2]], float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]
    u = np.unique(np.r_[np.linspace(0, L[-1], 40), [L[k] + d for k in (1, 2) for d in (-.14, -.09, -.05, -.02, .02, .05, .09, .14)]])
    P = CubicSpline(L, K)(u)
    s = .94 + .03 * f
    R = np.interp(u, L, np.array(FR) * s)
    shaft = np.zeros_like(u)
    for a, b in zip(L[:-1], L[1:]): shaft += np.where((u > a) & (u < b), np.sin(np.pi * (u - a) / (b - a)), 0)
    R *= 1 - .16 * shaft
    for k, am in ((1, .018), (2, .012)): R += am * np.exp(-((u - L[k]) / .055) ** 2)
    return P, R, u / L[-1]

# ------------------------------------------------------------------ meshing
def axis(stops):
    """[(start, step), ..., end]: smoothly graded sample positions."""
    a = [stops[0][0]]
    st = stops[:-1]; end = stops[-1]
    while a[-1] < end:
        a.append(a[-1] + np.interp(a[-1], [s[0] for s in st], [s[1] for s in st]))
    return np.array(a, F)

def grid_mesh(res=1.0, lo=(-7.16, -2.2, 0), hi=(4.46, .86, 3.62), detail=True):
    from skimage.measure import marching_cubes
    r = res
    gx = axis([(-7.16, .03 * r), (-2.4, .024 * r), (-1.6, .018 * r), (2.7, .018 * r), (3.15, .0085 * r), (4.46, .0085 * r), 4.46])
    gy = axis([(-2.2, .0155 * r), (-1.7, .0155 * r), (-.4, .020 * r), (.05, .0085 * r), (.72, .0085 * r), (.86, .016 * r), .86])
    gz = axis([(0, .0085 * r), (.26, .0085 * r), (.36, .0155 * r), (.75, .0165 * r), (1.1, .022 * r), (3.62, .022 * r), 3.62])
    gx, gy, gz = (g[(g >= l - .04) & (g <= h + .04)] for g, l, h in zip((gx, gy, gz), lo, hi))
    x, y, z = gx[:, None, None], gy[None, :, None], gz[None, None, :]
    def boxes(l, h):
        s = [slice(*np.searchsorted(g, (a, b))) for g, a, b in zip((gx, gy, gz), l, h)]
        if any(q.start >= q.stop for q in s): return None
        return tuple(s), x[s[0]], y[:, s[1]], z[:, :, s[2]]
    d = evaluate(x, y, z, boxes, False, detail)
    v, t, _, _ = marching_cubes(d, 0)
    P = np.stack([np.interp(v[:, i], np.arange(len(g)), g) for i, g in enumerate((gx, gy, gz))], 1)
    n = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    if (n * gradient(P[t[::997, 0]], detail=False).mean(0)).size and np.einsum('ij,ij->i', n[::997], gradient(P[t[::997, 0]], detail=False)).sum() < 0: t = t[:, ::-1]
    return P, t

# ------------------------------------------------------------------ labels
def label_distances(P):
    """Nearest sculpting group per point; the group says which bones may move it."""
    x, y, z = P[:, 0].astype(F), P[:, 1].astype(F), np.abs(P[:, 2]).astype(F)
    best = {}
    for op, to, p, k, lab in STEPS:
        if op != 'add' or lab is None: continue
        g = .5 if lab in ('axis', 'head', 'jaw') else .2
        m = np.flatnonzero((x > p.lo[0] - g) & (x < p.hi[0] + g) & (y > p.lo[1] - g) & (y < p.hi[1] + g) & (z > p.lo[2] - g) & (z < p.hi[2] + g))
        if not len(m): continue
        d = best.setdefault(lab, np.full(len(P), 9., F))
        d[m] = np.minimum(d[m], p(x[m], y[m], z[m]))
    names = list(best); return names, np.stack([best[n] for n in names], 1)

def cavity(P):
    """True on the surface of the mouth cavity."""
    x, y, z = P[:, 0].astype(F), P[:, 1].astype(F), np.abs(P[:, 2]).astype(F)
    o = np.zeros(len(P), bool)
    for op, to, p, k, _ in STEPS:
        if op == 'sub' and isinstance(p, Loft): o |= p(x, y, z) < .0035
    return o & (x > 3.5) & (x < 4.33)

# ------------------------------------------------------------------ warp: gives small parts more triangles
_gx = np.linspace(-8, 5, 4001)
_sx = np.interp(_gx, [-8, -6, 2.6, 3.25, 5], [1.25, 1.0, 1.0, 2.75, 2.9])
_wx = np.r_[0, np.cumsum((_sx[1:] + _sx[:-1]) / 2 * np.diff(_gx))]
def warp(P):
    s = np.interp(P[:, 0], _gx, _sx); return np.stack([np.interp(P[:, 0], _gx, _wx), .4 + (P[:, 1] - .4) * s, P[:, 2] * s], 1)
def unwarp(Q):
    x = np.interp(Q[:, 0], _wx, _gx); s = np.interp(x, _gx, _sx); return np.stack([x, .4 + (Q[:, 1] - .4) / s, Q[:, 2] / s], 1)

def b_mesh(P, T):
    import bpy
    me = bpy.data.meshes.new('m'); me.vertices.add(len(P)); me.vertices.foreach_set('co', P.astype('f').ravel())
    me.loops.add(len(T) * 3); me.loops.foreach_set('vertex_index', np.ascontiguousarray(T).astype('i').ravel())
    me.polygons.add(len(T)); me.polygons.foreach_set('loop_start', np.arange(len(T), dtype='i') * 3); me.update()
    o = bpy.data.objects.new('m', me); bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o; o.select_set(True); return o

def read(me):
    P = np.empty(len(me.vertices) * 3, 'f'); me.vertices.foreach_get('co', P)
    T = np.empty(len(me.loops), 'i'); me.loops.foreach_get('vertex_index', T); return P.reshape(-1, 3).astype(float), T.reshape(-1, 3)

def graph(P, T):
    import scipy.sparse as sp
    E = np.r_[T[:, :2], T[:, 1:], T[:, [2, 0]]]; E = np.unique(np.sort(E, 1), axis=0)
    return E, sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (len(P),) * 2)

def keep_big(P, T, least=400):
    from scipy.sparse.csgraph import connected_components
    _, g = graph(P, T); n, c = connected_components(g, False); big = np.bincount(c) >= least
    T = T[big[c[T[:, 0]]]]; u, inv = np.unique(T, return_inverse=True); return P[u], inv.reshape(-1, 3)

def project(P, it=4, detail=True):
    P = P.copy(); mid = P[:, 2] < 1e-4
    for _ in range(it):
        g = gradient(P, .002, detail); l = np.maximum((g * g).sum(1), .2)
        st = (sdf(P, detail) / l)[:, None] * g; n = np.linalg.norm(st, axis=1, keepdims=True)
        P -= st * np.minimum(1, .012 / np.maximum(n, 1e-9)); P[mid, 2] = 0; P[:, 2] = np.maximum(P[:, 2], 0)
    return P

BONES = list(rig.bones().keys()); BI = {n: i for i, n in enumerate(BONES)}
AX = [b for b in rig._C if not b.endswith('_R') and b not in ('head', 'jaw')]

def axis_weights(x):
    """Smooth blend between spine bones from the position along the body."""
    c = np.array([(rig._C[b][1][0] + rig._C[b][2][0]) / 2 for b in AX]); o = np.argsort(c); c = c[o]
    W = np.zeros((len(x), len(BONES))); i = np.clip(np.searchsorted(c, x) - 1, 0, len(c) - 2)
    t = np.clip((x - c[i]) / (c[i + 1] - c[i]), 0, 1); t = t * t * (3 - 2 * t); r = np.arange(len(x)); ids = np.array([BI[AX[j]] for j in o])
    np.add.at(W, (r, ids[i]), 1 - t); np.add.at(W, (r, ids[i + 1]), t); return W

SIGMA = dict(axis=.11, head=.035, jaw=.030, thigh_R=.13, shin_R=.07, foot_R=.045, uparm_R=.11, loarm_R=.06, hand_R=.04, whum_R=.13, wfore_R=.07, whand_R=.04, wthumb_R=.03)

def skin_weights(P, T, lab):
    """Start from one bone per vertex and let the weights diffuse across the surface."""
    import scipy.sparse as sp; from scipy.sparse.linalg import splu
    W = np.zeros((len(P), len(BONES))); ax = lab == 'axis'; W[ax] = axis_weights(P[ax, 0])
    for l in np.unique(lab[~ax]): W[lab == l, BI[l]] = 1
    E, _ = graph(P, T); ln = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    sg = np.array([SIGMA.get(l, .02) for l in lab]); s2 = np.minimum(sg[E[:, 0]], sg[E[:, 1]]) * np.maximum(sg[E[:, 0]], sg[E[:, 1]])
    c = s2 / np.maximum(ln, .004) ** 2 * .66
    A = sp.coo_matrix((c, (E[:, 0], E[:, 1])), (len(P),) * 2); A = A + A.T
    return np.maximum(splu((sp.eye(len(P)) + sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsc()).solve(W), 0)

def top4(W):
    j = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, j, 1); w[w < .01] = 0; w /= w.sum(1, keepdims=True); j[w == 0] = 0
    return j.astype(np.uint16), w.astype(F)

MIRROR = np.array([BI[n[:-2] + ('_L' if n.endswith('_R') else '_R')] if n[-2:] in ('_R', '_L') else i for i, n in enumerate(BONES)])
def mirror(d):
    n = len(d['pos']); s = np.array([1, 1, -1], F); o = {}
    for k, v in d.items():
        if k == 'tri': o[k] = np.r_[v, v[:, ::-1] + n]
        elif k in ('pos', 'nrm'): o[k] = np.r_[v, v * s]
        elif k == 'joints': o[k] = np.r_[v, MIRROR[v].astype(np.uint16)]
        else: o[k] = np.r_[v, v]
    return o
def save(name, d):
    os.makedirs(OUT, exist_ok=True)
    np.savez(f'{OUT}/{name}.npz', **{k: np.asarray(v, np.uint32 if k == 'tri' else np.uint16 if k == 'joints' else np.uint8 if k == 'kind' else F) for k, v in d.items()})
    print(name, len(d['pos']), 'verts', len(d['tri']), 'tris', flush=True)

# ------------------------------------------------------------------ swept parts
def sweep(P, R, sides, up=(0, 1, 0), squash=1., cap=True):
    """Tube along P. Returns pos, nrm, uv, tri with a duplicated seam column."""
    P = np.asarray(P, float); n = len(P); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.empty_like(P); u = V(*up)
    for i in range(n):
        u = u - T[i] * (u @ T[i]); u /= np.linalg.norm(u); N[i] = u
    B = np.cross(T, N); a = np.linspace(0, 2 * np.pi, sides + 1); a[-1] = 0; c, s = np.cos(a), np.sin(a)
    R = np.asarray(R, float); dR = np.gradient(R) / np.maximum(np.linalg.norm(np.gradient(P, axis=0), axis=1), 1e-6)
    pos = P[:, None] + R[:, None, None] * (c[None, :, None] * N[:, None] + squash * s[None, :, None] * B[:, None])
    nr = c[None, :, None] * N[:, None] + s[None, :, None] / squash * B[:, None] - dR[:, None, None] * T[:, None]
    nr /= np.linalg.norm(nr, axis=2, keepdims=True)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; L /= L[-1]
    uv = np.stack(np.broadcast_arrays(L[:, None], np.linspace(0, 1, sides + 1)[None]), 2)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing='ij'); q = (i * (sides + 1) + j).ravel(); w = sides + 1
    tri = np.r_[np.stack([q, q + 1, q + w], 1), np.stack([q + 1, q + w + 1, q + w], 1)]
    pos, nr, uv = pos.reshape(-1, 3), nr.reshape(-1, 3), uv.reshape(-1, 2)
    f = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    if (f * nr[tri[:, 0]]).sum() < 0: tri = tri[:, ::-1]
    return pos, nr, uv, tri

def join(parts):
    o = {k: [] for k in parts[0]}; n = 0
    for p in parts:
        for k, v in p.items(): o[k].append(v + n if k == 'tri' else v)
        n += len(p['pos'])
    return {k: np.concatenate(v) for k, v in o.items()}

def spike(pts, r0, r1, kind, bone, sides=8, rings=9, rough=0., squash=1., rng=None, w=None, power=.8):
    from scipy.interpolate import CubicSpline
    P = np.array(pts, float); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, 1, rings)
    C = CubicSpline(u / u[-1], P)(t) if len(P) > 2 else P[0] + (P[1] - P[0]) * t[:, None]
    r = r1 + (r0 - r1) * (1 - t) ** power
    if rough: r = r * (1 + rough * (np.sin(t * rings * 1.9) * .6 + (rng or np.random.default_rng(1)).normal(0, .5, rings)) * (1 - t))
    pos, nr, uv, tri = sweep(C, r, sides, squash=squash)
    n = len(pos); J = np.zeros((n, 4), int); Wt = np.zeros((n, 4)); Wt[:, 0] = 1
    if w is None: J[:, 0] = BI[bone]
    else: J[:], Wt[:] = w
    return dict(pos=pos, nrm=nr, uv=uv, tri=tri, joints=J, weights=Wt, kind=np.full(n, kind))

def surface_y(x, z):
    """Height of the back at (x, z)."""
    x, z = np.atleast_1d(x).astype(float), np.atleast_1d(z).astype(float); y = np.full(len(x), .9); 
    for _ in range(60): y -= np.maximum(sdf(np.stack([x, y, z], 1), False), 0) * .8
    return y

def keratin(body):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(7); R = []; M = []   # R gets mirrored, M sits on the midline
    h = lambda pts, r, rings=10, sides=9, bone='head', rough=.05: R.append(spike(pts, r, .0025, 0, bone, sides, rings, rough, rng=rng))
    R.append(spike([(3.43, .595, .118), (3.24, .690, .172), (2.98, .772, .252), (2.70, .792, .300), (2.44, .742, .292), (2.27, .662, .245)], .070, .003, 0, 'head', 16, 44, .030, .88, rng, power=.72))
    h([(3.38, .505, .180), (3.20, .535, .255), (3.02, .535, .300), (2.90, .505, .305)], .034, 16, 10)
    h([(3.58, .612, .176), (3.50, .668, .206), (3.43, .692, .222)], .019, 8)
    h([(3.49, .610, .172), (3.41, .655, .205), (3.345, .665, .225)], .015, 8)
    h([(3.38, .395, .200), (3.24, .385, .262), (3.13, .355, .290)], .026, 10)
    h([(3.42, .215, .190), (3.28, .165, .240), (3.18, .120, .255)], .025, 10, bone='jaw')
    h([(3.52, .165, .172), (3.43, .115, .205), (3.36, .085, .212)], .017, 8, bone='jaw')
    h([(3.63, .140, .145), (3.57, .095, .165)], .012, 6, bone='jaw')
    h([(4.14, .115, .055), (4.085, .062, .066), (4.04, .040, .068)], .013, 7, bone='jaw')
    h([(4.02, .125, .060), (3.98, .082, .070)], .009, 6, bone='jaw')
    # teeth: crocodile pattern, a few long ones among many small ones
    lx = np.array([3.50, 3.62, 3.74, 3.86, 3.98, 4.10, 4.21, 4.31, 4.368]); lz = np.array([.208, .203, .174, .148, .132, .123, .121, .110, .070])
    tx = np.array([3.67, 3.725, 3.785, 3.85, 3.905, 3.955, 4.01, 4.07, 4.12, 4.17, 4.225, 4.285, 4.335, 4.368]); big = [.42, .5, .62, .95, .7, .5, .66, 1.25, .8, .5, .72, 1.4, .95, .7]
    for x, q in zip(tx, big):
        x += rng.normal(0, .006); z = np.interp(x, lx, lz) - .024; L = .078 * q * rng.uniform(.85, 1.15); r = .0158 * (.5 + .5 * q)
        R.append(spike([(x, .322, z), (x + .004, .292 - L * .45, z + .006), (x - L * .22, .292 - L, z - .004)], r, .0015, 2, 'head', 7, 6, power=.62))
    jx = np.array([3.56, 3.70, 3.88, 4.04, 4.16, 4.25, 4.305]); jz = np.array([.186, .160, .131, .113, .104, .092, .060])
    for x, q in zip([3.755, 3.82, 3.88, 3.93, 3.985, 4.04, 4.095, 4.145, 4.20, 4.255, 4.295], [.5, .6, .9, .6, .7, .95, .6, .75, 1.35, 1.0, .7]):
        x += rng.normal(0, .006); z = np.interp(x, jx, jz) - .020; y = jawline(x); L = .066 * q * rng.uniform(.85, 1.15); r = .0145 * (.5 + .5 * q)
        R.append(spike([(x, y - .018, z), (x + .010, y + .012 + L * .45, z + .003), (x + .008 - L * .18, y + .012 + L, z - .006)], r, .0015, 2, 'jaw', 7, 6, power=.62))
    # claws
    for pre, L, r in (('htoe', .21, .036), ('ftoe', .165, .029)):
        for i in range(3):
            n = f'{pre}{i + 1}_R'; _, a, b_ = rig._C[n]; d = V(*b_) - V(*a); d[1] = 0; d /= np.linalg.norm(d); b_ = V(*b_); l = L * (1.1 if i == 1 else 1)
            R.append(spike([b_ - d * .035 + V(0, .012, 0), b_ + d * l * .45 + V(0, .018, 0), b_ + d * l * .95 - V(0, .065, 0)], r, .002, 1, n, 9, 10, squash=.72, power=.6))
    for n, a, b_, c, r in (('foot_R', (-1.17, -1.975, .447), (-1.24, -2.02, .435), (-1.29, -2.09, .43), .022), ('hand_R', (.865, -1.79, .378), (.875, -1.845, .345), (.93, -1.90, .33), .019),
                           ('wthumb_R', (1.43, .505, 3.295), (1.58, .505, 3.345), (1.69, .40, 3.37), .031)):
        R.append(spike([a, b_, c], r, .002, 1, n, 9, 10, squash=.75, power=.6))
    # dorsal scutes, irregular, biggest over the shoulders
    tree = cKDTree(body['pos']); xs = []; x = 3.12
    hgt = lambda x: np.interp(x, [-6.7, -5, -3, -1.2, .2, .9, 1.6, 2.6, 3.15], [.018, .036, .060, .080, .100, .112, .088, .062, .040])
    while x > -6.7:
        H = hgt(x) * rng.uniform(.68, 1.22); xs.append((x, H)); x -= H * rng.uniform(1.5, 2.1) + .012
    def scute(x, z, H, lean, out):
        y = float(surface_y(x, z)[0]); w = H * rng.uniform(1.0, 1.3)
        a = V(x, y - .022, z); t = V(x - H * lean, y + H, z + H * out)
        t_ = np.array([0, .25, .5, .75, 1.]); C = a + (t - a) * t_[:, None] + V(H * .16, 0, 0) * (4 * t_ * (1 - t_))[:, None]
        r = w * np.array([1, .80, .55, .28, .02]); m = 10; ang = np.linspace(0, 2 * np.pi, m + 1); ang[-1] = 0
        sh = np.stack([np.cos(ang), 0 * ang, .30 * np.sin(ang)], 1); pos = (C[:, None] + r[:, None, None] * sh[None]).reshape(-1, 3)
        nr = np.stack([np.cos(ang) * .30, 0 * ang + .25, np.sin(ang)], 1); nr /= np.linalg.norm(nr, axis=1, keepdims=True); nr = np.tile(nr, (5, 1))
        uv = np.stack([np.repeat(t_, m + 1), np.tile(np.linspace(0, 1, m + 1), 5)], 1)
        i, j = np.meshgrid(np.arange(4), np.arange(m), indexing='ij'); q = (i * (m + 1) + j).ravel()
        tri = np.r_[np.stack([q, q + 1, q + m + 1], 1), np.stack([q + 1, q + m + 2, q + m + 1], 1)]
        f = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
        if (f * nr[tri[:, 0]]).sum() < 0: tri = tri[:, ::-1]
        k = tree.query([x, y, z])[1]; n = len(pos)
        return dict(pos=pos, nrm=nr, uv=uv, tri=tri, joints=np.tile(body['joints'][k], (n, 1)), weights=np.tile(body['weights'][k], (n, 1)), kind=np.full(n, 3))
    for x, H in xs: M.append(scute(x, 0, H, rng.uniform(.9, 1.3), 0))
    for x, H in xs[2:-14]:
        if rng.random() < .86: R.append(scute(x + rng.normal(0, .02) - .05, .055 + H * .42 + rng.normal(0, .008), H * rng.uniform(.45, .65), 1.1, .3))
    R = [q for q in R if q['pos'][:, 1].min() > -2.5]   # where the tail is too thin the side scutes miss it; drop them
    return join([mirror(join(R)), join(M)])

def vertex_normals(P, T):
    """Normals from the field and from the triangles."""
    N = gradient(P, .006); N[P[:, 2] == 0, 2] = 0; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    Fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); G = np.zeros_like(P)
    for i in range(3): np.add.at(G, T[:, i], Fn)
    return N, G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)

def build():
    import bpy
    from scipy.sparse.csgraph import connected_components
    import scipy.sparse as sp
    t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
    P, T = keep_big(*grid_mesh(1.0)); say('sculpt', len(P), len(T))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    o = b_mesh(warp(P), T); m = o.modifiers.new('d', 'DECIMATE'); m.ratio = 24500 / len(T); m.use_collapse_triangulate = True
    g = o.vertex_groups.new(name='w'); e = np.linalg.norm(P - V(*EYE), axis=1); idx = np.arange(len(P)); near = (e < .085) | (np.linalg.norm(P - V(4.31, .437, .10), axis=1) < .045)
    g.add(idx[near].tolist(), .10, 'REPLACE'); g.add(idx[~near].tolist(), 1., 'REPLACE'); m.vertex_group = 'w'; m.vertex_group_factor = 1
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); P, T = read(me); P = unwarp(P); say('decimated', len(P), len(T))
    P[P[:, 2] < .0012, 2] = 0; P = project(P)
    a = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1); T = T[a > 1e-9]
    P, T = keep_big(P, T, 100)
    # relax the few spots where a deep crease left folded triangles
    for _ in range(6):
        N, G = vertex_normals(P, T); bad = (N * G).sum(1) < .75; bad[P[:, 2] == 0] = False
        if not bad.any(): break
        E, _ = graph(P, T); S, c = np.zeros_like(P), np.zeros(len(P))
        for i, j in ((0, 1), (1, 0)): np.add.at(S, E[:, i], P[E[:, j]]); np.add.at(c, E[:, i], 1)
        P[bad] = (S / c[:, None])[bad]
    print('creases left', int(bad.sum()))
    C = P[T].mean(1); hid = np.linalg.norm(C - V(*EYE), axis=1) < EYE_R + .0025; print('tris near eye', int((np.linalg.norm(C - V(*EYE), axis=1) < .1).sum()))
    T = T[~hid]; u, inv = np.unique(T, return_inverse=True); P, T = P[u], inv.reshape(-1, 3); say('projected')
    # labels
    names, D = label_distances(P); lab = np.array(names)[D.argmin(1)]; W = skin_weights(P, T, lab); say('weights')
    C = P[T].mean(1); _, D = label_distances(C); fl = np.array(names)[D.argmin(1)]; cav = cavity(C)
    isl = fl.astype('U16'); x = C[:, 0]; A = fl == 'axis'
    isl[A] = np.select([x[A] < -3.7, x[A] < -1.55, x[A] < 1.15], ['tailB', 'tailA', 'torso'], 'neck')
    for l in np.unique(fl):
        if l in ('axis', 'head', 'jaw'): continue
        _, h, t = rig._C[l]; h, t = V(*h), V(*t); m = fl == l; d = (t - h) / np.linalg.norm(t - h)
        ax = h + d * ((C[m] - h) @ d)[:, None]; n = V(0, 1, 0) if l[0] == 'w' or 'toe' in l else V(0, 0, 1)
        isl[m] = np.where((C[m] - ax) @ n > 0, l + '+', l + '-')
    isl[cav] = 'cavity'
    # tidy ragged borders, then absorb crumbs
    E = np.sort(np.r_[T[:, :2], T[:, 1:], T[:, [2, 0]]], 1); fi = np.tile(np.arange(len(T)), 3); ky = E[:, 0].astype(np.int64) * len(P) + E[:, 1]; od = np.argsort(ky, kind='stable')
    sm = np.flatnonzero(ky[od][1:] == ky[od][:-1]); f1, f2 = fi[od][sm], fi[od][sm + 1]
    nm, iv = np.unique(isl, return_inverse=True); ci = list(nm).index('cavity')
    Adj = sp.coo_matrix((np.ones(len(f1)), (f1, f2)), (len(T),) * 2).tocsr(); Adj = Adj + Adj.T
    def vote(iv, selfw): 
        H = np.zeros((len(T), len(nm))); H[np.arange(len(T)), iv] = 1; return (Adj @ H + selfw * H).argmax(1)
    for _ in range(6): nv = vote(iv, .9); keep = (iv == ci) | (nv == ci); iv = np.where(keep, iv, nv)
    for _ in range(40):
        same = iv[f1] == iv[f2]; _, cc = connected_components(sp.coo_matrix((np.ones(same.sum()), (f1[same], f2[same])), (len(T),) * 2), False)
        small = np.bincount(cc)[cc] < 45
        if not small.any(): break
        H = np.zeros((len(T), len(nm))); H[np.arange(len(T)), iv] = ~small; nv = (Adj @ H); ok = small & (nv.max(1) > 0); iv = np.where(ok, nv.argmax(1), iv)
    isl = nm[iv]; cav = isl == 'cavity'; say('islands', len(np.unique(cc)))
    # wing fingers join the same atlas
    Ps, Ts, Ws, Is, off_ = [P], [T], [W], [isl], len(P)
    for f in range(4):
        fp, fr, fu = finger_path(f); pos, nr, uv, tri = sweep(fp, fr, 9); col = 10; n = len(fp)
        q = np.arange(n * col).reshape(n, col); mp = q.copy(); mp[:, -1] = q[:, 0]; tri = mp.ravel()[tri]
        w = np.zeros((n, len(BONES))); b3 = [BI[f'wf{f + 1}{j}_R'] for j in 'abc']
        from rig import _C
        Lk = np.cumsum([0] + [np.linalg.norm(V(*_C[f'wf{f + 1}{j}_R'][2]) - V(*_C[f'wf{f + 1}{j}_R'][1])) for j in 'abc']); Lk /= Lk[-1]
        k1, k2 = ss(fu, Lk[1] - .035, Lk[1] + .035), ss(fu, Lk[2] - .03, Lk[2] + .03); hb = 1 - ss(fu, -.01, .035)
        w[:, b3[0]] = (1 - k1) * (1 - hb); w[:, b3[1]] = k1 * (1 - k2); w[:, b3[2]] = k2; w[:, BI['whand_R']] = hb
        ring = np.repeat(np.arange(n), col); rr = ring[tri].min(1)
        Ps.append(pos); Ts.append(tri + off_); Ws.append(w[ring]); off_ += len(pos)
        half = np.tile(np.tile(np.arange(9), n - 1) > 4, 2)
        Is.append(np.array([f'f{f}{r // 14}{"ab"[int(h)]}' for r, h in zip(rr, half)]))
    P, T, W, isl = np.concatenate(Ps), np.concatenate(Ts), np.concatenate(Ws), np.concatenate(Is)
    used, inv = np.unique(T, return_inverse=True); P, W, T = P[used], W[used], inv.reshape(-1, 3)
    # unwrap
    bpy.ops.wm.read_factory_settings(use_empty=True); o = b_mesh(P, T); me = o.data
    nm, iv = np.unique(isl, return_inverse=True); le = np.empty(len(T) * 3, 'i'); me.loops.foreach_get('edge_index', le)
    lo = np.full(len(me.edges), 1 << 30); hi = np.full(len(me.edges), -1); np.minimum.at(lo, le, np.repeat(iv, 3)); np.maximum.at(hi, le, np.repeat(iv, 3))
    me.attributes.new('uv_seam', 'BOOLEAN', 'EDGE').data.foreach_set('value', lo != hi)
    me.uv_layers.new(name='UVMap'); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.unwrap(method='ANGLE_BASED', fill_holes=True, margin=.002); bpy.ops.object.mode_set(mode='OBJECT')
    UV = np.empty(len(T) * 6, 'f'); me.uv_layers[0].uv.foreach_get('vector', UV); UV = UV.reshape(-1, 3, 2).astype(float); say('unwrapped')
    # one texel density, with more for the parts seen close up
    a3 = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1); e1, e2 = UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]
    a2 = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    E = np.sort(np.r_[T[:, :2], T[:, 1:], T[:, [2, 0]]], 1); fi = np.tile(np.arange(len(T)), 3); ky = E[:, 0].astype(np.int64) * len(P) + E[:, 1]; od = np.argsort(ky, kind='stable')
    sm = np.flatnonzero(ky[od][1:] == ky[od][:-1]); f1, f2 = fi[od][sm], fi[od][sm + 1]; same = iv[f1] == iv[f2]
    nc, cc = connected_components(sp.coo_matrix((np.ones(same.sum()), (f1[same], f2[same])), (len(T),) * 2), False)
    dens = lambda n: dict(head=3.6, jaw=3.3, cavity=.02, neck=1.25, tailB=.9).get(n, 1.5 if 'toe' in n else 1.2 if n[:4] in ('foot', 'hand') else .85 if n[0] == 'f' and n[1].isdigit() else 1.)
    for c in range(nc):
        m = cc == c; k = np.sqrt(a3[m].sum() / max(a2[m].sum(), 1e-12)) * dens(nm[iv[m][0]]); q = UV[m]; UV[m] = (q - q.reshape(-1, 2).mean(0)) * k * .05
    me.uv_layers[0].uv.foreach_set('vector', UV.astype('f').ravel()); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method='FRACTION', margin=.0035, shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT')
    u = np.empty(len(T) * 6, 'f'); me.uv_layers[0].uv.foreach_get('vector', u); UV = u.reshape(-1, 3, 2)
    e1, e2 = UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]; a2 = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2; hd = np.isin(isl, ['head', 'jaw'])
    say(f'packed: fill {a2.sum():.2f}, head share {a2[hd].sum() / a2.sum():.2f}, islands {nc}')
    # normals come from the field itself, slightly softened
    N, G = vertex_normals(P, T)
    bad = (G * N).sum(1) < .8; N[bad] = G[bad]
    J4, W4 = top4(W)
    def part(m):
        t, q = T[m].ravel(), UV[m].reshape(-1, 2); key = np.c_[t, np.round(q * 65536)]; _, i, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        return dict(pos=P[t[i]], nrm=N[t[i]], uv=q[i], tri=inv.reshape(-1, 3), joints=J4[t[i]], weights=W4[t[i]])
    cav = isl == 'cavity'; body = mirror(part(~cav)); save('body', body)
    # mouth: cavity lining plus a tongue
    mo = part(cav); mo['uv'] = np.c_[(mo['pos'][:, 0] - 3.45) * .5, .25 + mo['pos'][:, 2] * 1.5]
    tx = np.array([3.50, 3.62, 3.78, 3.94, 4.08, 4.17]); tp = np.stack([tx, jawline(tx) + np.array([-.018, .012, .018, .010, .012, .026]), 0 * tx], 1)
    tg = spike(tp, 1, 1, 0, 'jaw', 14, 22); t = np.linspace(0, 1, 22); hw = np.interp(t, [0, .2, .7, .92, 1], [.070, .078, .050, .026, .002])
    from scipy.interpolate import CubicSpline
    cp = CubicSpline(np.linspace(0, 1, 6), tp)(t); ang = np.linspace(0, 2 * np.pi, 15); cs, sn = np.cos(ang), np.sin(ang)
    prof = cs * .34 - .16 * np.exp(-(sn / .22) ** 2) * (cs > 0)
    tg['pos'] = np.stack([np.repeat(cp[:, 0], 15), (cp[:, 1, None] + hw[:, None] * prof).ravel(), (hw[:, None] * sn).ravel()], 1); tg['nrm'] = np.stack([0 * sn, cs, sn * .5], 1)[None].repeat(22, 0).reshape(-1, 3)
    tg['nrm'] /= np.linalg.norm(tg['nrm'], axis=1, keepdims=True); f = np.cross(tg['pos'][tg['tri'][:, 1]] - tg['pos'][tg['tri'][:, 0]], tg['pos'][tg['tri'][:, 2]] - tg['pos'][tg['tri'][:, 0]])
    if (f * tg['nrm'][tg['tri'][:, 0]]).sum() < 0: tg['tri'] = tg['tri'][:, ::-1]
    tg['uv'] = np.c_[tg['uv'][:, 0], .6 + .4 * tg['uv'][:, 1]]; tg['part'] = np.ones(len(tg['pos'])); tg.pop('kind'); mo = mirror(mo); mo['part'] = np.zeros(len(mo['pos'])); save('mouth', join([mo, tg]))
    save('keratin', keratin(body))
    # eyes
    look = V(.30, .05, .95); look /= np.linalg.norm(look); a, b_ = np.meshgrid(np.linspace(0, np.pi * .62, 17), np.linspace(0, 2 * np.pi, 29), indexing='ij')
    e1 = np.cross((0, 1, 0), look); e1 /= np.linalg.norm(e1); e2 = np.cross(look, e1)
    n = np.cos(a)[..., None] * look + np.sin(a)[..., None] * (np.cos(b_)[..., None] * e1 + np.sin(b_)[..., None] * e2); n = n.reshape(-1, 3)
    uv = np.stack([.5 + a / np.pi * np.cos(b_) * .8, .5 + a / np.pi * np.sin(b_) * .8], 2).reshape(-1, 2); i, j = np.meshgrid(np.arange(16), np.arange(28), indexing='ij'); q = (i * 29 + j).ravel()
    tri = np.r_[np.stack([q, q + 29, q + 1], 1), np.stack([q + 1, q + 29, q + 30], 1)]; J = np.zeros((len(n), 4), int); J[:, 0] = BI['head']; w = np.zeros((len(n), 4)); w[:, 0] = 1
    save('eyes', mirror(dict(pos=V(*EYE) + n * EYE_R, nrm=n, uv=uv, tri=tri, joints=J, weights=w)))
    json.dump(dict(eye_R=EYE, eye_L=(EYE[0], EYE[1], -EYE[2]), eye_radius=EYE_R, eye_look_R=look.tolist(), mouth=(4.05, .24, 0), mouth_dir=(.985, -.17, 0), jaw_hinge=HINGE, jaw_close_degrees=7.5, nostril_R=(4.318, .434, .108)), open(f'{OUT}/meta.json', 'w'))
    say('done')

if __name__ == '__main__' and sys.argv[1:] == ['build']: build()
