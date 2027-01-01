"""Shared skeleton of the dragon (bind pose).

Axes match three.js / glTF: +X forward (head), +Y up, +Z the dragon's right.
Only the right half is listed; `bones()` mirrors every *_R bone to *_L (z -> -z).
One unit is roughly one metre. Nose to tail is about 11.4 units, wingspan about 16.
"""
import json, sys

# name: (parent, head xyz, tail xyz)
_C = {}
def b(name, parent, head, tail): _C[name] = (parent, head, tail)

# --- axial skeleton
b('hips',   None,     (-1.15, .02, 0), (-.60, .06, 0))
b('spine1', 'hips',   (-.60, .06, 0),  (.00, .06, 0))
b('spine2', 'spine1', (.00, .06, 0),   (.60, .02, 0))
b('chest',  'spine2', (.60, .02, 0),   (1.15, .08, 0))
NECK = [(1.15, .08), (1.60, .17), (2.05, .25), (2.50, .32), (2.92, .38), (3.30, .42)]
for i in range(5):
    b(f'neck{i+1}', 'chest' if i == 0 else f'neck{i}', (*NECK[i], 0), (*NECK[i+1], 0))
b('head', 'neck5', (3.30, .42, 0), (4.35, .30, 0))
b('jaw',  'head',  (3.44, .30, 0), (4.28, .14, 0))     # bind pose: mouth open about 12 degrees
TAIL_X = [-1.15, -1.65, -2.15, -2.65, -3.15, -3.65, -4.15, -4.65, -5.15, -5.65, -6.15, -6.60, -7.05]
TAIL_Y = [.02, .03, .03, .02, .01, 0, 0, 0, 0, 0, 0, 0, 0]
for i in range(12):
    b(f'tail{i+1}', 'hips' if i == 0 else f'tail{i}', (TAIL_X[i], TAIL_Y[i], 0), (TAIL_X[i+1], TAIL_Y[i+1], 0))

# --- hind leg (digitigrade: thigh, shin, long metatarsal, toes)
b('thigh_R', 'hips',    (-1.05, -.12, .34), (-.55, -.84, .54))
b('shin_R',  'thigh_R', (-.55, -.84, .54),  (-1.18, -1.42, .52))
b('foot_R',  'shin_R',  (-1.18, -1.42, .52), (-.98, -1.92, .54))
for i, (dx, dz) in enumerate([(.42, -.20), (.52, 0), (.42, .20)]):
    b(f'htoe{i+1}_R', 'foot_R', (-.98, -1.92, .54 + dz * .35), (-.98 + dx, -2.04, .54 + dz))
# --- foreleg
b('uparm_R', 'chest',   (.86, -.32, .36), (.44, -.92, .52))
b('loarm_R', 'uparm_R', (.44, -.92, .52), (.80, -1.48, .50))
b('hand_R',  'loarm_R', (.80, -1.48, .50), (.95, -1.72, .51))
for i, (dx, dz) in enumerate([(.30, -.17), (.37, 0), (.30, .17)]):
    b(f'ftoe{i+1}_R', 'hand_R', (.95, -1.72, .51 + dz * .35), (.95 + dx, -1.84, .51 + dz))

# --- wing: humerus, forearm, wrist, thumb, four long fingers of three phalanges
SHO, ELB, WRI = (.55, .40, .34), (.02, .50, 1.55), (1.05, .52, 3.15)
b('wshoulder_R', 'chest', (.62, .20, .12), SHO)
b('whum_R', 'wshoulder_R', SHO, ELB)
b('wfore_R', 'whum_R', ELB, WRI)
b('whand_R', 'wfore_R', WRI, (1.10, .52, 3.35))
b('wthumb_R', 'whand_R', WRI, (1.45, .50, 3.30))
WTIPS = [(.10, .50, 8.20), (-1.75, .48, 7.10), (-2.95, .46, 5.25), (-3.05, .44, 3.20)]
# mid joints bow slightly forward/outward so the fingers arc like a bat's
WBOW = [(.34, .30), (.22, .26), (.10, .22), (-.02, .16)]
WKN = [(1.08, .52, 3.32), (1.00, .52, 3.30), (.92, .52, 3.24), (.86, .52, 3.16)]
for f in range(4):
    a, t, bow = WKN[f], WTIPS[f], WBOW[f]
    def at(s):
        k = 4 * s * (1 - s)
        return tuple(round(a[c] + (t[c] - a[c]) * s + (bow[0] * k if c == 0 else bow[1] * k if c == 2 else 0), 4) for c in range(3))
    pts = [a, at(.38), at(.72), t]
    for j in range(3):
        b(f'wf{f+1}{"abc"[j]}_R', 'whand_R' if j == 0 else f'wf{f+1}{"abc"[j-1]}_R', pts[j], pts[j+1])

# membrane attachments on the body (right side)
FLANK = [(.62, .30, .40), (.10, .22, .50), (-.50, .14, .44), (-1.10, .06, .38), (-1.75, .04, .26)]
LEAD_NECK = (1.35, .22, .26)   # front membrane (propatagium) root, runs to the wrist

def bones():
    out = {}
    for n, (p, h, t) in _C.items():
        out[n] = (p, h, t)
    for n, (p, h, t) in list(_C.items()):
        if n.endswith('_R'):
            pl = p[:-2] + '_L' if p and p.endswith('_R') else p
            out[n[:-2] + '_L'] = (pl, (h[0], h[1], -h[2]), (t[0], t[1], -t[2]))
    return out

if __name__ == '__main__':
    json.dump({n: {'parent': p, 'head': h, 'tail': t} for n, (p, h, t) in bones().items()}, sys.stdout)
