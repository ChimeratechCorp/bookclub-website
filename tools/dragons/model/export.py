"""Pack the sculpted meshes into one skinned GLB and the textures into WebP.

usage: python export.py <npz dir> <site dragon/ dir>
Bones have translation-only bind transforms. Textures stay outside the GLB so
phones can fetch a smaller set. Compress the GLB afterwards (see build.sh).
"""
import json, os, struct, sys
import numpy as np
from PIL import Image, ImageEnhance
from scipy.ndimage import binary_fill_holes
import rig

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
B = rig.bones(); names = list(B)
blob = bytearray(); views = []; accs = []

def acc(a, ctype, kind, target=None, minmax=False):
    a = np.ascontiguousarray(a)
    while len(blob) % 4: blob.append(0)
    views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': a.nbytes, **({'target': target} if target else {})})
    blob.extend(a.tobytes())
    d = {'bufferView': len(views) - 1, 'componentType': ctype, 'count': len(a), 'type': kind}
    if minmax: d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
    accs.append(d); return len(accs) - 1

nodes = []
for n, (p, h, t) in B.items():
    o = np.array(h) - (np.array(B[p][1]) if p else 0)
    nodes.append({'name': n, 'translation': [round(float(x), 5) for x in o]})
for i, n in enumerate(names):
    kids = [names.index(k) for k in names if B[k][0] == n]
    if kids: nodes[i]['children'] = kids
ibm = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
for i, n in enumerate(names): ibm[i, 3, :3] = -np.array(B[n][1])   # column-major
skin = {'joints': list(range(len(names))), 'skeleton': names.index('hips'),
        'inverseBindMatrices': acc(ibm.reshape(-1, 16), 5126, 'MAT4')}

meshes = []; mats = []; top = [names.index('hips')]
for name in ['body', 'keratin', 'mouth', 'eyes', 'membrane']:
    z = np.load(f'{src}/{name}.npz')
    f32 = lambda k: z[k].astype(np.float32)
    w = f32('weights'); w /= np.maximum(w.sum(1, keepdims=True), 1e-8)
    uv = f32('uv').copy()
    if name == 'keratin':   # horn and claws use the strip v 0-.75 of their texture, teeth .78-1
        tooth = z['kind'].reshape(-1) == 2; v = np.clip(uv[:, 1], 0, 1)
        uv[:, 1] = np.where(tooth, .79 + .2 * v, .01 + .73 * v)
    at = {'POSITION': acc(f32('pos'), 5126, 'VEC3', 34962, True), 'NORMAL': acc(f32('nrm'), 5126, 'VEC3', 34962),
          'TEXCOORD_0': acc(uv, 5126, 'VEC2', 34962),
          'JOINTS_0': acc(np.where(w > 0, z['joints'], 0).astype(np.uint16), 5123, 'VEC4', 34962),
          'WEIGHTS_0': acc(w, 5126, 'VEC4', 34962)}
    if name == 'membrane':
        at['_BILLOW'] = acc(f32('billow').reshape(-1), 5126, 'SCALAR', 34962)
        at['_EDGE'] = acc(f32('edge').reshape(-1), 5126, 'SCALAR', 34962)
        at['_BGRAD'] = acc(f32('bgrad'), 5126, 'VEC3', 34962)
    if name == 'mouth':
        at['_PART'] = acc(f32('part').reshape(-1), 5126, 'SCALAR', 34962)
    mats.append({'name': name})
    meshes.append({'name': name, 'primitives': [{'attributes': at, 'material': len(mats) - 1,
                   'indices': acc(z['tri'].astype(np.uint32).reshape(-1), 5125, 'SCALAR', 34963)}]})
    nodes.append({'name': name, 'mesh': len(meshes) - 1, 'skin': 0}); top.append(len(nodes) - 1)

while len(blob) % 4: blob.append(0)
g = {'asset': {'version': '2.0', 'generator': 'bookclub dragon'}, 'scene': 0, 'scenes': [{'nodes': top}], 'nodes': nodes,
     'skins': [skin], 'meshes': meshes, 'materials': mats, 'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': len(blob)}]}
j = json.dumps(g, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
with open(f'{dst}/dragon.raw.glb', 'wb') as f:
    f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(blob)))
    f.write(struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(blob), 0x004E4942) + bytes(blob))

if '--no-tex' not in sys.argv:
    for fn in sorted(os.listdir(f'{src}/tex')):
        im = Image.open(f'{src}/tex/{fn}'); base = fn[:-4]
        if base == 'membrane_color':   # calmer pigment; keep the frayed edge but close the pinholes
            a = np.array(im.split()[3]); a = np.where(binary_fill_holes(a > 40), np.maximum(a, 255 * (a <= 40)), a).astype(np.uint8)
            rgb = ImageEnhance.Contrast(ImageEnhance.Color(im.convert('RGB')).enhance(.72)).enhance(.8)
            im = Image.merge('RGBA', (*rgb.split(), Image.fromarray(a)))
        q = 88 if 'normal' in fn else 82
        for suffix, scale in (('', 1), ('-small', 2)):
            i2 = im if scale == 1 or im.width <= 512 else im.resize((im.width // scale,) * 2, Image.LANCZOS)
            if scale == 2 and im.width <= 512: continue
            i2.save(f'{dst}/{base}{suffix}.webp', quality=q, method=5, alpha_quality=90, exact=True)
