// A procedurally sculpted 3D dragon with a jointed, flapping wing skeleton.
// Local frame: +X is forward (the head), +Y is up, +Z is the dragon's left.
import * as THREE from 'three';
import { makeScaleTextures, makeMembraneTextures, makeHornTextures } from './textures.js';

const TAU = Math.PI * 2;
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (t) => t * t * (3 - 2 * t);
const clamp01 = (t) => Math.min(1, Math.max(0, t));

// ---------------------------------------------------------------------------
// Swept tube with a varying elliptical cross-section and analytic normals.
// Rebuilt in place every frame from a list of frames.
class SweptTube {
  constructor(rings, segs, material, uRepeat = 1) {
    this.rings = rings;
    this.segs = segs;
    this.uRepeat = uRepeat;
    const vCount = rings * (segs + 1);
    const g = new THREE.BufferGeometry();
    this.pos = new Float32Array(vCount * 3);
    this.nrm = new Float32Array(vCount * 3);
    const uv = new Float32Array(vCount * 2);
    for (let i = 0; i < rings; i++) {
      for (let j = 0; j <= segs; j++) {
        const k = i * (segs + 1) + j;
        uv[k * 2] = (1 - i / (rings - 1)) * uRepeat; // u runs tail -> head
        uv[k * 2 + 1] = j / segs;
      }
    }
    const idx = [];
    for (let i = 0; i < rings - 1; i++) {
      for (let j = 0; j < segs; j++) {
        const a = i * (segs + 1) + j, b = a + segs + 1;
        idx.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }
    g.setIndex(idx);
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('normal', new THREE.BufferAttribute(this.nrm, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    this.geometry = g;
    this.mesh = new THREE.Mesh(g, material);
    this.mesh.frustumCulled = false;
  }

  // frames: arrays P (points), T, N, B (unit vectors), ry, rz (radii), flat (belly flatten 0..1)
  update(P, N, B, ry, rz, flat) {
    const { rings, segs, pos, nrm } = this;
    let k = 0;
    for (let i = 0; i < rings; i++) {
      const p = P[i], n = N[i], b = B[i];
      const a = ry[i], c = rz[i];
      const f = flat ? flat[i] : 0;
      for (let j = 0; j <= segs; j++) {
        const phi = (j / segs) * TAU;
        const cy = -Math.cos(phi), sz = Math.sin(phi);
        // Flatten the underside a little (belly), keep the top round.
        const yr = cy < 0 ? a * (1 - 0.22 * f) : a;
        const oy = cy * yr, oz = sz * c;
        pos[k] = p.x + n.x * oy + b.x * oz;
        pos[k + 1] = p.y + n.y * oy + b.y * oz;
        pos[k + 2] = p.z + n.z * oy + b.z * oz;
        // Ellipse normal
        let ny = cy / Math.max(yr, 1e-4), nz = sz / Math.max(c, 1e-4);
        const l = Math.hypot(ny, nz) || 1;
        ny /= l; nz /= l;
        nrm[k] = n.x * ny + b.x * nz;
        nrm[k + 1] = n.y * ny + b.y * nz;
        nrm[k + 2] = n.z * ny + b.z * nz;
        k += 3;
      }
    }
    this.geometry.attributes.position.needsUpdate = true;
    this.geometry.attributes.normal.needsUpdate = true;
  }
}

// Build parallel-transport frames along a polyline.
function buildFrames(P, upHint) {
  const n = P.length;
  const T = [], N = [], B = [];
  for (let i = 0; i < n; i++) {
    const a = P[Math.max(0, i - 1)], b = P[Math.min(n - 1, i + 1)];
    T.push(new THREE.Vector3().subVectors(b, a).normalize());
  }
  let prevN = upHint.clone();
  for (let i = 0; i < n; i++) {
    const t = T[i];
    const nn = prevN.clone().addScaledVector(t, -prevN.dot(t)).normalize();
    N.push(nn);
    B.push(new THREE.Vector3().crossVectors(t, nn).normalize());
    prevN = nn;
  }
  return { T, N, B };
}

// A simple tapered tube along a short chain of points (bones, horns, legs).
function taperedChain(points, r0, r1, segs, material, rings = 10) {
  const curve = new THREE.CatmullRomCurve3(points);
  const P = curve.getSpacedPoints(rings - 1);
  const { N, B } = buildFrames(P, new THREE.Vector3(0, 1, 0.001));
  const tube = new SweptTube(rings, segs, material, 1);
  const ry = P.map((_, i) => lerp(r0, r1, Math.pow(i / (rings - 1), 0.9)));
  tube.update(P, N, B, ry, ry, null);
  return tube;
}

// ---------------------------------------------------------------------------
const PALETTES = {
  ruby: { top: '#6a0a20', belly: '#9a3a2c', accent: '#ffd27a', wing: '#6a0c26', vein: '#ffb36b', horn: '#3a2416', hornTip: '#f6e3b8', eye: '#ffb830', sparkle: '#ffd27a' },
  amethyst: { top: '#3c1f78', belly: '#c9a8f0', accent: '#9ff3ff', wing: '#4a2a94', vein: '#b6f4ff', horn: '#22163a', hornTip: '#e8e0ff', eye: '#7ff8ff', sparkle: '#c9b6ff' },
  emerald: { top: '#0d5a4c', belly: '#e6cf86', accent: '#a6ffd8', wing: '#126b58', vein: '#ffe58a', horn: '#1e2a1a', hornTip: '#f2f0c8', eye: '#ffe14d', sparkle: '#a6ffd8' },
  gold: { top: '#8a5a12', belly: '#f6e2a6', accent: '#fff0b0', wing: '#a05a16', vein: '#ffcf70', horn: '#2e1c0c', hornTip: '#fff6d8', eye: '#ff6a2a', sparkle: '#ffe59a' },
};

const materialCache = new Map();
function makeMaterials(name, texSize) {
  const key = name + texSize;
  if (materialCache.has(key)) return materialCache.get(key);
  const pal = PALETTES[name];
  const seed = Object.keys(PALETTES).indexOf(name) + 1;
  const scale = makeScaleTextures({ size: texSize, top: pal.top, belly: pal.belly, accent: pal.accent, seed });
  const membrane = makeMembraneTextures({ size: texSize, color: pal.wing, vein: pal.vein, seed: seed + 10 });
  const horn = makeHornTextures({ size: Math.max(128, texSize / 2), color: pal.horn, tip: pal.hornTip, seed: seed + 20 });
  for (const t of Object.values(scale)) t.repeat.set(1, 1);

  const body = new THREE.MeshPhysicalMaterial({
    map: scale.map, normalMap: scale.normalMap, roughnessMap: scale.roughnessMap,
    roughness: 1, metalness: 0.05, normalScale: new THREE.Vector2(1.2, 1.2),
    clearcoat: 0.35, clearcoatRoughness: 0.35,
    iridescence: 0.35, iridescenceIOR: 1.6, iridescenceThicknessMinimum: 200, iridescenceThicknessMaximum: 600,
    sheen: 0.12, sheenColor: new THREE.Color(pal.accent), sheenRoughness: 0.5,
    envMapIntensity: 1.0,
  });
  const head = body.clone();
  const wing = new THREE.MeshPhysicalMaterial({
    map: membrane.map, normalMap: membrane.normalMap, roughnessMap: membrane.roughnessMap,
    emissiveMap: membrane.emissiveMap, emissive: new THREE.Color('#ffffff'), emissiveIntensity: 0.55,
    roughness: 1, metalness: 0, side: THREE.DoubleSide,
    sheen: 0.4, sheenColor: new THREE.Color(pal.vein), sheenRoughness: 0.6,
    transparent: true, opacity: 0.94, depthWrite: true,
  });
  const bone = new THREE.MeshPhysicalMaterial({
    map: scale.map, normalMap: scale.normalMap, roughness: 0.55, metalness: 0.05,
    clearcoat: 0.3, iridescence: 0.4, iridescenceIOR: 1.6,
  });
  const hornMat = new THREE.MeshPhysicalMaterial({
    map: horn.map, normalMap: horn.normalMap, roughnessMap: horn.roughnessMap, roughness: 1,
    clearcoat: 0.55, clearcoatRoughness: 0.2,
  });
  const eye = new THREE.MeshPhysicalMaterial({
    map: makeEyeTexture(pal.eye), emissiveMap: makeEyeTexture(pal.eye), emissive: new THREE.Color('#ffffff'),
    emissiveIntensity: 2.2, roughness: 0.05, clearcoat: 1, clearcoatRoughness: 0.02,
  });
  const mouth = new THREE.MeshStandardMaterial({ color: '#3a0a12', roughness: 0.6, emissive: new THREE.Color('#ff5a1a'), emissiveIntensity: 0 });
  const tooth = new THREE.MeshPhysicalMaterial({ color: '#f4ecd8', roughness: 0.3, clearcoat: 0.6 });
  const mats = { pal, body, head, wing, bone, horn: hornMat, eye, mouth, tooth };
  materialCache.set(key, mats);
  return mats;
}

function makeEyeTexture(color) {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(64, 64, 4, 64, 64, 64);
  grd.addColorStop(0, '#fffbe0');
  grd.addColorStop(0.35, color);
  grd.addColorStop(0.85, '#5a1a00');
  grd.addColorStop(1, '#100400');
  g.fillStyle = grd;
  g.fillRect(0, 0, 128, 128);
  // Slit pupil (vertical in texture space)
  g.fillStyle = '#050000';
  g.beginPath();
  g.ellipse(64, 64, 9, 44, 0, 0, TAU);
  g.fill();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// ---------------------------------------------------------------------------
// Head: a sculpted parametric skull with a hinged lower jaw, horns and eyes.
function buildHead(mats) {
  const group = new THREE.Group();
  const L = 0.66;

  // Skull: t from back (0) to snout tip (1), phi around (0 = bottom).
  const rings = 34, segs = 28;
  const skull = new THREE.BufferGeometry();
  const pos = [], uv = [];
  const profile = (t) => {
    // width, height, centre height
    const w = t < 0.35 ? lerp(0.15, 0.165, t / 0.35) : lerp(0.165, 0.07, smooth((t - 0.35) / 0.65));
    let h = t < 0.3 ? lerp(0.17, 0.15, t / 0.3) : lerp(0.15, 0.065, smooth((t - 0.3) / 0.7));
    const cy = t < 0.3 ? 0.02 : lerp(0.02, -0.035, smooth((t - 0.3) / 0.7));
    const tip = t > 0.9 ? Math.sqrt(Math.max(0, 1 - Math.pow((t - 0.9) / 0.1, 2))) : 1;
    return [w * tip, h * tip, cy];
  };
  for (let i = 0; i < rings; i++) {
    const t = i / (rings - 1);
    const [w, h, cy] = profile(t);
    for (let j = 0; j <= segs; j++) {
      const phi = (j / segs) * TAU;
      let y = -Math.cos(phi), z = Math.sin(phi);
      // Flat underside where the jaw sits
      if (y < -0.2) y = -0.2 - (-(y) - 0.2) * 0.35;
      // Squarer cross-section
      const sq = 0.18;
      z = Math.sign(z) * Math.pow(Math.abs(z), 1 - sq);
      let yy = y * h + cy, zz = z * w;
      // Brow ridges: bumps above the eyes
      const brow = Math.exp(-Math.pow((t - 0.36) / 0.09, 2)) * Math.exp(-Math.pow((Math.abs(phi - Math.PI) - 0.75) / 0.28, 2));
      yy += brow * 0.045;
      zz += Math.sign(z) * brow * 0.02;
      // Nostril bumps near the tip
      const nos = Math.exp(-Math.pow((t - 0.88) / 0.04, 2)) * Math.exp(-Math.pow((Math.abs(phi - Math.PI) - 0.5) / 0.25, 2));
      yy += nos * 0.018;
      // Cheek bulge
      const cheek = Math.exp(-Math.pow((t - 0.2) / 0.12, 2)) * Math.exp(-Math.pow((Math.abs(phi - Math.PI) - 1.9) / 0.4, 2));
      zz += Math.sign(z) * cheek * 0.03;
      pos.push(t * L - 0.04, yy, zz);
      uv.push((1 - t) * 0.6, j / segs);
    }
  }
  const idx = [];
  for (let i = 0; i < rings - 1; i++) for (let j = 0; j < segs; j++) {
    const a = i * (segs + 1) + j, b = a + segs + 1;
    idx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  skull.setIndex(idx);
  skull.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  skull.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  skull.computeVertexNormals();
  fixSeamNormals(skull, rings, segs);
  const skullMesh = new THREE.Mesh(skull, mats.head);
  group.add(skullMesh);

  // Lower jaw, hinged near the back of the skull
  const jawPivot = new THREE.Group();
  jawPivot.position.set(0.04, -0.045, 0);
  group.add(jawPivot);
  const jaw = new THREE.BufferGeometry();
  const jp = [], juv = [];
  const jr = 20, js = 18;
  for (let i = 0; i < jr; i++) {
    const t = i / (jr - 1);
    const w = lerp(0.13, 0.055, smooth(t)) * (t > 0.92 ? Math.sqrt(Math.max(0, 1 - Math.pow((t - 0.92) / 0.08, 2))) : 1);
    const h = lerp(0.06, 0.028, t) * (t > 0.92 ? Math.sqrt(Math.max(0, 1 - Math.pow((t - 0.92) / 0.08, 2))) : 1);
    for (let j = 0; j <= js; j++) {
      const phi = (j / js) * TAU;
      let y = -Math.cos(phi), z = Math.sin(phi);
      y = y > 0 ? y * 0.25 : y;
      jp.push(t * (L - 0.1), y * h - 0.01 - t * 0.02, z * w);
      juv.push((1 - t) * 0.5, j / js);
    }
  }
  const jidx = [];
  for (let i = 0; i < jr - 1; i++) for (let j = 0; j < js; j++) {
    const a = i * (js + 1) + j, b = a + js + 1;
    jidx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  jaw.setIndex(jidx);
  jaw.setAttribute('position', new THREE.Float32BufferAttribute(jp, 3));
  jaw.setAttribute('uv', new THREE.Float32BufferAttribute(juv, 2));
  jaw.computeVertexNormals();
  fixSeamNormals(jaw, jr, js);
  jawPivot.add(new THREE.Mesh(jaw, mats.head));

  // Mouth interior (glows when breathing fire)
  const mouthGeo = new THREE.PlaneGeometry(L - 0.16, 0.16);
  mouthGeo.rotateX(-Math.PI / 2);
  const mouth = new THREE.Mesh(mouthGeo, mats.mouth);
  mouth.position.set((L - 0.16) / 2 + 0.04, -0.04, 0);
  group.add(mouth);

  // Teeth along upper and lower jaws
  const toothGeo = new THREE.ConeGeometry(0.009, 0.045, 6);
  for (let side = -1; side <= 1; side += 2) {
    for (let i = 0; i < 7; i++) {
      const t = 0.3 + i * 0.09;
      const [w] = profile(t);
      const up = new THREE.Mesh(toothGeo, mats.tooth);
      up.position.set(t * L - 0.04, -0.045 - 0.018, side * w * 0.82);
      up.rotation.x = Math.PI;
      group.add(up);
      const low = new THREE.Mesh(toothGeo, mats.tooth);
      low.position.set(t * (L - 0.1) - 0.02, 0.01, side * lerp(0.13, 0.055, smooth(t)) * 0.8);
      jawPivot.add(low);
    }
  }

  // Eyes
  const eyeGeo = new THREE.SphereGeometry(0.032, 20, 14);
  for (let side = -1; side <= 1; side += 2) {
    const eye = new THREE.Mesh(eyeGeo, mats.eye);
    eye.position.set(0.22, 0.085, side * 0.128);
    eye.rotation.y = side * 1.2;
    eye.rotation.x = Math.PI / 2;
    eye.scale.set(1, 1.35, 0.8);
    group.add(eye);
  }

  // Horns: big swept-back pair, a smaller pair, and cheek frills
  const hornSet = [
    { base: [0.06, 0.13, 0.1], pts: [[0.06, 0.13, 0.1], [-0.15, 0.24, 0.16], [-0.42, 0.28, 0.2], [-0.62, 0.2, 0.2]], r: 0.05 },
    { base: [0.14, 0.15, 0.06], pts: [[0.14, 0.15, 0.06], [0.0, 0.26, 0.07], [-0.16, 0.32, 0.06]], r: 0.026 },
    { base: [0.0, -0.02, 0.14], pts: [[0.02, -0.02, 0.15], [-0.14, -0.04, 0.22], [-0.26, -0.08, 0.26]], r: 0.022 },
    { base: [0.08, -0.05, 0.14], pts: [[0.1, -0.05, 0.13], [-0.02, -0.1, 0.2], [-0.12, -0.16, 0.22]], r: 0.016 },
    { base: [0.58, 0.02, 0.03], pts: [[0.58, 0.0, 0.03], [0.6, 0.06, 0.05], [0.58, 0.1, 0.06]], r: 0.012 },
  ];
  for (const h of hornSet) {
    for (let side = -1; side <= 1; side += 2) {
      const pts = h.pts.map(([x, y, z]) => new THREE.Vector3(x, y, z * side));
      const tube = taperedChain(pts, h.r, 0.002, 10, mats.horn, 14);
      group.add(tube.mesh);
    }
  }

  return { group, jawPivot, mouth, mouthLocal: new THREE.Vector3(L - 0.02, -0.04, 0) };
}

function fixSeamNormals(geo, rings, segs) {
  const n = geo.attributes.normal;
  for (let i = 0; i < rings; i++) {
    const a = i * (segs + 1), b = a + segs;
    const x = n.getX(a) + n.getX(b), y = n.getY(a) + n.getY(b), z = n.getZ(a) + n.getZ(b);
    const l = Math.hypot(x, y, z) || 1;
    n.setXYZ(a, x / l, y / l, z / l);
    n.setXYZ(b, x / l, y / l, z / l);
  }
}

// ---------------------------------------------------------------------------
// Wing: arm + 4 fingers, membrane panels rebuilt each frame.
const FINGERS = [
  { len: 1.95, angle: 0.1 },
  { len: 2.15, angle: 0.55 },
  { len: 2.0, angle: 1.02 },
  { len: 1.7, angle: 1.5 },
];
const HUMERUS = 0.62, FOREARM = 0.95;
const PANEL_U = 9, PANEL_V = 12;

class Wing {
  constructor(side, mats) {
    this.side = side;
    this.group = new THREE.Group();
    // Membrane: 5 panels, each (PANEL_U+1) x (PANEL_V+1)
    const panels = 5;
    const per = (PANEL_U + 1) * (PANEL_V + 1);
    const g = new THREE.BufferGeometry();
    this.pos = new Float32Array(panels * per * 3);
    const uv = new Float32Array(panels * per * 2);
    const idx = [];
    for (let p = 0; p < panels; p++) {
      for (let i = 0; i <= PANEL_U; i++) for (let j = 0; j <= PANEL_V; j++) {
        const k = p * per + i * (PANEL_V + 1) + j;
        // Spread panels across the texture so each gets different veins
        uv[k * 2] = (p + i / PANEL_U) / panels;
        uv[k * 2 + 1] = j / PANEL_V;
      }
      for (let i = 0; i < PANEL_U; i++) for (let j = 0; j < PANEL_V; j++) {
        const a = p * per + i * (PANEL_V + 1) + j, b = a + PANEL_V + 1;
        if (side > 0) idx.push(a, b, a + 1, b, b + 1, a + 1);
        else idx.push(a, a + 1, b, b, a + 1, b + 1);
      }
    }
    g.setIndex(idx);
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(panels * per * 3), 3));
    this.membrane = new THREE.Mesh(g, mats.wing);
    this.membrane.frustumCulled = false;
    this.group.add(this.membrane);

    // Bones as swept tubes
    this.arm = new SweptTube(16, 10, mats.bone, 1);
    this.group.add(this.arm.mesh);
    this.fingers = FINGERS.map(() => {
      const t = new SweptTube(12, 8, mats.bone, 1);
      this.group.add(t.mesh);
      return t;
    });
    // Thumb claw and finger-tip claws
    const clawGeo = new THREE.ConeGeometry(0.03, 0.16, 8);
    clawGeo.translate(0, 0.08, 0);
    this.thumb = new THREE.Mesh(clawGeo, mats.horn);
    this.group.add(this.thumb);

    this.joints = {
      S: new THREE.Vector3(), E: new THREE.Vector3(), W: new THREE.Vector3(),
      tips: FINGERS.map(() => new THREE.Vector3()), mids: FINGERS.map(() => new THREE.Vector3()),
    };
    this._tmp = { q: new THREE.Quaternion(), q2: new THREE.Quaternion(), v: new THREE.Vector3(), e: new THREE.Euler() };
  }

  // basis: {o (shoulder origin), f (forward), u (up), s (outward)} in dragon space
  // pose: {elev, sweep, twist, elbow, fold, camber}
  // hip: point in dragon space where the membrane meets the flank
  update(basis, pose, hip, flankPts) {
    const { o, f, u, s } = basis;
    const toWorld = (x, y, z, out) => out.set(
      o.x + f.x * x + u.x * y + s.x * z,
      o.y + f.y * x + u.y * y + s.y * z,
      o.z + f.z * x + u.z * y + s.z * z,
    );
    // Local wing space: x forward, y up, z outward.
    const { q, q2, e } = this._tmp;
    // Shoulder rotation
    e.set(pose.elev, pose.sweep, 0, 'XYZ');
    // elevation raises outward axis toward up: rotation about +X by +elev moves +Z toward -Y, so negate
    e.set(-pose.elev, pose.sweep, pose.twist, 'YXZ');
    q.setFromEuler(e);
    const hum = new THREE.Vector3(-0.2, 0.05, 1).normalize().multiplyScalar(HUMERUS).applyQuaternion(q);
    const Sx = 0, Sy = 0, Sz = 0;
    const Ex = Sx + hum.x, Ey = Sy + hum.y, Ez = Sz + hum.z;
    // Elbow: forearm swings forward, folding back with pose.elbow
    q2.setFromAxisAngle(new THREE.Vector3(0, 1, 0), -pose.elbow);
    const qE = q.clone().multiply(q2);
    const fore = new THREE.Vector3(0.55, -0.02, 0.83).normalize().multiplyScalar(FOREARM).applyQuaternion(qE);
    const Wx = Ex + fore.x, Wy = Ey + fore.y, Wz = Ez + fore.z;

    const J = this.joints;
    toWorld(Sx, Sy, Sz, J.S);
    toWorld(Ex, Ey, Ez, J.E);
    toWorld(Wx, Wy, Wz, J.W);

    // Fingers fan out from the wrist, swept back by fold
    const spreadK = 1 - 0.55 * pose.fold;
    const sweepBack = 0.45 * pose.fold;
    const local = [];
    FINGERS.forEach((fg, i) => {
      const ang = fg.angle * spreadK + sweepBack; // 0 = straight out (+z in wrist frame), PI/2 = backward
      const dir = new THREE.Vector3(-Math.sin(ang), -0.06 - pose.camber * (0.1 + i * 0.04), Math.cos(ang)).normalize().applyQuaternion(qE);
      const len = fg.len * (1 - 0.18 * pose.fold);
      // Fingers curve down/back slightly near the tip (camber)
      const mid = new THREE.Vector3(Wx, Wy, Wz).addScaledVector(dir, len * 0.55);
      const droop = new THREE.Vector3(0, -1, 0).applyQuaternion(qE).multiplyScalar(len * 0.06 * (1 + pose.camber));
      const tip = new THREE.Vector3(Wx, Wy, Wz).addScaledVector(dir, len).add(droop);
      local.push({ mid, tip });
      toWorld(mid.x, mid.y, mid.z, J.mids[i]);
      toWorld(tip.x, tip.y, tip.z, J.tips[i]);
    });

    // --- Bones ---
    this._updateChain(this.arm, [J.S, J.E, J.W], 0.075, 0.05, 16);
    FINGERS.forEach((_, i) => this._updateChain(this.fingers[i], [J.W, J.mids[i], J.tips[i]], 0.036, 0.008, 12));

    // Thumb claw at the wrist, pointing forward
    this.thumb.position.copy(J.W);
    const fwdDir = new THREE.Vector3().subVectors(J.W, J.E).normalize().add(f.clone().multiplyScalar(0.8)).normalize();
    this.thumb.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), fwdDir);

    // --- Membrane ---
    // Edge curves from root (v=0) to trailing edge (v=1)
    const edges = J.tips.map((tip, i) => [J.W, J.mids[i], tip]);
    // Inner edge: wrist -> elbow -> shoulder -> along the flank -> hip
    const inner = [J.W, J.E, J.S].concat(flankPts || []).concat([hip]);
    const panelsEdges = [[edges[0], edges[1]], [edges[1], edges[2]], [edges[2], edges[3]], [edges[3], inner]];
    // Leading panel (propatagium) between arm and first finger: small.
    const lead = [J.S, J.E, J.W];
    const leadTip = [J.S, J.W, J.tips[0]];

    let p = 0;
    const per = (PANEL_U + 1) * (PANEL_V + 1);
    const pos = this.pos;
    const A = new THREE.Vector3(), Bv = new THREE.Vector3(), P = new THREE.Vector3();
    const upDir = u.clone();
    const writePanel = (c0, c1, scallop, billow, start) => {
      for (let i = 0; i <= PANEL_U; i++) {
        const uu = i / PANEL_U;
        for (let j = 0; j <= PANEL_V; j++) {
          const vv = j / PANEL_V;
          const cut = 1 - scallop * Math.sin(Math.PI * uu);
          const v2 = vv * cut;
          polyAt(c0, v2, A);
          polyAt(c1, v2, Bv);
          P.lerpVectors(A, Bv, uu);
          // Billow: membrane sags opposite to the lift direction
          const sag = billow * Math.sin(Math.PI * uu) * Math.sin(Math.PI * Math.min(1, vv * 1.05)) * A.distanceTo(Bv);
          P.addScaledVector(upDir, -sag);
          const k = (start + i * (PANEL_V + 1) + j) * 3;
          pos[k] = P.x; pos[k + 1] = P.y; pos[k + 2] = P.z;
        }
      }
    };
    const billow = 0.08 + 0.1 * pose.billow;
    writePanel(leadTip, lead, 0.0, billow * 0.3, 0); p++;
    for (const [c0, c1] of panelsEdges) {
      writePanel(c0, c1, c1 === inner ? 0.14 : 0.17, billow, p * per);
      p++;
    }
    this.membrane.geometry.attributes.position.needsUpdate = true;
    this.membrane.geometry.computeVertexNormals();
  }

  _updateChain(tube, pts, r0, r1, rings) {
    const P = [];
    for (let i = 0; i < rings; i++) P.push(polyAt(pts, i / (rings - 1), new THREE.Vector3()));
    const { N, B } = buildFrames(P, new THREE.Vector3(0, 1, 0.01));
    const r = P.map((_, i) => lerp(r0, r1, i / (rings - 1)) * (1 + 0.35 * Math.exp(-Math.pow((i / (rings - 1) - 0.5) * 6, 2)) * 0));
    // Knuckle bulges
    tube.update(P, N, B, r, r, null);
  }
}

// Point along a polyline at normalised arc length t.
function polyAt(pts, t, out) {
  if (pts.length === 2) return out.lerpVectors(pts[0], pts[1], t);
  let total = 0;
  const lens = [];
  for (let i = 1; i < pts.length; i++) { const l = pts[i].distanceTo(pts[i - 1]); lens.push(l); total += l; }
  let d = t * total;
  for (let i = 0; i < lens.length; i++) {
    if (d <= lens[i] || i === lens.length - 1) {
      return out.lerpVectors(pts[i], pts[i + 1], lens[i] ? Math.min(1, d / lens[i]) : 0);
    }
    d -= lens[i];
  }
  return out.copy(pts[pts.length - 1]);
}

// ---------------------------------------------------------------------------
const SPINE_RINGS = 96;
const SPINE_REST = [
  // x, y  (neck front -> tail tip)
  [1.95, 0.42], [1.7, 0.36], [1.42, 0.24], [1.12, 0.1], [0.8, 0.02], [0.45, 0.0], [0.1, 0.0],
  [-0.25, 0.02], [-0.6, 0.02], [-0.98, 0.0], [-1.38, -0.02], [-1.8, 0.0], [-2.22, 0.03], [-2.62, 0.06], [-3.0, 0.08], [-3.35, 0.1],
];
// Radius along the spine (s = 0 neck front, 1 tail tip)
function spineRadius(s) {
  if (s < 0.05) return lerp(0.2, 0.2, s / 0.05);
  if (s < 0.2) return lerp(0.2, 0.27, (s - 0.05) / 0.15);
  if (s < 0.32) return lerp(0.27, 0.47, smooth((s - 0.2) / 0.12));
  if (s < 0.42) return lerp(0.47, 0.5, (s - 0.32) / 0.1);
  if (s < 0.53) return lerp(0.5, 0.34, smooth((s - 0.42) / 0.11));
  return lerp(0.34, 0.02, Math.pow((s - 0.53) / 0.47, 0.8));
}
const SHOULDER_S = 0.3, HIP_S = 0.5, FRONT_LEG_S = 0.33, BACK_LEG_S = 0.5;

export class Dragon {
  constructor(paletteName, { texSize = 512 } = {}) {
    const mats = makeMaterials(paletteName, texSize);
    this.mats = mats;
    this.pal = mats.pal;
    this.root = new THREE.Group();     // placed/oriented in the world by the caller
    this.rig = new THREE.Group();      // everything in dragon-local space
    this.root.add(this.rig);

    // Body tube
    const bodyLen = 5.4, circ = TAU * 0.3;
    this.body = new SweptTube(SPINE_RINGS, 40, mats.body, 2.4 * bodyLen / circ * 1.5);
    this.body.mesh.castShadow = false;
    this.rig.add(this.body.mesh);

    // Head
    const head = buildHead(mats);
    head.group.scale.setScalar(1.35);
    this.head = head;
    this.rig.add(head.group);

    // Dorsal spikes
    const spikeGeo = new THREE.ConeGeometry(1, 1, 7);
    spikeGeo.translate(0, 0.5, 0);
    this.spikeCount = 34;
    this.spikes = new THREE.InstancedMesh(spikeGeo, mats.horn, this.spikeCount);
    this.spikes.frustumCulled = false;
    this.rig.add(this.spikes);

    // Tail spade (two mirrored blades)
    const spade = new THREE.Shape();
    spade.moveTo(0, 0);
    spade.quadraticCurveTo(0.1, 0.24, 0.44, 0);
    spade.quadraticCurveTo(0.1, -0.24, 0, 0);
    const spadeGeo = new THREE.ExtrudeGeometry(spade, { depth: 0.02, bevelEnabled: true, bevelThickness: 0.015, bevelSize: 0.012, bevelSegments: 2, curveSegments: 10 });
    spadeGeo.rotateX(Math.PI / 2);
    spadeGeo.rotateY(Math.PI);
    this.spade = new THREE.Mesh(spadeGeo, mats.horn);
    this.rig.add(this.spade);

    // Legs
    this.legs = [];
    const legDefs = [
      { s: FRONT_LEG_S, side: 1, front: true }, { s: FRONT_LEG_S, side: -1, front: true },
      { s: BACK_LEG_S, side: 1, front: false }, { s: BACK_LEG_S, side: -1, front: false },
    ];
    for (const d of legDefs) this.legs.push(this._buildLeg(d, mats));

    // Wings
    this.wingL = new Wing(1, mats);
    this.wingR = new Wing(-1, mats);
    this.rig.add(this.wingL.group, this.wingR.group);

    // State
    this.time = Math.random() * 10;
    this.flapPhase = Math.random() * TAU;
    this.flapRate = 1.6; // flaps per second
    this.glide = 0;
    this.hover = 0;
    this.breath = 0;   // 0..1 how hard it is breathing fire
    this.jaw = 0;
    this.lookPitch = 0;
    this.seed = Math.random() * 100;

    // Scratch
    this._P = Array.from({ length: SPINE_RINGS }, () => new THREE.Vector3());
    this._ctrl = SPINE_REST.map(() => new THREE.Vector3());
    this._curve = new THREE.CatmullRomCurve3(this._ctrl, false, 'centripetal');
    this._m = new THREE.Matrix4();
    this._q = new THREE.Quaternion();
    this._v = new THREE.Vector3();
    this.mouthWorld = new THREE.Vector3();
    this.mouthDir = new THREE.Vector3();
    this.wingTipsWorld = [new THREE.Vector3(), new THREE.Vector3()];
    this.tailTipWorld = new THREE.Vector3();
  }

  _buildLeg({ s, side, front }, mats) {
    const g = new THREE.Group();
    const r = front ? 0.1 : 0.15;
    const pts = front
      ? [[0, 0, 0], [0.05, -0.2, 0.02], [-0.12, -0.34, 0.03], [0.02, -0.42, 0.02]]
      : [[0, 0, 0], [0.12, -0.24, 0.02], [-0.16, -0.42, 0.02], [-0.34, -0.5, 0.01]];
    const v = pts.map(([x, y, z]) => new THREE.Vector3(x, y, z * side));
    const tube = taperedChain(v, r * 1.7, r * 0.45, 12, mats.bone, 16);
    g.add(tube.mesh);
    // Claws
    const clawGeo = new THREE.ConeGeometry(0.018, 0.1, 6);
    clawGeo.translate(0, 0.05, 0);
    const foot = v[v.length - 1];
    for (let c = -1; c <= 1; c++) {
      const claw = new THREE.Mesh(clawGeo, mats.horn);
      claw.position.copy(foot);
      claw.rotation.set(c * 0.35 * side, 0, front ? -2.2 : 2.0);
      g.add(claw);
    }
    this.rig.add(g);
    return { g, s, side, front };
  }

  // dt in seconds. Call once per frame before rendering.
  update(dt) {
    this.time += dt;
    const t = this.time;
    const rate = this.flapRate * lerp(1, 1.25, this.hover) * (1 - 0.3 * this.breath);
    this.flapPhase += dt * rate * TAU * (1 - this.glide * 0.92);
    const ph = this.flapPhase;

    // ---- Wing pose over the flap cycle ----
    // sin(ph) > 0: wings up; downstroke is the fast part.
    let s = Math.sin(ph);
    const down = Math.cos(ph) < 0 ? 0 : 1; // 1 while rising (upstroke)
    s = s > 0 ? Math.pow(s, 0.8) : -Math.pow(-s, 0.9);
    const upstroke = clamp01(Math.cos(ph) * 0.5 + 0.5); // 1 at the start of upstroke
    const gl = this.glide;
    const elev = lerp(0.18 + 0.95 * s, 0.12 + 0.03 * Math.sin(t * 1.7), gl);
    const fold = lerp(0.55 * upstroke * (s > -0.2 ? 1 : 0.6), 0.08, gl);
    const pose = {
      elev,
      sweep: lerp(-0.2 * Math.cos(ph) * (1 + this.hover * 0.8), 0.1, gl),
      twist: lerp(0.15 * Math.cos(ph), 0.05, gl),
      elbow: lerp(0.45 + 0.75 * fold, 0.5, gl),
      fold,
      camber: lerp(0.5 + 0.5 * -Math.cos(ph), 0.6, gl),
      billow: lerp(clamp01(-Math.cos(ph)), 0.7, gl),
    };
    void down;

    // Body bobs: rises on the downstroke
    const bob = lerp(-0.12 * Math.sin(ph - 0.7), 0.03 * Math.sin(t * 1.3), gl);

    // ---- Spine ----
    const n = SPINE_REST.length;
    for (let i = 0; i < n; i++) {
      const [x, y] = SPINE_REST[i];
      const u = i / (n - 1);
      const tailW = Math.pow(Math.max(0, (u - 0.45) / 0.55), 1.4);
      const neckW = Math.pow(Math.max(0, (0.3 - u) / 0.3), 1.2);
      const wave = Math.sin(u * 7 - t * 2.3 + this.seed);
      const yy = y + bob * (1 - u * 0.5)
        + tailW * (0.22 * wave + 0.05 * Math.sin(ph - u * 4))
        + neckW * (0.05 * Math.sin(t * 1.1 + this.seed) + this.lookPitch * 0.35 - 0.04 * Math.sin(ph - 0.3));
      const zz = tailW * 0.32 * Math.sin(u * 5 - t * 1.6 + this.seed * 0.7) + neckW * 0.08 * Math.sin(t * 0.7 + this.seed);
      this._ctrl[i].set(x, yy, zz);
    }
    this._curve.updateArcLengths();
    const P = this._P;
    for (let i = 0; i < SPINE_RINGS; i++) this._curve.getPointAt(i / (SPINE_RINGS - 1), P[i]);
    const { T, N, B } = buildFrames(P, new THREE.Vector3(0, 1, 0));
    // buildFrames gives B = T x N; T points toward the tail here, so flip to keep +Z = left
    const ry = [], rz = [], flat = [];
    for (let i = 0; i < SPINE_RINGS; i++) {
      const u = i / (SPINE_RINGS - 1);
      const r = spineRadius(u);
      // Breathing chest swell
      const chest = 1 + 0.03 * Math.sin(t * 2.2) * Math.exp(-Math.pow((u - 0.37) / 0.08, 2));
      ry.push(r * 1.05 * chest);
      rz.push(r * 0.88 * chest);
      flat.push(u > 0.2 && u < 0.6 ? 1 : 0.4);
    }
    this.body.update(P, N, B, ry, rz, flat);

    // Frame helper: returns {p, f (forward toward head), u (up), l (left)} at s
    const frameAt = (sv) => {
      const i = Math.round(sv * (SPINE_RINGS - 1));
      const f = T[i].clone().negate();
      const up = N[i].clone();
      const left = new THREE.Vector3().crossVectors(f, up).normalize();
      return { i, p: P[i], f, u: up, l: left, ry: ry[i], rz: rz[i] };
    };

    // ---- Head ----
    const h0 = frameAt(0);
    const hf = h0.f.clone();
    // Pitch the head with lookPitch and breath (rears up to breathe fire)
    const pitch = this.lookPitch * 0.6 - 0.05 * this.breath - 0.12;
    hf.applyAxisAngle(h0.l, pitch).normalize();
    const hu = new THREE.Vector3().crossVectors(h0.l, hf).normalize();
    this._m.makeBasis(hf, hu, h0.l);
    this.head.group.quaternion.setFromRotationMatrix(this._m);
    this.head.group.position.copy(h0.p).addScaledVector(hf, -0.02);
    const jawTarget = this.breath > 0.02 ? 0.5 : 0.04 + 0.03 * Math.sin(t * 0.9);
    this.jaw += (jawTarget - this.jaw) * Math.min(1, dt * 10);
    this.head.jawPivot.rotation.z = -this.jaw;
    this.mats.mouth.emissiveIntensity = this.breath * 3;

    // ---- Dorsal spikes ----
    const m = this._m, q = this._q, sc = new THREE.Vector3();
    for (let k = 0; k < this.spikeCount; k++) {
      const sv = 0.02 + (k / (this.spikeCount - 1)) * 0.93;
      const fr = frameAt(sv);
      const h = Math.max(0.02, spineRadius(sv) * 0.55) * (sv < 0.28 ? 0.8 : 1);
      const pos = fr.p.clone().addScaledVector(fr.u, fr.ry * 0.92);
      const dir = fr.u.clone().addScaledVector(fr.f, -0.9).normalize();
      q.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      sc.set(h * 0.28, h, h * 0.12);
      m.compose(pos, q, sc);
      this.spikes.setMatrixAt(k, m);
    }
    this.spikes.instanceMatrix.needsUpdate = true;

    // ---- Tail spade ----
    const tf = frameAt(1);
    this._m.makeBasis(tf.f, tf.u, tf.l);
    this.spade.quaternion.setFromRotationMatrix(this._m);
    this.spade.position.copy(tf.p);

    // ---- Legs (tucked, gently paddling) ----
    for (const L of this.legs) {
      const fr = frameAt(L.s);
      this._m.makeBasis(fr.f, fr.u, fr.l);
      L.g.quaternion.setFromRotationMatrix(this._m);
      L.g.rotateZ((L.front ? 0.25 : -0.35) + 0.08 * Math.sin(t * 1.5 + L.side + (L.front ? 0 : 1)));
      L.g.position.copy(fr.p).addScaledVector(fr.l, L.side * fr.rz * 0.72).addScaledVector(fr.u, -fr.ry * 0.35);
    }

    // ---- Wings ----
    const sh = frameAt(SHOULDER_S);
    const hip = frameAt(HIP_S + 0.04);
    for (const wing of [this.wingL, this.wingR]) {
      const side = wing.side;
      const o = sh.p.clone().addScaledVector(sh.u, sh.ry * 0.55).addScaledVector(sh.l, side * sh.rz * 0.6);
      const basis = { o, f: sh.f, u: sh.u, s: sh.l.clone().multiplyScalar(side) };
      const hipPt = hip.p.clone().addScaledVector(hip.u, hip.ry * 0.1).addScaledVector(hip.l, side * hip.rz * 0.9);
      const flank = [0.36, 0.42, 0.48].map((sv) => {
        const fr = frameAt(sv);
        return fr.p.clone().addScaledVector(fr.u, fr.ry * 0.45).addScaledVector(fr.l, side * fr.rz * 0.8);
      });
      wing.update(basis, pose, hipPt, flank);
    }

    // ---- World-space outputs for effects ----
    this.root.updateMatrixWorld(true);
    this.mouthWorld.copy(this.head.mouthLocal).applyMatrix4(this.head.group.matrixWorld);
    this.mouthDir.set(1, -0.05, 0).transformDirection(this.head.group.matrixWorld);
    this.wingTipsWorld[0].copy(this.wingL.joints.tips[0]).applyMatrix4(this.rig.matrixWorld);
    this.wingTipsWorld[1].copy(this.wingR.joints.tips[0]).applyMatrix4(this.rig.matrixWorld);
    this.tailTipWorld.copy(P[SPINE_RINGS - 1]).applyMatrix4(this.rig.matrixWorld);
    this.isDownstroke = Math.cos(ph) < 0 && gl < 0.5;
  }
}

export { PALETTES };
