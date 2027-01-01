// Procedural PBR textures for the dragons, drawn at runtime on canvases.
// Scales for the body, leathery veined membranes for the wings, and ridged
// keratin for horns, claws and spikes. No image files needed.
import * as THREE from 'three';

// ---------- helpers ----------
function mulberry32(seed) {
  let a = (seed * 2654435761) >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hexToRgb(hex) {
  const h = hex.replace('#', '');
  const n = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const smoothstep = (a, b, x) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};

// Integer hash -> [0,1)
function hash2(x, y, seed) {
  let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 2246822519);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

// Periodic value noise: lattice of period px x py cells over the unit square.
function makeNoise(px, py, seed) {
  const lat = new Float32Array(px * py);
  for (let y = 0; y < py; y++) for (let x = 0; x < px; x++) lat[y * px + x] = hash2(x, y, seed);
  return function (u, v) {
    // u, v in [0,1) (wrapped)
    const fx = (((u % 1) + 1) % 1) * px, fy = (((v % 1) + 1) % 1) * py;
    const x0 = fx | 0, y0 = fy | 0;
    const x1 = (x0 + 1) % px, y1 = (y0 + 1) % py;
    let tx = fx - x0, ty = fy - y0;
    tx = tx * tx * (3 - 2 * tx);
    ty = ty * ty * (3 - 2 * ty);
    const a = lat[y0 * px + x0], b = lat[y0 * px + x1], c = lat[y1 * px + x0], d = lat[y1 * px + x1];
    return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
  };
}

function makeFbm(baseX, baseY, octaves, seed) {
  const layers = [];
  for (let o = 0; o < octaves; o++) layers.push(makeNoise(baseX << o, baseY << o, seed + o * 101));
  return function (u, v) {
    let s = 0, amp = 0.5, norm = 0;
    for (let o = 0; o < octaves; o++) { s += layers[o](u, v) * amp; norm += amp; amp *= 0.5; }
    return s / norm;
  };
}

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

// rgb: Uint8ClampedArray-ish source of length w*h*4, or a single-channel Float32Array (gray)
function toTexture(w, h, fill, opts) {
  const canvas = makeCanvas(w, h);
  const g = canvas.getContext('2d');
  const img = g.createImageData(w, h);
  fill(img.data);
  g.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = tex.wrapT = opts.wrap ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.anisotropy = 4;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.colorSpace = opts.srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function grayFill(buf) {
  return (d) => {
    for (let i = 0, j = 0; i < buf.length; i++, j += 4) {
      const v = Math.round(clamp01(buf[i]) * 255);
      d[j] = d[j + 1] = d[j + 2] = v; d[j + 3] = 255;
    }
  };
}

function rgbFill(r, g, b) {
  return (d) => {
    for (let i = 0, j = 0; i < r.length; i++, j += 4) {
      d[j] = r[i]; d[j + 1] = g[i]; d[j + 2] = b[i]; d[j + 3] = 255;
    }
  };
}

// Tangent-space normal map (OpenGL convention, green = +v) from a height field.
// Canvas row 0 is v = 1 (CanvasTexture flips Y), so dh/dv = -dh/drow.
function heightToNormal(hgt, w, h, strength, wrap) {
  const out = new Uint8ClampedArray(w * h * 4);
  const at = (x, y) => {
    if (wrap) { x = (x + w) % w; y = (y + h) % h; } else {
      x = x < 0 ? 0 : x >= w ? w - 1 : x;
      y = y < 0 ? 0 : y >= h ? h - 1 : y;
    }
    return hgt[y * w + x];
  };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const tl = at(x - 1, y - 1), t = at(x, y - 1), tr = at(x + 1, y - 1);
      const l = at(x - 1, y), r = at(x + 1, y);
      const bl = at(x - 1, y + 1), b = at(x, y + 1), br = at(x + 1, y + 1);
      const dx = (tr + 2 * r + br) - (tl + 2 * l + bl);
      const dyRow = (bl + 2 * b + br) - (tl + 2 * t + tr);
      let nx = -dx * strength;
      let ny = dyRow * strength; // = -dh/dv
      let nz = 1;
      const inv = 1 / Math.hypot(nx, ny, nz);
      nx *= inv; ny *= inv; nz *= inv;
      const j = (y * w + x) * 4;
      out[j] = (nx * 0.5 + 0.5) * 255;
      out[j + 1] = (ny * 0.5 + 0.5) * 255;
      out[j + 2] = (nz * 0.5 + 0.5) * 255;
      out[j + 3] = 255;
    }
  }
  return out;
}

function normalTexture(n, w, h, wrap) {
  return toTexture(w, h, (d) => d.set(n), { wrap, srgb: false });
}

// ---------- body scales ----------
// u (x) runs along the body and tiles; v (y) wraps around it once.
// v = 0.5 is the spine (dorsal), v = 0 / 1 the belly.
export function makeScaleTextures(opts = {}) {
  const N = opts.size || 512;
  const seed = opts.seed == null ? 1 : opts.seed;
  const top = hexToRgb(opts.top || '#6E1E3A');
  const belly = hexToRgb(opts.belly || '#C9A26B');
  const accent = hexToRgb(opts.accent || '#F2C46D');
  const rand = mulberry32(seed);

  const C = 10; // scale columns along x
  const R = 24; // scale rows around (even so rows tile)
  const cw = N / C, ch = N / R;
  const PLATES = 16; // belly plates along x

  // Per-scale random values
  const jit = new Float32Array(C * R * 3);
  for (let i = 0; i < jit.length; i++) jit[i] = rand();

  const micro = makeFbm(32, 32, 3, seed + 7);
  const mottle = makeFbm(4, 8, 4, seed + 13);

  const H = new Float32Array(N * N);
  const Rr = new Uint8ClampedArray(N * N), Gg = new Uint8ClampedArray(N * N), Bb = new Uint8ClampedArray(N * N);
  const Rough = new Float32Array(N * N);

  // Canvas row y -> v = 1 - (y + 0.5) / N
  for (let y = 0; y < N; y++) {
    const v = 1 - (y + 0.5) / N;
    const dB = Math.min(v, 1 - v); // distance to belly centerline (0 .. 0.5)
    const bellyW = 1 - smoothstep(0.15, 0.24, dB); // 1 on the belly
    const dorsal = smoothstep(0.2, 0.5, dB); // 1 along the spine
    const row = Math.floor(y / ch);
    for (let x = 0; x < N; x++) {
      const u = (x + 0.5) / N;
      const idx = y * N + x;

      // ---- scales: find the top-most scale covering this pixel ----
      let best = -1e9, bh = 0, bEdge = 1, bShadow = 0, bId = 0, found = false;
      for (let dj = -1; dj <= 1; dj++) {
        const j = row + dj;
        const jr = ((j % R) + R) % R;
        const cy = (j + 0.5) * ch;
        const off = (jr & 1) * 0.5;
        const col = Math.floor(x / cw - off);
        for (let di = 0; di <= 1; di++) {
          const i = col + di;
          const cx = (i + 0.5 + off) * cw;
          // a: 0 at the scale's center, + toward its free tip (backward, -x)
          const a = (cx - x) / cw;
          const b = (y - cy) / ch;
          if (a < -0.35 || a > 1.0) continue;
          // teardrop: ellipse centred at a = 0.32, pointier toward the tip
          const ea = (a - 0.32) / 0.67;
          const taper = 1 - 0.18 * Math.max(0, ea);
          const eb = b / (1.15 * taper);
          const d2 = ea * ea + eb * eb;
          if (d2 >= 1) continue;
          // forward scales overlap the ones behind them
          const prio = cx + (dj === 0 ? 0.01 : 0);
          if (prio > best) {
            best = prio;
            found = true;
            const d = Math.sqrt(d2);
            // dome + lift toward the free edge + a faint central keel
            const dome = Math.sqrt(1 - d2);
            const lift = 0.35 + 0.65 * smoothstep(-0.35, 0.9, a);
            const keel = 0.12 * Math.max(0, 1 - Math.abs(b) / 0.25) * smoothstep(-0.2, 0.6, a);
            bh = (dome * 0.75 + 0.25) * lift + keel;
            // fall off sharply at the rim so the overlap casts a step
            bh *= smoothstep(1.0, 0.86, d) * 0.6 + 0.4;
            bEdge = d;
            bShadow = smoothstep(0.2, -0.3, a); // base tucked under the scale in front
            const ii = ((i % C) + C) % C;
            bId = (jr * C + ii) * 3;
          }
        }
      }

      const mn = micro(u, v);
      const mt = mottle(u, v);

      // scale color
      let sr, sg, sb, sh, srough;
      if (found) {
        const vj = 0.82 + jit[bId] * 0.32; // value jitter
        const hj = (jit[bId + 1] - 0.5) * 0.12; // hue-ish jitter
        // side colour drifts toward the belly tint
        const side = 1 - dorsal;
        let cr = top[0] + (belly[0] - top[0]) * side * 0.35;
        let cg = top[1] + (belly[1] - top[1]) * side * 0.35;
        let cb = top[2] + (belly[2] - top[2]) * side * 0.35;
        cr *= vj * (1 + hj); cg *= vj; cb *= vj * (1 - hj);
        // lighter accent rim on the free edge
        const rim = smoothstep(0.72, 0.98, bEdge) * 0.35;
        cr += (accent[0] - cr) * rim; cg += (accent[1] - cg) * rim; cb += (accent[2] - cb) * rim;
        // occlusion where the scale slides under its neighbour, and at the rim
        const ao = (1 - 0.55 * bShadow) * (1 - 0.25 * smoothstep(0.9, 1.0, bEdge));
        const mm = 0.85 + 0.3 * mt;
        sr = cr * ao * mm; sg = cg * ao * mm; sb = cb * ao * mm;
        sh = bh * (1 - 0.35 * bShadow) + (mn - 0.5) * 0.06;
        srough = 0.38 + 0.2 * smoothstep(0.5, 1, bEdge) + 0.35 * bShadow + (mn - 0.5) * 0.08;
      } else {
        sr = top[0] * 0.2; sg = top[1] * 0.2; sb = top[2] * 0.2;
        sh = 0; srough = 0.85;
      }

      // belly plates
      let pr = 0, pg = 0, pb = 0, ph = 0, prough = 0.6;
      if (bellyW > 0) {
        const pu = u * PLATES;
        const f = pu - Math.floor(pu); // 0..1 within a plate; plates overlap backward
        // each plate rises from its front groove and rolls off at the back
        const prof = smoothstep(0.0, 0.12, f) * (1 - 0.55 * smoothstep(0.55, 1.0, f));
        const groove = 1 - smoothstep(0.0, 0.1, f);
        // plates curve slightly and have a faint lateral crease at the midline
        const lateral = 1 - Math.pow(dB / 0.24, 2) * 0.4;
        const crease = 0.08 * (1 - smoothstep(0, 0.012, Math.abs(dB - 0.0)));
        ph = prof * 0.85 * lateral - crease + (mn - 0.5) * 0.05 + (mt - 0.5) * 0.04;
        const pid = Math.floor(pu) % PLATES;
        const pj = 0.9 + hash2(pid, 3, seed) * 0.18;
        const ao = 1 - 0.5 * groove;
        const mm = 0.9 + 0.2 * mt;
        pr = belly[0] * pj * ao * mm; pg = belly[1] * pj * ao * mm; pb = belly[2] * pj * ao * mm;
        prough = 0.58 + 0.25 * groove + (mn - 0.5) * 0.08;
      }

      const w = bellyW;
      H[idx] = sh * (1 - w) + ph * w;
      Rr[idx] = sr * (1 - w) + pr * w;
      Gg[idx] = sg * (1 - w) + pg * w;
      Bb[idx] = sb * (1 - w) + pb * w;
      Rough[idx] = srough * (1 - w) + prough * w;
    }
  }

  const normal = heightToNormal(H, N, N, 2.2, true);
  return {
    map: toTexture(N, N, rgbFill(Rr, Gg, Bb), { wrap: true, srgb: true }),
    normalMap: normalTexture(normal, N, N, true),
    roughnessMap: toTexture(N, N, grayFill(Rough), { wrap: true, srgb: false }),
  };
}

// ---------- wing membranes ----------
// u: across a panel between two bones (0..1); v: from the root (0) to the trailing edge (1).
export function makeMembraneTextures(opts = {}) {
  const N = opts.size || 512;
  const seed = opts.seed == null ? 3 : opts.seed;
  const base = hexToRgb(opts.color || '#8A2440');
  const vein = hexToRgb(opts.vein || '#3A0B1C');
  const rand = mulberry32(seed + 99);

  // Vein field drawn by branching random walks from the root toward the trailing edge
  const V = new Float32Array(N * N);
  function stamp(px, py, r, s) {
    const x0 = Math.max(0, Math.floor(px - r - 1)), x1 = Math.min(N - 1, Math.ceil(px + r + 1));
    const y0 = Math.max(0, Math.floor(py - r - 1)), y1 = Math.min(N - 1, Math.ceil(py + r + 1));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const d = Math.hypot(x - px, y - py) / (r + 0.5);
        if (d < 1) {
          const k = (1 - d * d) * s;
          const i = y * N + x;
          if (k > V[i]) V[i] = k;
        }
      }
    }
  }
  // x = u*N, y (canvas row) = (1 - v) * N
  function grow(u, v, ang, width, depth) {
    let x = u * N, y = (1 - v) * N;
    let steps = 0;
    const maxSteps = 900;
    while (steps++ < maxSteps && width > 0.35 && y > -2 && x > -2 && x < N + 2) {
      stamp(x, y, width, Math.min(1, 0.55 + width * 0.25));
      ang += (rand() - 0.5) * 0.28;
      // keep heading toward the trailing edge (up the canvas)
      ang += (-Math.PI / 2 - ang) * 0.04;
      x += Math.cos(ang) * 1.5;
      y += Math.sin(ang) * 1.5;
      width *= 0.9975;
      if (depth < 4 && rand() < 0.012) {
        const side = rand() < 0.5 ? -1 : 1;
        grow(x / N, 1 - y / N, ang + side * (0.5 + rand() * 0.5), width * 0.62, depth + 1);
        width *= 0.88;
      }
    }
  }
  const trunks = 5;
  for (let t = 0; t < trunks; t++) {
    const u0 = (t + 0.5) / trunks + (rand() - 0.5) * 0.08;
    grow(u0, 0, -Math.PI / 2 + (rand() - 0.5) * 0.5, 3.2 + rand() * 1.2, 0);
  }
  // veins along the bones at both panel edges
  for (let y = 0; y < N; y++) { stamp(4, y, 2.6, 0.9); stamp(N - 5, y, 2.6, 0.9); }

  const mottle = makeFbm(4, 4, 4, seed + 5);
  const fine = makeFbm(32, 32, 3, seed + 11);
  const wobble = makeFbm(3, 2, 3, seed + 17);

  const H = new Float32Array(N * N);
  const Rr = new Uint8ClampedArray(N * N), Gg = new Uint8ClampedArray(N * N), Bb = new Uint8ClampedArray(N * N);
  const Er = new Uint8ClampedArray(N * N), Eg = new Uint8ClampedArray(N * N), Eb = new Uint8ClampedArray(N * N);
  const Rough = new Float32Array(N * N);
  // Warm magical glow tint from the base colour
  const glow = [Math.min(255, base[0] * 1.6 + 60), Math.min(255, base[1] * 1.3 + 30), Math.min(255, base[2] * 1.2 + 40)];

  for (let y = 0; y < N; y++) {
    const v = 1 - (y + 0.5) / N;
    for (let x = 0; x < N; x++) {
      const u = (x + 0.5) / N;
      const i = y * N + x;
      const m = mottle(u, v);
      const f = fine(u, v);
      const vn = V[i];
      // wrinkles roughly parallel to the trailing edge
      const wv = v * 46 + wobble(u, v) * 9 + u * 3;
      const wr = Math.sin(wv * Math.PI * 2);
      const wrinkle = (wr * wr * wr) * 0.5 * (0.3 + 0.7 * smoothstep(0.1, 0.9, v)) * smoothstep(0.35, 0.75, f);
      H[i] = vn * 0.45 + wrinkle * 0.05 + (f - 0.5) * 0.08 + (m - 0.5) * 0.1;

      // thinner (lighter) toward the trailing edge, a little darker near the bones
      const thin = 0.72 + 0.4 * smoothstep(0.0, 1.0, v) - 0.15 * (1 - smoothstep(0, 0.08, Math.min(u, 1 - u)));
      const mm = (0.82 + 0.36 * m) * (0.95 + 0.1 * f) * thin;
      let r = base[0] * mm, g = base[1] * mm, b = base[2] * mm;
      const vk = Math.min(1, vn * 1.2);
      r += (vein[0] - r) * vk; g += (vein[1] - g) * vk; b += (vein[2] - b) * vk;
      Rr[i] = r; Gg[i] = g; Bb[i] = b;

      // emissive: glowing veins + soft glow toward the trailing edge
      const e = Math.min(1, vn * 0.55 * (0.5 + 0.5 * v) + smoothstep(0.72, 1.0, v) * 0.32 * (0.7 + 0.6 * m));
      Er[i] = glow[0] * e; Eg[i] = glow[1] * e; Eb[i] = glow[2] * e;

      Rough[i] = 0.62 + (f - 0.5) * 0.12 - vn * 0.1 + wrinkle * 0.04;
    }
  }

  const normal = heightToNormal(H, N, N, 1.3, false);
  return {
    map: toTexture(N, N, rgbFill(Rr, Gg, Bb), { wrap: false, srgb: true }),
    normalMap: normalTexture(normal, N, N, false),
    roughnessMap: toTexture(N, N, grayFill(Rough), { wrap: false, srgb: false }),
    emissiveMap: toTexture(N, N, rgbFill(Er, Eg, Eb), { wrap: false, srgb: true }),
  };
}

// ---------- horns, claws, spikes ----------
// u along the length (0 base .. 1 tip), v around.
export function makeHornTextures(opts = {}) {
  const N = opts.size || 256;
  const col = hexToRgb(opts.color || '#3B2A22');
  const tip = hexToRgb(opts.tip || '#F0DDB0');
  const seed = opts.seed == null ? 5 : opts.seed;
  const streak = makeFbm(2, 16, 4, seed);
  const ringN = makeFbm(8, 2, 3, seed + 3);
  const fine = makeFbm(32, 32, 2, seed + 9);

  const H = new Float32Array(N * N);
  const Rr = new Uint8ClampedArray(N * N), Gg = new Uint8ClampedArray(N * N), Bb = new Uint8ClampedArray(N * N);
  const Rough = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    const v = 1 - (y + 0.5) / N;
    for (let x = 0; x < N; x++) {
      const u = (x + 0.5) / N;
      const i = y * N + x;
      // growth rings: dense at the base, fading toward the polished tip
      const ring = Math.sin((u * 20 + ringN(u, v) * 1.5) * Math.PI * 2);
      const ringAmt = 1 - smoothstep(0.55, 0.95, u);
      const s = streak(u, v);
      const fn = fine(u, v);
      H[i] = ring * 0.5 * ringAmt + (s - 0.5) * 0.25 + (fn - 0.5) * 0.05;
      const t = smoothstep(0.15, 0.95, u);
      const k = 0.8 + 0.35 * s + (ring > 0.7 ? 0.06 : 0) * ringAmt;
      Rr[i] = (col[0] + (tip[0] - col[0]) * t) * k;
      Gg[i] = (col[1] + (tip[1] - col[1]) * t) * k;
      Bb[i] = (col[2] + (tip[2] - col[2]) * t) * k;
      Rough[i] = 0.38 - 0.13 * t + (ring < -0.6 ? 0.08 : 0) * ringAmt + (fn - 0.5) * 0.05;
    }
  }
  const normal = heightToNormal(H, N, N, 1.6, true);
  return {
    map: toTexture(N, N, rgbFill(Rr, Gg, Bb), { wrap: true, srgb: true }),
    normalMap: normalTexture(normal, N, N, true),
    roughnessMap: toTexture(N, N, grayFill(Rough), { wrap: true, srgb: false }),
  };
}
