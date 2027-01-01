// Flight paths. A path is a list of points given as (screen x, screen y, distance),
// so the same move composes itself on a wide desktop and a tall phone. The points
// become one smooth (curvature-continuous) curve in the world; speed comes from
// energy (fast when low, slow when high) and bank from the real sideways pull.
import * as THREE from 'three';

const { clamp, lerp } = THREE.MathUtils;
const UP = new THREE.Vector3(0, 1, 0);
const RATE = 120; // samples per second of the baked flight

// Smooth keyframes: [[time, value], ...] with eased, overshoot-free blends.
function keys(list, t) {
  if (t <= list[0][0]) return list[0][1];
  for (let i = 1; i < list.length; i++) {
    if (t <= list[i][0]) {
      const k = (t - list[i - 1][0]) / (list[i][0] - list[i - 1][0]);
      return lerp(list[i - 1][1], list[i][1], k * k * k * (k * (k * 6 - 15) + 10));
    }
  }
  return list[list.length - 1][1];
}

const SWOOP = {
  seconds: 6.6,
  // x, y in -1..1 of the view, distance from the viewer in metres. `tall` is used on portrait screens.
  wide: [
    [-0.14, 0.80, 150], [-0.34, 0.75, 126], [-0.56, 0.67, 103], [-0.74, 0.53, 81], [-0.83, 0.34, 62], [-0.84, 0.13, 46], [-0.74, -0.04, 31],
    [-0.44, -0.14, 21.5], [0.00, -0.16, 18.5], [0.46, -0.08, 19], [0.96, 0.08, 21], [1.52, 0.32, 24], [2.15, 0.62, 28],
  ],
  tall: [
    [0.10, 0.82, 165], [-0.14, 0.77, 141], [-0.38, 0.69, 118], [-0.58, 0.56, 96], [-0.70, 0.39, 76], [-0.74, 0.20, 60], [-0.66, 0.03, 46],
    [-0.38, -0.08, 35], [0.00, -0.12, 31], [0.50, -0.05, 31], [1.15, 0.08, 33], [1.95, 0.26, 36], [2.9, 0.48, 40],
  ],
  gravity: 9.8, lift: 18, v0: 26, far: 32,
  flap: [[0, 0.8], [0.9, 0.7], [1.6, 0], [2.7, 0], [3.2, 0.75], [4.0, 0.6], [4.5, 0.15], [5.1, 1], [6.6, 1]],
  flapRate: [[0, 0.5], [4.6, 0.5], [5.4, 0.66], [7.0, 0.6], [8.4, 0.52]],
  tuck: [[1.3, 0], [2.15, 1], [2.6, 1], [3.35, 0]],
  flare: [[2.9, 0], [3.5, 0.45], [4.0, 0.55], [4.7, 0]],
  roar: [[3.45, 0], [3.8, 1], [4.6, 1], [5.05, 0]],
  fire: [[0, 0]],
  gaze: [[2.6, 0], [3.4, 0.9], [4.5, 0.8], [5.3, 0]], // how much it looks at the viewer
  opacity: [[0, 0], [0.8, 1]],
};

const FLYBY = {
  seconds: 4.8,
  wide: [
    [-1.42, 0.86, 62], [-1.14, 0.80, 58], [-0.84, 0.73, 54], [-0.52, 0.68, 51], [-0.18, 0.66, 49.5], [0.18, 0.67, 50], [0.54, 0.72, 52.5], [0.90, 0.81, 57], [1.24, 0.92, 63], [1.56, 1.04, 70],
  ],
  tall: [
    [-1.95, 0.88, 84], [-1.55, 0.84, 80], [-1.12, 0.80, 76], [-0.68, 0.77, 73], [-0.22, 0.75, 71], [0.24, 0.76, 71], [0.70, 0.78, 73], [1.16, 0.82, 77], [1.62, 0.88, 82], [2.05, 0.95, 88],
  ],
  gravity: 9.8, lift: 20, v0: 20, far: 400,
  flap: [[0, 0.8], [1.5, 0.8], [2.1, 0.1], [3.3, 0.1], [3.9, 0.9]],
  flapRate: [[0, 0.56], [5, 0.62]],
  tuck: [[0, 0]],
  flare: [[0, 0]],
  roar: [[1.6, 0], [1.95, 1], [3.1, 1], [3.5, 0]],
  fire: [[1.85, 0], [2.05, 1], [2.95, 1], [3.2, 0]],
  gaze: [[0, 0.15]],
  opacity: [[0, 1]],
};

// Uniform cubic B-spline: continuous in position, direction and curvature.
function bspline(P, u, out) {
  const n = P.length, x = clamp(u, 0, 1) * (n - 1), i = Math.min(n - 2, Math.floor(x)), t = x - i;
  const at = (k) => P[clamp(k, 0, n - 1)];
  const t2 = t * t, t3 = t2 * t;
  const a = (1 - 3 * t + 3 * t2 - t3) / 6, b = (4 - 6 * t2 + 3 * t3) / 6, c = (1 + 3 * t + 3 * t2 - 3 * t3) / 6, d = t3 / 6;
  return out.set(0, 0, 0).addScaledVector(at(i - 1), a).addScaledVector(at(i), b).addScaledVector(at(i + 1), c).addScaledVector(at(i + 2), d);
}

function gaussian(arr, sigma) { // smooth an array of vectors in time
  const r = Math.ceil(sigma * 2.5), w = [];
  let sum = 0;
  for (let i = -r; i <= r; i++) { const g = Math.exp(-(i * i) / (2 * sigma * sigma)); w.push(g); sum += g; }
  return arr.map((_, i) => {
    const o = new THREE.Vector3();
    for (let k = -r; k <= r; k++) o.addScaledVector(arr[clamp(i + k, 0, arr.length - 1)], w[k + r] / sum);
    return o;
  });
}

export class Flight {
  constructor(name, camera, { flip = false } = {}) {
    const def = name === 'flyby' ? FLYBY : SWOOP;
    this.def = def;
    this.name = name;
    this.duration = def.seconds;
    const tall = clamp((1.25 - camera.aspect) / 0.6, 0, 1); // 0 desktop, 1 phone
    const h = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)), m = flip ? -1 : 1;
    const P = def.wide.map((p, i) => {
      const q = def.tall[i], sx = lerp(p[0], q[0], tall), sy = lerp(p[1], q[1], tall), d = lerp(p[2], q[2], tall);
      return new THREE.Vector3(sx * h * camera.aspect * d * m, sy * h * d, -d);
    });
    this._bake(P, def, camera);
    this.state = {
      position: new THREE.Vector3(), quaternion: new THREE.Quaternion(), velocity: new THREE.Vector3(), accel: new THREE.Vector3(),
      flap: 0, flapRate: 0.5, tuck: 0, flare: 0, roar: 0, fire: 0, load: 1, lookYaw: 0, lookPitch: 0, lookRoll: 0,
      yawRate: 0, pitchRate: 0, rollRate: 0, speed: 0, opacity: 1,
    };
  }

  _bake(P, def, camera) {
    // 1. Arc length table
    const N = 1600, pts = [], len = [0], p = new THREE.Vector3();
    for (let i = 0; i <= N; i++) {
      pts.push(bspline(P, i / N, p).clone());
      if (i) len.push(len[i - 1] + pts[i].distanceTo(pts[i - 1]));
    }
    const total = len[N];
    const at = (s, out) => {
      let a = 0, b = N;
      while (b - a > 1) { const c = (a + b) >> 1; if (len[c] <= s) a = c; else b = c; }
      return out.lerpVectors(pts[a], pts[b], clamp((s - len[a]) / (len[b] - len[a] || 1), 0, 1));
    };
    // 2. Speed from energy, then scaled so the flight lasts exactly `seconds`
    const top = Math.max(...pts.map((q) => q.y));
    // (and it covers ground quicker while it is only a speck, so the time goes to the close pass)
    const speedAt = (q) => Math.sqrt(def.v0 * def.v0 + 2 * def.gravity * (top - q.y)) * (1 + q.distanceTo(camera.position) / def.far);
    let time = 0;
    for (let i = 1; i <= N; i++) time += (len[i] - len[i - 1]) / speedAt(pts[i]);
    const k = time / def.seconds;
    const n = Math.ceil(def.seconds * RATE), pos = [];
    let s = 0;
    for (let i = 0; i <= n; i++) {
      pos.push(at(s, new THREE.Vector3()));
      // midpoint step
      const v1 = speedAt(pos[i]) * k, mid = at(Math.min(total, s + v1 / RATE / 2), p);
      s = Math.min(total, s + (speedAt(mid) * k) / RATE);
    }
    // 3. Velocity and acceleration
    const d = (a, i) => new THREE.Vector3().subVectors(a[Math.min(n, i + 1)], a[Math.max(0, i - 1)]).multiplyScalar(RATE / (Math.min(n, i + 1) - Math.max(0, i - 1)));
    const vel = gaussian(pos.map((_, i) => d(pos, i)), 6);
    const acc = gaussian(vel.map((_, i) => d(vel, i)), 24);
    // 4. Orientation: the lift vector (pull of the turn plus gravity) is "up".
    const quat = [], m4 = new THREE.Matrix4(), f = new THREE.Vector3(), u = new THREE.Vector3(), r = new THREE.Vector3(), q2 = new THREE.Quaternion();
    for (let i = 0; i <= n; i++) {
      const t = i / RATE;
      f.copy(vel[i]).normalize();
      u.copy(acc[i]).addScaledVector(f, -acc[i].dot(f)).addScaledVector(UP, def.lift);
      u.addScaledVector(f, -u.dot(f)).normalize();
      r.crossVectors(f, u);
      const q = new THREE.Quaternion().setFromRotationMatrix(m4.makeBasis(f, u, r));
      // Angle of attack: a little always, a lot when braking, none in the dive.
      const aoa = 0.07 * (1 - keys(def.tuck, t)) + 0.36 * keys(def.flare, t);
      q.multiply(q2.setFromAxisAngle(new THREE.Vector3(0, 0, 1), aoa));
      if (i && q.dot(quat[i - 1]) < 0) q.set(-q.x, -q.y, -q.z, -q.w);
      quat.push(q);
    }
    const maxV = Math.max(...vel.map((v) => v.length()));
    Object.assign(this, { n, pos, vel, acc, quat, maxV, eye: camera.position.clone() });
  }

  /** Fill and return this.state for time t (seconds). */
  sample(t) {
    const S = this.state, D = this.def, x = clamp(t * RATE, 0, this.n), i = Math.min(this.n - 1, Math.floor(x)), k = x - i;
    S.position.lerpVectors(this.pos[i], this.pos[i + 1], k);
    S.velocity.lerpVectors(this.vel[i], this.vel[i + 1], k);
    S.quaternion.slerpQuaternions(this.quat[i], this.quat[i + 1], k);
    const inv = (this._inv ||= new THREE.Quaternion()).copy(S.quaternion).invert();
    S.accel.lerpVectors(this.acc[i], this.acc[i + 1], k).applyQuaternion(inv).multiplyScalar(1 / D.lift).clampScalar(-2.5, 2.5);
    S.load = clamp(1 + S.accel.y, 0.3, 3);
    // Angular rates, in body axes
    const w = Math.round(0.05 * RATE), a = this.quat[Math.max(0, i - w)], b = this.quat[Math.min(this.n, i + w)];
    const dq = (this._dq ||= new THREE.Quaternion()).copy(a).invert().multiply(b);
    const g = (2 * Math.sign(dq.w || 1)) / 0.1;
    S.rollRate = dq.x * g; S.yawRate = dq.y * g; S.pitchRate = dq.z * g;
    S.speed = S.velocity.length() / this.maxV;
    for (const c of ['flap', 'flapRate', 'tuck', 'flare', 'roar', 'fire', 'opacity']) S[c] = keys(D[c], t);
    // Look ahead along the path, and at the viewer when it wants to be seen.
    const ahead = this.pos[Math.min(this.n, i + Math.round(0.55 * RATE))], v = (this._v ||= new THREE.Vector3());
    const look = (this._l ||= new THREE.Vector3()).subVectors(ahead, S.position);
    if (look.lengthSq() < 1) look.copy(S.velocity);
    look.normalize();
    const gaze = keys(D.gaze, t);
    if (gaze > 0) look.lerp(v.subVectors(this.eye, S.position).normalize(), gaze).normalize();
    look.applyQuaternion(inv);
    const yaw = Math.atan2(-look.z, Math.max(0.05, look.x)), pitch = Math.asin(clamp(look.y, -1, 1));
    S.lookYaw = clamp(yaw, -1.05, 1.05); S.lookPitch = clamp(pitch, -0.75, 0.8);
    // Keep the head closer to level than the body.
    v.copy(UP).applyQuaternion(inv);
    S.lookRoll = clamp(Math.atan2(v.z, Math.max(0.15, v.y)) * 0.6, -0.8, 0.8);
    return S;
  }
}
