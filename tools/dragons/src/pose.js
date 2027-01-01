// Layered procedural animation for the dragon skeleton.
//
// Every bone has an identity rotation in the bind pose, so a rotation set here
// is expressed in dragon axes: +X forward, +Y up, +Z the dragon's right.
//   about Z: + pitches up    about Y: + turns left    about X: + rolls right
//
// Each joint is a blend of whole-animal poses (glide, wingbeat, dive tuck,
// braking flare) with inertia on top: legs hang on springs, and the tail is a
// chain that follows the body late instead of waving by itself.
import * as THREE from 'three';

const { clamp, lerp } = THREE.MathUtils;
const X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1);
const DOWNSTROKE = 0.58; // share of each beat spent pushing down

// Wingbeat phase (0..1) -> angle: 0..PI on the downstroke, PI..2PI on the upstroke.
function beatAngle(p) {
  p -= Math.floor(p);
  return p < DOWNSTROKE ? (Math.PI * p) / DOWNSTROKE : Math.PI * (1 + (p - DOWNSTROKE) / (1 - DOWNSTROKE));
}

// Damped spring for a single angle.
class Spring {
  constructor(freq, damp) { this.w = freq * Math.PI * 2; this.z = damp; this.x = 0; this.v = 0; this.fresh = true; }
  step(target, dt) {
    if (this.fresh) { this.x = target; this.v = 0; this.fresh = false; return this.x; }
    this.v += (this.w * this.w * (target - this.x) - 2 * this.z * this.w * this.v) * dt;
    this.x += this.v * dt;
    return this.x;
  }
}

// Leg poses: pitch of each joint (relative to its parent), sideways splay, toe curl and toe spread.
const HIND = {
  cruise: [-1.26, 0.5, -0.95, -0.5, 0.05, 0.1],
  dive:   [0.62, -1.02, 0.85, -0.75, 0.02, 0.0],
  flare:  [0.5, 0.62, -0.5, 0.3, 0.2, 1.0],
};
const FORE = {
  cruise: [-0.72, 1.5, -1.65, -0.7, 0.0, 0.1],
  dive:   [-0.92, 1.68, -1.8, -0.9, -0.04, 0.0],
  flare:  [0.95, -0.55, 0.45, 0.25, 0.16, 1.0],
};

const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _q3 = new THREE.Quaternion();
const _v = new THREE.Vector3(), _v2 = new THREE.Vector3(), _axis = new THREE.Vector3();

export class DragonPose {
  constructor(bones) {
    this.bones = bones;
    this.rest = {};
    this.dir = {};
    for (const n in bones) this.rest[n] = bones[n].position.clone();
    // Direction each bone points in the bind pose: toward its first listed child.
    const toward = (n, child) => { if (bones[n] && bones[child]) this.dir[n] = this.rest[child].clone().normalize(); };
    for (const s of ['R', 'L']) {
      toward(`whum_${s}`, `wfore_${s}`);
      toward(`wfore_${s}`, `whand_${s}`);
      for (let f = 1; f <= 4; f++) {
        toward(`wf${f}a_${s}`, `wf${f}b_${s}`);
        toward(`wf${f}b_${s}`, `wf${f}c_${s}`);
        if (this.dir[`wf${f}b_${s}`]) this.dir[`wf${f}c_${s}`] = this.dir[`wf${f}b_${s}`].clone();
      }
    }
    this.tail = [];
    for (let i = 1; bones[`tail${i}`]; i++) {
      const next = bones[`tail${i + 1}`];
      this.tail.push({
        bone: bones[`tail${i}`],
        rest: next ? this.rest[`tail${i + 1}`].clone().normalize() : new THREE.Vector3(-1, 0, 0),
        d: new THREE.Vector3(), v: new THREE.Vector3(),
      });
    }
    this.legs = [];
    for (const s of ['R', 'L']) {
      this.legs.push(this._leg(s, ['thigh', 'shin', 'foot'], 'htoe', HIND));
      this.legs.push(this._leg(s, ['uparm', 'loarm', 'hand'], 'ftoe', FORE));
    }
    this.jaw = new Spring(3.2, 0.8);
    this.drive = { billow: 0, flutter: 0 };
    this.reset();
  }

  _leg(side, names, toe, poses) {
    return {
      side, names, toe, poses, hind: toe === 'htoe', offset: (side === 'R' ? 0 : 0.16) + (toe === 'htoe' ? 0 : 0.3),
      // Lighter, further joints swing faster but overshoot more.
      s: [new Spring(1.5, 0.6), new Spring(1.9, 0.5), new Spring(2.3, 0.45), new Spring(2.8, 0.5), new Spring(1.5, 0.7), new Spring(1.8, 0.8)],
    };
  }

  reset() {
    this.phase = 0;
    this.time = 0;
    for (const t of this.tail) t.fresh = true;
    for (const l of this.legs) for (const s of l.s) s.fresh = true;
    this.jaw.fresh = true;
  }

  set(name, q, mirror) {
    const b = this.bones[name];
    if (!b) return;
    if (mirror) b.quaternion.set(-q.x, -q.y, q.z, q.w); else b.quaternion.copy(q);
  }

  /**
   * state: quaternion (root, world), flap 0..1, flapRate Hz, tuck 0..1, flare 0..1, roar 0..1,
   *        load (g), lookYaw, lookPitch, lookRoll, yawRate, pitchRate, rollRate, accel (body axes, in g), speed 0..1
   */
  update(dt, state) {
    // Springs want small steps; slow frames get several.
    const n = Math.max(1, Math.ceil(dt / (1 / 90)));
    for (let i = 0; i < n; i++) this._step(dt / n, state, i === n - 1);
  }

  _step(dt, s, last) {
    this.time += dt;
    this.phase += dt * s.flapRate;
    const body = this._body(s);
    this._wings(s, 1, 'R', last);
    this._wings(s, -1, 'L', last);
    this._neck(s, body, dt);
    this._legs(s, dt);
    this._tail(s, dt);
  }

  _body(s) {
    const B = this.bones, t = this.time;
    const a = beatAngle(this.phase), push = Math.sin(a) * s.flap;
    // The body sinks as the wings rise and is heaved up by the downstroke.
    const a2 = beatAngle(this.phase - 0.06);
    const heave = -0.34 * Math.sin(a2) * s.flap + 0.03 * Math.sin(t * 1.1) * (1 - s.flap);
    B.hips.position.copy(this.rest.hips);
    B.hips.position.y += heave;
    const pitch = 0.075 * Math.sin(beatAngle(this.phase - 0.12)) * s.flap + 0.012 * Math.sin(t * 0.9);
    const bendYaw = clamp(s.yawRate * 0.05, -0.07, 0.07);
    const arch = clamp((s.load - 1) * 0.02, -0.04, 0.05) + 0.05 * s.flare - 0.03 * s.tuck;
    const spine = (name, pz, k) => {
      _q.setFromAxisAngle(Z, pz).multiply(_q2.setFromAxisAngle(Y, bendYaw * k));
      this.set(name, _q);
    };
    spine('hips', pitch, 0.4);
    spine('spine1', -pitch * 0.5 + arch, 1);
    spine('spine2', -pitch * 0.3 + arch, 1);
    spine('chest', -0.03 * push + arch * 0.6, 1);
    // Breathing: the rib cage swells, undone at the chest so nothing else scales.
    const br = 0.5 + 0.5 * Math.sin(t * 2.1), ky = 1 + 0.016 * br + 0.03 * s.roar, kz = 1 + 0.024 * br + 0.04 * s.roar;
    B.spine2.scale.set(1, ky, kz);
    B.chest.scale.set(1, 1 / ky, 1 / kz);
    return { heave, pitch: pitch * 0.2 + arch * 2.6 - 0.03 * push, yaw: bendYaw * 3.4 };
  }

  _wings(s, side, S, last) {
    const R = this.bones[`whum_${S}`];
    if (!R) return;
    const mirror = side < 0, p = this.phase, flap = s.flap, t = this.time;
    const glide = (1 - flap) * (1 - s.tuck) * (1 - s.flare);
    const swing = (lag) => Math.cos(beatAngle(p - lag)); // +1 top, -1 bottom
    const press = (lag) => Math.sin(beatAngle(p - lag)); // + pushing down, - recovering
    const recover = (lag) => { const v = Math.max(0, -press(lag)); return v * v * (3 - 2 * v); };

    // Rolling into and out of turns uses one wing more than the other; gliding needs small trims.
    const roll = clamp(s.rollRate * 0.09, -0.16, 0.16) * side; // + lowers this wing
    const trim = glide * (0.035 * Math.sin(t * 1.3 + side) + 0.02 * Math.sin(t * 2.9 + side * 2.1));

    const loadUp = clamp((s.load - 1) * 0.05, -0.06, 0.16);
    let elev = 0.1 + loadUp + flap * (0.1 + 0.6 * swing(0)) + trim - roll;
    elev = lerp(elev, 0.2, s.tuck);
    elev += s.flare * 0.16;
    const sweep = flap * (-0.17 * swing(0.02) + 0.05) - 0.06 * glide + 0.2 * s.flare - 0.3 * s.tuck;
    const twist = flap * (-0.2 * Math.max(0, press(0.02)) + 0.3 * recover(0.02)) + 0.26 * s.flare - 0.05 * s.tuck + roll * 0.5;
    // Folding: elbow first, then the wrist, then the fingers.
    const fold = (lag) => clamp(0.05 * glide + flap * 0.5 * recover(lag) + 0.86 * s.tuck * (1 - 0.3 * flap), 0, 0.92);
    const fE = fold(0), fW = fold(0.035), fF = fold(0.07);

    const up = (name, ang) => { // quaternion that lifts a bone out of the wing plane
      const d = this.dir[name];
      _axis.crossVectors(mirror ? _v.set(d.x, d.y, -d.z) : d, Y).normalize();
      return _q3.setFromAxisAngle(_axis, ang);
    };

    // Shoulder girdle carries a little of the stroke.
    _q.setFromAxisAngle(X, -elev * 0.16);
    this.set(`wshoulder_${S}`, _q, mirror);
    _q.setFromAxisAngle(X, -elev * 0.84)
      .multiply(_q2.setFromAxisAngle(Y, sweep - 0.5 * fE))
      .multiply(_q2.setFromAxisAngle(Z, twist * 0.5));
    this.set(`whum_${S}`, _q, mirror);
    // The forearm and hand trail the shoulder: air load bends them up on the way down.
    _q.setFromAxisAngle(Y, 1.0 * fE).multiply(up(`wfore_${S}`, flap * (0.12 * press(0.06) - 0.06) + 0.02)).multiply(_q2.setFromAxisAngle(Z, twist * 0.3));
    this.set(`wfore_${S}`, _q, mirror);
    _q.setFromAxisAngle(Y, -1.5 * fW + 0.05 * s.flare)
      .multiply(_q2.setFromAxisAngle(X, -(flap * 0.17 * press(0.1) + loadUp * 0.3 - 0.03)))
      .multiply(_q2.setFromAxisAngle(Z, twist * 0.35));
    this.set(`whand_${S}`, _q, mirror);
    _q.setFromAxisAngle(Y, 0.35 * fW).multiply(_q2.setFromAxisAngle(Z, -0.3 * s.flare));
    this.set(`wthumb_${S}`, _q, mirror);

    const close = [0, 0.4, 0.86, 1.3];
    for (let f = 0; f < 4; f++) {
      const lag = 0.12 + f * 0.012;
      const camber = -0.03 * f * (0.5 + 0.8 * s.flare); // rear fingers hang lower: a cupped wing
      _q.setFromAxisAngle(Y, close[f] * fF * 0.95 - 0.035 * f * s.flare)
        .multiply(up(`wf${f + 1}a_${S}`, flap * 0.1 * press(lag) + loadUp * 0.3 + camber));
      this.set(`wf${f + 1}a_${S}`, _q, mirror);
      const curl = 0.16 * fF;
      _q.copy(up(`wf${f + 1}b_${S}`, flap * 0.15 * press(lag + 0.04) + loadUp * 0.5 - 0.03 - curl * 0.4)).premultiply(_q2.setFromAxisAngle(Y, -curl));
      this.set(`wf${f + 1}b_${S}`, _q, mirror);
      _q.copy(up(`wf${f + 1}c_${S}`, flap * 0.2 * press(lag + 0.08) + loadUp * 0.8 - 0.03 - curl * 0.5)).premultiply(_q2.setFromAxisAngle(Y, -curl));
      this.set(`wf${f + 1}c_${S}`, _q, mirror);
    }

    if (last && side > 0) {
      const d = this.drive;
      d.billow = clamp(flap * (press(0.05) > 0 ? press(0.05) : 0.45 * press(0.05)) + (1 - flap) * 0.42 * s.load * (1 - s.tuck) + 0.35 * s.flare, -0.6, 1.4);
      d.flutter = clamp(0.12 + 0.35 * s.speed + 0.5 * flap * recover(0.05) + 0.35 * s.flare + 0.25 * s.tuck, 0, 1);
      d.fold = fW;
    }
  }

  _neck(s, body, dt) {
    // Flying shape: lifted at the base, levelled at the top. It straightens in the dive
    // and coils back in the flare, then lunges forward with the roar.
    const coil = clamp(0.55 + 0.9 * s.flare - 0.6 * s.tuck - 0.8 * s.roar, -0.1, 1.5);
    const S = [0.15, 0.13, 0.02, -0.11, -0.17];
    // Cancel the heave so the head travels on a steady line.
    const steady = -body.heave / 2.1;
    const K = [1.25, 0.35, -0.1, -0.55, -0.95];
    const wantP = clamp(s.lookPitch, -0.9, 0.9) - body.pitch, wantY = clamp(s.lookYaw, -1.1, 1.1) - body.yaw;
    const shareP = [0.1, 0.13, 0.17, 0.2, 0.2], shareY = [0.12, 0.15, 0.18, 0.19, 0.18];
    for (let i = 0; i < 5; i++) {
      _q.setFromAxisAngle(Y, wantY * shareY[i])
        .multiply(_q2.setFromAxisAngle(Z, S[i] * coil + steady * K[i] + wantP * shareP[i]));
      if (i > 1) _q.multiply(_q2.setFromAxisAngle(X, s.lookRoll * 0.16));
      this.set(`neck${i + 1}`, _q);
    }
    _q.setFromAxisAngle(Y, wantY * 0.18)
      .multiply(_q2.setFromAxisAngle(Z, wantP * 0.2 - 0.02 * coil + 0.2 * s.roar))
      .multiply(_q2.setFromAxisAngle(X, s.lookRoll * 0.35));
    this.set('head', _q);
    // The bind pose has the mouth about 0.2 rad open; rest is nearly shut.
    const pant = 0.03 + 0.02 * Math.sin(this.time * 2.1);
    const tremble = s.roar * 0.025 * Math.sin(this.time * 47);
    const open = this.jaw.step(pant + 0.62 * s.roar, dt) + tremble;
    _q.setFromAxisAngle(Z, 0.2 - clamp(open, 0, 0.75));
    this.set('jaw', _q);
  }

  _legs(s, dt) {
    const flap = s.flap * (1 - s.tuck);
    const cruise = Math.max(0, 1 - s.tuck - s.flare);
    for (const L of this.legs) {
      const { poses, side, hind } = L, mirror = side === 'L', sg = mirror ? -1 : 1;
      const mix = (i) => poses.cruise[i] * cruise + poses.dive[i] * s.tuck + poses.flare[i] * s.flare;
      // Inertia: limbs are left behind by acceleration, sag when the load rises.
      const swing = clamp(-s.accel.x * 0.16 - (s.load - 1) * 0.05 - s.pitchRate * 0.12, -0.35, 0.35) * (hind ? 1 : 0.6);
      const slide = clamp(-s.accel.z * 0.14 * sg - s.rollRate * 0.07 * sg, -0.22, 0.25);
      const a = beatAngle(this.phase - 0.1 - L.offset * 0.5);
      const pedal = Math.sin(a) * flap, late = Math.sin(beatAngle(this.phase - 0.24 - L.offset * 0.5)) * flap;
      const idle = Math.sin(this.time * 1.7 + L.offset * 9) * 0.05 * cruise;
      const k = hind ? 1 : 0.7;
      const th = L.s[0].step(mix(0) + swing + (0.24 * pedal) * k + idle, dt);
      const sh = L.s[1].step(mix(1) + swing * 0.5 - (0.34 * late) * k - idle, dt);
      const ft = L.s[2].step(mix(2) + swing * 0.4 + (0.3 * late) * k + idle, dt);
      const to = L.s[3].step(mix(3) - 0.28 * pedal * k + 0.12 * Math.sin(this.time * 2.3 + L.offset * 7) * (1 - s.tuck), dt);
      const sp = L.s[4].step(mix(4) + slide, dt);
      const fan = L.s[5].step(mix(5), dt);
      _q.setFromAxisAngle(X, -clamp(sp, -0.12, 0.4)).multiply(_q2.setFromAxisAngle(Z, clamp(th, hind ? -1.55 : -1.1, hind ? 1.0 : 1.3)));
      this.set(`${L.names[0]}_${side}`, _q, mirror);
      this.set(`${L.names[1]}_${side}`, _q.setFromAxisAngle(Z, hind ? clamp(sh, -1.3, 0.95) : clamp(sh, -0.8, 1.8)), mirror);
      this.set(`${L.names[2]}_${side}`, _q.setFromAxisAngle(Z, clamp(ft, hind ? -1.5 : -1.95, 1.1)), mirror);
      for (let i = 0; i < 3; i++) {
        _q.setFromAxisAngle(Y, (1 - i) * (0.26 * fan - 0.12)).multiply(_q2.setFromAxisAngle(Z, clamp(to + (i === 1 ? 0.06 : 0), -1.0, 0.6)));
        this.set(`${L.toe}${i + 1}_${side}`, _q, mirror);
      }
    }
  }

  _tail(s, dt) {
    const B = this.bones, n = this.tail.length;
    // World orientation at the tail root.
    const q = _q3.copy(s.quaternion).multiply(B.hips.quaternion);
    const lift = 0.018 * s.tuck - 0.012 * (1 - s.tuck) - 0.035 * s.flare;
    for (let i = 0; i < n; i++) {
      const T = this.tail[i], u = i / (n - 1);
      // Where this joint would sit if it were rigid: in line with the one before, with a little shape.
      const bend = -lift * (1 - 1.9 * u); // pitch about Z; the chain points to -X
      _v.copy(T.rest).applyAxisAngle(Z, bend).applyQuaternion(q);
      if (T.fresh) { T.d.copy(_v); T.v.set(0, 0, 0); T.fresh = false; }
      const w = lerp(19, 8.5, u), z = 0.72;
      T.v.addScaledVector(_v2.subVectors(_v, T.d), w * w * dt).multiplyScalar(Math.exp(-2 * z * w * dt));
      T.d.addScaledVector(T.v, dt).normalize();
      // Limit each joint so the chain can never kink.
      const max = lerp(0.14, 0.27, u), ang = _v.angleTo(T.d);
      if (ang > max) {
        T.d.copy(_v.lerp(T.d, max / ang)).normalize();
        T.v.multiplyScalar(0.9);
      }
      _q2.copy(q).invert();
      T.bone.quaternion.setFromUnitVectors(T.rest, _v2.copy(T.d).applyQuaternion(_q2));
      q.multiply(T.bone.quaternion);
    }
  }
}
