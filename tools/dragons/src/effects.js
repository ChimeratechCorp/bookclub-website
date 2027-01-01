// Magical effects for the dragons: fire breath, fairy-dust sparkle trails,
// and a twinkling night sky with fireflies and soft nebula wisps.
// Every system is a single pooled THREE.Points (or a few planes) with a
// procedural shader, so no texture files are needed.
import * as THREE from 'three';

// ---------- shared helpers ----------

// Size attenuation: a point of world size S at view depth z covers
// S * proj[1][1] * (viewportHeight / 2) / z pixels.
const POINT_SIZE_GLSL = /* glsl */ `
  uniform float uPixelRatio;
  uniform float uViewH;
  float pointSize(float worldSize, vec4 mv) {
    return worldSize * projectionMatrix[1][1] * uViewH * 0.5 * uPixelRatio / max(0.001, -mv.z);
  }
`;

const _size = new THREE.Vector2();
function attachViewUniforms(points, uniforms, owner) {
  points.onBeforeRender = (renderer) => {
    renderer.getSize(_size);
    uniforms.uViewH.value = _size.y;
    if (!owner._manualPR) uniforms.uPixelRatio.value = renderer.getPixelRatio();
  };
}

function baseUniforms() {
  return {
    uPixelRatio: { value: 1 },
    uViewH: { value: 800 },
    uTime: { value: 0 },
  };
}

// Cheap smooth pseudo-turbulence (sum of sines), returns into out.
function turbulence(x, y, z, t, out) {
  out.x = Math.sin(y * 1.7 + t * 3.1) + Math.sin(z * 2.3 - t * 2.2) * 0.6;
  out.y = Math.sin(z * 1.9 + t * 2.7) + Math.sin(x * 2.1 + t * 1.6) * 0.6;
  out.z = Math.sin(x * 1.3 - t * 2.9) + Math.sin(y * 2.6 + t * 2.0) * 0.6;
  return out;
}

// ---------- 1. Fire breath ----------

const FIRE_VERT = /* glsl */ `
  ${POINT_SIZE_GLSL}
  attribute float aAge;   // 0..1, >1 means dead
  attribute float aSize;
  attribute float aSeed;
  varying float vAge;
  varying float vSeed;
  void main() {
    vAge = aAge;
    vSeed = aSeed;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float grow = mix(0.55, 2.8, pow(clamp(aAge, 0.0, 1.0), 0.7));
    gl_PointSize = aAge > 1.0 ? 0.0 : pointSize(aSize * grow, mv);
  }
`;

const FLAME_FRAG = /* glsl */ `
  uniform float uTime;
  uniform float uGain;
  varying float vAge;
  varying float vSeed;
  vec3 fireRamp(float a) {
    vec3 white = vec3(1.0, 0.92, 0.7);
    vec3 yellow = vec3(1.0, 0.62, 0.12);
    vec3 orange = vec3(1.0, 0.30, 0.03);
    vec3 red = vec3(0.7, 0.06, 0.02);
    vec3 dark = vec3(0.2, 0.02, 0.02);
    vec3 c = mix(white, yellow, smoothstep(0.0, 0.08, a));
    c = mix(c, orange, smoothstep(0.08, 0.24, a));
    c = mix(c, red, smoothstep(0.24, 0.42, a));
    c = mix(c, dark, smoothstep(0.42, 0.6, a));
    return c;
  }
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    if (r > 1.0) discard;
    // Wobbly, licking edge instead of a perfect disc
    float ang = atan(p.y, p.x);
    float edge = 1.0 - 0.18 * sin(ang * 5.0 + vSeed * 40.0 + uTime * 9.0) * smoothstep(0.1, 0.6, vAge);
    float soft = smoothstep(edge, 0.0, r);
    soft *= soft;
    float flicker = 0.8 + 0.2 * sin(uTime * 37.0 + vSeed * 91.0);
    float fade = (1.0 - smoothstep(0.3, 0.62, vAge)) * smoothstep(0.0, 0.03, vAge + 0.01);
    float intensity = mix(2.2, 0.9, smoothstep(0.0, 0.35, vAge)); // hot core blooms
    vec3 col = fireRamp(vAge) * intensity * flicker * uGain;
    gl_FragColor = vec4(col * soft * fade, 1.0);
  }
`;

const SMOKE_FRAG = /* glsl */ `
  uniform float uTime;
  varying float vAge;
  varying float vSeed;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    if (r > 1.0) discard;
    float ang = atan(p.y, p.x);
    float edge = 1.0 - 0.15 * sin(ang * 3.0 + vSeed * 17.0 + uTime * 2.0);
    float soft = smoothstep(edge, 0.0, r);
    float a = smoothstep(0.38, 0.58, vAge) * (1.0 - smoothstep(0.7, 1.0, vAge));
    // Smoke lit from below by the fire: warm ember tint fading to dusky purple
    vec3 col = mix(vec3(0.16, 0.05, 0.05), vec3(0.07, 0.04, 0.09), smoothstep(0.5, 0.9, vAge));
    gl_FragColor = vec4(col, soft * a * 0.5);
  }
`;

export class FireBreath {
  constructor(scene, opts = {}) {
    this.scene = scene;
    this.count = opts.count || 1500;
    this.rate = opts.rate || 600; // particles per second at full power
    this.speed = opts.speed || 13; // initial speed, world units / s
    this.size = opts.size || 0.42; // base world size of a puff
    this.life = opts.life || 1.1; // seconds
    const n = this.count;

    this.pos = new Float32Array(n * 3);
    this.vel = new Float32Array(n * 3);
    this.age = new Float32Array(n).fill(2);
    this.maxLife = new Float32Array(n).fill(1);
    this.sizes = new Float32Array(n);
    this.seeds = new Float32Array(n);
    for (let i = 0; i < n; i++) this.seeds[i] = Math.random();
    this.head = 0;
    this.carry = 0;
    this.time = 0;

    const geo = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage);
    this.ageAttr = new THREE.BufferAttribute(this.age, 1).setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr = new THREE.BufferAttribute(this.sizes, 1).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', this.posAttr);
    geo.setAttribute('aAge', this.ageAttr);
    geo.setAttribute('aSize', this.sizeAttr);
    geo.setAttribute('aSeed', new THREE.BufferAttribute(this.seeds, 1));
    this.geometry = geo;

    this.uniforms = baseUniforms();
    this.uniforms.uGain = { value: opts.gain || 0.24 };
    this.flameMat = new THREE.ShaderMaterial({
      uniforms: this.uniforms, vertexShader: FIRE_VERT, fragmentShader: FLAME_FRAG,
      blending: THREE.AdditiveBlending, depthWrite: false, transparent: true,
    });
    this.smokeMat = new THREE.ShaderMaterial({
      uniforms: this.uniforms, vertexShader: FIRE_VERT, fragmentShader: SMOKE_FRAG,
      blending: THREE.NormalBlending, depthWrite: false, transparent: true,
    });
    this.smoke = new THREE.Points(geo, this.smokeMat);
    this.flame = new THREE.Points(geo, this.flameMat);
    for (const p of [this.smoke, this.flame]) {
      p.frustumCulled = false;
      attachViewUniforms(p, this.uniforms, this);
    }
    this.smoke.renderOrder = 10;
    this.flame.renderOrder = 11;
    scene.add(this.smoke, this.flame);

    this.light = new THREE.PointLight(0xff7a2a, 0, opts.lightDistance || 14, 1.6);
    this.lightMax = opts.lightIntensity || 60;
    scene.add(this.light);
    this._amount = 0;
    this._t = new THREE.Vector3();
  }

  setPixelRatio(pr) { this._manualPR = true; this.uniforms.uPixelRatio.value = pr; }

  emit(position, direction, power = 1, dt = 1 / 60) {
    if (power <= 0) return;
    this.carry += this.rate * power * dt;
    const spread = 0.18;
    // Build a basis around the direction for the cone spread
    const d = direction;
    let ux = -d.y, uy = d.x, uz = 0;
    if (Math.abs(d.z) > 0.9) { ux = 0; uy = -d.z; uz = d.y; }
    const ul = Math.hypot(ux, uy, uz) || 1; ux /= ul; uy /= ul; uz /= ul;
    const vx = d.y * uz - d.z * uy, vy = d.z * ux - d.x * uz, vz = d.x * uy - d.y * ux;
    while (this.carry >= 1) {
      this.carry -= 1;
      const i = this.head;
      this.head = (this.head + 1) % this.count;
      const a = Math.random() * Math.PI * 2, r = Math.sqrt(Math.random()) * spread;
      const ca = Math.cos(a) * r, sa = Math.sin(a) * r;
      const dx = d.x + ux * ca + vx * sa, dy = d.y + uy * ca + vy * sa, dz = d.z + uz * ca + vz * sa;
      const sp = this.speed * (0.75 + Math.random() * 0.45) * (0.6 + 0.4 * power);
      // Spawn spread slightly along the emission frame so it is a stream, not a blob
      const jitter = Math.random() * sp * dt;
      this.pos[i * 3] = position.x + dx * jitter;
      this.pos[i * 3 + 1] = position.y + dy * jitter;
      this.pos[i * 3 + 2] = position.z + dz * jitter;
      this.vel[i * 3] = dx * sp;
      this.vel[i * 3 + 1] = dy * sp;
      this.vel[i * 3 + 2] = dz * sp;
      this.age[i] = 0;
      this.maxLife[i] = this.life * (0.7 + Math.random() * 0.6);
      this.sizes[i] = this.size * (0.7 + Math.random() * 0.7) * (0.7 + 0.3 * power);
    }
  }

  update(dt) {
    this.time += dt;
    this.uniforms.uTime.value = this.time;
    const t = this.time, turb = this._t;
    const drag = Math.exp(-1.7 * dt);
    let sx = 0, sy = 0, sz = 0, hot = 0;
    for (let i = 0; i < this.count; i++) {
      if (this.age[i] > 1) continue;
      const k = this.age[i] + dt / this.maxLife[i];
      this.age[i] = k > 1 ? 2 : k;
      if (k > 1) continue;
      const j = i * 3;
      const px = this.pos[j], py = this.pos[j + 1], pz = this.pos[j + 2];
      turbulence(px * 0.9, py * 0.9, pz * 0.9, t + this.seeds[i] * 3, turb);
      const tk = 6 * k; // turbulence grows as flames billow out
      this.vel[j] = this.vel[j] * drag + turb.x * tk * dt;
      this.vel[j + 1] = this.vel[j + 1] * drag + (turb.y * tk + 3.2 * k) * dt; // hot air rises
      this.vel[j + 2] = this.vel[j + 2] * drag + turb.z * tk * dt;
      this.pos[j] = px + this.vel[j] * dt;
      this.pos[j + 1] = py + this.vel[j + 1] * dt;
      this.pos[j + 2] = pz + this.vel[j + 2] * dt;
      if (k < 0.45) {
        const w = 1 - k / 0.45;
        sx += this.pos[j] * w; sy += this.pos[j + 1] * w; sz += this.pos[j + 2] * w; hot += w;
      }
    }
    this.posAttr.needsUpdate = true;
    this.ageAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
    const target = Math.min(1, hot / 120);
    this._amount += (target - this._amount) * Math.min(1, dt * 12);
    if (hot > 0) this.light.position.set(sx / hot, sy / hot, sz / hot);
    this.light.intensity = this.lightMax * this._amount * (0.85 + 0.15 * Math.sin(t * 31));
  }

  /** 0..1, how much flame is alive right now */
  get amount() { return this._amount; }

  dispose() {
    this.scene.remove(this.smoke, this.flame, this.light);
    this.geometry.dispose();
    this.flameMat.dispose();
    this.smokeMat.dispose();
    this.light.dispose && this.light.dispose();
  }
}

// ---------- 2. Sparkle trail ----------

const SPARKLE_VERT = /* glsl */ `
  ${POINT_SIZE_GLSL}
  uniform float uTime;
  attribute float aAge;
  attribute float aSize;
  attribute float aSeed;
  attribute vec3 aColor;
  varying float vAge;
  varying float vSeed;
  varying vec3 vColor;
  varying float vTwinkle;
  void main() {
    vAge = aAge;
    vSeed = aSeed;
    vColor = aColor;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float tw = 0.55 + 0.45 * sin(uTime * (9.0 + aSeed * 10.0) + aSeed * 60.0);
    vTwinkle = tw;
    float life = (1.0 - aAge) * smoothstep(0.0, 0.06, aAge);
    gl_PointSize = aAge > 1.0 ? 0.0 : pointSize(aSize * (0.6 + 0.6 * tw) * (0.35 + 0.65 * life), mv);
  }
`;

const SPARKLE_FRAG = /* glsl */ `
  varying float vAge;
  varying float vSeed;
  varying vec3 vColor;
  varying float vTwinkle;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float a = vSeed * 6.2831;
    float c = cos(a), s = sin(a);
    p = mat2(c, -s, s, c) * p;
    float r = length(p);
    // 4-point star: bright core + two crossed thin rays
    float core = exp(-r * r * 22.0);
    float rays = exp(-abs(p.x) * 26.0) * (1.0 - smoothstep(0.0, 1.0, abs(p.y)))
               + exp(-abs(p.y) * 26.0) * (1.0 - smoothstep(0.0, 1.0, abs(p.x)));
    float halo = exp(-r * r * 5.0) * 0.25;
    float shape = (core * 1.2 + rays * 0.8 * vTwinkle + halo) * 0.55;
    float life = (1.0 - smoothstep(0.55, 1.0, vAge)) * smoothstep(0.0, 0.05, vAge);
    vec3 col = mix(vColor, vec3(1.0, 0.96, 0.85), core * 0.3) * (0.9 + vTwinkle);
    gl_FragColor = vec4(col * shape * life, 1.0);
  }
`;

export class SparkleTrail {
  constructor(scene, opts = {}) {
    this.scene = scene;
    this.count = opts.count || 2000;
    this.size = opts.size || 0.2;
    this.life = opts.life || 1.8;
    this.baseColor = new THREE.Color(opts.color || '#ffd27a');
    const n = this.count;
    this.pos = new Float32Array(n * 3);
    this.vel = new Float32Array(n * 3);
    this.age = new Float32Array(n).fill(2);
    this.maxLife = new Float32Array(n).fill(1);
    this.sizes = new Float32Array(n);
    this.colors = new Float32Array(n * 3);
    this.seeds = new Float32Array(n);
    for (let i = 0; i < n; i++) this.seeds[i] = Math.random();
    this.head = 0;
    this.time = 0;

    const geo = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage);
    this.ageAttr = new THREE.BufferAttribute(this.age, 1).setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr = new THREE.BufferAttribute(this.sizes, 1).setUsage(THREE.DynamicDrawUsage);
    this.colAttr = new THREE.BufferAttribute(this.colors, 3).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', this.posAttr);
    geo.setAttribute('aAge', this.ageAttr);
    geo.setAttribute('aSize', this.sizeAttr);
    geo.setAttribute('aColor', this.colAttr);
    geo.setAttribute('aSeed', new THREE.BufferAttribute(this.seeds, 1));
    this.geometry = geo;
    this.uniforms = baseUniforms();
    this.material = new THREE.ShaderMaterial({
      uniforms: this.uniforms, vertexShader: SPARKLE_VERT, fragmentShader: SPARKLE_FRAG,
      blending: THREE.AdditiveBlending, depthWrite: false, transparent: true,
    });
    this.points = new THREE.Points(geo, this.material);
    this.points.frustumCulled = false;
    this.points.renderOrder = 12;
    attachViewUniforms(this.points, this.uniforms, this);
    scene.add(this.points);
    this._c = new THREE.Color();
    this._gold = new THREE.Color('#ffe2a0');
    this._white = new THREE.Color('#ffffff');
  }

  setPixelRatio(pr) { this._manualPR = true; this.uniforms.uPixelRatio.value = pr; }

  /** color is optional (THREE.Color or hex string) to tint per emitter */
  emit(position, velocity, dt = 1 / 60, color) {
    const i = this.head;
    this.head = (this.head + 1) % this.count;
    const j = i * 3;
    this.pos[j] = position.x + (Math.random() - 0.5) * 0.08;
    this.pos[j + 1] = position.y + (Math.random() - 0.5) * 0.08;
    this.pos[j + 2] = position.z + (Math.random() - 0.5) * 0.08;
    // Inherit a little of the emitter motion, plus a random puff
    const vx = velocity ? velocity.x : 0, vy = velocity ? velocity.y : 0, vz = velocity ? velocity.z : 0;
    this.vel[j] = vx * 0.12 + (Math.random() - 0.5) * 1.4;
    this.vel[j + 1] = vy * 0.12 + (Math.random() - 0.5) * 1.4;
    this.vel[j + 2] = vz * 0.12 + (Math.random() - 0.5) * 1.4;
    this.age[i] = 0;
    this.maxLife[i] = this.life * (0.6 + Math.random() * 0.8);
    this.sizes[i] = this.size * (0.5 + Math.random() * 1.0);
    const c = this._c.copy(color ? (color.isColor ? color : this._c.set(color)) : this.baseColor);
    const m = Math.random();
    if (m < 0.2) c.lerp(this._gold, 0.75); else if (m < 0.3) c.lerp(this._white, 0.5);
    this.colors[j] = c.r; this.colors[j + 1] = c.g; this.colors[j + 2] = c.b;
  }

  update(dt) {
    this.time += dt;
    this.uniforms.uTime.value = this.time;
    const drag = Math.exp(-1.4 * dt);
    const t = this.time;
    for (let i = 0; i < this.count; i++) {
      if (this.age[i] > 1) continue;
      const k = this.age[i] + dt / this.maxLife[i];
      if (k > 1) { this.age[i] = 2; continue; }
      this.age[i] = k;
      const j = i * 3, sd = this.seeds[i];
      // Gentle fall with a lazy spiral drift
      this.vel[j] = this.vel[j] * drag + Math.sin(t * 2.0 + sd * 30) * 0.5 * dt;
      this.vel[j + 1] = this.vel[j + 1] * drag - 0.55 * dt;
      this.vel[j + 2] = this.vel[j + 2] * drag + Math.cos(t * 1.7 + sd * 30) * 0.5 * dt;
      this.pos[j] += this.vel[j] * dt;
      this.pos[j + 1] += this.vel[j + 1] * dt;
      this.pos[j + 2] += this.vel[j + 2] * dt;
    }
    this.posAttr.needsUpdate = true;
    this.ageAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
    this.colAttr.needsUpdate = true;
  }

  dispose() {
    this.scene.remove(this.points);
    this.geometry.dispose();
    this.material.dispose();
  }
}

// ---------- 3. Magic sky ----------

const STAR_VERT = /* glsl */ `
  ${POINT_SIZE_GLSL}
  uniform float uTime;
  attribute float aSize;
  attribute float aSeed;
  attribute vec3 aColor;
  varying float vTw;
  varying vec3 vColor;
  varying float vSeed;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float tw = 0.5 + 0.5 * sin(uTime * (0.8 + aSeed * 2.5) + aSeed * 50.0);
    tw = pow(tw, 3.0);
    vTw = tw;
    vColor = aColor;
    vSeed = aSeed;
    gl_PointSize = max(1.5 * uPixelRatio, pointSize(aSize * (0.7 + 0.8 * tw), mv));
  }
`;

const STAR_FRAG = /* glsl */ `
  varying float vTw;
  varying vec3 vColor;
  varying float vSeed;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    float core = exp(-r * r * 18.0);
    float rays = (exp(-abs(p.x) * 30.0) + exp(-abs(p.y) * 30.0)) * (1.0 - smoothstep(0.2, 1.0, r));
    float bright = step(0.86, vSeed); // a few stars get glints
    float shape = core + rays * bright * vTw * 0.8;
    float a = shape * (0.35 + 0.65 * vTw);
    gl_FragColor = vec4(vColor * a * 0.9, 1.0);
  }
`;

const MOTE_VERT = /* glsl */ `
  ${POINT_SIZE_GLSL}
  uniform float uTime;
  attribute float aSize;
  attribute float aSeed;
  attribute vec3 aColor;
  varying vec3 vColor;
  varying float vPulse;
  void main() {
    float s = aSeed * 6.2831;
    vec3 p = position;
    // Slow meandering drift on a lissajous path around its home point
    p.x += sin(uTime * 0.11 + s * 3.0) * 1.6 + sin(uTime * 0.37 + s) * 0.3;
    p.y += sin(uTime * 0.17 + s * 5.0) * 0.9 + cos(uTime * 0.43 + s * 2.0) * 0.25;
    p.z += cos(uTime * 0.13 + s * 7.0) * 0.8;
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;
    float pulse = 0.5 + 0.5 * sin(uTime * (0.9 + aSeed * 1.3) + s * 4.0);
    pulse = smoothstep(0.1, 1.0, pulse);
    vPulse = pulse;
    vColor = aColor;
    gl_PointSize = pointSize(aSize * (0.75 + 0.5 * pulse), mv);
  }
`;

const MOTE_FRAG = /* glsl */ `
  varying vec3 vColor;
  varying float vPulse;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;
    float core = exp(-r2 * 30.0);
    float glow = exp(-r2 * 6.0) * 0.35;
    float a = (core * 1.3 + glow) * (0.15 + 0.85 * vPulse);
    gl_FragColor = vec4(mix(vColor, vec3(1.0, 0.97, 0.9), core * 0.5) * a, 1.0);
  }
`;

const NEBULA_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const NEBULA_FRAG = /* glsl */ `
  uniform float uTime;
  uniform vec3 uColorA;
  uniform vec3 uColorB;
  uniform float uAlpha;
  uniform float uSeed;
  varying vec2 vUv;
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
               mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
  }
  float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 5; i++) { v += a * noise(p); p = p * 2.03 + 17.1; a *= 0.5; }
    return v;
  }
  void main() {
    vec2 uv = vUv;
    float t = uTime * 0.02;
    vec2 q = uv * vec2(3.0, 1.6) + uSeed;
    vec2 warp = vec2(fbm(q + vec2(t, -t * 0.7)), fbm(q + vec2(-t * 0.8, t) + 5.2));
    float n = fbm(q + warp * 1.6 + vec2(t * 0.5, 0.0));
    // Long ribbon shape for aurora-like wisps
    float band = exp(-pow((uv.y - 0.5 - 0.18 * sin(uv.x * 4.0 + uSeed + t * 3.0)) * 3.2, 2.0));
    float edge = smoothstep(0.0, 0.25, uv.x) * smoothstep(1.0, 0.75, uv.x) * smoothstep(0.0, 0.2, uv.y) * smoothstep(1.0, 0.8, uv.y);
    float d = smoothstep(0.35, 0.85, n) * band * edge;
    vec3 col = mix(uColorA, uColorB, smoothstep(0.3, 0.8, warp.x));
    gl_FragColor = vec4(col * d * uAlpha, 1.0);
  }
`;

export class MagicSky {
  constructor(scene, opts = {}) {
    this.scene = scene;
    this.objects = [];
    this.uniforms = baseUniforms();
    const spreadX = opts.spreadX || 1; // multiply to widen for ultra-wide screens
    const rnd = (a, b) => a + Math.random() * (b - a);

    // Stars
    {
      const n = opts.stars || 420;
      const pos = new Float32Array(n * 3), size = new Float32Array(n), seed = new Float32Array(n), col = new Float32Array(n * 3);
      const tints = [new THREE.Color('#fff6e6'), new THREE.Color('#ffd9a8'), new THREE.Color('#d9c8ff'), new THREE.Color('#ffc7d9')];
      for (let i = 0; i < n; i++) {
        const z = rnd(-60, -40);
        const halfH = Math.tan(20 * Math.PI / 180) * (20 - z) * 1.15;
        pos[i * 3] = rnd(-1, 1) * halfH * 2.4 * spreadX;
        pos[i * 3 + 1] = rnd(-1, 1) * halfH;
        pos[i * 3 + 2] = z;
        size[i] = rnd(0.12, 0.38) * (Math.random() < 0.08 ? 2.2 : 1);
        seed[i] = Math.random();
        const c = tints[Math.floor(Math.random() * tints.length)];
        col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b;
      }
      this.stars = this._points(pos, size, seed, col, STAR_VERT, STAR_FRAG);
    }

    // Fireflies / motes
    {
      const n = opts.motes || 150;
      const pos = new Float32Array(n * 3), size = new Float32Array(n), seed = new Float32Array(n), col = new Float32Array(n * 3);
      const tints = [new THREE.Color('#ffc964'), new THREE.Color('#ff8fb0'), new THREE.Color('#c7a2ff'), new THREE.Color('#ffe9b0')];
      for (let i = 0; i < n; i++) {
        const z = rnd(-10, 5);
        const halfH = Math.tan(20 * Math.PI / 180) * (20 - z);
        pos[i * 3] = rnd(-1, 1) * halfH * 1.9 * spreadX;
        pos[i * 3 + 1] = rnd(-1, 1) * halfH * 1.05;
        pos[i * 3 + 2] = z;
        size[i] = rnd(0.1, 0.24);
        seed[i] = Math.random();
        const c = tints[Math.floor(Math.random() * tints.length)];
        col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b;
      }
      this.motes = this._points(pos, size, seed, col, MOTE_VERT, MOTE_FRAG);
    }

    // Nebula / aurora wisps
    this.wisps = [];
    const wispDefs = opts.wisps || [
      { a: '#7a2e8f', b: '#c23a6a', x: -12, y: 6, z: -50, w: 90, h: 34, rot: 0.12, alpha: 0.22 },
      { a: '#2e3f8f', b: '#8a3aa8', x: 16, y: -4, z: -55, w: 100, h: 38, rot: -0.18, alpha: 0.18 },
      { a: '#1f6f7a', b: '#6a3aa0', x: 0, y: 14, z: -58, w: 110, h: 30, rot: 0.05, alpha: 0.13 },
    ];
    for (const d of wispDefs) {
      const u = {
        uTime: this.uniforms.uTime,
        uColorA: { value: new THREE.Color(d.a) },
        uColorB: { value: new THREE.Color(d.b) },
        uAlpha: { value: d.alpha },
        uSeed: { value: Math.random() * 20 },
      };
      const m = new THREE.Mesh(
        new THREE.PlaneGeometry(d.w * spreadX, d.h),
        new THREE.ShaderMaterial({
          uniforms: u, vertexShader: NEBULA_VERT, fragmentShader: NEBULA_FRAG,
          blending: THREE.AdditiveBlending, depthWrite: false, transparent: true,
        })
      );
      m.position.set(d.x, d.y, d.z);
      m.rotation.z = d.rot;
      m.renderOrder = -10;
      m.frustumCulled = false;
      scene.add(m);
      this.objects.push(m);
      this.wisps.push(m);
    }
    this.time = 0;
  }

  _points(pos, size, seed, col, vs, fs) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
    g.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
    const m = new THREE.ShaderMaterial({
      uniforms: this.uniforms, vertexShader: vs, fragmentShader: fs,
      blending: THREE.AdditiveBlending, depthWrite: false, transparent: true,
    });
    const p = new THREE.Points(g, m);
    p.frustumCulled = false;
    p.renderOrder = -5;
    attachViewUniforms(p, this.uniforms, this);
    this.scene.add(p);
    this.objects.push(p);
    return p;
  }

  setPixelRatio(pr) { this._manualPR = true; this.uniforms.uPixelRatio.value = pr; }

  update(dt, time) {
    this.time = time !== undefined ? time : this.time + dt;
    this.uniforms.uTime.value = this.time;
    for (let i = 0; i < this.wisps.length; i++) {
      this.wisps[i].position.x += Math.sin(this.time * 0.03 + i * 2) * 0.004;
    }
  }

  dispose() {
    for (const o of this.objects) {
      this.scene.remove(o);
      o.geometry.dispose();
      o.material.dispose();
    }
  }
}
