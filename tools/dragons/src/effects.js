// Fire breath: pooled THREE.Points with procedural shaders, so no texture files are needed.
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
    if (aAge > 1.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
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
    if (opts.additiveAlpha) {
      // On a see-through premultiplied canvas: add light, leave the coverage alone,
      // so the flame brightens the page behind it instead of darkening it.
      Object.assign(this.flameMat, {
        blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
        blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
      });
    }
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

  emit(position, direction, power = 1, dt = 1 / 60, carrier = null) {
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
      // A flying source hands its own speed to the flame
      this.vel[i * 3] = dx * sp + (carrier ? carrier.x : 0);
      this.vel[i * 3 + 1] = dy * sp + (carrier ? carrier.y : 0);
      this.vel[i * 3 + 2] = dz * sp + (carrier ? carrier.z : 0);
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
