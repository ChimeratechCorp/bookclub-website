// WhoSpunnit? dragons: realistic 3D dragons with flapping wings, fire breath
// and fairy-dust magic, rendered on a fixed canvas behind the page.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { Dragon } from './dragon.js';
import { FireBreath, SparkleTrail, MagicSky } from './effects.js';

(function start() {
  const canvas = document.createElement('canvas');
  canvas.className = 'dragon-canvas';
  canvas.setAttribute('aria-hidden', 'true');

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
  } catch (e) {
    return; // No WebGL: the page works fine without dragons.
  }
  document.body.prepend(canvas);
  document.documentElement.classList.add('has-3d-dragons');

  const small = () => window.innerWidth < 700;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 200);
  camera.position.set(0, 0, 20);

  // Background: the page's own night-sky gradient, so the canvas blends in.
  const bg = document.createElement('canvas');
  bg.width = 64; bg.height = 256;
  {
    const g = bg.getContext('2d');
    const grd = g.createLinearGradient(0, 0, 0, 256);
    grd.addColorStop(0, '#3A1A3A');
    grd.addColorStop(0.45, '#1D1428');
    grd.addColorStop(1, '#150E1D');
    g.fillStyle = grd;
    g.fillRect(0, 0, 64, 256);
  }
  const bgTex = new THREE.CanvasTexture(bg);
  bgTex.colorSpace = THREE.SRGBColorSpace;
  scene.background = bgTex;

  // Lighting: soft image-based light plus a warm moon key and a lilac rim
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.3;
  scene.add(new THREE.HemisphereLight('#c3aaff', '#2a0f1e', 0.5));
  const key = new THREE.DirectionalLight('#ffe0b5', 1.8);
  key.position.set(-6, 9, 12);
  scene.add(key);
  const rim = new THREE.DirectionalLight('#a58bff', 3.2);
  rim.position.set(6, 4, -12);
  scene.add(rim);
  const under = new THREE.DirectionalLight('#ff6f8f', 0.8);
  under.position.set(0, -8, 4);
  scene.add(under);

  // Magic
  const sky = new MagicSky(scene, { spreadX: 1.6, motes: small() ? 70 : 150 });
  const fire = new FireBreath(scene, small() ? { count: 900, size: 0.2, speed: 7, lightIntensity: 25 } : { count: 1500 });
  const sparkles = new SparkleTrail(scene, { count: small() ? 900 : 2000 });

  // Post-processing
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.7, 0.55, 0.85);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // ---------------------------------------------------------------- Dragons
  const texSize = small() ? 256 : 512;
  const hero = document.querySelector('.hero');
  const heroL = new Dragon('ruby', { texSize });
  const heroR = new Dragon('amethyst', { texSize });
  heroL.side = -1; heroR.side = 1;
  heroL.hover = heroR.hover = 1;
  heroR.flapPhase = heroL.flapPhase + 2.2;
  heroL.nextBreath = 5; heroR.nextBreath = 11;
  scene.add(heroL.root, heroR.root);

  const flierPalettes = ['emerald', 'gold', 'ruby', 'amethyst'];
  const fliers = [];
  function makeFlier(i, initial) {
    const d = new Dragon(flierPalettes[i % flierPalettes.length], { texSize: 256 });
    d.dir = Math.random() < 0.5 ? 1 : -1;
    d.depth = -6 - Math.random() * 14;
    d.progress = initial ? Math.random() : 0;
    d.duration = 26 + Math.random() * 16;
    d.baseY = (Math.random() - 0.3) * 5;
    d.phaseY = Math.random() * 10;
    d.nextBreath = 8 + Math.random() * 14;
    d.glideTimer = 3 + Math.random() * 4;
    d.gliding = false;
    d.flapRate = 1.3 + Math.random() * 0.3;
    d.root.scale.setScalar(0.85);
    scene.add(d.root);
    return d;
  }
  const flierCount = () => (small() ? 1 : 2);
  for (let i = 0; i < flierCount(); i++) fliers.push(makeFlier(i, true));

  // Screen <-> world helpers
  let W = 1, H = 1;
  const viewHeightAt = (z) => 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * (camera.position.z - z);
  const screenToWorld = (px, py, z, out) => {
    const vh = viewHeightAt(z), vw = vh * camera.aspect;
    return out.set((px / W - 0.5) * vw, (0.5 - py / H) * vh, z);
  };

  function resize() {
    W = window.innerWidth; H = window.innerHeight;
    const pr = Math.min(window.devicePixelRatio || 1, small() ? 1.5 : 1.75);
    renderer.setPixelRatio(pr);
    renderer.setSize(W, H, false);
    composer.setPixelRatio(pr);
    composer.setSize(W, H);
    bloom.resolution.set(W / 2, H / 2);
    camera.aspect = W / H;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  const mBasis = new THREE.Matrix4();
  const fwd = new THREE.Vector3(), up = new THREE.Vector3(), left = new THREE.Vector3(), tmp = new THREE.Vector3();
  function orient(obj, forward, bank) {
    fwd.copy(forward).normalize();
    up.set(0, 1, 0).addScaledVector(fwd, -fwd.y).normalize();
    if (bank) up.applyAxisAngle(fwd, bank);
    left.crossVectors(fwd, up).normalize();
    up.crossVectors(left, fwd).normalize();
    mBasis.makeBasis(fwd, up, left);
    obj.quaternion.setFromRotationMatrix(mBasis);
  }

  function breathe(d, secs) { d.breathTime = Math.max(d.breathTime || 0, secs); }

  // The wheel calls this when it lands on a book.
  window.dragonsRoar = function () {
    breathe(heroL, 1.8);
    setTimeout(() => breathe(heroR, 1.8), 250);
    for (const f of fliers) breathe(f, 1.2);
  };

  const heroPos = new THREE.Vector3();
  let time = 0;

  function updateHero(d, dt) {
    const rect = hero ? hero.getBoundingClientRect() : { left: 0, right: W, top: 0, height: 220, width: W };
    const z = small() ? -3 : -1;
    const px = d.side < 0 ? rect.left + rect.width * (small() ? 0.12 : 0.15) : rect.right - rect.width * (small() ? 0.12 : 0.15);
    const py = rect.top + rect.height * (small() ? 0.5 : 0.62);
    screenToWorld(px, py, z, heroPos);
    // Size: dragon length about a fifth of the screen width (clamped)
    const pxPerUnit = H / viewHeightAt(z);
    const lengthPx = Math.min(small() ? 165 : 330, Math.max(110, W * 0.2));
    const s = lengthPx / (5.4 * pxPerUnit);
    d.root.scale.setScalar(s);
    const bobY = Math.sin(time * 1.1 + d.side) * 0.15 * s;
    d.root.position.set(heroPos.x + Math.sin(time * 0.6 + d.side * 2) * 0.2 * s, heroPos.y + bobY, heroPos.z);
    // Face inward and a little toward the viewer, chest up like it's hovering
    const inward = -d.side;
    tmp.set(inward * 0.9, 0.1 - 0.08 * d.breath, 0.38);
    orient(d.root, tmp, inward * (0.12 + 0.05 * Math.sin(time * 0.8 + d.side)));
  }

  function updateFlier(d, dt, i) {
    d.progress += dt / d.duration;
    if (d.progress > 1) {
      scene.remove(d.root);
      fliers[i] = makeFlier(i + Math.floor(Math.random() * 4), false);
      return;
    }
    const z = d.depth;
    const vw = viewHeightAt(z) * camera.aspect;
    const margin = 6;
    const x = (d.progress - 0.5) * (vw + margin * 2) * d.dir;
    const y = d.baseY + Math.sin(d.progress * 5 + d.phaseY) * 1.6 + Math.sin(d.progress * 11 + d.phaseY) * 0.4;
    const zz = z + Math.sin(d.progress * 4 + d.phaseY) * 2.5;
    const prev = tmp.copy(d.root.position);
    d.root.position.set(x, y, zz);
    const vel = new THREE.Vector3().subVectors(d.root.position, prev);
    if (vel.lengthSq() > 1e-8) {
      const bank = -d.dir * Math.cos(d.progress * 5 + d.phaseY) * 0.35;
      orient(d.root, vel, bank);
      // Climb: flap; dive/level: glide sometimes
      d.glideTimer -= dt;
      if (d.glideTimer <= 0) { d.gliding = !d.gliding; d.glideTimer = d.gliding ? 1.5 + Math.random() * 2 : 3 + Math.random() * 4; }
      const wantGlide = d.gliding && vel.y <= 0.002 ? 1 : 0;
      d.glide += (wantGlide - d.glide) * Math.min(1, dt * 2.5);
    }
  }

  function updateBreath(d, dt) {
    d.nextBreath -= dt;
    if (d.nextBreath <= 0) {
      breathe(d, 1.2 + Math.random() * 0.6);
      d.nextBreath = (d.hover ? 12 : 14) + Math.random() * 10;
    }
    if (d.breathTime > 0) d.breathTime -= dt;
    const target = d.breathTime > 0 ? 1 : 0;
    d.breath += (target - d.breath) * Math.min(1, dt * 6);
  }

  const sparkVel = new THREE.Vector3();
  function emitEffects(d, dt) {
    if (d.breath > 0.35 && d.breathTime > 0) {
      fire.emit(d.mouthWorld, d.mouthDir, Math.min(1, d.breath) * (d.hover ? 1 : 0.7), dt);
    }
    if (d.isDownstroke || Math.random() < 0.3) {
      for (const tip of d.wingTipsWorld) {
        sparkVel.set((Math.random() - 0.5) * 0.4, -0.3 - Math.random() * 0.3, (Math.random() - 0.5) * 0.4);
        sparkles.emit(tip, sparkVel, dt, d.pal.sparkle);
      }
    }
    if (Math.random() < 0.5) {
      sparkVel.set(0, -0.2, 0);
      sparkles.emit(d.tailTipWorld, sparkVel, dt, d.pal.sparkle);
    }
  }

  function step(dt) {
    time += dt;
    for (const d of [heroL, heroR]) {
      updateBreath(d, dt);
      updateHero(d, dt);
      d.update(dt);
      emitEffects(d, dt);
    }
    for (let i = 0; i < fliers.length; i++) {
      const d = fliers[i];
      updateFlier(d, dt, i);
      const cur = fliers[i];
      updateBreath(cur, dt);
      cur.update(dt);
      emitEffects(cur, dt);
    }
    fire.update(dt);
    sparkles.update(dt);
    sky.update(dt, time);
  }

  function render() { composer.render(); }

  // Adaptive quality: if frames are slow, drop resolution, then bloom.
  let slowTime = 0, quality = 2;
  function adapt(rawDt) {
    if (quality === 0) return;
    slowTime = rawDt > 0.034 ? slowTime + rawDt : Math.max(0, slowTime - rawDt * 0.5);
    if (slowTime > 2) {
      slowTime = 0;
      quality--;
      if (quality === 1) { renderer.setPixelRatio(1); composer.setPixelRatio(1); composer.setSize(W, H); }
      if (quality === 0) { bloom.enabled = false; }
    }
  }

  let running = false, last = 0;
  function frame(now) {
    if (!running) return;
    const raw = (now - last) / 1000 || 0.016;
    const dt = Math.min(0.05, raw);
    last = now;
    if (raw < 0.5) adapt(raw);
    step(dt);
    render();
    requestAnimationFrame(frame);
  }
  function go() {
    if (reduceMotion.matches) {
      running = false;
      step(0.016);
      render();
      return;
    }
    if (!running) {
      running = true;
      last = performance.now();
      requestAnimationFrame(frame);
    }
  }
  if (reduceMotion.addEventListener) reduceMotion.addEventListener('change', go);
  window.addEventListener('scroll', () => { if (!running) { step(0); render(); } }, { passive: true });

  // Test hook: drive the clock by hand.
  window.__dragons3d = {
    stop() { running = false; },
    step(n = 1, dt = 1 / 30) { for (let i = 0; i < n; i++) step(dt); render(); },
    roar: () => window.dragonsRoar(),
    scene, camera, renderer, heroL, heroR, fliers,
  };
  go();
})();
