// WhoSpunnit? dragon: one realistic dragon makes one big swoop when the site
// opens, then leaves the page alone. It comes back for a short pass behind the
// page when the wheel picks a book. Nothing is drawn or computed in between.
import * as THREE from 'three';
import { Flight } from './flight.js';
import { DragonPose } from './pose.js';
import { FireBreath } from './effects.js';
import { loadDragon } from './dragon-model.js';

const PAGE = '#1D1428'; // the page's night colour: the dragon fades into it with distance

(function start() {
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  const noop = () => {};
  window.dragonsRoar = noop;
  if (reduce.matches) return;

  const small = Math.min(window.innerWidth, window.innerHeight) < 700;
  const debug = (window.__dragon3d = { ready: false, stop: noop, seek: noop, step: noop });

  let canvas, renderer, scene, camera, key, rim, page, fire, model, pose;
  let W = 1, H = 1, ratio = 1;
  let flight = null, time = 0, queued = false, raf = 0, manual = false, last = 0;
  const mouth = new THREE.Vector3(), breath = new THREE.Vector3(), q = new THREE.Quaternion();

  function resize() {
    W = window.innerWidth; H = window.innerHeight;
    renderer.setPixelRatio(ratio);
    renderer.setSize(W, H, false);
    camera.aspect = W / H;
    camera.updateProjectionMatrix();
  }

  // A dusk sky painted for the reflections: cool overhead, warm low on the horizon,
  // a soft moon, dark ground. Only materials see it.
  function duskEnvironment() {
    const s = new THREE.Scene();
    const mat = new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false,
      vertexShader: 'varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `varying vec3 d;
        void main(){
          vec3 n = normalize(d);
          float h = n.y;
          vec3 sky = mix(vec3(.17,.14,.25), vec3(.045,.06,.13), smoothstep(0., .75, h));
          float west = pow(max(0., dot(normalize(vec3(n.x, 0., n.z)), normalize(vec3(.35, 0., -1.)))), 3.);
          sky += vec3(1.1,.42,.2) * west * exp(-abs(h - .04) * 9.);
          vec3 ground = vec3(.03,.022,.03);
          vec3 c = mix(ground, sky, smoothstep(-.12, .05, h));
          float moon = max(0., dot(n, normalize(vec3(-.45,.72,.55))));
          c += vec3(.8,.9,1.15) * (pow(moon, 60.) * 9. + pow(moon, 6.) * .28);
          gl_FragColor = vec4(c, 1.);
        }`,
    });
    s.add(new THREE.Mesh(new THREE.SphereGeometry(10, 48, 24), mat));
    const p = new THREE.PMREMGenerator(renderer);
    const t = p.fromScene(s, 0.02).texture;
    p.dispose(); mat.dispose();
    return t;
  }

  // The dragon's soft shadow falling on the page behind it, so it sits in the page
  // and not on top of it. A wide blur of the key light's shadow map.
  function pageShadow() {
    const m = new THREE.ShadowMaterial({ color: '#0a0410', opacity: 0, depthTest: false, depthWrite: false, fog: false });
    const taps = small ? 16 : 32;
    m.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(/gl_FragColor = [^;]*;/, `
        float lit = 0.0;
        #if NUM_DIR_LIGHT_SHADOWS > 0
        float turn = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
        for (int i = 0; i < ${taps}; i++) {
          float a = float(i) * 2.3999632 + turn, r = sqrt((float(i) + 0.5) / ${taps}.0) * 0.06;
          vec4 c = vDirectionalShadowCoord[0];
          c.xy += vec2(cos(a), sin(a)) * r * c.w;
          lit += getShadow(directionalShadowMap[0], directionalLightShadows[0].shadowMapSize, 1.0, 0.0, 1.0, c);
        }
        lit /= ${taps}.0;
        #else
        lit = 1.0;
        #endif
        gl_FragColor = vec4(color, opacity * (1.0 - lit));`);
    };
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), m);
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    mesh.renderOrder = -1;
    return mesh;
  }

  function setup() {
    canvas = document.createElement('canvas');
    canvas.className = 'dragon-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;pointer-events:none;display:none';
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, premultipliedAlpha: true, powerPreference: 'high-performance' });
    ratio = Math.min(window.devicePixelRatio || 1, small ? 2 : 1.75);
    renderer.setClearColor(0x000000, 0);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.4;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;

    scene = new THREE.Scene();
    // Fog only touches the dragon; the cleared background stays transparent.
    scene.fog = new THREE.FogExp2(PAGE, 0.0072);
    scene.environment = duskEnvironment();
    scene.environmentIntensity = 0.9;
    camera = new THREE.PerspectiveCamera(36, 1, 1, 700);

    key = new THREE.DirectionalLight('#fff0e2', 4.2); // moon, high over the viewer's left shoulder
    key.castShadow = true;
    key.shadow.mapSize.setScalar(small ? 1024 : 2048);
    Object.assign(key.shadow.camera, { left: -9.5, right: 9.5, top: 9.5, bottom: -9.5, near: 5, far: 55 });
    key.shadow.bias = -0.0006;
    key.shadow.normalBias = 0.03;
    key.shadow.radius = 2.5;
    rim = new THREE.DirectionalLight('#ffc596', 2.4); // last sunlight, low behind: glows through the wings
    rim.castShadow = true; // without it the creases between limbs glow
    rim.shadow.mapSize.setScalar(1024);
    Object.assign(rim.shadow.camera, { left: -9.5, right: 9.5, top: 9.5, bottom: -9.5, near: 2, far: 45 });
    rim.shadow.bias = -0.001;
    rim.shadow.normalBias = 0.05;
    const fill = new THREE.HemisphereLight('#8f9bd0', '#2a1a1c', 0.55);
    const front = new THREE.DirectionalLight('#ffe8cf', 1.1); // cream bounce off the page, so the belly reads in the bank
    front.position.set(2, -3, 10);
    scene.add(key, key.target, rim, rim.target, fill, front);

    page = pageShadow();
    scene.add(page);

    fire = new FireBreath(scene, {
      count: small ? 1100 : 2000, rate: small ? 650 : 1100, size: 0.62, speed: 21, life: 0.95,
      gain: 0.2, lightIntensity: 420, lightDistance: 26, additiveAlpha: true,
    });
    window.addEventListener('resize', resize);
    resize();
  }

  const keyOffset = new THREE.Vector3(-13, 22, 17), rimOffset = new THREE.Vector3(9, 4, -20);

  // Put everything where it belongs for the current time; no drawing.
  function advance(dt) {
    time += dt;
    const s = flight.sample(time);
    model.root.position.copy(s.position);
    model.root.quaternion.copy(s.quaternion);
    pose.update(dt, s);
    const u = model.wingUniforms;
    if (u) {
      if (u.uBillow) u.uBillow.value = pose.drive.billow;
      if (u.uFlutter) u.uFlutter.value = pose.drive.flutter;
      if (u.uTime) u.uTime.value = time;
    }
    key.target.position.copy(s.position);
    key.position.copy(s.position).add(keyOffset);
    rim.target.position.copy(s.position);
    rim.position.copy(s.position).add(rimOffset);
    // It falls a little way behind the dragon and only shows when it is near.
    const near = flight.name === 'swoop' ? THREE.MathUtils.smoothstep(-s.position.distanceTo(camera.position), -70, -24) : 0;
    page.visible = near > 0.01;
    page.material.opacity = 0.5 * near;
    page.quaternion.copy(camera.quaternion);
    page.position.copy(s.position).addScaledVector(camera.getWorldDirection(breath), 4.5);
    if (s.fire > 0.02) {
      model.root.updateMatrixWorld(true);
      model.mouth.getWorldPosition(mouth);
      breath.set(1, -0.1, 0).applyQuaternion(model.mouth.getWorldQuaternion(q)).normalize();
      fire.emit(mouth, breath, s.fire, dt, s.velocity);
    }
    fire.update(dt);
    canvas.style.opacity = s.opacity.toFixed(3);
  }

  function draw() {
    // Off-screen shadow work is wasted when the dragon is a speck.
    key.castShadow = rim.castShadow = flight.state.position.distanceTo(camera.position) < 190;
    renderer.render(scene, camera);
  }

  function begin(name, opts) {
    flight = new Flight(name, camera, opts);
    time = 0;
    pose.reset();
    canvas.style.zIndex = name === 'swoop' ? '50' : '-1';
    canvas.style.display = 'block';
    canvas.style.opacity = '0';
    last = 0;
    if (!manual) { cancelAnimationFrame(raf); raf = requestAnimationFrame(frame); }
  }

  function end() {
    flight = null;
    cancelAnimationFrame(raf);
    renderer.clear();
    canvas.style.display = 'none';
    if (queued) { queued = false; begin('flyby', { flip: Math.random() < 0.5 }); }
  }

  // If the device can't keep up, draw fewer pixels.
  let slow = 0;
  function adapt(ms) {
    slow = ms > 26 ? slow + 1 : Math.max(0, slow - 0.5);
    if (slow > 10 && ratio > 0.75) { slow = 0; ratio = Math.max(0.75, ratio * 0.75); resize(); }
  }

  function frame(now) {
    if (!flight || manual) return;
    const ms = last ? now - last : 16;
    last = now;
    if (ms < 400) adapt(ms);
    advance(Math.min(ms / 1000, 0.08)); // after a long stall, carry on instead of jumping
    if (time >= flight.duration) { end(); return; }
    draw();
    raf = requestAnimationFrame(frame);
  }

  async function load() {
    setup();
    model = await loadDragon({ renderer, small });
    model.root.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } });
    scene.add(model.root);
    pose = new DragonPose(model.bones);
    // Build shaders and upload textures before the first visible frame.
    model.root.position.set(0, 0, -30);
    key.target.position.copy(model.root.position);
    key.position.copy(model.root.position).add(keyOffset);
    await renderer.compileAsync(scene, camera);
    document.body.prepend(canvas);
    renderer.render(scene, camera);

    window.dragonsRoar = () => {
      if (reduce.matches) return;
      if (flight) queued = flight.name === 'swoop'; else begin('flyby', { flip: Math.random() < 0.5 });
    };
    Object.assign(debug, {
      ready: true, scene, camera, renderer, model, pose,
      stop() { manual = true; cancelAnimationFrame(raf); },
      step(dt = 1 / 60) { if (!flight) return; advance(dt); draw(); },
      // Replays the flight from its start, so springs and fire are always the same.
      seek(name, t, step = 1 / 60) {
        this.stop();
        if (!flight || flight.name !== name || time > t) { fire.age.fill(2); begin(name); pose.reset(); advance(0.0001); }
        while (time + step <= t) advance(step);
        if (t > time) advance(t - time);
        draw();
      },
    });
    if (!manual) begin('swoop');
  }

  function soon() {
    const go = () => load().catch(() => { // no WebGL or no download: the page just works
      if (canvas) canvas.remove();
      window.dragonsRoar = noop;
    });
    if (window.requestIdleCallback) requestIdleCallback(go, { timeout: 1500 }); else setTimeout(go, 200);
  }
  if (document.readyState === 'complete') soon(); else window.addEventListener('load', soon, { once: true });
})();
