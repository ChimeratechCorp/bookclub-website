// Animated dragons: flapping wings, swaying tails, and the odd burst of fire.
// Everything is drawn on one fixed canvas that sits behind the page content.
(function () {
  'use strict';

  const canvas = document.createElement('canvas');
  canvas.className = 'dragon-canvas';
  canvas.setAttribute('aria-hidden', 'true');
  document.body.prepend(canvas);
  const ctx = canvas.getContext('2d');

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const DEG = Math.PI / 180;
  const VIEW_TILT = 24 * DEG; // camera looks down on the dragons a little
  const SIN_TILT = Math.sin(VIEW_TILT);
  const COS_TILT = Math.cos(VIEW_TILT);

  let W = 0, H = 0, DPR = 1;
  function resize() {
    DPR = Math.min(window.devicePixelRatio || 1, 2);
    W = window.innerWidth;
    H = window.innerHeight;
    canvas.width = Math.round(W * DPR);
    canvas.height = Math.round(H * DPR);
  }
  window.addEventListener('resize', resize);
  resize();

  const rand = (a, b) => a + Math.random() * (b - a);
  const lerp = (a, b, t) => a + (b - a) * t;

  // ---------- Colours ----------
  const PALETTES = [
    { body: '#2A0F22', belly: '#6E2236', wing: 'rgba(150, 30, 55, 0.78)', wingFar: 'rgba(70, 14, 32, 0.9)', bone: '#1A0815', spike: '#C4904A', eye: '#FFD36B' },
    { body: '#14192E', belly: '#3B2F5C', wing: 'rgba(80, 60, 140, 0.75)', wingFar: 'rgba(36, 26, 70, 0.9)', bone: '#0B0C1A', spike: '#EBC788', eye: '#9FF3FF' },
    { body: '#2B1A0E', belly: '#7A4A22', wing: 'rgba(190, 110, 40, 0.72)', wingFar: 'rgba(90, 45, 18, 0.9)', bone: '#170D06', spike: '#FBE7B5', eye: '#FF7A3D' },
  ];

  // ---------- Wing ----------
  // Wing skeleton in its own flat plane: a runs along the body (+ is forward),
  // b runs out along the span.
  const WING = {
    shoulder: [0, 0],
    elbow: [-8, 36],
    wrist: [15, 70],
    tips: [[10, 142], [-26, 132], [-58, 108], [-72, 66]],
    root: [-56, 2],
  };

  // Project a wing-plane point into body space (x forward, y down on screen).
  // theta: how far the wing is raised (radians). side: +1 near wing, -1 far wing.
  function wingPoint(a, b, theta, side) {
    const depth = side * b * Math.cos(theta); // + = toward the viewer
    const up = b * Math.sin(theta);
    const persp = 1 / (1 - depth / 900);
    const screenUp = up * COS_TILT - depth * SIN_TILT;
    return [(a + depth * 0.12) * persp, -screenUp * persp];
  }

  function wingShape(theta, fold, side) {
    // Folding pulls the fingers in toward the wrist and sweeps them back.
    const [wa, wb] = WING.wrist;
    const k = 1 - 0.42 * fold;
    const sweep = 0.35 * fold;
    const tips = WING.tips.map(([a, b]) => {
      let da = (a - wa) * k, db = (b - wb) * k;
      const c = Math.cos(sweep), s = Math.sin(sweep);
      return [wa + da * c - db * s, wb + da * s + db * c];
    });
    const elbow = [WING.elbow[0], WING.elbow[1] * (1 - 0.15 * fold)];
    const wrist = [wa - 6 * fold, wb * (1 - 0.18 * fold)];
    const p = (pt) => wingPoint(pt[0], pt[1], theta, side);
    return {
      shoulder: p(WING.shoulder), elbow: p(elbow), wrist: p(wrist),
      tips: tips.map(p), root: p(WING.root),
    };
  }

  function drawWing(g, shape, fill, bone, lw) {
    const { shoulder, elbow, wrist, tips, root } = shape;
    // Membrane with scalloped trailing edge
    g.beginPath();
    g.moveTo(shoulder[0], shoulder[1]);
    g.lineTo(elbow[0], elbow[1]);
    g.lineTo(wrist[0], wrist[1]);
    g.lineTo(tips[0][0], tips[0][1]);
    const edge = tips.concat([root]);
    for (let i = 1; i < edge.length; i++) {
      const a = edge[i - 1], b = edge[i];
      const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
      const cx = lerp(mx, wrist[0], 0.28), cy = lerp(my, wrist[1], 0.28);
      g.quadraticCurveTo(cx, cy, b[0], b[1]);
    }
    g.closePath();
    g.fillStyle = fill;
    g.fill();

    // Bones
    g.strokeStyle = bone;
    g.lineCap = 'round';
    g.lineJoin = 'round';
    g.lineWidth = lw * 2.2;
    g.beginPath();
    g.moveTo(shoulder[0], shoulder[1]);
    g.lineTo(elbow[0], elbow[1]);
    g.lineTo(wrist[0], wrist[1]);
    g.stroke();
    g.lineWidth = lw;
    g.beginPath();
    for (const t of tips) { g.moveTo(wrist[0], wrist[1]); g.lineTo(t[0], t[1]); }
    g.stroke();
    // Thumb claw
    g.lineWidth = lw * 1.4;
    g.beginPath();
    g.moveTo(wrist[0], wrist[1]);
    g.lineTo(wrist[0] + 7, wrist[1] - 3);
    g.stroke();
  }

  // ---------- Body ----------
  function catmull(pts, n) {
    const out = [];
    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[i - 1] || pts[i], p1 = pts[i], p2 = pts[i + 1], p3 = pts[i + 2] || pts[i + 1];
      for (let j = 0; j < n; j++) {
        const t = j / n, t2 = t * t, t3 = t2 * t;
        out.push([
          0.5 * (2 * p1[0] + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
          0.5 * (2 * p1[1] + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
        ]);
      }
    }
    out.push(pts[pts.length - 1]);
    return out;
  }

  // Thickness along the spine, u = 0 at the head, 1 at the tail tip.
  function thickness(u) {
    if (u < 0.12) return lerp(4.5, 5.5, u / 0.12);
    if (u < 0.3) return lerp(5.5, 12, (u - 0.12) / 0.18);
    if (u < 0.42) return 12.5;
    if (u < 0.55) return lerp(12.5, 7, (u - 0.42) / 0.13);
    return lerp(7, 0.6, Math.pow((u - 0.55) / 0.45, 0.8));
  }

  function spinePoints(t, d) {
    const sway = (u, amp, speed, off) => amp * Math.sin(u * 5 - t * speed + off) * u * u;
    const neckLift = d.breath > 0 ? -6 : 0;
    const raw = [
      [62, -20 + neckLift + Math.sin(t * 1.3) * 2],
      [46, -16 + neckLift * 0.6],
      [30, -6],
      [14, 0],
      [-6, 3],
      [-24, 2],
      [-44, -1],
      [-62, 2],
      [-80, 6],
      [-96, 4],
      [-112, -2],
      [-126, -8],
    ];
    return raw.map((p, i) => {
      const u = i / (raw.length - 1);
      return [p[0], p[1] + (u > 0.4 ? sway(u, 16, 2.4, d.seed) : 0)];
    });
  }

  function drawDragon(g, d, t) {
    const pal = d.pal;
    const phase = d.flapPhase;
    const gliding = d.glide;
    // Flap: quick powerful downstroke, slower recovery
    let s = Math.sin(phase);
    s = s > 0 ? s : -Math.pow(-s, 0.75);
    let theta = lerp(18 * DEG + 52 * DEG * s, 12 * DEG + 3 * DEG * Math.sin(t * 2), gliding);
    let fold = lerp(Math.max(0, Math.cos(phase)) * 0.6, 0.12, gliding);
    const bob = lerp(-4 * Math.sin(phase - 0.6), Math.sin(t * 1.5) * 1.5, gliding);

    g.save();
    g.translate(0, bob);

    const spine = catmull(spinePoints(t, d), 6);
    const n = spine.length;

    // Far wing first (behind the body)
    const farShape = wingShape(theta, fold, -1);
    g.save();
    g.translate(18, -8);
    drawWing(g, farShape, pal.wingFar, pal.bone, 1.6);
    g.restore();

    // Far legs
    drawLeg(g, -18, 8, t, pal, 0.85, 1);
    drawLeg(g, 20, 8, t, pal, 0.75, 0.9);

    // Body outline from the spine
    const top = [], bot = [];
    for (let i = 0; i < n; i++) {
      const u = i / (n - 1);
      const p = spine[i];
      const q = spine[Math.min(n - 1, i + 1)], o = spine[Math.max(0, i - 1)];
      let tx = q[0] - o[0], ty = q[1] - o[1];
      const len = Math.hypot(tx, ty) || 1;
      tx /= len; ty /= len;
      const nx = -ty, ny = tx;
      const th = thickness(u) * 1.3;
      const belly = u > 0.15 && u < 0.5 ? 1.15 : 1;
      top.push([p[0] + nx * th, p[1] + ny * th]);
      bot.push([p[0] - nx * th * belly, p[1] - ny * th * belly]);
    }
    const grad = g.createLinearGradient(0, -16, 0, 16);
    grad.addColorStop(0, pal.body);
    grad.addColorStop(0.55, pal.body);
    grad.addColorStop(1, pal.belly);
    g.beginPath();
    g.moveTo(top[0][0], top[0][1]);
    for (let i = 1; i < n; i++) g.lineTo(top[i][0], top[i][1]);
    for (let i = n - 1; i >= 0; i--) g.lineTo(bot[i][0], bot[i][1]);
    g.closePath();
    g.fillStyle = grad;
    g.fill();

    // Back spikes
    g.fillStyle = pal.spike;
    for (let i = 3; i < n - 4; i += 3) {
      const u = i / (n - 1);
      const a = top[i], b = top[i + 1];
      const tx = b[0] - a[0], ty = b[1] - a[1];
      const len = Math.hypot(tx, ty) || 1;
      const nx = -ty / len, ny = tx / len;
      const h = Math.max(1.5, thickness(u) * 0.55);
      g.beginPath();
      g.moveTo(a[0] - tx * 0.4, a[1] - ty * 0.4);
      g.lineTo(a[0] + nx * h - tx * 0.9, a[1] + ny * h - ty * 0.9);
      g.lineTo(b[0], b[1]);
      g.fill();
    }

    // Tail spade
    const tip = spine[n - 1], pre = spine[n - 3];
    const ta = Math.atan2(tip[1] - pre[1], tip[0] - pre[0]);
    g.save();
    g.translate(tip[0], tip[1]);
    g.rotate(ta);
    g.beginPath();
    g.moveTo(-2, 0);
    g.quadraticCurveTo(4, -9, 14, 0);
    g.quadraticCurveTo(4, 9, -2, 0);
    g.fillStyle = pal.body;
    g.fill();
    g.restore();

    // Near legs
    drawLeg(g, -16, 12, t + 0.4, pal, 1, 1.15);
    drawLeg(g, 22, 10, t + 0.4, pal, 0.85, 1);

    // Head
    const h0 = spine[0], h1 = spine[3];
    const headAngle = Math.atan2(h0[1] - h1[1], h0[0] - h1[0]);
    drawHead(g, h0[0], h0[1], headAngle, d, t);

    // Near wing (in front of the body)
    const nearShape = wingShape(theta, fold, 1);
    g.save();
    g.translate(16, -5);
    drawWing(g, nearShape, pal.wing, pal.bone, 1.9);
    g.restore();

    g.restore();
    const mc = Math.cos(headAngle), ms = Math.sin(headAngle);
    return { angle: headAngle, mouth: [h0[0] + mc * 30 - ms * 2, h0[1] + bob + ms * 30 + mc * 2] };
  }

  function drawLeg(g, x, y, t, pal, scale, shade) {
    g.save();
    g.translate(x, y);
    g.scale(scale, scale);
    g.strokeStyle = shade < 1 ? pal.bone : pal.body;
    g.lineCap = 'round';
    g.lineJoin = 'round';
    g.lineWidth = 4.5;
    const k = Math.sin(t * 2) * 2;
    g.beginPath();
    g.moveTo(0, 0);
    g.lineTo(-6, 9 + k * 0.3);
    g.lineTo(-14, 12 + k * 0.5);
    g.stroke();
    g.lineWidth = 1.4;
    g.beginPath();
    for (let c = -1; c <= 1; c++) { g.moveTo(-14, 12 + k * 0.5); g.lineTo(-19, 13 + c * 2.5 + k * 0.5); }
    g.stroke();
    g.restore();
  }

  function drawHead(g, x, y, angle, d, t) {
    const pal = d.pal;
    const jaw = d.breath > 0 ? 0.42 : 0.05 + 0.04 * Math.sin(t * 3);
    g.save();
    g.translate(x, y);
    g.rotate(angle);
    g.scale(1.35, 1.35);
    // Horns
    g.fillStyle = pal.spike;
    g.beginPath();
    g.moveTo(-2, -4); g.quadraticCurveTo(-12, -10, -22, -9); g.quadraticCurveTo(-11, -6, -3, -1); g.fill();
    g.beginPath();
    g.moveTo(1, -5); g.quadraticCurveTo(-6, -14, -15, -16); g.quadraticCurveTo(-5, -9, 3, -3); g.fill();
    // Lower jaw
    g.save();
    g.rotate(jaw);
    g.beginPath();
    g.moveTo(-3, 1);
    g.lineTo(19, 3);
    g.lineTo(18, 5);
    g.lineTo(-2, 6);
    g.closePath();
    g.fillStyle = pal.belly;
    g.fill();
    g.restore();
    // Skull and snout
    g.beginPath();
    g.moveTo(-5, -5);
    g.quadraticCurveTo(4, -8, 12, -4);
    g.lineTo(22, -1);
    g.quadraticCurveTo(24, 1, 21, 2.5);
    g.lineTo(4, 3);
    g.quadraticCurveTo(-5, 5, -6, 0);
    g.closePath();
    g.fillStyle = pal.body;
    g.fill();
    // Brow ridge
    g.strokeStyle = pal.spike;
    g.lineWidth = 0.9;
    g.beginPath(); g.moveTo(3, -5.5); g.lineTo(11, -4.2); g.stroke();
    // Glowing eye
    g.save();
    g.shadowColor = pal.eye;
    g.shadowBlur = 8;
    g.fillStyle = pal.eye;
    g.beginPath();
    g.ellipse(8, -2.8, 1.9, 1.1, 0.1, 0, Math.PI * 2);
    g.fill();
    g.restore();
    // Nostril smoke glow
    g.fillStyle = 'rgba(255, 140, 60, 0.55)';
    g.beginPath(); g.arc(20, -0.5, 0.8, 0, Math.PI * 2); g.fill();
    g.restore();
  }

  // ---------- Fire ----------
  const flames = [];
  function emitFire(x, y, angle, scale, power) {
    for (let i = 0; i < 3; i++) {
      const a = angle + rand(-0.14, 0.14);
      const sp = rand(260, 380) * scale * power;
      flames.push({ x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, life: 0, max: rand(0.45, 0.75), r: rand(3, 6) * scale });
    }
  }
  function drawFlames(dt) {
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (let i = flames.length - 1; i >= 0; i--) {
      const f = flames[i];
      f.life += dt;
      if (f.life > f.max) { flames.splice(i, 1); continue; }
      f.x += f.vx * dt; f.y += f.vy * dt;
      f.vx *= 0.96; f.vy = f.vy * 0.96 - 40 * dt;
      const k = f.life / f.max;
      const r = f.r * (1 + k * 4.5);
      const grd = ctx.createRadialGradient(f.x, f.y, 0, f.x, f.y, r);
      const alpha = (1 - k) * 0.85;
      grd.addColorStop(0, `rgba(255, 245, 200, ${alpha})`);
      grd.addColorStop(0.35, `rgba(255, ${Math.round(170 - 120 * k)}, 40, ${alpha * 0.8})`);
      grd.addColorStop(1, 'rgba(160, 20, 30, 0)');
      ctx.fillStyle = grd;
      ctx.beginPath();
      ctx.arc(f.x, f.y, r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // ---------- Dragons ----------
  // Hovering pair beside the title, plus fliers that cross the sky.
  const hero = document.querySelector('.hero');
  const dragons = [];

  function makeHoverer(side) {
    return {
      kind: 'hover', side, pal: PALETTES[side < 0 ? 0 : 1], seed: rand(0, 6),
      flapPhase: rand(0, 6), flapSpeed: 7.5, glide: 0, breath: 0, nextBreath: rand(3, 7) + (side > 0 ? 4 : 0),
      x: 0, y: 0, scale: 1, facing: -side, alpha: 1,
    };
  }

  function makeFlier(initial) {
    const dir = Math.random() < 0.5 ? 1 : -1;
    const depth = rand(0.35, 1);
    const scale = lerp(0.35, 0.8, depth) * Math.min(1, Math.max(0.6, W / 1200));
    return {
      kind: 'fly', pal: PALETTES[Math.floor(rand(0, PALETTES.length))], seed: rand(0, 6),
      flapPhase: rand(0, 6), flapSpeed: rand(5, 6.5), glide: 0, glideTimer: rand(2, 5), gliding: false,
      breath: 0, nextBreath: rand(6, 14),
      dir, facing: dir, scale, depth,
      x: initial ? rand(0.1, 0.9) * W : (dir > 0 ? -260 * scale : W + 260 * scale),
      baseY: rand(0.12, 0.8) * H, y: 0,
      speed: lerp(45, 110, depth) * (W < 700 ? 0.8 : 1),
      wobble: rand(0, 6), alpha: lerp(0.35, 0.8, depth), tilt: 0,
    };
  }

  const heroL = makeHoverer(-1), heroR = makeHoverer(1);
  dragons.push(heroL, heroR);
  const maxFliers = () => (W < 700 ? 1 : 3);
  for (let i = 0; i < maxFliers(); i++) dragons.push(makeFlier(true));
  let spawnTimer = 0;

  // Both hero dragons breathe fire when the wheel lands on a book.
  window.dragonsRoar = function () {
    heroL.breath = 1.4; heroR.breath = 1.6;
    heroL.nextBreath = 9; heroR.nextBreath = 13;
    for (const d of dragons) if (d.kind === 'fly') d.breath = rand(0.6, 1.1);
  };

  function update(dt, t) {
    const heroRect = hero ? hero.getBoundingClientRect() : { left: 0, top: 0, width: W, height: 200, bottom: 200 };
    const heroScale = Math.max(0.5, Math.min(0.95, W / 1300));
    const small = W < 700;
    for (const d of dragons) {
      d.flapPhase += dt * d.flapSpeed * (d.breath > 0 ? 0.7 : 1);
      if (d.breath > 0) d.breath -= dt;
      d.nextBreath -= dt;
      if (d.nextBreath <= 0) {
        d.breath = d.kind === 'hover' ? 1.1 : 0.9;
        d.nextBreath = d.kind === 'hover' ? rand(9, 16) : rand(10, 20);
      }
      if (d.kind === 'hover') {
        const pad = small ? 0.13 : 0.14;
        const cx = d.side < 0 ? heroRect.left + heroRect.width * pad : heroRect.right - heroRect.width * pad;
        d.scale = heroScale * (small ? 0.75 : 1);
        d.x = cx + Math.sin(t * 0.7 + d.seed) * 10 * d.scale;
        d.y = heroRect.top + heroRect.height * (small ? 0.55 : 0.5) + Math.sin(t * 1.1 + d.seed) * 6;
        d.tilt = -0.12 + Math.sin(t * 0.9 + d.seed) * 0.05;
        d.alpha = small ? 0.75 : 1;
      } else {
        d.x += d.dir * d.speed * dt;
        d.y = d.baseY + Math.sin(t * 0.35 + d.wobble) * 40 * d.depth;
        d.tilt = Math.cos(t * 0.35 + d.wobble) * 0.12 * d.dir;
        d.glideTimer -= dt;
        if (d.glideTimer <= 0) {
          d.gliding = !d.gliding;
          d.glideTimer = d.gliding ? rand(1.5, 3) : rand(3, 6);
        }
        d.glide += ((d.gliding ? 1 : 0) - d.glide) * Math.min(1, dt * 3);
      }
    }
    // Recycle fliers that left the screen
    for (let i = dragons.length - 1; i >= 0; i--) {
      const d = dragons[i];
      if (d.kind === 'fly' && (d.x < -400 || d.x > W + 400)) dragons.splice(i, 1);
    }
    const fliers = dragons.filter((d) => d.kind === 'fly').length;
    spawnTimer -= dt;
    if (fliers < maxFliers() && spawnTimer <= 0) {
      dragons.push(makeFlier(false));
      spawnTimer = rand(2, 6);
    }
  }

  function render(t, dt) {
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    ctx.clearRect(0, 0, W, H);
    // Far dragons first
    const order = dragons.slice().sort((a, b) => (a.kind === 'hover') - (b.kind === 'hover') || (a.depth || 1) - (b.depth || 1));
    for (const d of order) {
      if (d.y < -300 || d.y > H + 300) continue;
      ctx.save();
      ctx.globalAlpha = d.alpha;
      ctx.translate(d.x, d.y);
      ctx.rotate(d.tilt * d.facing);
      ctx.scale(d.scale * d.facing, d.scale);
      if (d.kind === 'hover') {
        ctx.shadowColor = 'rgba(176, 48, 74, 0.55)';
        ctx.shadowBlur = 18 * d.scale;
      }
      const head = drawDragon(ctx, d, t + d.seed);
      ctx.restore();
      if (d.breath > 0 && dt > 0) {
        // Mouth position and fire direction in screen space
        const r = d.tilt * d.facing;
        const c = Math.cos(r), s = Math.sin(r);
        const lx = head.mouth[0] * d.scale * d.facing, ly = head.mouth[1] * d.scale;
        const mx = d.x + lx * c - ly * s, my = d.y + lx * s + ly * c;
        const ang = Math.atan2(Math.sin(head.angle), d.facing * Math.cos(head.angle)) + r;
        const power = Math.min(1, d.breath * 3);
        emitFire(mx, my, ang, d.scale * (d.kind === 'hover' ? 1 : 0.8), power);
      }
    }
    drawFlames(dt);
  }

  let last = performance.now();
  let running = false;
  function frame(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    const t = now / 1000;
    update(dt, t);
    render(t, dt);
    if (running) requestAnimationFrame(frame);
  }

  function start() {
    if (reduceMotion.matches) {
      running = false;
      update(0, 0);
      render(0, 0);
      return;
    }
    if (!running) {
      running = true;
      last = performance.now();
      requestAnimationFrame(frame);
    }
  }
  reduceMotion.addEventListener && reduceMotion.addEventListener('change', start);
  window.addEventListener('resize', () => { if (!running) { update(0, 0); render(0, 0); } });
  window.addEventListener('scroll', () => { if (!running) { update(0, 0); render(0, 0); } }, { passive: true });
  // Expose for testing: step the animation by hand
  window.__dragons = { update, render, drawDragon, PALETTES, stop() { running = false; } };
  start();
})();
