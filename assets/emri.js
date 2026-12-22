/* Hero scene: a small body on an inclined, eccentric orbit around a spinning black hole, crossing the disc
   twice an orbit. Each crossing heats a patch of the disc (sheared out by the flow) and gives an X-ray flare.
   "Throw in a star" sends in a star that is torn apart near the hole; its debris falls back onto the disc.

   What is computed: every body and every piece of debris follows a Kerr geodesic (a = 0.7), integrated in
   Boyer-Lindquist coordinates. Light bending is Schwarzschild, direct image only: the disc is taken to be opaque,
   so it hides the secondary images, though the orbit is still drawn, dimmer, where it passes behind the disc.
   The disc is coloured by a thin-disc flux profile with the Kerr redshift of circular orbits.
   The gravitational waveform is the plus polarisation, as seen from the current viewing angle, from the quadrupole
   formula applied to the Kerr orbit with Boyer-Lindquist coordinates read as flat spherical ones (a "numerical
   kludge"). It follows the small body only: no radiation reaction, and nothing from the thrown-in star.
   What is schematic: the shape and height of the flares, light travel times (left out), and the energy spread of the debris (exaggerated).
   Lengths and times are in units of M. Without JavaScript a still of the same scene (assets/emri.webp) is shown. */
(() => {
  'use strict';
  const fig = document.querySelector('.scene');
  const img = fig && fig.querySelector('img');
  if (!img || !document.createElement('canvas').getContext) return;

  const { sin, cos, sqrt, abs, exp, min, max, PI, hypot, floor, random } = Math;
  const TAU = 2 * PI, FH = 0.9, HOLE = '#0b1218', MIST = '#e6ecee', LAMP = '#f0cf82', ICE = '#a9cbdf';
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---- Kerr geodesics: Hamiltonian form in Mino time, stepped in coordinate time ----
  const a = 0.7, RH = 1 + sqrt(1 - a * a), RIN = 3.393, ROUT = 31;
  // state: r, theta, phi, p_r, p_theta; constants of motion: E, L
  function deriv(y, E, L, d) {
    const r = y[0], s = sin(y[1]), c = cos(y[1]), s2 = s * s, D = r * r - 2 * r + a * a, P = E * (r * r + a * a) - a * L;
    const dt = (r * r + a * a) * P / D + a * (L - a * E * s2);
    d[0] = D * y[3] / dt;
    d[1] = y[4] / dt;
    d[2] = (a * P / D - a * E + L / s2) / dt;
    d[3] = (-(r - 1) * y[3] * y[3] + 2 * E * r * P / D - P * P * (r - 1) / (D * D) - r) / dt;
    d[4] = (L * L * c / (s2 * s) + a * a * (1 - E * E) * s * c) / dt;
  }
  const k1 = new Float64Array(5), k2 = new Float64Array(5), k3 = new Float64Array(5), k4 = new Float64Array(5), yt = new Float64Array(5);
  function step(y, E, L, h) {
    deriv(y, E, L, k1);
    for (let i = 0; i < 5; i++) yt[i] = y[i] + 0.5 * h * k1[i];
    deriv(yt, E, L, k2);
    for (let i = 0; i < 5; i++) yt[i] = y[i] + 0.5 * h * k2[i];
    deriv(yt, E, L, k3);
    for (let i = 0; i < 5; i++) yt[i] = y[i] + h * k3[i];
    deriv(yt, E, L, k4);
    for (let i = 0; i < 5; i++) y[i] += h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6;
  }
  // radial momentum that puts a particle on shell, given everything else
  function radial(r, th, pth, E, L) {
    const D = r * r - 2 * r + a * a, P = E * (r * r + a * a) - a * L, s2 = sin(th) ** 2;
    return sqrt(max(0, (P * P / D - pth * pth - (L - a * E * s2) ** 2 / s2 - r * r - a * a * cos(th) ** 2) / D));
  }
  const Om = r => 1 / (r * sqrt(r) + a);

  // ---- light bending: impact parameter b for a point at radius r, an angle psi away from the line of sight ----
  const NP = 361, NR = 90, R0 = 2.05, R1 = 90, LR = Math.log(R1 / R0), T = new Float32Array(NP * NR);
  (() => {
    const bs = [];
    for (let k = 0; k <= 130; k++) bs.push(5.19615 * k / 130 * 0.9999);
    for (let k = 0; k <= 260; k++) bs.push(5.19615 + 1e-5 * Math.pow(90 / 1e-5, k / 260));
    const nb = bs.length, U = new Float32Array(nb * NP), dp = TAU / (NP - 1), sub = 4, h = dp / sub;
    for (let j = 0; j < nb; j++) {
      let u = 0, v = 1 / max(bs[j], 1e-3), out = false;
      for (let i = 1; i < NP; i++) {
        for (let q = 0; q < sub && !out; q++) {             // u'' = 3u^2 - u
          const a1 = 3 * u * u - u, u2 = u + 0.5 * h * v, v2 = v + 0.5 * h * a1, a2 = 3 * u2 * u2 - u2;
          const u3 = u + 0.5 * h * v2, v3 = v + 0.5 * h * a2, a3 = 3 * u3 * u3 - u3, u4 = u + h * v3, v4 = v + h * a3, a4 = 3 * u4 * u4 - u4;
          u += h * (v + 2 * v2 + 2 * v3 + v4) / 6; v += h * (a1 + 2 * a2 + 2 * a3 + a4) / 6;
          if (u > 0.6) { u = 9; out = true; } else if (u < 0) { u = 0; out = true; }
        }
        U[j * NP + i] = u;
      }
    }
    for (let i = 0; i < NP; i++) {
      let j = 0;                                            // at fixed psi, u falls as b grows
      for (let m = 0; m < NR; m++) {
        const ut = 1 / (R0 * exp(LR * m / (NR - 1)));
        while (j < nb - 1 && U[j * NP + i] > ut) j++;
        const hi = U[max(0, j - 1) * NP + i], lo = U[j * NP + i];
        T[i * NR + m] = i === 0 ? 0 : j === 0 ? bs[0] : bs[j - 1] + (hi - lo > 1e-12 ? min(1, (min(hi, 1) - ut) / (min(hi, 1) - lo)) : 0) * (bs[j] - bs[j - 1]);
      }
    }
  })();
  function impact(r, psi) {
    const x = psi / TAU * (NP - 1), y = min(NR - 1.001, max(0, Math.log(r / R0) / LR * (NR - 1)));
    const i = min(NP - 2, floor(x)), j = floor(y), u = x - i, w = y - j, k = i * NR + j;
    return (1 - u) * ((1 - w) * T[k] + w * T[k + 1]) + u * ((1 - w) * T[k + NR] + w * T[k + NR + 1]);
  }

  // ---- camera ----
  const CX = 500, CY = 285;
  let S = 13.4;                                             // pixels per M, smaller when looking down on the disc so it still fits
  let tilt = 1.2, az = 0;                                   // inclination of the view (0 is face on) and azimuth
  const q = [0, 0, 0];
  function project(r, th, ph) {                     // fills q with x, y and b sin(chi), the photon's axial impact parameter
    const s = sin(th), p = ph - az, nx = s * cos(p), ny = s * sin(p), nz = cos(th), ci = cos(tilt), si = sin(tilt);
    const X = ny, Y = nz * si - nx * ci, h = hypot(X, Y) || 1e-9, psi = Math.atan2(h, nx * si + nz * ci);
    const b = impact(r, psi);
    q[0] = CX + S * b * X / h; q[1] = CY - S * b * Y / h; q[2] = b * X / h;
  }

  // ---- disc colours: thin-disc flux times g^4 ----
  const ramp = [[43, 62, 75], [92, 123, 141], [150, 176, 189], [226, 196, 130], [246, 222, 165]];
  function shade(r, lam) {
    const x = r * sqrt(r), g = sqrt(1 - 3 / r + 2 * a / x) / (1 + a / x) / (1 + Om(r) * lam * sin(tilt));
    const F = (1 - sqrt(RIN * 0.985 / r)) / (r * r * r) * g * g * g * g * 1900;
    const v = min(3.999, 4 * Math.pow(max(0, F), 0.27) * 0.86), i = floor(v), w = v - i, A = ramp[i], B = ramp[i + 1];
    return 'rgb(' + [0, 1, 2].map(n => Math.round(A[n] + w * (B[n] - A[n]))).join() + ')';
  }

  // ---- page elements ----
  const wrap = document.createElement('div');
  wrap.className = 'scene-wrap';
  const canvas = document.createElement('canvas');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', img.alt);
  wrap.append(canvas);
  img.replaceWith(wrap);
  const btn = document.createElement('button');
  btn.type = 'button'; btn.className = 'scene-star'; btn.textContent = 'Throw in a star';
  if (!still) fig.append(btn);
  for (const [c, s] of [['x', 'X-ray flares'], ['gw', 'Gravitational waves']]) {
    const l = document.createElement('span');
    l.className = 'scene-label ' + c; l.textContent = s; l.setAttribute('aria-hidden', 'true');
    fig.append(l);
  }
  const ctx = canvas.getContext('2d'), cache = document.createElement('canvas'), cctx = cache.getContext('2d');
  let px = 1, cssW = 0;

  // ---- the scene ----
  const E0 = 0.967982566506, L0 = 2.466692942366, Q0 = 9.987229044838;       // p = 13, e = 0.35, inclination 52 degrees
  const body = Float64Array.of(20, PI / 2, 2.2, 0, -sqrt(Q0));
  const STAR = { L: 3.27274390379, Q: 2.12319713713, RT: 9 };                 // parabolic, periapsis 4.5, inclination 24 degrees
  const RATE = 46, DT = 0.5, TRAIL = 760, SPAN = 1500;
  let t = 0, trail = [], wave = [], flares = [], star = null, debris = [], visible = true, raf = 0, last = 0;

  function flare(r, ph, size) {
    const n = Math.round(10 + 50 * size), bits = [];
    for (let i = 0; i < n; i++) {
      const g = () => (random() + random() + random() - 1.5) * 1.15, rr = max(RIN + 0.1, r + g() * (0.5 + size));
      bits.push([rr, ph + g() * (0.5 + size) / r, Om(rr)]);
    }
    flares.push({ t, r, size, bits });
  }
  const pulse = x => x < 0 ? 0 : (1 - exp(-x / 7)) * exp(-x / 30) * 1.75;     // quick rise, slower decay
  function brightness(at) {
    let v = 0;
    for (const f of flares) if (at > f.t && at - f.t < 260) v += f.size * pulse(at - f.t);
    return v;
  }
  function disrupt() {                                       // frozen-in energies: the near side is bound, the far side escapes
    const [r, th, ph, , pth] = star.y;
    for (let i = 0; i < 300; i++) {
      const u = 2 * random() - 1, E = 1 + 0.034 * u + 0.002 * (random() - 0.5), rr = r + 0.45 * u;
      const L = star.L * (1 + 0.006 * (random() - 0.5)), h = th + 0.02 * (random() - 0.5);
      debris.push({ y: Float64Array.of(rr, h, ph + 0.02 * (random() - 0.5), -radial(rr, h, pth, E, L), pth), E, L, t });
    }
    star = null;
  }
  // second time derivative of x_i x_j along the orbit, by central differences: xx, xy, xz, yy, yz, zz
  let m1 = null, m2 = null;
  function radiate() {
    const s = body[0] * sin(body[1]), x = s * cos(body[2]), y = s * sin(body[2]), z = body[0] * cos(body[1]);
    const m = [x * x, x * y, x * z, y * y, y * z, z * z];
    if (m2) for (let i = 0; i < 6; i++) wave.push((m[i] - 2 * m1[i] + m2[i]) / (DT * DT));
    m2 = m1; m1 = m;
    const most = 6 * SPAN / DT;
    if (wave.length > most) wave.splice(0, wave.length - most);
  }
  function advance() {
    const c0 = cos(body[1]);
    step(body, E0, L0, DT);
    t += DT;
    radiate();
    if (c0 * cos(body[1]) < 0) flare(body[0], body[2], Math.pow(11 / body[0], 0.9));   // closer in, hotter and brighter
    trail.push(body[0], body[1], body[2]);
    if (trail.length > 3 * TRAIL) trail.splice(0, trail.length - 3 * TRAIL);
    if (star) { step(star.y, 1, star.L, DT); if (star.y[0] < STAR.RT) disrupt(); }
    let spark = 0;
    for (let i = debris.length - 1; i >= 0; i--) {
      const d = debris[i], z = cos(d.y[1]);
      step(d.y, d.E, d.L, DT);
      const r = d.y[0], back = t - d.t > 110;
      const lands = back && z * cos(d.y[1]) < 0 && r > RIN && r < ROUT && random() < 0.6;
      if (lands && spark++ < 2) flare(r, d.y[2], 0.09);
      if (lands || !(r > RH * 1.03) || r > 55 || t - d.t > 1500) debris.splice(i, 1);
    }
    if (flares.length && t - flares[0].t > SPAN + 260) flares.shift();
  }
  function throwStar() {
    const r = 46, th = PI / 2 - 0.05, L = STAR.L, s2 = sin(th) ** 2, pth = -sqrt(max(0, STAR.Q - cos(th) ** 2 * L * L / s2));
    star = { L, y: Float64Array.of(r, th, az + 3.7, -radial(r, th, pth, 1, L), pth) };
  }

  // ---- drawing, in a 1000 x 900 frame ----
  function background() {                                    // the hole and the disc: redrawn only when the view changes
    const k = canvas.width / 1000, c = cctx;
    S = min(13.4, 275 / (ROUT * cos(tilt) + 5 * sin(tilt) + 2));
    cache.width = canvas.width; cache.height = canvas.height;
    c.setTransform(k, 0, 0, k, 0, 0);
    const bc = 5.19615 * S;
    c.beginPath(); c.arc(CX, CY, bc, 0, TAU); c.fillStyle = HOLE; c.fill();
    c.lineCap = 'round';
    const N = 30, M = 150, rings = [];
    for (let i = 0; i < N; i++) rings.push(Math.pow(Math.pow(RIN + 0.25, 0.6) + (Math.pow(ROUT, 0.6) - Math.pow(RIN + 0.25, 0.6)) * i / (N - 1), 1 / 0.6));
    const ring = r => {
      let x0, y0;
      for (let j = 0; j <= M; j++) {
        project(r, PI / 2, TAU * j / M);
        if (j) { c.beginPath(); c.moveTo(x0, y0); c.lineTo(q[0], q[1]); c.strokeStyle = shade(r, q[2]); c.stroke(); }
        x0 = q[0]; y0 = q[1];
      }
    };
    c.lineWidth = 1.7;
    for (const r of rings) ring(r);
  }
  const below = th => cos(th) * cos(tilt) < 0;               // on the far side of the disc from us
  function dot(r, th, ph, size, col, alpha) {
    project(r, th, ph);
    ctx.globalAlpha = alpha * (below(th) ? 0.45 : 1);
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(q[0], q[1], size, 0, TAU); ctx.fill();
  }
  function drawFlares() {
    for (const f of flares) {
      const age = t - f.t; if (age > 190) continue;
      const v = pulse(age) * min(1, f.size);
      if (f.size > 0.5 && age < 90) {
        project(f.r, PI / 2, f.bits[0][1] + f.bits[0][2] * age);
        const R = 26 + 34 * min(1, age / 25), g = ctx.createRadialGradient(q[0], q[1], 0, q[0], q[1], R);
        ctx.globalAlpha = min(1, v);
        g.addColorStop(0, 'rgba(255,238,196,.85)'); g.addColorStop(0.35, 'rgba(240,207,130,.32)'); g.addColorStop(1, 'rgba(240,207,130,0)');
        ctx.fillStyle = g; ctx.beginPath(); ctx.arc(q[0], q[1], R, 0, TAU); ctx.fill();
      }
      for (const [r, p, w] of f.bits) dot(r, PI / 2, p + w * age, 2.3, LAMP, max(0, min(1, 1.15 * exp(-age / 75))));
    }
  }
  function drawTrail() {
    const n = trail.length / 3; let x0 = 0, y0 = 0;
    ctx.lineCap = 'round';
    for (let i = 0; i < n; i += 4) {
      project(trail[3 * i], trail[3 * i + 1], trail[3 * i + 2]);
      if (i) {
        const u = i / n;
        ctx.globalAlpha = (0.04 + 0.85 * u * u) * (below(trail[3 * i + 1]) ? 0.4 : 1);
        ctx.lineWidth = 1 + 2.2 * u; ctx.strokeStyle = MIST;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(q[0], q[1]); ctx.stroke();
      }
      x0 = q[0]; y0 = q[1];
    }
  }
  function drawCurve() {                                     // the light curve: the last few orbits, now at the right
    const X0 = 40, X1 = 960, Y = 725, H = 60, n = 400;
    ctx.beginPath();
    for (let i = 0; i <= n; i++) {
      const at = t - SPAN * (1 - i / n), v = brightness(at), y = Y - H * 1.5 * v / (1 + 0.5 * v);
      if (i) ctx.lineTo(X0 + (X1 - X0) * i / n, y); else ctx.moveTo(X0, y);
    }
    const g = ctx.createLinearGradient(X0, 0, X1, 0);
    g.addColorStop(0, 'rgba(240,207,130,0)'); g.addColorStop(0.25, 'rgba(240,207,130,.7)'); g.addColorStop(1, LAMP);
    ctx.globalAlpha = 1; ctx.strokeStyle = g; ctx.lineWidth = 2.6; ctx.lineJoin = 'round'; ctx.stroke();
    const v = brightness(t);
    ctx.fillStyle = LAMP; ctx.beginPath(); ctx.arc(X1, Y - H * 1.5 * v / (1 + 0.5 * v), 5, 0, TAU); ctx.fill();
  }
  function drawWave() {                                      // h_plus = (I_XX - I_YY) / 2 in the plane of the sky, over the same stretch of time
    const X0 = 40, X1 = 960, Y = 835, H = 320, n = wave.length / 6, all = SPAN / DT;
    const sa = sin(az), ca = cos(az), ci = cos(tilt), si = sin(tilt), v = [-ci * ca, -ci * sa, si];
    const c = [(sa * sa - v[0] * v[0]) / 2, -sa * ca - v[0] * v[1], -v[0] * v[2], (ca * ca - v[1] * v[1]) / 2, -v[1] * v[2], -v[2] * v[2] / 2];
    let x = 0, y = 0;
    ctx.beginPath();
    for (let k = 0; k < n; k += 4) {
      let h = 0;
      for (let i = 0; i < 6; i++) h += c[i] * wave[6 * k + i];
      x = X1 - (X1 - X0) * (n - 1 - k) / all; y = Y - H * h;
      if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    }
    const g = ctx.createLinearGradient(X0, 0, X1, 0);
    g.addColorStop(0, 'rgba(169,203,223,0)'); g.addColorStop(0.25, 'rgba(169,203,223,.7)'); g.addColorStop(1, ICE);
    ctx.globalAlpha = 1; ctx.strokeStyle = g; ctx.lineWidth = 2.4; ctx.lineJoin = 'round'; ctx.stroke();
    ctx.fillStyle = ICE; ctx.beginPath(); ctx.arc(x, y, 5, 0, TAU); ctx.fill();
  }
  function draw() {
    const k = canvas.width / 1000;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(cache, 0, 0);
    ctx.setTransform(k, 0, 0, k, 0, 0);
    drawFlares(); drawTrail();
    for (const d of debris) dot(d.y[0], d.y[1], d.y[2], 2.1, '#f6dea5', min(0.85, max(0, (50 - d.y[0]) / 16)));
    if (star) dot(star.y[0], star.y[1], star.y[2], 9, '#ffe9b8', min(1, (47 - star.y[0]) / 6 + 0.15));
    dot(body[0], body[1], body[2], 12.5, 'rgba(24,34,43,.9)', 1);
    dot(body[0], body[1], body[2], 8.5, MIST, 1);
    drawCurve(); drawWave();
    ctx.globalAlpha = 1;
  }

  // ---- running ----
  function frame(now) {
    raf = 0;
    const dt = min(0.05, max(0, now / 1000 - last)); last = now / 1000;
    let n = Math.round(dt * RATE / DT);
    while (n-- > 0) advance();
    btn.disabled = !!star || debris.length > 40;
    draw();
    if (visible && !document.hidden) raf = requestAnimationFrame(frame);
  }
  function start() { if (!raf && visible && !still) { last = performance.now() / 1000; raf = requestAnimationFrame(frame); } }
  function resize() {
    const w = wrap.getBoundingClientRect().width;
    if (!w) return;
    cssW = w; px = min(2, devicePixelRatio || 1);
    const W = Math.round(w * px);
    if (canvas.width !== W) { canvas.width = W; canvas.height = Math.round(W * FH); background(); }
    draw(); start();
  }
  for (let i = 0; i < 2 * SPAN; i++) advance();               // start with a few orbits already behind us
  btn.addEventListener('click', () => { if (!star) throwStar(); start(); });

  // drag to look at it from another side (sideways only on a touch screen, so the page still scrolls)
  let grab = null;
  canvas.addEventListener('pointerdown', e => { grab = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => {
    if (!grab) return;
    az -= (e.clientX - grab[0]) / cssW * 3;
    tilt = min(1.42, max(0.15, tilt - (e.clientY - grab[1]) / cssW * 2));
    grab = [e.clientX, e.clientY];
    background(); if (!raf) draw();
  });
  for (const n of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(n, () => { grab = null; });

  if ('ResizeObserver' in window) new ResizeObserver(resize).observe(wrap); else addEventListener('resize', resize);
  if ('IntersectionObserver' in window) new IntersectionObserver(es => { visible = es[es.length - 1].isIntersecting; start(); }).observe(wrap);
  document.addEventListener('visibilitychange', start);
  resize();
})();
