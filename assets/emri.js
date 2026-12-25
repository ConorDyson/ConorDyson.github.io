/* Hero scene: a small body on an inclined, eccentric orbit around a spinning black hole, passing through
   the disc, which glows for a while where the body went through. Its gravitational waveform runs underneath.
   "Throw in a star" clears the disc and the small body away and sends in a star, which is torn into a long stream.
   Half of the stream escapes; the rest falls back and slowly settles into a new disc, and the small body returns.

   What is computed: every body and every piece of debris follows a Kerr geodesic (a = 0.7), integrated in
   Boyer-Lindquist coordinates. Light bending is Schwarzschild: each pixel's ray is followed through up to three
   crossings of the disc plane, so the far side is lifted over the hole and the underside and the photon ring show
   inside the inner edge. The bodies are placed with the same rays (direct image only).
   The disc is shaded by a thin-disc flux profile with the Kerr redshift of circular orbits, and the
   glowing patches are sheared and carried round at the Kerr orbital frequency.
   The gravitational waveform is the plus polarisation, as seen from the current viewing angle, from the quadrupole
   formula applied to the Kerr orbit with Boyer-Lindquist coordinates read as flat spherical ones (a "numerical
   kludge"). It follows the small body only: no radiation reaction, and nothing from the thrown-in star.
   What is schematic: the colours, the texture of the disc, the glow (purely visual), light travel times (left out), the size of the
   star and the energy spread of its debris (both exaggerated), the slower clock while it is torn, and the way the returning
   debris settles into a disc (a damped motion towards circular orbits, not a fluid calculation).
   Lengths and times are in units of M. Without JavaScript or WebGL 2 a still (assets/emri.webp) is shown. */
(() => {
  'use strict';
  const fig = document.querySelector('.scene');
  const img = fig && fig.querySelector('img');
  if (!img) return;
  const glc = document.createElement('canvas');
  const gl = glc.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false });
  if (!gl) return;

  const { sin, cos, sqrt, abs, exp, log, min, max, PI, hypot, floor, random } = Math;
  const TAU = 2 * PI, FH = 0.79, GH = 0.6, MIST = '#f3ecdc';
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

  // ---- light bending: u = 1/r along a ray of impact parameter b, an angle psi round from the line of sight ----
  // Rays are spaced logarithmically on both sides of the critical one, where they wind round the hole.
  const BC = 5.196152423, NB = 512, HB = 256, NP = 541, BMAX = 90, EPS = 1e-5, PSI = 3 * PI;
  const LIN = log(BC / EPS), LOUT = log(BMAX / EPS);
  const bAt = j => j < HB ? BC - BC * exp(-LIN * j / (HB - 1)) : BC + EPS * exp(LOUT * (j - HB) / (NB - HB - 1));
  const jAt = b => b < BC ? min(HB - 1, -log((BC - b) / BC) / LIN * (HB - 1)) : HB + max(0, log((b - BC) / EPS + 1e-12) / LOUT) * (NB - HB - 1);
  const U = new Float32Array(NB * NP);
  for (let j = 0; j < NB; j++) {
    const sub = 3, h = PSI / (NP - 1) / sub;
    let u = 0, v = 1 / max(bAt(j), 1e-3), end = false;
    for (let i = 1; i < NP; i++) {
      for (let n = 0; n < sub && !end; n++) {               // u'' = 3u^2 - u
        const a1 = 3 * u * u - u, u2 = u + 0.5 * h * v, v2 = v + 0.5 * h * a1, a2 = 3 * u2 * u2 - u2;
        const u3 = u + 0.5 * h * v2, v3 = v + 0.5 * h * a2, a3 = 3 * u3 * u3 - u3, u4 = u + h * v3, v4 = v + h * a3, a4 = 3 * u4 * u4 - u4;
        u += h * (v + 2 * v2 + 2 * v3 + v4) / 6; v += h * (a1 + 2 * a2 + 2 * a3 + a4) / 6;
        if (!(u < 1)) { u = 1; end = true; } else if (u < -0.002) { u = -0.002; end = true; }   // gone for good
      }
      U[j * NP + i] = u;
    }
  }
  function uAt(b, psi) {
    const x = min(NP - 1.001, psi / PSI * (NP - 1)), y = min(NB - 1.001, max(0, jAt(b))), i = floor(x), j = floor(y), p = x - i, w = y - j, k = j * NP + i;
    return (1 - w) * ((1 - p) * U[k] + p * U[k + 1]) + w * ((1 - p) * U[k + NP] + p * U[k + NP + 1]);
  }
  function impact(r, psi) {                                  // the direct ray that reaches radius r at psi: u falls as b grows
    const ut = 1 / r;
    let lo = 0, hi = BMAX;
    for (let n = 0; n < 26; n++) { const m = 0.5 * (lo + hi); if (uAt(m, psi) > ut) lo = m; else hi = m; }
    return 0.5 * (lo + hi);
  }

  // ---- camera, in a frame 1000 wide ----
  const CX = 500, CY = 290;
  let S = 14.4;                                             // units of the frame per M, smaller when looking down on the disc
  let tilt = 1.25, az = 0;                                  // inclination of the view (0 is face on) and azimuth
  const q = [0, 0, 0];
  function project(r, th, ph) {                              // fills q with x, y and how much of the point the disc lets through
    const s = sin(th), p = ph - az, nx = s * cos(p), ny = s * sin(p), nz = cos(th), ci = cos(tilt), si = sin(tilt);
    const X = ny, Y = nz * si - nx * ci, h = hypot(X, Y) || 1e-9, psi = Math.atan2(h, nx * si + nz * ci);
    const b = impact(r, psi), cross = Math.atan2(ci, -Y / h * si);
    q[0] = CX + S * b * X / h; q[1] = CY - S * b * Y / h; q[2] = 1;
    if (cross < psi) q[2] = 1 - cover(1 / max(1e-6, uAt(b, cross)));
  }
  const ease = (a, b, x) => { x = min(1, max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };
  const RFADE = 19;
  let old = 1, form = 0;                                     // how much of the old disc is left, how far the new one has formed
  const formed = r => max(old, ease(0, 0.5, form * 2.4 - 0.9 * abs(log(r / 10)) - 0.35));
  const cover = r => 0.97 * ease(RIN, RIN + 0.35, r) * (1 - ease(RFADE, ROUT, r)) * formed(r);

  // ---- the disc, drawn by the graphics card ----
  const NF = 28;                                             // glowing patches drawn at once
  const VS = `#version 300 es
  void main() { gl_Position = vec4(vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2. - 1., 0., 1.); }`;
  const FS = `#version 300 es
  precision highp float; precision highp int; precision highp sampler2D;
  uniform sampler2D rays, glow;
  uniform vec2 size; uniform float S, tilt, az, time, old, form, lit; uniform int pass, nf; uniform vec4 hot[${NF}]; uniform vec2 heat[${NF}];
  out vec4 o;
  const float PI = 3.14159265, BC = ${BC}, SPIN = 0.7, RIN = 3.393, ROUT = 31.;
  float uAt(float b, float psi) {
    float x = min(${NP - 1}. - .001, psi / (3. * PI) * ${NP - 1}.);
    float y = b < BC ? min(${HB - 1}., -log((BC - b) / BC) / ${LIN} * ${HB - 1}.) : ${HB}. + max(0., log((b - BC) / ${EPS} + 1e-12) / ${LOUT}) * ${NB - HB - 1}.;
    y = clamp(y, 0., ${NB - 1}. - .001);
    ivec2 i = ivec2(x, y); vec2 f = fract(vec2(x, y));
    return mix(mix(texelFetch(rays, i, 0).r, texelFetch(rays, i + ivec2(1, 0), 0).r, f.x),
               mix(texelFetch(rays, i + ivec2(0, 1), 0).r, texelFetch(rays, i + ivec2(1), 0).r, f.x), f.y);
  }
  float hash(ivec3 p) { uvec3 v = uvec3(p) * uvec3(1597334677u, 3812015801u, 2798796415u); uint n = (v.x ^ v.y ^ v.z) * 1597334677u; n ^= n >> 15; return float(n * 2246822519u >> 8) / 16777215.; }
  float noise(vec3 p) {
    ivec3 i = ivec3(floor(p)); vec3 f = fract(p); f = f * f * (3. - 2. * f); ivec2 e = ivec2(0, 1);
    return mix(mix(mix(hash(i), hash(i + e.yxx), f.x), mix(hash(i + e.xyx), hash(i + e.yyx), f.x), f.y),
               mix(mix(hash(i + e.xxy), hash(i + e.yxy), f.x), mix(hash(i + e.xyy), hash(i + e.yyy), f.x), f.y), f.z);
  }
  float omega(float r) { return 1. / (r * sqrt(r) + SPIN); }
  float gas(float r, float ph) {                             // texture carried round by the flow, renewed before it winds up too far
    const float P = 110.; float sum = 0., lr = log(r);
    for (int k = 0; k < 2; k++) {
      float c = time / P + .5 * float(k), age = (fract(c) - .5) * P, w = 1. - abs(2. * fract(c) - 1.), a = ph - omega(r) * age;
      vec3 p = vec3(cos(a) * 2.2, sin(a) * 2.2, lr * 9.) + vec3(17.3, 9.1, 31.7) * mod(floor(c), 64.) + 40. * float(k);
      sum += w * (.55 * noise(p) + .3 * noise(p * vec3(2.1, 2.1, 2.7)) + .15 * noise(p * vec3(4.3, 4.3, 6.1)));
    }
    return sum;
  }
  vec3 ramp(float v) {                                       // dark olive, bronze green, lamp, pale
    vec3 c = mix(vec3(.060, .095, .070), vec3(.250, .270, .165), smoothstep(.10, .50, v));
    c = mix(c, vec3(.74, .47, .22), smoothstep(.46, .72, v));
    c = mix(c, vec3(1.12, .78, .42), smoothstep(.66, .90, v));
    return mix(c, vec3(1.55, 1.34, 1.04), smoothstep(.86, 1.18, v));
  }
  vec4 disc(float r, float ph, float lam) {                  // colour and cover of the disc at one crossing
    float cov = .97 * smoothstep(RIN, RIN + .35, r) * (1. - smoothstep(${RFADE}., ROUT, r));
    if (cov < .002) return vec4(0.);
    float x = r * sqrt(r), g = sqrt(1. - 3. / r + 2. * SPIN / x) / (1. + SPIN / x) / (1. + omega(r) * lam * sin(tilt)), g2 = g * g;
    float F = max(0., 1. - sqrt(RIN * .985 / r)) / (r * r * r) * g2 * g2 * 1900.;
    float n = gas(r, ph), fresh = smoothstep(0., .5, form * 2.4 - .9 * abs(log(r / 10.)) - .7 * (1. - n));
    cov *= max(old, fresh); if (cov < .002) return vec4(0.);
    float v = .86 * pow(F, .27) * (.80 + .40 * n) + .16 * fresh * (1. - form) * (1. - old);   // hotter while it is new
    vec3 c = ramp(v) * (.62 + .76 * n);
    float h = 0.;
    for (int i = 0; i < nf; i++) {                           // a round spot at first, sheared by the flow since
      float dr = r - hot[i].x, d = ph - hot[i].y - omega(r) * hot[i].z, s = heat[i].y;
      if (abs(dr) > 3.5 * s) continue;
      d = (d - 2. * PI * floor(d / (2. * PI) + .5)) * hot[i].x;
      h += heat[i].x * exp(-.5 * (dr * dr + d * d) / (s * s));
    }
    h *= g2 * g * (.7 + .6 * n);
    c += vec3(1.25, .80, .34) * h + vec3(.55, .60, .55) * h * h;
    return vec4(c, 1.) * cov;
  }
  vec4 scene(vec2 at) {                                      // front to back through the crossings of the disc plane
    vec2 p = at / S; float b = max(length(p), 1e-4); vec2 e = p / b;
    if (b > 46.) return vec4(0.);
    float ci = cos(tilt), si = sin(tilt), psi = atan(ci, -e.y * si), ph = atan(sin(psi) * e.x, cos(psi) * si - sin(psi) * e.y * ci) + az;
    vec4 c = vec4(0.);
    for (int k = 0; k < 3; k++) {
      float u = uAt(b, psi + PI * float(k));
      if (u > .02 && u < .4) c += (1. - c.a) * disc(1. / u, ph + PI * float(k), b * e.x);
      if (u >= .5 || c.a > .96) break;
    }
    float w = .75 * 1000. / size.x / S, hole = 1. - smoothstep(BC - w, BC + w, b);
    float rim = lit * (exp(-pow((b - BC - .12) / .10, 2.)) + .30 * exp(-max(0., b - BC) / .7) * (1. - hole));    // light caught just outside the shadow
    return c + (1. - c.a) * (vec4(vec3(.012, .020, .028), 1.) * hole + vec4(vec3(1., .86, .62) * rim, rim));
  }
  void main() {
    if (pass == 1 || pass == 2) {                            // blur, across then down
      vec2 d = pass == 1 ? vec2(1, 0) : vec2(0, 1); vec3 s = vec3(0.); float sw = 0.;
      for (int i = -14; i <= 14; i++) { float w = exp(-float(i * i) / 72.); s += w * texture(glow, (gl_FragCoord.xy + d * float(i)) / size).rgb; sw += w; }
      o = vec4(s / sw, 1.); return;
    }
    vec2 at = gl_FragCoord.xy / size.x * 1000. - vec2(${CX}., ${GH * 1000 - CY}.);
    if (pass == 0) { vec4 c = scene(at); o = vec4(max(vec3(0.), c.rgb - .45) * .5, 1.); return; }
    float px = 1000. / size.x * .25;                         // four rays a pixel near the hole, where there are edges
    vec4 c = length(at) > 8.6 * S ? scene(at) : .25 * (scene(at + px * vec2(.5, 1.5)) + scene(at + px * vec2(-1.5, .5)) + scene(at + px * vec2(-.5, -1.5)) + scene(at + px * vec2(1.5, -.5)));
    vec3 g = texture(glow, gl_FragCoord.xy / size).rgb * 1.5;
    vec2 m = min(gl_FragCoord.xy, size - gl_FragCoord.xy) / size.x * 1000.;
    c.rgb = c.rgb + g * smoothstep(0., 70., min(m.x, m.y));
    c.rgb = mix(c.rgb, 1. - exp(-1.25 * c.rgb), smoothstep(.35, .9, c.rgb));
    c.rgb += (hash(ivec3(gl_FragCoord.xy, 7)) - .5) / 255. * step(.004, c.a);
    o = vec4(clamp(c.rgb, 0., 1.), clamp(max(c.a, max(c.r, max(c.g, c.b)) * .6), 0., 1.));
  }`;
  function build() {
    const pr = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
      const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(pr, s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.warn(gl.getShaderInfoLog(s));
    }
    gl.linkProgram(pr);
    return gl.getProgramParameter(pr, gl.LINK_STATUS) ? pr : null;
  }
  const prog = build();
  if (!prog) return;
  gl.useProgram(prog);
  const loc = n => gl.getUniformLocation(prog, n), un = {};
  for (const n of ['rays', 'glow', 'size', 'S', 'tilt', 'az', 'time', 'old', 'form', 'lit', 'pass', 'nf', 'hot', 'heat']) un[n] = loc(n);
  gl.bindVertexArray(gl.createVertexArray());
  const texture = (unit, filter) => {
    const x = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, x);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return x;
  };
  texture(0, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, NP, NB, 0, gl.RED, gl.FLOAT, U);
  gl.uniform1i(un.rays, 0);
  const GW = 300, GHT = Math.round(GW * GH), soft = [1, 2].map(i => {
    const tex = texture(i, gl.LINEAR), fb = gl.createFramebuffer();
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, GW, GHT, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return fb;
  });
  const hot = new Float32Array(4 * NF), heat = new Float32Array(2 * NF);
  function drawDisc(now) {
    let n = 0;
    for (let i = spots.length - 1; i >= 0 && n < NF; i--) {
      const f = spots[i], age = now - f.t; if (age < 0 || age > 210) continue;
      hot.set([f.r, f.ph, age, 0], 4 * n); heat.set([2.1 * min(1.1, 0.25 + f.size) * glow(age), 0.5 + 0.75 * f.size], 2 * n); n++;
    }
    gl.uniform1i(un.nf, n); gl.uniform4fv(un.hot, hot); gl.uniform2fv(un.heat, heat);
    gl.uniform1f(un.S, S); gl.uniform1f(un.tilt, tilt); gl.uniform1f(un.az, az); gl.uniform1f(un.time, now); gl.uniform1f(un.old, old); gl.uniform1f(un.form, form); gl.uniform1f(un.lit, lit);
    const run = (pass, fb, src, w, h) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, w, h);
      gl.uniform1i(un.pass, pass); gl.uniform1i(un.glow, src); gl.uniform2f(un.size, w, h); gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    run(0, soft[0], 2, GW, GHT); run(1, soft[1], 1, GW, GHT); run(2, soft[0], 2, GW, GHT); run(3, null, 1, glc.width, glc.height);
  }

  // ---- page elements ----
  const wrap = document.createElement('div');
  wrap.className = 'scene-wrap';
  glc.className = 'scene-disc'; glc.setAttribute('aria-hidden', 'true');
  const canvas = document.createElement('canvas');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', img.alt);
  wrap.append(glc, canvas);
  img.replaceWith(wrap);
  const btn = document.createElement('button');
  btn.type = 'button'; btn.className = 'scene-star'; btn.textContent = 'Throw in a star';
  if (!still) fig.append(btn);
  const label = document.createElement('span');
  label.className = 'scene-label'; label.textContent = 'Gravitational waves'; label.setAttribute('aria-hidden', 'true');
  fig.append(label);
  const ctx = canvas.getContext('2d');
  let cssW = 0, fine = 1, slow = 0;                          // fine: resolution of the disc, lowered if the machine can't keep up

  // ---- the scene ----
  const E0 = 0.967982566506, L0 = 2.466692942366, Q0 = 9.987229044838;       // p = 13, e = 0.35, inclination 52 degrees
  const body = Float64Array.of(20, PI / 2, 2.2, 0, -sqrt(Q0));
  const STAR = { L: 0, Q: 0, INC: 55 * PI / 180, RP: 6, RT: 12.5, SIZE: 1.4 };   // parabolic; periapsis, where it breaks up, radius
  {                                                          // its constants of motion, from the periapsis and the inclination
    let lo = 1, hi = 12; const ci = cos(STAR.INC), r = STAR.RP, D = r * r - 2 * r + a * a;
    for (let n = 0; n < 50; n++) { const G = (lo + hi) / 2, L = G * ci; if ((r * r + a * a - a * L) ** 2 > D * (r * r + (L - a) ** 2 + G * G - L * L)) lo = G; else hi = G; }
    STAR.L = lo * ci; STAR.Q = lo * lo - STAR.L ** 2;
  }
  const RATE = 40, DT = 0.5, SPAN = 1500, EVERY = 4, TRAIL = 110;             // a trail point every EVERY steps
  let t = 0, steps = 0, rest = 0, trail = [], wave = [], spots = [], star = null, debris = [], torn = -1e9, event = false, settled = 0, small = 1, pace = 1, lit = 0, visible = true, raf = 0, last = 0;
  const glow = x => (1 - exp(-x / 7)) * exp(-x / 30) * 1.75;  // quick to light up, slower to fade
  function disrupt() {                                       // frozen-in energies: the near side is bound, the far side escapes
    const [r, th, ph, , pth] = star.y, ring = cssW < 500 ? 16 : 26;
    for (let k = 0; k < ring; k++) {                         // threads side by side, each running from the bound end to the free one
      const w = 0.2 * sqrt((k + 0.5) / ring), y = w * cos(2.4 * k), z = w * sin(2.4 * k); let before = null;
      for (let i = 0; i < 90; i++) {
        const x = -1 + 2 * (i + 0.5 * random()) / 90, thin = sqrt(1 - x * x), u = x + 0.25;
        const E = 1 + (u < 0 ? 0.078 : 0.042) * u, L = star.L * (1 + 0.006 * y), rr = r + STAR.SIZE * x, h = th + STAR.SIZE * thin * z / r;
        const m = pth * (1 + 0.006 * z), s = Float64Array.of(rr, h, ph + STAR.SIZE * thin * y / (r * sin(th)), -radial(rr, h, m, E, L), m);
        const d = { y: s, was: s.slice(0, 3), E, L, out: false, disc: 0, vr: 0, w: 0, inc: 0, node: 0, arg: 0, R: 0, thin: 0.2 + 0.8 * thin, before, p: [0, 0, 0], at: -1 };
        debris.push(d); before = d;
      }
    }
    torn = t; star = null; settled = 0;
  }
  // debris that has come back: its orbit, kept as a tilted circle of changing radius, sinks into the plane of the disc
  function settle(d) {
    const y = d.y;
    if (!d.disc) {
      const at = v => [v[0] * sin(v[1]) * cos(v[2]), v[0] * sin(v[1]) * sin(v[2]), v[0] * cos(v[1])], p = at(d.was), n = at(y);
      const l = [p[1] * n[2] - p[2] * n[1], p[2] * n[0] - p[0] * n[2], p[0] * n[1] - p[1] * n[0]], m = hypot(...l) || 1;
      d.inc = Math.acos(l[2] / m); d.node = Math.atan2(l[0], -l[1]);
      const c = cos(d.node), s = sin(d.node);
      d.arg = Math.atan2((n[1] * c - n[0] * s) * cos(d.inc) + n[2] * sin(d.inc), n[0] * c + n[1] * s);
      d.disc = t; d.vr = (y[0] - d.was[0]) / DT; d.w = m / (y[0] * d.was[0] * DT); d.R = RIN + 0.6 + 15 * Math.pow(random(), 1.3); settled++;
    }
    const w = 0.04;
    d.vr += (-w * w * (y[0] - d.R) - 1.8 * w * d.vr) * DT;
    d.w += (Om(max(y[0], RIN)) - d.w) * 0.05 * DT; d.inc *= 1 - 0.014 * DT;
    y[0] = max(RIN, y[0] + d.vr * DT); d.arg += d.w * DT; onRing(d, 0, y);
  }
  function onRing(d, n, y) {                                 // where it was n units of time ago
    const g = d.arg - n * d.w; if (n) y[0] = max(RIN, d.y[0] - n * d.vr);
    y[1] = Math.acos(sin(d.inc) * sin(g)); y[2] = d.node + Math.atan2(cos(d.inc) * sin(g), cos(g));
  }
  const spot = new Float64Array(3);
  // second time derivative of x_i x_j along the orbit, by central differences: xx, xy, xz, yy, yz, zz
  let m1 = null, m2 = null;
  function radiate() {
    const s = body[0] * sin(body[1]), x = s * cos(body[2]), y = s * sin(body[2]), z = body[0] * cos(body[1]);
    const m = [x * x, x * y, x * z, y * y, y * z, z * z];
    if (m2) wave.push(m.map((v, i) => (v - 2 * m1[i] + m2[i]) / (DT * DT))); else wave.push([0, 0, 0, 0, 0, 0]);
    m2 = m1; m1 = m;
    if (wave.length > 2 * SPAN / DT) wave.splice(0, wave.length - SPAN / DT - 8);
  }
  const was = new Float64Array(3);                           // where the body was one step ago, to draw between steps
  function advance() {
    const c0 = cos(body[1]);
    was.set(body.subarray(0, 3));
    step(body, E0, L0, DT);
    t += DT; steps++;
    radiate();
    if (c0 * cos(body[1]) < 0) { spots.push({ t, r: body[0], ph: body[2], size: small * Math.pow(11 / body[0], 0.9) }); while (spots.length && t - spots[0].t > 210) spots.shift(); }
    if (steps % EVERY === 0) { trail.push({ y: Array.from(body.subarray(0, 3)), p: null }); if (trail.length > TRAIL) trail.shift(); }
    if (star) { star.was = star.y.slice(0, 3); step(star.y, 1, star.L, DT); if (star.y[0] < STAR.RT) disrupt(); }
    for (let i = debris.length - 1; i >= 0; i--) {
      const d = debris[i], r0 = d.y[0];
      if (d.disc) { d.was.set(d.y.subarray(0, 3)); settle(d); d.was[2] += TAU * Math.round((d.y[2] - d.was[2]) / TAU); } else {
        const in0 = d.y[3] < 0;
        d.was.set(d.y.subarray(0, 3));
        step(d.y, d.E, d.L, DT);
        if (d.y[3] < 0 && !in0) d.out = true;                // past its farthest point, on the way back
        if (d.out && (d.y[0] < 8 || d.y[3] > 0)) { settle(d); d.was[2] += TAU * Math.round((d.y[2] - d.was[2]) / TAU); }
      }
      const r = d.y[0];
      if (!(r > RH * 1.05) || r > 62 || (d.disc && formed(r) > 0.97 && t - d.disc > 60)) { debris[i] = debris[debris.length - 1]; debris.pop(); }
    }
    if (event) {
      const since = t - torn, on = star ? 0 : ease(140, 760, since) * min(1, settled / 380);
      if (old > 0 && form === 0) old = max(0, old - DT / 70);
      form = max(form, form + (on - form) * 0.015);
      small = min(1, max(0, small + (form > 0.45 ? DT / 90 : -DT / 60)));
      if (form > 0.985) { event = false; old = 1; form = 0; small = 1; debris = []; }
    }
    lit += ((event ? (1 - max(old, form)) * (star ? 0.3 + 2 / max(4, star.y[0]) : 0.35 + 0.5 * exp(-(t - torn) / 160)) : 0) - lit) * 0.04;
    // a slower clock while the star is torn
    const slowly = (star && star.y[0] < 17) || (!star && t - torn < 70);
    pace += ((slowly ? 0.5 : 1) - pace) * 0.04;
  }
  function throwStar() {
    const r = 46, th = PI / 2 - 0.35 * STAR.INC, L = STAR.L, s2 = sin(th) ** 2, pth = -sqrt(max(0, STAR.Q - cos(th) ** 2 * L * L / s2));
    event = true; old = 1; form = 0; debris = [];
    star = { L, y: Float64Array.of(r, th, az + PI / 4, -radial(r, th, pth, 1, L), pth) };
    star.was = star.y.slice(0, 3);
  }

  // ---- drawing what moves, in a 1000 x 790 frame ----
  const GHOST = 0.22;                                        // what lies behind the disc is still hinted at
  const seen = () => GHOST + (1 - GHOST) * q[2];
  const side = x => min(1, max(0, min(x, 1000 - x) / 60));
  const mid = (a, b, f) => a + (b - a) * f;
  function place(y0, y1, f) { project(mid(y0[0], y1[0], f), mid(y0[1], y1[1], f), mid(y0[2], y1[2], f)); }
  function orb(size, core, halo, alpha) {                    // a small bright body with a soft halo, at q
    const v = alpha * seen(), g = ctx.createRadialGradient(q[0], q[1], 0, q[0], q[1], size * 4.5);
    g.addColorStop(0, `rgba(${halo},.55)`); g.addColorStop(0.3, `rgba(${halo},.2)`); g.addColorStop(1, `rgba(${halo},0)`);
    ctx.globalAlpha = v; ctx.fillStyle = g; ctx.beginPath(); ctx.arc(q[0], q[1], size * 4.5, 0, TAU); ctx.fill();
    ctx.fillStyle = core; ctx.beginPath(); ctx.arc(q[0], q[1], size, 0, TAU); ctx.fill();
  }
  function drawTrail(f) {
    const pts = [];
    for (const o of trail) { if (!o.p) { project(...o.y); o.p = [q[0], q[1], seen()]; } pts.push(o.p); }
    place(was, body, f); pts.pop(); pts.push([q[0], q[1], seen()]);
    const n = pts.length, mx = i => (pts[i][0] + pts[i + 1][0]) / 2, my = i => (pts[i][1] + pts[i + 1][1]) / 2;
    if (small < 0.01) return;
    ctx.lineCap = 'butt'; ctx.strokeStyle = MIST;
    const slip = (steps % EVERY + f) / EVERY;                // so the tail fades smoothly rather than a point at a time
    for (let i = 1; i < n; i++) {
      const u = max(0, (i - slip) / n);
      ctx.globalAlpha = 0.9 * small * u * u * pts[i][2]; ctx.lineWidth = 0.8 + 2.6 * u;
      ctx.beginPath(); ctx.moveTo(mx(i - 1), my(i - 1));
      if (i < n - 1) ctx.quadraticCurveTo(pts[i][0], pts[i][1], mx(i), my(i)); else ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.stroke();
    }
  }
  // the debris: short streaks along the motion, white hot near the hole and redder far out, with a soft glow round them
  const layer = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c.getContext('2d'); };
  const haze = layer(250, 198), wide = layer(50, 40), HUES = ['255,244,222', '255,214,142', '255,170,92', '236,120,72'], LEVELS = 6;
  let count = 0;
  const bins = Array.from({ length: HUES.length * LEVELS }, () => []);
  function drawDebris(f) {
    if (!debris.length) return;
    for (const b of bins) b.length = 0;
    const last = 1 - ease(0.72, 0.98, form);
    const put = (r, v) => bins[(r < 9 ? 0 : r < 16 ? 1 : r < 30 ? 2 : 3) * LEVELS + min(LEVELS - 1, floor(v * LEVELS))];
    count++;
    for (const d of debris) {
      const r = d.y[0]; place(d.was, d.y, f);
      const x = q[0], y = q[1], v = last * d.thin * seen() * side(x) * min(1, max(0, min(y, 640 - y) / 70)) * min(1, max(0, (62 - r) / 30));
      d.p[0] = x; d.p[1] = y; d.p[2] = v; d.at = count;
      if (d.disc) {                                          // settling: a curved streak along the way it came
        const w = v * 0.55 * ease(-20, 30, t - d.disc) * (1 - 0.98 * formed(r)); if (w < 0.02) continue;
        const back = n => { onRing(d, n, spot); project(spot[0], spot[1], spot[2]); };
        const n = min(4 + (t - d.disc) / 8, 7, 0.55 / d.w); back(n); const mx = q[0], my = q[1]; back(2 * n);
        if (hypot(q[0] - x, q[1] - y) < 150) put(r + 3, w).push(x, y, 2 * mx - (x + q[0]) / 2, 2 * my - (y + q[1]) / 2, q[0], q[1]);
      } else if (d.before && d.before.at === count && !d.before.disc) {    // still in the stream: joined to the next piece of its thread
        const o = d.before.p, far = hypot(o[0] - x, o[1] - y); if (far > 170) continue;
        const w = min(v, o[2]) * min(1, 0.12 + 14 / (far + 4)); if (w < 0.02) continue;
        put(r, w).push(x, y, (x + o[0]) / 2, (y + o[1]) / 2, o[0], o[1]);
      }
    }
    const strokes = (c, width, alpha) => bins.forEach((b, i) => {
      if (!b.length) return;
      c.strokeStyle = `rgb(${HUES[floor(i / LEVELS)]})`; c.globalAlpha = alpha * (i % LEVELS + 0.6) / LEVELS; c.lineWidth = width;
      c.beginPath(); for (let j = 0; j < b.length; j += 6) { c.moveTo(b[j], b[j + 1]); c.quadraticCurveTo(b[j + 2], b[j + 3], b[j + 4], b[j + 5]); } c.stroke();
    });
    const thick = 1 - ease(5, 60, t - torn);                 // still nearly a star at first
    haze.setTransform(1, 0, 0, 1, 0, 0); haze.clearRect(0, 0, 250, 198); haze.setTransform(0.25, 0, 0, 0.25, 0, 0); 
    haze.globalCompositeOperation = 'lighter';
    strokes(haze, 12 + 14 * thick, 0.6);
    wide.clearRect(0, 0, 50, 40); wide.imageSmoothingQuality = 'high'; wide.drawImage(haze.canvas, 0, 0, 50, 39.6);
    ctx.globalCompositeOperation = 'lighter'; ctx.imageSmoothingQuality = 'high';
    ctx.globalAlpha = 0.5; ctx.drawImage(wide.canvas, 0, 0, 50, 39.6, 0, 0, 1000, 792);
    ctx.globalAlpha = 0.6; ctx.drawImage(haze.canvas, 0, 0, 1000, 792);
    ctx.lineCap = thick > 0.05 ? 'round' : 'butt'; strokes(ctx, 1.8 + 11 * thick, 0.6);
    ctx.globalCompositeOperation = 'source-over';
  }
  function drawStar(f) {                                     // the star itself, drawn out along the line to the hole as it nears
    let y0, y1, v, body = 1;
    if (star) { y0 = star.was; y1 = star.y; v = min(1, (47 - y1[0]) / 5 + 0.05); }
    else if (t - torn < 75 && debris.length > 60) { const d = debris[56]; y0 = d.was; y1 = d.y; v = 1 - ease(12, 75, t - torn); body = 1 - ease(0, 14, t - torn); } else return;
    place(y0, y1, f); const x = q[0], y = q[1], r = y1[0], R = STAR.SIZE * S, pull = 1 + 0.5 * Math.pow(STAR.RT / r, 3);
    ctx.save(); ctx.translate(x, y); ctx.globalAlpha = v * side(x) * seen();
    let g = ctx.createRadialGradient(0, 0, 0, 0, 0, R * 4.6);
    g.addColorStop(0, 'rgba(255,196,110,.6)'); g.addColorStop(0.3, 'rgba(255,170,90,.22)'); g.addColorStop(1, 'rgba(255,150,80,0)');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(0, 0, R * 4.6, 0, TAU); ctx.fill();
    ctx.globalAlpha *= body; const o = star ? y1 : debris[20].y;
    project(star ? r * 0.9 : o[0], o[1], o[2]); ctx.rotate(Math.atan2(q[1] - y, q[0] - x)); ctx.scale(pull, 1 / sqrt(pull));
    g = ctx.createRadialGradient(0, 0, 0, 0, 0, R);
    g.addColorStop(0, '#fffaf0'); g.addColorStop(0.55, '#ffe9bd'); g.addColorStop(0.9, '#ffc46e'); g.addColorStop(1, 'rgba(255,170,90,0)');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(0, 0, R, 0, TAU); ctx.fill();
    ctx.restore();
  }
  function curve(data, f, value, Y, rgb, width) {            // the last few orbits, now at the right
    const X0 = 40, X1 = 960, n = data.length, dx = (X1 - X0) * DT / SPAN, m = min(n - 1, Math.ceil(SPAN / DT));
    const yAt = i => Y - value(data[i]), end = n < 2 ? Y : mid(yAt(n - 2), yAt(n - 1), f);
    ctx.beginPath(); ctx.moveTo(X1, end);
    for (let i = n - 2; i >= n - m; i--) if (i === n - 2 || (steps - (n - 1 - i)) % 3 === 0) ctx.lineTo(X1 - dx * (n - 2 - i + f), yAt(i));
    const g = ctx.createLinearGradient(X0, 0, X1, 0);
    g.addColorStop(0, `rgba(${rgb},0)`); g.addColorStop(0.3, `rgba(${rgb},.7)`); g.addColorStop(1, `rgb(${rgb})`);
    ctx.globalAlpha = 1; ctx.strokeStyle = g; ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.stroke();
    ctx.fillStyle = `rgb(${rgb})`; ctx.beginPath(); ctx.arc(X1, end, 5, 0, TAU); ctx.fill();
  }
  function draw() {
    const f = rest / DT, k = canvas.width / 1000;
    drawDisc(t - DT + rest);
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(k, 0, 0, k, 0, 0);
    drawTrail(f); drawDebris(f);
    drawStar(f);
    if (small > 0.01) { place(was, body, f); orb(5.5, '#ffffff', '243,226,190', small); }
    // h_plus = (I_XX - I_YY) / 2 in the plane of the sky, over the last few orbits
    const sa = sin(az), ca = cos(az), ci = cos(tilt), v = [-ci * ca, -ci * sa, sin(tilt)];
    const c = [(sa * sa - v[0] * v[0]) / 2, -sa * ca - v[0] * v[1], -v[0] * v[2], (ca * ca - v[1] * v[1]) / 2, -v[1] * v[2], -v[2] * v[2] / 2];
    curve(wave, f, m => 320 * (c[0] * m[0] + c[1] * m[1] + c[2] * m[2] + c[3] * m[3] + c[4] * m[4] + c[5] * m[5]), 715, '243,236,220', 2.4);
    ctx.globalAlpha = 1;
  }

  // ---- running ----
  function frame(now) {
    raf = 0;
    const dt = max(0, now / 1000 - last);
    rest += min(0.05, dt) * RATE * pace; last = now / 1000;
    slow = dt > 0.024 ? slow + 1 : max(0, slow - 1);
    if (slow > 45 && fine > 0.4) { fine *= 0.72; slow = 0; discSize(); }
    while (rest >= DT) { advance(); rest -= DT; }
    btn.disabled = event;
    draw();
    if (visible && !document.hidden) raf = requestAnimationFrame(frame);
  }
  function start() { if (!raf && visible && !still) { last = performance.now() / 1000; raf = requestAnimationFrame(frame); } }
  function discSize() { glc.width = Math.round(canvas.width * fine); glc.height = Math.round(glc.width * GH); }
  function view() { S = min(14.4, 280 / (ROUT * 0.92 * cos(tilt) + 5 * sin(tilt) + 2)); for (const o of trail) o.p = null; }
  function resize() {
    const w = wrap.getBoundingClientRect().width;
    if (!w) return;
    cssW = w;
    const W = Math.round(w * min(2, max(1.5, devicePixelRatio || 1)));
    if (canvas.width !== W) { canvas.width = W; canvas.height = Math.round(W * FH); discSize(); }
    draw(); start();
  }
  for (let i = 0; i < 2 * SPAN; i++) advance();               // start with a few orbits already behind us
  view();
  btn.addEventListener('click', () => { if (!event) throwStar(); start(); });

  // drag to look at it from another side (sideways only on a touch screen, so the page still scrolls)
  let grab = null;
  canvas.addEventListener('pointerdown', e => { grab = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => {
    if (!grab) return;
    az -= (e.clientX - grab[0]) / cssW * 3;
    tilt = min(1.45, max(0.15, tilt - (e.clientY - grab[1]) / cssW * 2));
    grab = [e.clientX, e.clientY];
    view(); if (!raf) draw();
  });
  for (const n of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(n, () => { grab = null; });

  glc.addEventListener('webglcontextlost', () => {            // the graphics card dropped us: go back to the still
    visible = false; cancelAnimationFrame(raf); wrap.replaceWith(img); btn.remove(); label.remove();
  });
  if ('ResizeObserver' in window) new ResizeObserver(resize).observe(wrap); else addEventListener('resize', resize);
  if ('IntersectionObserver' in window) new IntersectionObserver(es => { visible = es[es.length - 1].isIntersecting; start(); }).observe(wrap);
  document.addEventListener('visibilitychange', start);
  resize();
})();
