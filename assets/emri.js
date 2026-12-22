/* Hero scene: a small body on an inclined, eccentric orbit around a spinning black hole, crossing the disc
   twice an orbit. Each crossing heats a patch of the disc, which the flow then shears out, and gives an X-ray flare.
   "Throw in a star" sends in a star that is torn apart near the hole; its debris falls back onto the disc.

   What is computed: every body and every piece of debris follows a Kerr geodesic (a = 0.7), integrated in
   Boyer-Lindquist coordinates. Light bending is Schwarzschild: each pixel's ray is followed through up to three
   crossings of the disc plane, so the far side is lifted over the hole and the underside and the photon ring show
   inside the inner edge. The bodies are placed with the same rays (direct image only).
   The disc is shaded by a thin-disc flux profile with the Kerr redshift of circular orbits, and heated patches are
   carried round at the Kerr orbital frequency.
   The gravitational waveform is the plus polarisation, as seen from the current viewing angle, from the quadrupole
   formula applied to the Kerr orbit with Boyer-Lindquist coordinates read as flat spherical ones (a "numerical
   kludge"). It follows the small body only: no radiation reaction, and nothing from the thrown-in star.
   What is schematic: the colours, the texture of the disc, the shape and height of the flares, light travel times
   (left out), and the energy spread of the debris (exaggerated).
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
  const TAU = 2 * PI, FH = 0.9, GH = 0.6, MIST = '#e6ecee', LAMP = '#f0cf82', ICE = '#a9cbdf';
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
  const cover = r => 0.97 * ease(RIN, RIN + 0.35, r) * (1 - ease(RFADE, ROUT, r));

  // ---- the disc, drawn by the graphics card ----
  const NF = 28;                                             // heated patches drawn at once
  const VS = `#version 300 es
  void main() { gl_Position = vec4(vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2. - 1., 0., 1.); }`;
  const FS = `#version 300 es
  precision highp float; precision highp int; precision highp sampler2D;
  uniform sampler2D rays, glow;
  uniform vec2 size; uniform float S, tilt, az, time; uniform int pass, nf; uniform vec4 hot[${NF}]; uniform vec2 heat[${NF}];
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
  vec3 ramp(float v) {                                       // slate, blue-grey, lamp, pale
    vec3 c = mix(vec3(.060, .100, .130), vec3(.210, .315, .380), smoothstep(.10, .50, v));
    c = mix(c, vec3(.74, .47, .22), smoothstep(.46, .72, v));
    c = mix(c, vec3(1.12, .78, .42), smoothstep(.66, .90, v));
    return mix(c, vec3(1.55, 1.34, 1.04), smoothstep(.86, 1.18, v));
  }
  vec4 disc(float r, float ph, float lam) {                  // colour and cover of the disc at one crossing
    float cov = .97 * smoothstep(RIN, RIN + .35, r) * (1. - smoothstep(${RFADE}., ROUT, r));
    if (cov < .002) return vec4(0.);
    float x = r * sqrt(r), g = sqrt(1. - 3. / r + 2. * SPIN / x) / (1. + SPIN / x) / (1. + omega(r) * lam * sin(tilt)), g2 = g * g;
    float F = max(0., 1. - sqrt(RIN * .985 / r)) / (r * r * r) * g2 * g2 * 1900.;
    float n = gas(r, ph), v = .86 * pow(F, .27) * (.80 + .40 * n);
    vec3 c = ramp(v) * (.62 + .76 * n);
    float h = 0.;
    for (int i = 0; i < nf; i++) {                           // heated patch: a round spot at first, sheared by the flow since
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
    return c + (1. - c.a) * vec4(vec3(.012, .020, .028), 1.) * hole;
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
  for (const n of ['rays', 'glow', 'size', 'S', 'tilt', 'az', 'time', 'pass', 'nf', 'hot', 'heat']) un[n] = loc(n);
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
    for (let i = flares.length - 1; i >= 0 && n < NF; i--) {
      const f = flares[i], age = now - f.t; if (age < 0 || age > 210) continue;
      hot.set([f.r, f.ph, age, 0], 4 * n); heat.set([2.1 * min(1.1, 0.25 + f.size) * pulse(age), 0.5 + 0.75 * f.size], 2 * n); n++;
    }
    gl.uniform1f(un.S, S); gl.uniform1f(un.tilt, tilt); gl.uniform1f(un.az, az); gl.uniform1f(un.time, now);
    gl.uniform1i(un.nf, n); gl.uniform4fv(un.hot, hot); gl.uniform2fv(un.heat, heat);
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
  const labels = [['x', 'X-ray flares'], ['gw', 'Gravitational waves']].map(([c, s]) => {
    const l = document.createElement('span');
    l.className = 'scene-label ' + c; l.textContent = s; l.setAttribute('aria-hidden', 'true');
    fig.append(l); return l;
  });
  const ctx = canvas.getContext('2d');
  let cssW = 0, fine = 1, slow = 0;                          // fine: resolution of the disc, lowered if the machine can't keep up

  // ---- the scene ----
  const E0 = 0.967982566506, L0 = 2.466692942366, Q0 = 9.987229044838;       // p = 13, e = 0.35, inclination 52 degrees
  const body = Float64Array.of(20, PI / 2, 2.2, 0, -sqrt(Q0));
  const STAR = { L: 3.27274390379, Q: 2.12319713713, RT: 9 };                 // parabolic, periapsis 4.5, inclination 24 degrees
  const RATE = 40, DT = 0.5, SPAN = 1500, EVERY = 4, TRAIL = 110;             // a trail point every EVERY steps
  let t = 0, steps = 0, rest = 0, trail = [], wave = [], light = [], flares = [], star = null, debris = [], visible = true, raf = 0, last = 0;
  const flare = (r, ph, size) => flares.push({ t, r, ph, size });
  const pulse = x => x < 0 ? 0 : (1 - exp(-x / 7)) * exp(-x / 30) * 1.75;     // quick rise, slower decay
  function brightness(at) {
    let v = 0;
    for (const f of flares) v += f.size * pulse(at - f.t);
    return v;
  }
  function disrupt() {                                       // frozen-in energies: the near side is bound, the far side escapes
    const [r, th, ph, , pth] = star.y;
    for (let i = 0; i < 900; i++) {
      const u = 2 * random() - 1, n = () => (random() + random() + random() - 1.5) / 1.5, E = 1 + 0.034 * u + 0.0015 * n(), rr = r + 0.45 * u;
      const L = star.L * (1 + 0.004 * n()), h = th + 0.014 * n(), y = Float64Array.of(rr, h, ph + 0.014 * n(), -radial(rr, h, pth, E, L), pth);
      debris.push({ y, was: y.slice(0, 3), E, L, t });
    }
    star = null;
  }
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
    if (c0 * cos(body[1]) < 0) flare(body[0], body[2], Math.pow(11 / body[0], 0.9));   // closer in, hotter and brighter
    if (steps % EVERY === 0) { trail.push({ y: Array.from(body.subarray(0, 3)), p: null }); if (trail.length > TRAIL) trail.shift(); }
    if (star) { star.was = star.y.slice(0, 3); step(star.y, 1, star.L, DT); if (star.y[0] < STAR.RT) disrupt(); }
    let spark = 0;
    for (let i = debris.length - 1; i >= 0; i--) {
      const d = debris[i], z = cos(d.y[1]);
      d.was.set(d.y.subarray(0, 3));
      step(d.y, d.E, d.L, DT);
      const r = d.y[0], back = t - d.t > 110;
      const lands = back && z * cos(d.y[1]) < 0 && r > RIN && r < 26 && random() < 0.6;
      if (lands && spark++ < 1) flare(r, d.y[2], 0.09);
      if (lands || !(r > RH * 1.03) || r > 55 || t - d.t > 1500) debris.splice(i, 1);
    }
    while (flares.length && t - flares[0].t > 260) flares.shift();
    light.push(brightness(t));
    if (light.length > 2 * SPAN / DT) light.splice(0, light.length - SPAN / DT - 8);
  }
  function throwStar() {
    const r = 46, th = PI / 2 - 0.05, L = STAR.L, s2 = sin(th) ** 2, pth = -sqrt(max(0, STAR.Q - cos(th) ** 2 * L * L / s2));
    star = { L, y: Float64Array.of(r, th, az + 3.7, -radial(r, th, pth, 1, L), pth) };
    star.was = star.y.slice(0, 3);
  }

  // ---- drawing what moves, in a 1000 x 900 frame ----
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
    ctx.lineCap = 'butt'; ctx.strokeStyle = MIST;
    const slip = (steps % EVERY + f) / EVERY;                // so the tail fades smoothly rather than a point at a time
    for (let i = 1; i < n; i++) {
      const u = max(0, (i - slip) / n);
      ctx.globalAlpha = 0.9 * u * u * pts[i][2]; ctx.lineWidth = 0.8 + 2.6 * u;
      ctx.beginPath(); ctx.moveTo(mx(i - 1), my(i - 1));
      if (i < n - 1) ctx.quadraticCurveTo(pts[i][0], pts[i][1], mx(i), my(i)); else ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.stroke();
    }
  }
  function drawDebris(f) {                                   // short streaks along the motion
    ctx.lineCap = 'round'; ctx.strokeStyle = '#f6d592'; ctx.lineWidth = 1.7;
    for (const d of debris) {
      place(d.was, d.y, f); const x = q[0], y = q[1], v = seen();
      const a = min(0.6, max(0, (48 - d.y[0]) / 26)) * v * side(x); if (a < 0.01) continue;
      place(d.was, d.y, f - 2.5);
      if (hypot(q[0] - x, q[1] - y) > 40) continue;
      ctx.globalAlpha = a; ctx.beginPath(); ctx.moveTo(q[0], q[1]); ctx.lineTo(x + 0.01, y); ctx.stroke();
    }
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
    if (star) { place(star.was, star.y, f); orb(7, '#fff1cf', '244,208,130', min(1, (47 - star.y[0]) / 6 + 0.1) * side(q[0])); }
    place(was, body, f); orb(5.5, '#ffffff', '190,216,232', 1);
    curve(light, f, v => 90 * v / (1 + 0.5 * v), 725, '240,207,130', 2.6);
    // h_plus = (I_XX - I_YY) / 2 in the plane of the sky, over the same stretch of time
    const sa = sin(az), ca = cos(az), ci = cos(tilt), v = [-ci * ca, -ci * sa, sin(tilt)];
    const c = [(sa * sa - v[0] * v[0]) / 2, -sa * ca - v[0] * v[1], -v[0] * v[2], (ca * ca - v[1] * v[1]) / 2, -v[1] * v[2], -v[2] * v[2] / 2];
    curve(wave, f, m => 320 * (c[0] * m[0] + c[1] * m[1] + c[2] * m[2] + c[3] * m[3] + c[4] * m[4] + c[5] * m[5]), 835, '169,203,223', 2.4);
    ctx.globalAlpha = 1;
  }

  // ---- running ----
  function frame(now) {
    raf = 0;
    const dt = max(0, now / 1000 - last);
    rest += min(0.05, dt) * RATE; last = now / 1000;
    slow = dt > 0.024 ? slow + 1 : max(0, slow - 1);
    if (slow > 45 && fine > 0.4) { fine *= 0.72; slow = 0; discSize(); }
    while (rest >= DT) { advance(); rest -= DT; }
    btn.disabled = !!star || debris.length > 120;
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
  btn.addEventListener('click', () => { if (!star) throwStar(); start(); });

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
    visible = false; cancelAnimationFrame(raf); wrap.replaceWith(img); btn.remove(); for (const l of labels) l.remove();
  });
  if ('ResizeObserver' in window) new ResizeObserver(resize).observe(wrap); else addEventListener('resize', resize);
  if ('IntersectionObserver' in window) new IntersectionObserver(es => { visible = es[es.length - 1].isIntersecting; start(); }).observe(wrap);
  document.addEventListener('visibilitychange', start);
  resize();
})();
