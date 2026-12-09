// Jarvis HD orb: an amber particle reactor that follows jarvisd's state. Original design.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const SHELL = 34000, FRAG = 6000, CORE = 8000, N = SHELL + FRAG + CORE;

// ---- state targets ----------------------------------------------------------------
const AMBER = new THREE.Color(1.0, 0.62, 0.18), RED = new THREE.Color(1.0, 0.18, 0.1);
const LOOK = {
  idle:         { spin: 0.06, swirl: 0.15, tint: AMBER, glow: 0.9 },
  listening:    { spin: 0.10, swirl: 0.30, tint: new THREE.Color(1.0, 0.32, 0.16), glow: 1.0 },
  transcribing: { spin: 0.30, swirl: 0.9, tint: AMBER, glow: 1.05 },
  thinking:     { spin: 0.45, swirl: 1.4, tint: new THREE.Color(1.0, 0.7, 0.25), glow: 1.15 },
  speaking:     { spin: 0.14, swirl: 0.4, tint: new THREE.Color(1.0, 0.68, 0.26), glow: 1.1 },
  error:        { spin: 0.03, swirl: 0.1, tint: RED, glow: 0.8 },
};
let state = 'idle', level = 0, levelT = 0;
const cur = { spin: 0.06, swirl: 0.15, glow: 0.9, tint: AMBER.clone() };

// ---- renderer ------------------------------------------------------------------------
const canvas = document.getElementById('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x000000, 1);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 50);
camera.position.set(0, 0, 4.3);

// deterministic random, so every launch draws the same reactor
let seed = 1337;
const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(6.2831853 * rnd());

// ---- particles -----------------------------------------------------------------------
const pos = new Float32Array(N * 3), aux = new Float32Array(N * 3); // aux: seed, kind, size
const unit = () => { const z = rnd() * 2 - 1, a = rnd() * 6.2831853, r = Math.sqrt(1 - z * z); return [r * Math.cos(a), z, r * Math.sin(a)]; };
for (let i = 0; i < N; i++) {
  let p, kind, size;
  if (i < SHELL) {             // the shell: dense banded sphere, thinner toward the poles
    p = unit();
    const band = 0.5 + 0.5 * Math.sin(p[1] * 14.0 + Math.atan2(p[2], p[0]) * 3.0);
    const r = 1.0 + gauss() * 0.025 + band * 0.04;
    p = p.map(v => v * r); kind = 0; size = 1.0 + rnd() * 1.2;
  } else if (i < SHELL + FRAG) { // fragments: scattered shards just outside the shell
    p = unit(); const r = 1.08 + Math.pow(rnd(), 3) * 0.55;
    p = p.map(v => v * r); kind = 2; size = 1.6 + rnd() * 3.0;
  } else {                     // the core: tangled loops (random Lissajous strands)
    const k = i - SHELL - FRAG, strand = k % 40, t = rnd() * 6.2831853;
    seed ^= 0; const s = strand * 1.37 + 0.5;
    const a = 2 + (strand % 3), b = 3 + (strand % 4), c = 1 + (strand % 5);
    const r = 0.22 + 0.06 * Math.sin(s * 3.1);
    p = [r * Math.sin(a * t + s), r * Math.sin(b * t + s * 1.7), r * Math.cos(c * t + s * 0.6)];
    p = p.map(v => v + gauss() * 0.008); kind = 1; size = 1.2 + rnd() * 1.5;
  }
  pos.set(p, i * 3); aux.set([rnd(), kind, size], i * 3);
}
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
geo.setAttribute('aux', new THREE.BufferAttribute(aux, 3));

const uni = {
  uTime: { value: 0 }, uSpin: { value: 0 }, uSwirl: { value: 0 }, uLevel: { value: 0 },
  uTint: { value: AMBER.clone() }, uGlow: { value: 1 }, uPx: { value: renderer.getPixelRatio() },
};
const pointsMat = new THREE.ShaderMaterial({
  uniforms: uni, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  vertexShader: /* glsl */`
    attribute vec3 aux;
    uniform float uTime, uSpin, uSwirl, uLevel, uPx;
    varying float vA; varying float vKind; varying float vHot;
    mat2 rot(float a){ float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
    void main(){
      float sd = aux.x, kind = aux.y;
      vec3 p = position;
      float lat = p.y;
      // swirl: latitude bands turn at different rates
      p.xz = rot(uSpin + uSwirl * lat * 0.9 + (kind > 1.5 ? sd * 0.4 : 0.0)) * p.xz;
      if (kind > 0.5 && kind < 1.5) {          // core spins on its own tilted axis, faster
        p.xy = rot(uSpin * 2.3) * p.xy; p.yz = rot(uSpin * 1.7) * p.yz;
        p *= 1.0 + uLevel * 0.9;
      } else {
        float pulse = 1.0 + uLevel * (0.10 + 0.08 * sin(lat * 9.0 + uTime * 7.0));
        float breathe = 1.0 + 0.012 * sin(uTime * 0.8 + sd * 6.28);
        p *= pulse * breathe;
        if (kind > 1.5) p += normalize(p) * 0.04 * sin(uTime * 0.6 + sd * 40.0);
      }
      p.yz = rot(0.32) * p.yz;                 // fixed tilt toward the viewer
      vec4 mv = modelViewMatrix * vec4(p, 1.0);
      float depth = clamp((-mv.z - 3.3) / 2.0, 0.0, 1.0);   // 0 near, 1 far side
      float flick = 0.55 + 0.45 * sin(uTime * (2.0 + sd * 9.0) + sd * 80.0);
      vA = (1.0 - depth * 0.78) * flick * (kind > 1.5 ? 0.55 : 1.0);
      vKind = kind;
      vHot = kind > 0.5 && kind < 1.5 ? 1.0 : 0.0;
      gl_PointSize = aux.z * uPx * (1.0 + uLevel * 0.6) * (3.4 / -mv.z);
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: /* glsl */`
    uniform vec3 uTint; uniform float uGlow;
    varying float vA; varying float vKind; varying float vHot;
    void main(){
      vec2 c = gl_PointCoord - 0.5; float d = dot(c, c);
      if (d > 0.25) discard;
      float a = smoothstep(0.25, 0.0, d);
      if (vKind > 1.5) a = step(abs(c.x) + abs(c.y), 0.5) * 0.9;  // shards are diamonds
      vec3 col = mix(uTint, vec3(1.0, 0.93, 0.75), vHot * 0.65);
      gl_FragColor = vec4(col * a * vA * uGlow * (vHot > 0.5 ? 0.9 : 0.38), 1.0);
    }`,
});
scene.add(new THREE.Points(geo, pointsMat));

// ---- fractured ring arcs ---------------------------------------------------------------
const rings = new THREE.Group(); scene.add(rings);
const ringMats = [];
function arcRing(radius, tilt, pieces, width) {
  const g = new THREE.Group(); g.rotation.set(tilt[0], tilt[1], tilt[2]);
  const verts = [];
  for (let k = 0; k < pieces; k++) {
    const a0 = rnd() * Math.PI * 2, len = 0.15 + rnd() * 1.1, steps = Math.ceil(len * 40);
    for (let s = 0; s < steps; s++) {
      const a = a0 + (len * s) / steps, b = a0 + (len * (s + 1)) / steps;
      verts.push(Math.cos(a) * radius, Math.sin(a) * radius, 0, Math.cos(b) * radius, Math.sin(b) * radius, 0);
    }
  }
  const lg = new THREE.BufferGeometry(); lg.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  const m = new THREE.LineBasicMaterial({ color: AMBER, transparent: true, opacity: width, blending: THREE.AdditiveBlending, depthWrite: false });
  ringMats.push(m); g.add(new THREE.LineSegments(lg, m));
  g.userData.rate = (rnd() - 0.5) * 0.6; rings.add(g); return g;
}
arcRing(1.30, [1.35, 0.1, 0], 7, 0.75);
arcRing(1.42, [1.1, -0.45, 0.3], 5, 0.5);
arcRing(1.55, [0.25, 0.6, 0], 4, 0.35);
arcRing(1.18, [1.7, 0.3, 0.8], 6, 0.6);
arcRing(1.68, [1.45, 0, 0], 3, 0.25);

// ---- bloom --------------------------------------------------------------------------------
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.7, 0.18, 0.32);
composer.addPass(bloom);
composer.addPass(new OutputPass());

function resize() {
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
  renderer.setSize(w, h, false); composer.setSize(w, h);
  bloom.resolution.set(w, h); uni.uPx.value = renderer.getPixelRatio();
  camera.aspect = w / h;
  // fit the outermost ring (r 1.68, plus pulse headroom) to the narrower side with ~8% margin;
  // z stays 4.3 so the depth/point-size shader math is unchanged
  const R = 1.68 * 1.3, half = R / 0.92 / 4.3;  // 1.3 = pulse + perspective growth of near side
  camera.fov = 2 * Math.atan(half / Math.min(1, w / h)) * 180 / Math.PI;
  camera.position.z = 4.3;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize); resize();

// ---- HUD --------------------------------------------------------------------------------
const $ = id => document.getElementById(id);
const bars = [...Array(12)].map(() => document.createElement('i'));
const barsR = [...Array(12)].map(() => document.createElement('i'));
bars.forEach(b => $('barsL').appendChild(b)); barsR.forEach(b => $('barsR').appendChild(b));
for (let i = 0; i < 31; i++) $('ticks').appendChild(document.createElement('i'));
$('count').textContent = (N / 1000).toFixed(0) + 'K';

// ---- jarvisd events (state, level, features, timings only; never text) -------------------
function connect() {
  const es = new EventSource('events');
  es.onmessage = e => {
    let m; try { m = JSON.parse(e.data); } catch { return; }
    if (m.type === 'state.change') {
      state = LOOK[m.state] ? m.state : 'error';
      $('state').textContent = m.down ? 'OFFLINE' : state.toUpperCase();
      document.body.classList.toggle('red', state === 'error' || state === 'listening');
    } else if (m.type === 'audio.level') {
      levelT = Math.min(1, m.rms * 4);
    } else if (m.type === 'features.changed') {
      const on = m.features.filter(f => f.enabled).length;
      $('feat').textContent = m.muted ? 'MUTED' : `${on}/${m.features.length} SYS`;
    } else if (m.type === 'timings') {
      const v = Object.values(m.ms); if (v.length) $('feat').textContent = `${Math.round(Math.max(...v))} MS`;
    }
  };
}
connect();

// ---- loop -----------------------------------------------------------------------------------
let last = performance.now(), frames = 0, fpsAt = last, ready = false, spinAcc = 0;
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  const L = LOOK[state], k = 1 - Math.exp(-dt * 3);
  cur.spin += (L.spin - cur.spin) * k; cur.swirl += (L.swirl - cur.swirl) * k; cur.glow += (L.glow - cur.glow) * k;
  cur.tint.lerp(L.tint, k);
  if (state !== 'speaking' && state !== 'listening') levelT *= Math.exp(-dt * 6);
  level += (levelT - level) * (1 - Math.exp(-dt * 18));
  spinAcc += cur.spin * dt * 2.0;
  uni.uTime.value = now / 1000; uni.uSpin.value = spinAcc; uni.uSwirl.value = cur.swirl * Math.sin(now / 2600);
  uni.uLevel.value = level; uni.uTint.value.copy(cur.tint); uni.uGlow.value = cur.glow;
  rings.children.forEach((g, i) => { g.rotation.z += dt * g.userData.rate * (0.6 + cur.spin * 6); });
  ringMats.forEach(m => m.color.copy(cur.tint));
  bloom.strength = 0.5 + cur.glow * 0.2 + level * 0.5;
  composer.render();

  for (let i = 0; i < bars.length; i++) {
    const w = 4 + 26 * Math.max(0, Math.min(1, level * 1.2 + 0.12 * Math.sin(now / 300 + i * 0.9) + 0.08));
    bars[i].style.width = w.toFixed(0) + 'px';
    barsR[bars.length - 1 - i].style.width = (4 + 22 * (0.5 + 0.5 * Math.sin(now / 700 + i))).toFixed(0) + 'px';
  }
  frames++;
  if (now - fpsAt > 1000) { $('fps').textContent = Math.round(frames * 1000 / (now - fpsAt)) + ' FPS'; document.body.dataset.fps = String(Math.round(frames * 1000 / (now - fpsAt))); frames = 0; fpsAt = now; }
  if (!ready) { ready = true; document.body.dataset.ready = `${N} particles`; }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
