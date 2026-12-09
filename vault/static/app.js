// Jarvis vault: a 3D force-directed map of the notes, on the vendored three.js. Read-only.
import * as THREE from "three";

const $ = (id) => document.getElementById(id);
const AMBER = new THREE.Color(0xffb547), CYAN = new THREE.Color(0x5ee7ff), HOT = new THREE.Color(0xffffff);

const g = await (await fetch("api/graph")).json();
const nodes = g.nodes, N = nodes.length;
const index = new Map(nodes.map((n, i) => [n.id, i]));
const links = g.links.map((l) => [index.get(l.source), index.get(l.target)]).filter(([a, b]) => a !== undefined && b !== undefined);
$("count").textContent = `${N} NODES · ${links.length} LINKS`;

// ---- force simulation (3D; exact repulsion for small vaults, sampled for large ones) ----
const pos = new Float32Array(N * 3), vel = new Float32Array(N * 3);
for (let i = 0; i < N; i++) {  // spread on a sphere-ish shell by golden angle
  const y = 1 - (2 * (i + 0.5)) / N, r = Math.sqrt(1 - y * y), t = i * 2.39996, R = 40 + Math.cbrt(N) * 6;
  pos[i * 3] = Math.cos(t) * r * R; pos[i * 3 + 1] = y * R; pos[i * 3 + 2] = Math.sin(t) * r * R;
}
let alpha = 1;
function tick() {
  const k = 30, rep = 900 * alpha, sample = N > 1500 ? 400 : N;
  for (let i = 0; i < N; i++) {
    const ix = i * 3;
    for (let s = 0; s < sample; s++) {
      const j = sample === N ? s : (Math.random() * N) | 0;
      if (j === i) continue;
      const jx = j * 3, dx = pos[ix] - pos[jx], dy = pos[ix + 1] - pos[jx + 1], dz = pos[ix + 2] - pos[jx + 2];
      const d2 = dx * dx + dy * dy + dz * dz + 0.01, f = (rep * (N / sample)) / (d2 * Math.sqrt(d2));
      vel[ix] += dx * f; vel[ix + 1] += dy * f; vel[ix + 2] += dz * f;
    }
    vel[ix] -= pos[ix] * 0.004 * alpha; vel[ix + 1] -= pos[ix + 1] * 0.004 * alpha; vel[ix + 2] -= pos[ix + 2] * 0.004 * alpha;
  }
  for (const [a, b] of links) {
    const ax = a * 3, bx = b * 3, dx = pos[bx] - pos[ax], dy = pos[bx + 1] - pos[ax + 1], dz = pos[bx + 2] - pos[ax + 2];
    const d = Math.sqrt(dx * dx + dy * dy + dz * dz) + 0.01, f = ((d - k) / d) * 0.04 * alpha;
    vel[ax] += dx * f; vel[ax + 1] += dy * f; vel[ax + 2] += dz * f;
    vel[bx] -= dx * f; vel[bx + 1] -= dy * f; vel[bx + 2] -= dz * f;
  }
  for (let i = 0; i < N * 3; i++) { vel[i] *= 0.6; pos[i] += Math.max(-8, Math.min(8, vel[i])); }
  alpha = Math.max(0, alpha * 0.985);
}
for (let i = 0; i < 60; i++) tick();  // settle a little before the first frame

// ---- scene ----
const canvas = $("gl");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x000000, 0.0025);
const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 5000);

const radius = (n) => (n.kind === "tag" ? 1.2 : 1.4) + Math.sqrt(n.links) * 1.1;
const mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 16, 12),
  new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.92 }), N);
const base = nodes.map((n) => (n.kind === "tag" ? CYAN : AMBER).clone());
nodes.forEach((n, i) => mesh.setColorAt(i, base[i]));
scene.add(mesh);
const halo = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 12, 8),
  new THREE.MeshBasicMaterial({ color: 0xffb547, transparent: true, opacity: 0.08, depthWrite: false, blending: THREE.AdditiveBlending }), N);
scene.add(halo);

const lineGeo = new THREE.BufferGeometry();
const linePos = new Float32Array(links.length * 6);
lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
const lines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ color: 0xffb547, transparent: true, opacity: 0.28, blending: THREE.AdditiveBlending, depthWrite: false }));
scene.add(lines);

// faint orbit rings, consistent with the orb
for (const [r, tilt] of [[1.0, 0.3], [1.25, -0.5]]) {
  const R = (60 + Math.cbrt(N) * 8) * r, pts = [];
  for (let a = 0; a <= 128; a++) pts.push(new THREE.Vector3(Math.cos(a / 64 * Math.PI) * R, 0, Math.sin(a / 64 * Math.PI) * R));
  const ring = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xffb547, transparent: true, opacity: 0.12 }));
  ring.rotation.x = tilt; scene.add(ring);
}

const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), sv = new THREE.Vector3(), pv = new THREE.Vector3();
function sync() {
  for (let i = 0; i < N; i++) {
    const r = radius(nodes[i]);
    pv.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
    mesh.setMatrixAt(i, m4.compose(pv, q, sv.set(r, r, r)));
    halo.setMatrixAt(i, m4.compose(pv, q, sv.set(r * 2.4, r * 2.4, r * 2.4)));
  }
  mesh.instanceMatrix.needsUpdate = halo.instanceMatrix.needsUpdate = true;
  mesh.computeBoundingSphere(); mesh.computeBoundingBox?.();
  links.forEach(([a, b], k) => { linePos.set(pos.subarray(a * 3, a * 3 + 3), k * 6); linePos.set(pos.subarray(b * 3, b * 3 + 3), k * 6 + 3); });
  lineGeo.attributes.position.needsUpdate = true;
}

// ---- camera: drag to orbit, wheel to zoom, slow auto-rotate ----
let yaw = 0.6, pitch = 0.25, dist = 140 + Math.cbrt(N) * 22, dragging = false, moved = 0, lx = 0, ly = 0, auto = true;
const target = new THREE.Vector3();
canvas.addEventListener("pointerdown", (e) => { dragging = true; moved = 0; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => {
  if (dragging) {
    yaw -= (e.clientX - lx) * 0.005; pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - ly) * 0.005));
    moved += Math.abs(e.clientX - lx) + Math.abs(e.clientY - ly); lx = e.clientX; ly = e.clientY; auto = false;
  } else hover(e);
});
canvas.addEventListener("pointerup", (e) => { dragging = false; if (moved < 5) click(e); });
canvas.addEventListener("wheel", (e) => { dist = Math.max(20, Math.min(3000, dist * Math.exp(e.deltaY * 0.001))); e.preventDefault(); }, { passive: false });

const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
function pick(e) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  const hit = ray.intersectObject(mesh)[0];
  return hit ? hit.instanceId : -1;
}
let hovered = -1, selected = -1;
function paint() {
  nodes.forEach((n, i) => mesh.setColorAt(i, i === selected || i === hovered ? HOT : base[i]));
  mesh.instanceColor.needsUpdate = true;
}
function hover(e) {
  const i = pick(e);
  if (i !== hovered) { hovered = i; paint(); $("hover").textContent = i >= 0 ? `${nodes[i].title} · ${nodes[i].links} links` : ""; }
}
function click(e) { const i = pick(e); if (i >= 0) focusNode(i); }

function focusNode(i) {
  selected = i; paint();
  target.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]); auto = false;
  const n = nodes[i];
  if (n.kind === "note") openNote(n.id);
  else showTag(n);
}

// ---- side panel ----
async function openNote(id) {
  const r = await fetch("api/note?id=" + encodeURIComponent(id));
  $("panel").hidden = false;
  $("ppath").textContent = id;
  if (!r.ok) { $("ptitle").textContent = "not found"; $("pbody").textContent = ""; return; }
  const n = await r.json();
  $("ptitle").textContent = n.title;
  $("pbody").innerHTML = n.html;  // server-escaped markdown subset; CSP blocks any inline script
  $("pbody").scrollTop = 0;
}
function showTag(n) {
  $("panel").hidden = false; $("ptitle").textContent = n.title; $("ppath").textContent = `tag · ${n.links} notes`;
  const ul = document.createElement("ul");
  for (const [a, b] of links) {
    const other = nodes[a].id === n.id ? b : nodes[b].id === n.id ? a : -1;
    if (other < 0) continue;
    const li = document.createElement("li"), link = document.createElement("a");
    link.className = "note"; link.dataset.note = nodes[other].id; link.textContent = nodes[other].title;
    li.append(link); ul.append(li);
  }
  $("pbody").replaceChildren(ul);
}
$("pbody").addEventListener("click", (e) => {
  const a = e.target.closest("a.note");
  if (a) { e.preventDefault(); const i = index.get(a.dataset.note); if (i !== undefined) focusNode(i); else openNote(a.dataset.note); }
});
$("close").addEventListener("click", () => { $("panel").hidden = true; selected = -1; paint(); });

// ---- search ----
let st = 0;
$("q").addEventListener("input", () => {
  clearTimeout(st);
  st = setTimeout(async () => {
    const qv = $("q").value.trim(), ul = $("results");
    if (!qv) { ul.replaceChildren(); return; }
    const { results } = await (await fetch("api/search?q=" + encodeURIComponent(qv))).json();
    ul.replaceChildren(...results.map((n) => {
      const li = document.createElement("li"), s = document.createElement("small");
      li.textContent = n.title; s.textContent = n.id; li.append(s);
      li.addEventListener("click", () => { focusNode(index.get(n.id)); ul.replaceChildren(); });
      return li;
    }));
  }, 120);
});

// ---- loop ----
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
}
addEventListener("resize", resize); resize();
let first = true;
const look = new THREE.Vector3();
renderer.setAnimationLoop(() => {
  if (alpha > 0.002) tick();
  sync();
  if (auto) yaw += 0.0012;
  look.lerp(target, 0.08);
  camera.position.set(look.x + dist * Math.cos(pitch) * Math.sin(yaw), look.y + dist * Math.sin(pitch), look.z + dist * Math.cos(pitch) * Math.cos(yaw));
  camera.lookAt(look);
  renderer.render(scene, camera);
  if (first) { first = false; document.body.dataset.ready = `${N} nodes`; }
});
