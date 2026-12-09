// The reactor: one frame as RasterProps `cells`, from half-block cells (two square-ish pixels a cell, each its
// own 24-bit colour; quadrant/braille cells would trade that colour for resolution, sextants are not BMP).
// Edges are anti-aliased analytically (one-pixel coverage ramps), and the glow falls off to a lower floor.
// Layers, outside in: tick marks, a segmented outer ring (turns while thinking), a counter-turning arc,
// a notched coil, the glowing core. Speaking turns the middle ring into a waveform of the real voice level.
import type { JarvisState } from '../types'

const DEFAULT = 0x01000000 // the terminal's own color
const UPPER = 0x2580 // ▀ : the foreground paints the top pixel, the background the bottom one
const LOWER = 0x2584 // ▄

type RGB = [number, number, number]
export const PALETTE = {
  cyan: [0x00, 0xe5, 0xff] as RGB, // the reactor's light
  gold: [0xf5, 0xb7, 0x3b] as RGB, // the accent
  red: [0xff, 0x3b, 0x4e] as RGB,
  steel: [0x3f, 0x8c, 0xc8] as RGB,
}
/** The look: 'amber' (particle sphere, fractured rings) or 'cyan' (the earlier arc reactor). */
export const THEME: 'amber' | 'cyan' = 'amber'
/** How the reactor is drawn: 'ascii' (text glyphs, coloured, inside the Raster) or 'pixel' (half-block pixels). */
export const STYLE: 'ascii' | 'pixel' = 'ascii'
export const AMBER = {
  base: [0xff, 0x9a, 0x1f] as RGB, // the reactor's body
  light: [0xff, 0xb3, 0x47] as RGB, // the usual light
  hi: [0xff, 0xd2, 0x7a] as RGB, // highlights
  red: [0xff, 0x4a, 0x2a] as RGB, // listening tint / error
}
const AMBER_OF: Record<JarvisState, RGB> = {
  idle: AMBER.base,
  listening: [0xff, 0x6a, 0x3a],
  transcribing: AMBER.light,
  thinking: AMBER.light,
  speaking: AMBER.hi,
  error: AMBER.red,
}
const CYAN_OF: Record<JarvisState, RGB> = {
  idle: PALETTE.steel,
  listening: PALETTE.red,
  transcribing: [0xff, 0x7a, 0x3b],
  thinking: PALETTE.cyan,
  speaking: PALETTE.cyan,
  error: PALETTE.gold,
}
const RGB_OF = THEME === 'amber' ? AMBER_OF : CYAN_OF

const toHex = (c: RGB) => '#' + c.map(v => v.toString(16).padStart(2, '0')).join('')
export const hex = (s: JarvisState): string => toHex(RGB_OF[s])
export const GOLD = toHex(PALETTE.gold)
export const CYAN = toHex(PALETTE.cyan)
/** The pane's light and frame colours for the active theme. */
export const LIGHT = THEME === 'amber' ? toHex(AMBER.light) : CYAN
export const FRAME = THEME === 'amber' ? '#8a5a1c' : '#1d6f8a'
export const DIM = THEME === 'amber' ? '#a8742c' : '#3f8cc8'

/** The holo-console's raster: the full pane width (square pixels), the reactor plus orbits and grid. */
export function holoSize(bodyColumns: number): { cols: number; rows: number } {
  const cols = Math.max(16, Math.min(48, bodyColumns)) & ~1
  return { cols, rows: Math.min(cols / 2, 16) } // wide, not square: the orbits span the width, the pane keeps its rows
}

// 16 brightness steps per hue keep a frame well inside the Raster's 1024 color pairs.
function shade([r, g, b]: RGB, k: number, white: number): number {
  const q = Math.round(Math.min(1, k) * 15) / 15
  const w = Math.round(white * 4) / 4 // four whiteness steps keep the pair count down
  const mix = (c: number) => Math.round((c + (255 - c) * w) * q)
  return (mix(r) << 16) | (mix(g) << 8) | mix(b)
}

const band = (d: number, width: number) => Math.exp(-(d * d) / width) // a soft line at distance d
const TAU = 2 * Math.PI
const wrap = (a: number) => ((a % TAU) + TAU) % TAU
// Anti-aliasing: a hard edge becomes a ramp about one pixel wide (e in pixels from the edge, + inside).
const cover = (e: number) => (e <= -0.5 ? 0 : e >= 0.5 ? 1 : e + 0.5)
// Angular coverage of a periodic mask: `f` in [0,1) of one period, `half` the lit half-width (in periods),
// `px` how many periods one pixel spans at this radius, so the edge stays one pixel soft at any radius.
const lit = (f: number, half: number, px: number) => cover((half - Math.abs(f - 0.5)) / Math.max(px, 1e-3))

// Static geometry per size: radius and angle of each pixel centre, computed once (no per-frame trig).
type Geom = { r: Float32Array; th: Float32Array; dx: Float32Array; dy: Float32Array; grid: Float32Array }
const GEOM = new Map<number, Geom>()
const GRID = 6 // grid pitch in pixels
function geom(W: number, H: number) {
  const id = W * 1000 + H
  let g = GEOM.get(id)
  if (g === undefined) {
    const n = W * H
    const r = new Float32Array(n), th = new Float32Array(n), dx = new Float32Array(n), dy = new Float32Array(n)
    const grid = new Float32Array(n)
    const cx = (W - 1) / 2, cy = (H - 1) / 2
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x
      dx[p] = x - cx
      dy[p] = y - cy
      r[p] = Math.hypot(x - cx, y - cy)
      th[p] = wrap(Math.atan2(y - cy, x - cx))
      // the holographic grid: thin lines every GRID pixels, centred, fading out towards the edges
      const gx = Math.abs((((x - cx) % GRID) + GRID) % GRID - GRID / 2), gy = Math.abs((((y - cy) % GRID) + GRID) % GRID - GRID / 2)
      const line = Math.max(cover(gx - GRID / 2 + 1), cover(gy - GRID / 2 + 1))
      const fade = Math.max(0, 1 - (r[p]! / (Math.min(W, H) / 2 + 2)) ** 2)
      grid[p] = line * fade
    }
    g = { r, th, dx, dy, grid }
    GEOM.set(id, g)
  }
  return g
}

// Orbits of the holo-console: tilted ellipses (a of the half-width, b of the half-height), each with two bright
// dashes that run round it. `dir` sets which way the dashes run and the tilt precesses.
const ORBITS = [
  { a: 0.97, b: 0.30, tilt: 0.28, dir: 1 },
  { a: 0.88, b: 0.50, tilt: -0.38, dir: -1 },
  { a: 0.78, b: 0.26, tilt: 0.9, dir: 1 },
]
const ORBIT_SPEED: Record<JarvisState, number> = {
  idle: 0.25, listening: 0.6, transcribing: 1.7, thinking: 1.7, speaking: 0.6, error: 0.08,
}

/**
 * One frame of the reactor. `levels` is the recent audio level history (0-1, newest last).
 * `holo` draws the holo-console version: a smaller reactor centred in the raster, three orbiting rings
 * and a faint grid with a slow scanline behind it.
 */
export function ringCells(state: JarvisState, frame: number, levels: readonly number[], cols: number, rows: number, holo = false): string {
  if (STYLE === 'ascii') return glyphCells(state, frame, levels, cols, rows)
  if (holo && THEME === 'amber') return sphereCells(state, frame, levels, cols, rows)
  const W = cols, H = rows * 2
  const R = holo ? (Math.min(W, H) / 2) * 0.66 : W / 2 - 1.6 // the tick circle
  const t = frame / 12 // seconds at 12 frames a second
  const now = levels.length > 0 ? (levels[levels.length - 1] ?? 0) : 0
  const rgb = RGB_OF[state]
  const busy = state === 'thinking' || state === 'transcribing'
  const spin = busy ? t * 1.6 : 0 // outer segments turn while working
  const counter = busy ? -t * 3.2 : 0.6 // the inner arc turns the other way
  const glow =
    state === 'idle' ? 0.55
    : state === 'listening' ? 0.75 + 0.25 * now
    : state === 'speaking' ? 0.7 + 0.3 * now
    : state === 'error' ? 0.8
    : 0.9
  const { r: RR, th: TH, dx: DX, dy: DY, grid: GR } = geom(W, H)
  // holo layers, per frame: orbit rotations and dash phases, the scanline row, the voice pulse
  const halfW = W / 2 - 0.8, halfH = H / 2 - 0.8
  const pulse = state === 'speaking' ? 0.55 + 0.9 * now : state === 'listening' ? 0.75 + 0.5 * now : busy ? 0.85 + 0.15 * Math.sin(t * 4) : 0.8
  const orb = holo
    ? ORBITS.map((o, i) => {
        const tilt = o.tilt + 0.12 * Math.sin(o.dir * t * 0.05 + i) // a slow sway, bounded so it stays in frame
        const a = o.a * halfW, b = o.b * halfH
        return { a, b, ia: 1 / a, ib: 1 / b, ia2: 1 / (a * a), ib2: 1 / (b * b), c: Math.cos(tilt), s: Math.sin(tilt), phase: o.dir * t * ORBIT_SPEED[state] + i * 2.1, gold: i === 1 }
      })
    : []
  const scanY = ((t * 4) % (H + 12)) - 6
  const grid = holo ? 0.2 : 0
  const pix = new Uint32Array(W * H).fill(DEFAULT)
  const rOuter = R - 1.8, rArc = R * 0.68, rCoil = R * 0.47, rCore = R * 0.27
  const wave = state === 'speaking'
  const at = (n: number) => levels[levels.length - 1 - Math.min(n % 12, 12 - (n % 12))] ?? 0
  for (let p = 0; p < W * H; p++) {
    const r = RR[p]!, th = TH[p]!
    const perPx = 1 / (TAU * Math.max(r, 0.5)) // one pixel of arc, in turns
    let k = 0, white = 0
    // tick marks: 36 short marks with a soft rim, every third one gold-tipped
    const tickPos = (th / TAU) * 36
    const tickK = Math.abs(r - R) < 1.6 ? lit(tickPos % 1, 0.18, 36 * perPx) * cover(1.05 - Math.abs(r - R)) * 0.42 * glow : 0
    k = tickK
    // holo: the reactor's layers stop a few pixels past its tick circle
    if (!holo || r < R + 6) {
      // segmented outer ring: 10 segments with soft gaps and a wide halo
      const segF = ((wrap(th - spin) / TAU) * 10) % 1
      const segK = cover((segF - 0.12) / (10 * perPx)) * cover((1 - segF) / (10 * perPx))
      if (segK > 0) k = Math.max(k, segK * (band(r - rOuter, 0.6) + 0.2 * band(r - rOuter, 5)) * glow)
      // counter-turning arc: two thin arcs of 100 degrees each, soft-ended
      const arcA = wrap(th - counter) % Math.PI
      const arcK = cover(arcA / (2 * Math.PI * perPx)) * cover((1.75 - arcA) / (TAU * perPx))
      if (arcK > 0) k = Math.max(k, arcK * band(r - rArc, 0.4) * 0.8 * glow)
      // the coil: a ring with 12 bright notches, blended rather than switched
      const n = lit((th / TAU) * 12 % 1, 0.16, 12 * perPx)
      k = Math.max(k, (band(r - rCoil, 0.35) * 0.55 * (1 - n) + band(r - rCoil, 0.9) * 0.95 * n) * glow)
      // the core: a hot centre fading out, whiter at the middle
      const core = band(r, rCore * rCore * 1.4)
      if (core * glow > k) {
        k = core * glow
        white = 0.65 * core
      }
      // speaking: the middle ring becomes a waveform that ripples out with the voice level history
      if (wave) {
        const pos = (wrap(th + Math.PI / 2) / TAU) * 12, i = Math.floor(pos), f = pos - i
        const sample = at(i) * (1 - f) + at(i + 1) * f
        const line = band(r - (rCoil + 1.6 + sample * (rOuter - rCoil - 3)), 0.5)
        if (line > k) {
          k = line
          white = 0.3 * line
        }
      }
    }
    let col = tickK >= k && tickK > 0 && Math.floor(tickPos) % 3 === 0 ? PALETTE.gold : rgb
    if (holo) {
      // orbits: distance to each tilted ellipse (first-order), a faint full ring plus two running dashes;
      // the half behind the reactor is dimmed so the rings read as passing round it
      const x = DX[p]!, y = DY[p]!
      for (const o of orb) {
        if (r > o.a + 2 || r < o.b - 2) continue
        const u = x * o.c + y * o.s, v = -x * o.s + y * o.c
        const ua = u * o.ia, vb = v * o.ib
        const f = Math.sqrt(ua * ua + vb * vb)
        const ga = u * o.ia2, gb = v * o.ib2
        const g = Math.sqrt(ga * ga + gb * gb) / Math.max(f, 1e-3)
        const d = (f - 1) / Math.max(g, 1e-3)
        if (Math.abs(d) > 2) continue
        const psi = Math.atan2(vb, ua)
        const dash = lit(((wrap(psi - o.phase) / TAU) * 2) % 1, 0.17, 0.02)
        let ok = band(d, 0.3 * pulse) * (0.22 + 0.6 * dash) * pulse
        if (v < 0 && r < R + 1) ok *= 0.2
        if (ok > k) {
          k = ok
          white = 0.15 * dash
          col = o.gold && dash > 0.5 ? PALETTE.gold : rgb
        }
      }
      // grid and scanline: low, steel, under everything else
      const scan = band(DY[p]! + (H - 1) / 2 - scanY, 2.5)
      const gk = (GR[p]! * (grid + 0.25 * scan) + 0.1 * scan) * (r < R ? 0.3 : 1)
      if (gk > k) {
        k = gk
        white = 0
        col = PALETTE.steel
      }
    }
    if (k > 0.05) pix[p] = shade(col, k, white)
  }
  const words = new Uint32Array(cols * rows * 3)
  for (let row = 0; row < rows; row++) {
    for (let x = 0; x < cols; x++) {
      const top = pix[2 * row * W + x] ?? DEFAULT
      const bottom = pix[(2 * row + 1) * W + x] ?? DEFAULT
      const cell =
        top === DEFAULT && bottom === DEFAULT ? [0x20, DEFAULT, DEFAULT]
        : bottom === DEFAULT ? [UPPER, top, DEFAULT]
        : top === DEFAULT ? [LOWER, bottom, DEFAULT]
        : [UPPER, top, bottom]
      words.set(cell, (row * cols + x) * 3)
    }
  }
  // The hooks environment has Uint8Array#toBase64 (TC39 base64); es2023's lib does not declare it yet.
  return (new Uint8Array(words.buffer) as Uint8Array & { toBase64(): string }).toBase64()
}

// ---------------------------------------------------------------------------------------------------------------
// Amber holo sphere: a few hundred seeded particles on a turning sphere shell, three fractured partial rings of
// broken arcs, and a bright tangled core. Everything is splatted additively into a float buffer, then tone-mapped
// and quantised (16 brightness x 4 whiteness steps per hue) so a frame stays well inside 1024 colour pairs.
// All buffers are made once per size; a frame allocates nothing but its output string.
const N_PART = 140 // fewer, brighter particles: crisp against black at 36 px
function mulberry32(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296
  }
}
const PX = new Float32Array(N_PART), PY = new Float32Array(N_PART), PZ = new Float32Array(N_PART)
const PPH = new Float32Array(N_PART), PFQ = new Float32Array(N_PART), PSH = new Float32Array(N_PART)
{
  const rnd = mulberry32(0x7a12c3)
  const ga = Math.PI * (3 - Math.sqrt(5))
  for (let i = 0; i < N_PART; i++) {
    const y = 1 - (2 * (i + 0.5)) / N_PART + (rnd() - 0.5) * 0.04 // fibonacci shell, jittered
    const rr = Math.sqrt(Math.max(0, 1 - y * y)), a = i * ga + (rnd() - 0.5) * 0.3
    const shell = 0.93 + 0.12 * rnd() // a slightly thick shell
    PX[i] = Math.cos(a) * rr * shell; PY[i] = y * shell; PZ[i] = Math.sin(a) * rr * shell
    PPH[i] = rnd() * TAU; PFQ[i] = 1.5 + 4 * rnd()
    PSH[i] = rnd() < 0.12 ? 1 : 0 // fragments: a short streak instead of a dot
  }
}
// Rings: tilt (x then z), radius in sphere radii, speed, 24 arc slots each lit or broken (seeded).
const RINGS = [
  { tx: 1.25, tz: 0.35, r: 1.28, sp: 0.35, keep: 0.6 },
  { tx: 1.45, tz: -0.55, r: 1.12, sp: -0.5, keep: 0.5 },
  { tx: 0.5, tz: 1.1, r: 1.42, sp: 0.22, keep: 0.4 },
]
const SLOTS = 24
const RING_ON = new Uint8Array(RINGS.length * SLOTS)
{
  const rnd = mulberry32(0x5eed)
  for (let i = 0; i < RING_ON.length; i++) RING_ON[i] = rnd() < RINGS[Math.floor(i / SLOTS)]!.keep ? 1 : 0
}
type SBuf = { k: Float32Array; w: Float32Array; pix: Uint32Array; words: Uint32Array }
const SBUF = new Map<number, SBuf>()
const SPEED: Record<JarvisState, number> = { idle: 0.25, listening: 0.4, transcribing: 1.1, thinking: 1.3, speaking: 0.45, error: 0.06 }

function sphereCells(state: JarvisState, frame: number, levels: readonly number[], cols: number, rows: number): string {
  const W = cols, H = rows * 2, n = W * H
  let b = SBUF.get(W * 1000 + H)
  if (b === undefined) {
    b = { k: new Float32Array(n), w: new Float32Array(n), pix: new Uint32Array(n), words: new Uint32Array(cols * rows * 3) }
    SBUF.set(W * 1000 + H, b)
  }
  const K = b.k, WH = b.w, pix = b.pix
  K.fill(0); WH.fill(0)
  const t = frame / 12
  const now = levels.length > 0 ? (levels[levels.length - 1] ?? 0) : 0
  const speak = state === 'speaking' ? now : 0
  const ang = t * SPEED[state] // accumulated rotation; thinking turns faster
  const cx = (W - 1) / 2, cy = (H - 1) / 2
  const Rs = (Math.min(W, H) / 2) * 0.5 * (1 + 0.06 * speak)
  const gain = state === 'idle' ? 0.8 : state === 'error' ? 0.9 + 0.1 * Math.sin(t * 6) : 1
  const cA = Math.cos(ang), sA = Math.sin(ang), cT = Math.cos(0.38), sT = Math.sin(0.38)
  const splat = (x: number, y: number, v: number, wh: number) => {
    // hard pixels: nearest pixel only, no bilinear spread (that smeared into blocks at 36 px)
    const x0 = Math.round(x), y0 = Math.round(y)
    if (x0 < 0 || y0 < 0 || x0 >= W || y0 >= H) return
    const p = y0 * W + x0
    if (v > K[p]!) { K[p] = v; WH[p] = v * wh } // max, not sum: no dim build-up
  }
  // particles: rotate about y, tilt about x; dimmer behind, per-particle flicker
  for (let i = 0; i < N_PART; i++) {
    const x1 = PX[i]! * cA + PZ[i]! * sA, z1 = -PX[i]! * sA + PZ[i]! * cA
    const y2 = PY[i]! * cT - z1 * sT, z2 = PY[i]! * sT + z1 * cT
    const depth = (z2 + 1) / 2 // 1 in front
    const fl = 0.55 + 0.45 * Math.sin(t * PFQ[i]! * (state === 'thinking' ? 1.8 : 1) + PPH[i]!)
    const v = depth < 0.35 ? 0 : (0.55 + 0.6 * depth) * (0.75 + 0.25 * fl) * gain // back half dropped
    const sx = cx + x1 * Rs, sy = cy + y2 * Rs
    splat(sx, sy, v, depth > 0.8 ? 0.25 : 0)
    if (PSH[i] === 1) { // a fragment: a short streak along the direction of travel
      const tx = -sA * PX[i]! + cA * PZ[i]!
      splat(sx + tx * 1.2, sy, v * 0.6, 0); splat(sx + tx * 2.2, sy, v * 0.3, 0)
    }
  }
  // fractured rings: sampled points on tilted circles, arcs lit by seeded slots, the back half dimmed
  for (let j = 0; j < RINGS.length; j++) {
    const g = RINGS[j]!, rr = Rs * g.r * (1 + 0.08 * speak)
    const cx1 = Math.cos(g.tx), sx1 = Math.sin(g.tx), cz = Math.cos(g.tz), sz = Math.sin(g.tz)
    const steps = Math.ceil(TAU * rr * 1.4), rot = ang * g.sp * 2.4 + j
    for (let s = 0; s < steps; s++) {
      const u = s / steps, slot = Math.floor(u * SLOTS)
      if (RING_ON[j * SLOTS + slot] === 0) continue
      const a = u * TAU + rot
      const x = Math.cos(a), y0 = Math.sin(a)
      const y = y0 * cx1, z = y0 * sx1 // tilt about x
      const X = x * cz - y * sz, Y = x * sz + y * cz
      const v = (z > 0 ? 1.2 : 0.5) * gain // hard arc ends
      splat(cx + X * rr, cy + Y * rr, v, z > 0 && j === 0 ? 0.3 : 0)
    }
  }
  // the core: tangled Lissajous filaments plus an additive glow; it swells with the voice
  const coreR = Rs * (0.3 + 0.25 * speak)
  const tw = state === 'thinking' || state === 'transcribing' ? 2.2 : 1
  for (let c = 0; c < 4; c++) {
    for (let s = 0; s < 48; s++) {
      const a = (s / 48) * TAU
      const x = Math.sin(a * (2 + c) + t * tw * (0.7 + 0.3 * c)) * Math.cos(a + c)
      const y = Math.sin(a * (3 + (c & 1)) - t * tw * 0.6 + c * 1.3)
      splat(cx + x * coreR, cy + y * coreR, 1.1 * gain, 0.8)
    }
  }
  // a tight hot core disc plus at most a 1-pixel low halo (no soft falloff)
  const cR = Rs * (0.22 + 0.15 * speak), lim = cR + 1.5
  const yA = Math.max(0, Math.floor(cy - lim)), yB = Math.min(H - 1, Math.ceil(cy + lim))
  const xA = Math.max(0, Math.floor(cx - lim)), xB = Math.min(W - 1, Math.ceil(cx + lim))
  const hot = (1.6 + 0.6 * speak) * gain
  for (let y = yA; y <= yB; y++) for (let x = xA; x <= xB; x++) {
    const d = Math.hypot(x - cx, y - cy), p = y * W + x
    if (d <= cR) { K[p] = Math.max(K[p]!, hot); WH[p] = K[p]! * 0.7 }
    else if (d <= cR + 1 && K[p]! < 0.18 * gain) { K[p] = 0.18 * gain; WH[p] = 0 }
  }
  // quantise: tone-map intensity, whiteness as a share of it
  const base = RGB_OF[state]
  for (let p = 0; p < n; p++) {
    const k = K[p]!
    if (k < 0.15) { pix[p] = DEFAULT; continue }
    const v = 1 - Math.exp(-1.6 * k)
    const w = Math.min(0.75, WH[p]! / k)
    pix[p] = shade(base, v, w)
  }
  const words = b.words
  for (let row = 0; row < rows; row++) {
    for (let x = 0; x < cols; x++) {
      const top = pix[2 * row * W + x]!, bottom = pix[(2 * row + 1) * W + x]!, o = (row * cols + x) * 3
      if (top === DEFAULT && bottom === DEFAULT) { words[o] = 0x20; words[o + 1] = DEFAULT; words[o + 2] = DEFAULT }
      else if (bottom === DEFAULT) { words[o] = UPPER; words[o + 1] = top; words[o + 2] = DEFAULT }
      else if (top === DEFAULT) { words[o] = LOWER; words[o + 1] = bottom; words[o + 2] = DEFAULT }
      else { words[o] = UPPER; words[o + 1] = top; words[o + 2] = bottom }
    }
  }
  return (new Uint8Array(words.buffer) as Uint8Array & { toBase64(): string }).toBase64()
}

// ---------------------------------------------------------------------------------------------------------------
// Glyph reactor (STYLE 'ascii'): the arc reactor drawn in text characters, each cell a glyph with its own colour,
// still inside the Raster so it animates through blit. Cells are ~2:1, so rows count double vertically.
// Outside in: a box-drawn outer ring, 10 '#' coils round a middle ring (one highlight turning), an inner triangle,
// a bright core. idle turns slowly, thinking fast, speaking pulses core and rings with the level, listening/error red.
const COIL_SPEED: Record<JarvisState, number> = { idle: 0.6, listening: 1, transcribing: 5, thinking: 7, speaking: 1.5, error: 0 }
const GLYPH_RED: RGB = THEME === 'amber' ? AMBER.red : PALETTE.red
// Tangent glyph for a ring point at angle th (screen y down): the line runs perpendicular to the radius.
function tangent(th: number): number {
  const d = ((th * 180) / Math.PI + 360) % 180 // 0 = right/left, 90 = bottom/top
  if (d < 22.5 || d >= 157.5) return 0x2502 // │ at the sides
  if (d >= 67.5 && d < 112.5) return 0x2500 // ─ at top and bottom
  // corners: rounded arcs where the ring bends hardest, diagonals elsewhere
  return d < 90 ? 0x2571 : 0x2572 // ╱ (top-left, bottom-right) or ╲
}
export function glyphCells(state: JarvisState, frame: number, levels: readonly number[], cols: number, rows: number): string {
  const t = frame / 12
  const now = levels.length > 0 ? (levels[levels.length - 1] ?? 0) : 0
  const red = state === 'listening' || state === 'error'
  const base = red ? GLYPH_RED : RGB_OF[state]
  const speak = state === 'speaking' ? now : 0
  const cx = (cols - 1) / 2, cy = (rows - 1) / 2
  const R = Math.max(3, Math.min(cols / 2 - 1, rows - 1)) // radius in columns; vertical is R / 2 rows
  const rO = R, rC = R * 0.68, rI = R * 0.4, rK = R * 0.13
  const hiSeg = Math.floor(t * COIL_SPEED[state]) % 10
  const ringK = 0.55 + 0.45 * speak + (state === 'error' ? 0.15 * Math.sin(t * 6) : 0)
  const words = new Uint32Array(cols * rows * 3)
  const C = (o: number, ch: number, col: RGB, k: number, w = 0) => { words[o] = ch; words[o + 1] = shade(col, k, w); words[o + 2] = DEFAULT }
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
    const o = (y * cols + x) * 3
    words[o] = 0x20; words[o + 1] = DEFAULT; words[o + 2] = DEFAULT
    const dx = x - cx, dy = (y - cy) * 2
    const r = Math.hypot(dx, dy), th = wrap(Math.atan2(dy, dx))
    const tol = 0.42 * (Math.abs(Math.cos(th)) + 2 * Math.abs(Math.sin(th))) // one cell, either way
    if (Math.abs(r - rO) <= tol) { C(o, tangent(th), base, ringK); continue }
    if (Math.abs(r - rC) <= tol * 1.2) {
      const pos = (wrap(th + Math.PI / 2) / TAU) * 10, seg = Math.floor(pos), f = pos - seg
      if (f > 0.15 && f < 0.85) {
        const hi = seg === hiSeg
        C(o, hi ? 0x2588 : 0x23, hi ? AMBER_HI_OR(base) : base, hi ? 1 : 0.6 + 0.3 * speak, hi ? 0.3 : 0) // █ or #
      }
      continue
    }
    // inner triangle, point up: three edges at distance rI*0.5 from the centre
    const tri = [0, 1, 2].map(i => { const a = -Math.PI / 2 + (i * TAU) / 3; return dx * Math.cos(a) + dy * Math.sin(a) })
    const edge = Math.max(...tri)
    if (r < rI && Math.abs(edge - rI * 0.5) <= tol * 0.8) {
      const i = tri.indexOf(edge)
      C(o, i === 0 ? 0x2500 : i === 1 ? 0x2571 : 0x2572, base, 0.75 + 0.25 * speak)
      continue
    }
    if (r <= rK + 0.6 * speak * R * 0.15 + 0.6) {
      const hot = r < 1.2 ? 1 : 0.85
      C(o, r < 1.2 ? 0x25c9 : r < rK * 0.8 ? 0x4f : 0x2a, base, Math.min(1, hot * (0.8 + 0.4 * speak)), r < 1.2 ? 0.7 : 0.35 + 0.3 * speak) // ◉ O *
    }
  }
  return (new Uint8Array(words.buffer) as Uint8Array & { toBase64(): string }).toBase64()
}
const AMBER_HI_OR = (c: RGB): RGB => (c === AMBER.base || c === AMBER.light ? AMBER.hi : c)
