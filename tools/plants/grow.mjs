#!/usr/bin/env node
// Grow Engine's jungle plants with TreeGen Studio (github.com/SamG-Coder/ProcThreeTree, MIT, v2.30.2).
//
//     git clone --branch v2.30.2 https://github.com/SamG-Coder/ProcThreeTree <folder> && npm ci --prefix <folder>
//     node tools/plants/grow.mjs <folder> <out>
//
// Written to <out>: `jungle.bin` (read by engine/src/vegetation/plants.rs, which has the layout) and the
// skins the plants wear as `skin-<n>-color.rgba` and `skin-<n>-relief.rgba` (512 x 512, for
// tools/plants/skins.py). Same version, same bytes.
//
// The generator's leaves, stalks and petals are regular grids of points. Each of our three levels keeps the
// rows and columns that stay within a tolerance of the grown surface, and leaves out what is too
// small to see at its distance: the generator's own far levels stop at a thousand triangles, or are cards.
import { mkdirSync, writeFileSync } from 'node:fs'
import { deflateSync } from 'node:zlib'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, out] = process.argv.slice(2)
if (!root || !out) throw Error('usage: node tools/plants/grow.mjs <ProcThreeTree folder> <out folder>')
const { createTree, presets } = await import(pathToFileURL(join(resolve(root), 'src/index.js')))

/** In the order of `JunglePlant` in plants.rs. `skin`: which detail map it wears. */
const PLANTS = [
  { species: 'Banana', skin: 0 },
  { species: 'Monstera', skin: 1 },
  { species: 'Elephant Ear', skin: 1 },
  { species: 'Heliconia chartacea', skin: 0 },
  { species: 'Dwarf Jamaican Heliconia', skin: 0 },
  { species: 'Torch Ginger', skin: 0 },
  { species: 'Scarlet Bromeliad', skin: 0 },
  { species: 'Philodendron verrucosum', skin: 1 },
]
const VARIANTS = 3
/**
 * How far a level may stray from the grown surface, and the smallest piece it keeps, metres, for a plant
 * as high as a man. A higher one is seen from farther off (`JunglePlant::model`'s distances grow with it).
 */
const LEVELS = [
  { off: 0.012, least: 0.0 },
  { off: 0.045, least: 0.08 },
  { off: 0.11, least: 0.28 },
]
const WRAP = 8192

/**
 * The generator's greens lean to blue; ours are lit by a blue sky, and stand beside our own. Linear.
 * The least red and the most blue keep the velvet leaves (philodendron, monstera) from turning teal in shade.
 */
const warmer = ([r, g, b]) => (g > r && g > b ? [Math.max(r * 1.25, g * 0.3), g, Math.min(b * 0.55, g * 0.22)] : [r, g, b])

const hash = (n) => {
  n = Math.imul(n ^ (n >>> 16), 0x45d9f3b)
  n = Math.imul(n ^ (n >>> 16), 0x45d9f3b)
  return ((n ^ (n >>> 16)) >>> 0) / 2 ** 32
}

/**
 * The fewest lines (rows, or columns with `across`) of a grid that leave no point of it farther than `off`
 * from the straight way between the lines on either side: the line that is farthest off comes back first.
 * A torn or lobed edge keeps its corners that way.
 */
function lines(p, g, off, across, first) {
  const [n, others] = across ? [g.cols, g.rows] : [g.rows, g.cols]
  const at = (line, o, k) => p[(g.start + (across ? o * (g.cols + 1) + line : line * (g.cols + 1) + o)) * 3 + k]
  const keep = [...new Set(first)]
  for (;;) {
    let [worst, pick, slot] = [off * off, -1, 0]
    for (let s = 1; s < keep.length; s++) {
      const [a, b] = [keep[s - 1], keep[s]]
      for (let i = a + 1; i < b; i++) {
        const t = (i - a) / (b - a)
        for (let o = 0; o <= others; o++) {
          let d = 0
          for (let k = 0; k < 3; k++) d += (at(i, o, k) - at(a, o, k) * (1 - t) - at(b, o, k) * t) ** 2
          if (d > worst) [worst, pick, slot] = [d, i, s]
        }
      }
    }
    if (pick < 0 || keep.length > n) return keep
    keep.splice(slot, 0, pick)
  }
}

/** The rows and columns a level keeps of a grid. A stalk keeps three sides. */
function fit(p, g, off) {
  const third = (k) => Math.round((g.cols * k) / 3)
  return [
    lines(p, g, off, false, [0, g.rows]),
    lines(p, g, off, true, g.wrap ? [0, third(1), third(2), g.cols] : [0, g.cols]),
  ]
}

function gridsOf(geometry) {
  const p = geometry.attributes.position.array
  const grids = []
  let start = 0
  for (let k = 0; k < geometry.lodGrids.length; k += 3) {
    const [rows, cols, flags] = geometry.lodGrids.subarray(k, k + 3)
    const end = start + (rows + 1) * (cols + 1)
    const lo = [Infinity, Infinity, Infinity]
    const hi = lo.map((v) => -v)
    for (let i = start; i < end; i++)
      for (let a = 0; a < 3; a++) {
        lo[a] = Math.min(lo[a], p[i * 3 + a])
        hi[a] = Math.max(hi[a], p[i * 3 + a])
      }
    const size = Math.hypot(...hi.map((v, a) => v - lo[a]))
    grids.push({ rows, cols, start, size, wrap: !!(flags & WRAP), id: k / 3 })
    start = end
  }
  return grids
}

/** One level: arrays of what plants.rs reads. */
function level(geometry, grids, { off, least }, height, reach, seed) {
  const { position, normal, color, uv } = geometry.attributes
  const m = { p: [], n: [], c: [], uv: [], live: [], tris: [] }
  for (const g of grids) {
    if (g.size < least) continue
    const [rows, cols] = fit(position.array, g, off)
    const [h, w] = [rows.length - 1, cols.length - 1]
    const base = m.p.length / 3
    const tint = 0.25 + 0.5 * hash(seed * 7919 + g.id)
    for (const j of rows)
      for (const i of cols) {
        const v = g.start + j * (g.cols + 1) + i
        const at = [position.getX(v), position.getY(v), position.getZ(v)]
        let n = [normal.getX(v), normal.getY(v), normal.getZ(v)]
        const flat = Math.hypot(at[0], at[2])
        if (!g.wrap) {
          // A leaf is one sheet: its normal looks up and out of the plant, and leans to the sky, for
          // the light of the whole sky comes through it.
          const outward = n[1] * 1.5 + (n[0] * at[0] + n[2] * at[2]) / Math.max(flat, 1e-3)
          if (outward < 0) n = n.map((x) => -x)
          n[1] += 0.45
        }
        const l = Math.hypot(...n) || 1
        m.p.push(...at)
        m.n.push(...n.map((x) => x / l))
        m.c.push(...warmer([color.getX(v), color.getY(v), color.getZ(v)]))
        m.uv.push(uv.getX(v), uv.getY(v))
        // Both follow the place alone, so a leaf never parts from its stalk.
        const [up, away] = [Math.min(at[1] / height, 1), Math.min(flat / reach, 1)]
        const sway = Math.min(1, 0.05 + 0.4 * Math.hypot(at[1], flat) ** 0.7 * Math.max(up, away))
        const deep = 0.75 * (1 - up) ** 1.3 * (1 - 0.7 * away)
        m.live.push(Math.min(sway, 0.8), tint, deep)
      }
    const quad = (a, b, c, d) => m.tris.push(a, b, c, a, c, d)
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        const a = base + j * (w + 1) + i
        const [b, c, d] = [a + 1, a + w + 2, a + w + 1]
        quad(a, b, c, d)
        // The back is not drawn: a sheet gets one of its own.
        if (!g.wrap) quad(a, d, c, b)
      }
  }
  return m
}

const chunks = []
const u32 = (...v) => chunks.push(Buffer.from(Uint32Array.from(v).buffer))
const f32 = (...v) => chunks.push(Buffer.from(Float32Array.from(v).buffer))
/** Numbers as bytes, one component after the other (they pack better so), low bytes before high ones. */
function planes(values, width, bytes, scale) {
  const n = values.length / width
  const b = Buffer.alloc(values.length * bytes)
  const top = 256 ** bytes - 1
  for (let k = 0; k < width; k++)
    for (let i = 0; i < n; i++) {
      const x = Math.round(Math.min(1, Math.max(0, scale(values[i * width + k], k))) * top)
      for (let y = 0; y < bytes; y++) b[(k * bytes + y) * n + i] = (x >> (8 * y)) & 255
    }
  chunks.push(b)
}

mkdirSync(out, { recursive: true })
const skins = new Set()
u32(PLANTS.length, VARIANTS, LEVELS.length)
for (const [at, { species, skin }] of PLANTS.entries()) {
  const told = []
  for (let variant = 0; variant < VARIANTS; variant++) {
    const seed = presets[species].seed + variant * 1013
    const tree = createTree({ ...presets[species], seed, resolution: 512 })
    const { geometry, material } = tree.children[1]
    if (tree.children[0].geometry.attributes.position.count) throw Error(`${species} has wood: not a plant of grids`)
    if (!skins.has(skin)) {
      skins.add(skin)
      for (const [name, map] of [['color', material.map], ['relief', material.normalMap]]) {
        const { width, height, data } = map.image
        if (width !== 512 || height !== 512 || data.length !== 512 * 512 * 4) throw Error(`${species}: an odd ${name} map`)
        writeFileSync(join(out, `skin-${skin}-${name}.rgba`), data)
      }
    }
    const p = geometry.attributes.position.array
    let [height, reach] = [0, 0]
    for (let i = 0; i < p.length; i += 3) {
      height = Math.max(height, p[i + 1])
      reach = Math.max(reach, Math.hypot(p[i], p[i + 2]))
    }
    const grids = gridsOf(geometry)
    // What stops a walker: a stalk that stands on the ground, as wide as at knee height.
    const stalk = Math.max(0, ...grids.filter((g) => g.wrap).map((g) => {
      const c = [0, 0]
      const rows = g.cols + 1
      for (let i = 0; i < g.cols; i++) for (const k of [0, 1]) c[k] += p[(g.start + i) * 3 + k * 2] / g.cols
      const r = Math.hypot(p[g.start * 3] - c[0], p[g.start * 3 + 2] - c[1])
      return p[g.start * 3 + 1] < 0.1 && g.size > 1 && rows > 3 ? r : 0
    }))
    u32(skin)
    f32(height, reach, stalk)
    const k = Math.min(2, Math.max(0.5, height / 1.8))
    for (const { off, least } of LEVELS) {
      const m = level(geometry, grids, { off: off * k, least: least * k }, height, reach, at * 100 + variant)
      const lo = [0, 1, 2].map((k) => m.p.reduce((a, v, i) => (i % 3 === k ? Math.min(a, v) : a), Infinity))
      const size = [0, 1, 2].map((k) => m.p.reduce((a, v, i) => (i % 3 === k ? Math.max(a, v - lo[k]) : a), 1e-6))
      if (m.p.length / 3 > 65535) throw Error(`${species}: too many points for 16 bits`)
      u32(m.p.length / 3, m.tris.length / 3)
      f32(...lo, ...size)
      planes(m.p, 3, 2, (v, k) => (v - lo[k]) / size[k])
      planes(m.n, 3, 1, (v) => v * 0.5 + 0.5)
      // The root: dark greens keep their steps.
      planes(m.c, 3, 1, Math.sqrt)
      planes(m.uv, 2, 2, (v) => v)
      planes(m.live, 3, 1, (v) => v)
      planes(m.tris, 1, 2, (v) => v / 65535)
      if (!variant) told.push(m.tris.length / 3)
    }
    if (!variant) told.push(`${height.toFixed(2)} m high`, `${reach.toFixed(2)} m wide`, `stalk ${stalk.toFixed(2)}`)
    tree.dispose()
  }
  console.log(species, told.join(' / '))
}
const raw = Buffer.concat(chunks)
const packed = deflateSync(raw, { level: 9 })
writeFileSync(join(out, 'jungle.bin'), packed)
console.log(`${raw.length} bytes, packed ${packed.length}`)
