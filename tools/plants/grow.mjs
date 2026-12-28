#!/usr/bin/env node
// Grow Engine's wild plants with TreeGen Studio (github.com/SamG-Coder/ProcThreeTree, MIT, v2.30.2).
//
//     git clone --branch v2.30.2 https://github.com/SamG-Coder/ProcThreeTree <folder> && npm ci --prefix <folder>
//     node tools/plants/grow.mjs <folder> <out> [name ...]
//
// Written to <out>: `wild.bin` (read by engine/src/vegetation/plants.rs, which has the layout) and the
// skins the plants wear as `skin-<n>-color.rgba` and `skin-<n>-relief.rgba` (512 x 512, for
// tools/plants/skins.py). Same version, same bytes. With names, only those kinds are grown and told about.
//
// The generator's own far levels stop at a thousand triangles, or are cards, so the three levels are made here.
// A plant is taken apart into its pieces (leaves, stalks, petals, thorns, twigs). A level draws each piece
// with the fewest points that stay within a tolerance, and when that is still more than its share of triangles
// it leaves out small pieces and widens the others of their size, so the plant keeps its colour and bulk.
import { mkdirSync, writeFileSync } from 'node:fs'
import { deflateSync } from 'node:zlib'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, out, ...only] = process.argv.slice(2)
if (!root || !out) throw Error('usage: node tools/plants/grow.mjs <ProcThreeTree folder> <out folder> [name ...]')
const load = (path) => import(pathToFileURL(join(resolve(root), path)))
const { createTree, grow, rules, presets } = await load('src/index.js')
const { MeshoptSimplifier } = await load('node_modules/three/examples/jsm/libs/meshopt_simplifier.module.js')
await MeshoptSimplifier.ready

/** The plants' own cells of the vegetation atlas, behind its 36 twigs (`PLANT_SKIN` in atlas.rs). */
const SKIN = 36
const [STREAKED, VEINED, PEAR, BARREL, GORSE, BROOM, HEATHER, BILBERRY, SAGEBRUSH, ROCKROSE, JUNIPER, LOG] =
  Array.from({ length: 12 }, (_, i) => SKIN + i)
/** Cells and bark strips that trees wear too (atlas.rs, tools/bark_sheet.py). */
const [LEATHERY, HAZEL, TUFTED, FERN] = [11, 18, 25, 28]
const [PLANE, PALM, CYPRESS, SMOOTH, OLIVE] = [3, 5, 6, 7, 10]

/**
 * In the order of `WildPlant` in plants.rs. `species`: the generator's name.
 *   `cell`: the detail map it wears.
 *   `patch: [n, r]`: so many side by side within `r` metres, for what is too small to stand alone.
 *   `size`: how much larger than grown.
 *   `share`: triangles of the near, middle and far level. Without it every piece above a size stays.
 *   `stiff`: the wind does not move it. `through`: how much light comes through its leaves. `rough`: its gloss (pictured twigs: as a tree's).
 *   `closed`: its lumps are closed, and some of them come inside out.
 *   `close`: made of loose strips, which the generator grows for a close look only.
 *   `bark`: it has wood, in this strip. `leaves`: what its twigs carry:
 *     `spray: [n, m]`: n pictured twigs (`cell`) m metres long, held out and up;
 *     `cards: true`: every leaf of the generator, in `cell`.
 *   `mat: [cell, n, m, h, colour]`: each of the patch lies on a cushion h metres high of n sprigs m metres long.
 *   `swell`: how much larger a round piece may get that stands for others at a lighter level; a long one up to twice as wide.
 */
const PLANTS = [
  { name: 'Banana', cell: STREAKED },
  { name: 'Monstera', cell: VEINED },
  { name: 'ElephantEar', species: 'Elephant Ear', cell: VEINED },
  { name: 'HangingHeliconia', species: 'Heliconia chartacea', cell: STREAKED },
  { name: 'ClawHeliconia', species: 'Dwarf Jamaican Heliconia', cell: STREAKED },
  { name: 'TorchGinger', species: 'Torch Ginger', cell: STREAKED },
  { name: 'Bromeliad', species: 'Scarlet Bromeliad', cell: STREAKED },
  { name: 'Philodendron', species: 'Philodendron verrucosum', cell: VEINED },
  { name: 'TreeFern', species: 'Tasmanian Tree Fern', bark: PALM, leaves: { cell: FERN, cards: true }, share: [6000, 1800, 420] },
  { name: 'ParrotHeliconia', species: 'Parrot Heliconia', close: true, cell: STREAKED },
  { name: 'FigTree', species: 'Moreton Bay Fig', bark: PLANE, leaves: { cell: LEATHERY, spray: [1100, 1.7] }, share: [12000, 4000, 900] },
  // The fen.
  { name: 'TussockSedge', species: 'Greater Tussock-Sedge', close: true, cell: STREAKED },
  { name: 'Cattail', species: 'Broadleaf Cattail', cell: STREAKED },
  { name: 'CottonGrass', species: 'Cotton Grass', cell: STREAKED, patch: [5, 0.45] },
  { name: 'Bogbean', close: true, cell: VEINED, patch: [4, 0.4] },
  { name: 'Sundew', species: 'Round-leaved Sundew', cell: VEINED, patch: [7, 0.3], size: 1.6 },
  { name: 'PitcherPlant', species: 'Trumpet Pitcher Plant', cell: STREAKED, closed: true },
  { name: 'Mangrove', species: 'Loop-root Mangrove', bark: OLIVE, leaves: { cell: LEATHERY, spray: [620, 1.15] }, share: [9000, 3000, 700] },
  { name: 'BogMoss', species: 'Red Bog Moss', cell: VEINED, patch: [5, 0.5], size: 1.5, stiff: true, share: [2600, 500, 60], mat: [SAGEBRUSH, 34, 0.17, 0.13, [0.62, 0.16, 0.11]] },
  // The deep wood.
  { name: 'Bluebell', species: 'English Bluebell', close: true, cell: STREAKED, patch: [5, 0.45] },
  { name: 'Foxglove', close: true, cell: VEINED, patch: [2, 0.25] },
  { name: 'Bramble', species: 'Blackberry Bramble', cell: VEINED, swell: 1.35 },
  { name: 'FlyAgaric', species: 'Fly Agaric', cell: VEINED, patch: [3, 0.32], stiff: true, through: 0, rough: 0.5 },
  { name: 'Morel', species: 'Common Morel', cell: VEINED, patch: [4, 0.3], stiff: true, through: 0, rough: 0.8 },
  { name: 'HollowLog', species: 'Hollow Log', cell: LOG, stiff: true, through: 0, rough: 0.9 },
  { name: 'Hazel', species: 'Common Hazel', bark: SMOOTH, leaves: { cell: HAZEL, spray: [300, 0.75] } },
  { name: 'CushionMoss', species: 'Cushion Moss', cell: VEINED, closed: true, patch: [5, 0.42], size: 1.8, stiff: true, share: [1600, 200, 20], mat: [SAGEBRUSH, 40, 0.13, 0.17, [0.4, 0.58, 0.1]] },
  // The warm coast.
  { name: 'Lavender', species: 'English Lavender', cell: STREAKED, patch: [2, 0.3] },
  { name: 'Poppy', species: 'Common Poppy', close: true, cell: VEINED, patch: [4, 0.42] },
  { name: 'Rockrose', species: 'Sage-leaved Rockrose', bark: SMOOTH, leaves: { cell: ROCKROSE, spray: [150, 0.42] } },
  { name: 'Broom', species: 'Common Broom', bark: SMOOTH, leaves: { cell: BROOM, spray: [170, 0.85] } },
  { name: 'FeatherGrass', species: 'Mexican Feather Grass', close: true, cell: STREAKED },
  { name: 'Gorse', species: 'Western Gorse', bark: SMOOTH, leaves: { cell: GORSE, spray: [190, 0.42] }, size: 1.5 },
  { name: 'Dandelion', cell: VEINED, patch: [4, 0.4] },
  { name: 'Thistle', species: 'Spear Thistle', cell: VEINED, share: [5400, 2800, 480], swell: 1.2 },
  // Red crags and steppe.
  { name: 'PricklyPear', species: 'Prickly Pear', cell: PEAR, stiff: true, through: 0, rough: 0.6 },
  { name: 'Agave', species: 'Blue Agave', cell: STREAKED, stiff: true, through: 0.15, rough: 0.6 },
  { name: 'Spinifex', species: 'Hard Spinifex', close: true, cell: STREAKED },
  { name: 'Sagebrush', species: 'Big Sagebrush', bark: CYPRESS, leaves: { cell: SAGEBRUSH, spray: [240, 0.5] }, size: 0.8 },
  { name: 'BarrelCactus', species: 'Golden Barrel Cactus', cell: BARREL, stiff: true, through: 0, rough: 0.7 },
  { name: 'JoshuaTree', species: 'Joshua Tree', bark: PALM, leaves: { cell: TUFTED, spray: [520, 0.75] }, share: [8000, 2400, 560] },
  { name: 'DragonTree', species: "Dragon's Blood Tree", bark: PLANE, leaves: { cell: TUFTED, spray: [1300, 0.95] }, share: [12000, 3600, 900] },
  { name: 'Aloe', species: 'Aloe Vera', cell: STREAKED, patch: [2, 0.4], stiff: true, through: 0.2 },
  // The heights.
  { name: 'Edelweiss', close: true, cell: VEINED, patch: [5, 0.3], size: 1.3 },
  { name: 'Juniper', species: 'Common Juniper', bark: CYPRESS, leaves: { cell: JUNIPER, spray: [260, 0.55] }, size: 0.55 },
  { name: 'Bilberry', bark: SMOOTH, leaves: { cell: BILBERRY, spray: [130, 0.3] }, size: 1.1 },
  { name: 'Saxifrage', species: 'Purple Saxifrage', cell: VEINED, patch: [6, 0.36], size: 2, mat: [SAGEBRUSH, 24, 0.14, 0.08, [0.3, 0.42, 0.16]] },
  { name: 'Heather', species: 'Common Heather', bark: CYPRESS, leaves: { cell: HEATHER, spray: [150, 0.32] }, size: 1.1 },
  { name: 'Crowberry', species: 'Black Crowberry', cell: VEINED, patch: [3, 0.4], size: 1.4, share: [2600, 500, 90], swell: 1.3, mat: [SAGEBRUSH, 44, 0.24, 0.16, [0.2, 0.3, 0.05]] },
  { name: 'Gentian', species: 'Pannonian Gentian', close: true, cell: VEINED, patch: [2, 0.25] },
  { name: 'MountainAvens', species: 'Mountain Avens', cell: VEINED, patch: [6, 0.35], size: 1.3 },
]
/** Whose picture each skin is. The sprays among the cells are pictures of their own (tools/plants/skins.py). */
const WORN = { [STREAKED]: 'Banana', [VEINED]: 'Monstera', [PEAR]: 'PricklyPear', [BARREL]: 'BarrelCactus', [LOG]: 'HollowLog' }
/** The first eight, the jungle's, cost what they do and have three variants, the others two. */
const FREE = 8
/** What each of the others may cost at its three levels, unless it says so itself. */
const SHARE = [5200, 1200, 260]
/**
 * How far a level may stray from the grown surface, and the smallest piece it keeps, metres, for a plant
 * as high as a man. A higher one is seen from farther off (`WildPlant`'s model's distances grow with it).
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

/** The pieces of a geometry of grids: each a grid of points, with its size. */
function gridsOf(geometry, wood) {
  const p = geometry.attributes.position.array
  const grids = []
  let start = 0
  for (let k = 0; k < geometry.lodGrids.length; k += 3) {
    const [rows, cols, flags] = geometry.lodGrids.subarray(k, k + 3)
    const end = start + (rows + 1) * (cols + 1)
    const g = { rows, cols, start, wrap: wood || !!(flags & WRAP), id: k / 3 }
    if (rows && cols) grids.push({ ...g, size: extent(p, start, end) })
    start = end
  }
  return grids
}

function extent(p, start, end) {
  const lo = [Infinity, Infinity, Infinity]
  const hi = lo.map((v) => -v)
  for (let i = start; i < end; i++)
    for (let a = 0; a < 3; a++) {
      lo[a] = Math.min(lo[a], p[i * 3 + a])
      hi[a] = Math.max(hi[a], p[i * 3 + a])
    }
  return Math.hypot(...hi.map((v, a) => v - lo[a]))
}

const point = ({ position, normal, color, uv }, v) => ({
  p: [position.getX(v), position.getY(v), position.getZ(v)],
  n: [normal.getX(v), normal.getY(v), normal.getZ(v)],
  c: [color.getX(v), color.getY(v), color.getZ(v)],
  uv: [uv.getX(v), uv.getY(v)],
})

/** A grid as a level draws it: `points`, `tris` (seen from their front), `sheet` (it needs a back). */
function drawnGrid(geometry, g, off) {
  const [rows, cols] = fit(geometry.attributes.position.array, g, off)
  const w = cols.length
  const points = rows.flatMap((j) => cols.map((i) => point(geometry.attributes, g.start + j * (g.cols + 1) + i)))
  const tris = []
  for (let j = 0; j < rows.length - 1; j++)
    for (let i = 0; i < w - 1; i++) {
      const a = j * w + i
      tris.push([a, a + 1, a + w + 1], [a, a + w + 1, a + w])
    }
  return { points, tris, sheet: !g.wrap, id: g.id, rows, cols }
}

/** The loose strips of a close-up plant: every set of points that hang together. */
function stripsOf(geometry) {
  const { position } = geometry.attributes
  const [n, index] = [position.count, geometry.index.array]
  const up = Int32Array.from({ length: n }, (_, i) => i)
  const top = (i) => {
    while (up[i] !== i) i = up[i] = up[up[i]]
    return i
  }
  for (let t = 0; t < index.length; t += 3) for (const k of [1, 2]) up[top(index[t + k])] = top(index[t])
  const strips = new Map()
  const at = new Int32Array(n)
  for (let i = 0; i < n; i++) {
    const s = strips.get(top(i)) ?? strips.set(top(i), { points: [], index: [], id: strips.size }).get(top(i))
    at[i] = s.points.push(point(geometry.attributes, i)) - 1
  }
  for (let t = 0; t < index.length; t += 3)
    strips.get(top(index[t])).index.push(at[index[t]], at[index[t + 1]], at[index[t + 2]])
  for (const s of strips.values()) {
    // A stalk's sides look every way, a leaf's one way.
    const mean = [0, 1, 2].map((k) => s.points.reduce((a, q) => a + q.n[k], 0) / s.points.length)
    s.sheet = Math.hypot(...mean) > 0.35
  }
  return [...strips.values()].filter((s) => s.index.length)
}

/** A strip as a level draws it. A thin one would fold up into nothing: it keeps half of its face at least. */
function drawnStrip(s, off) {
  const flat = Float32Array.from(s.points.flatMap((q) => q.p))
  const whole = Uint32Array.from(s.index)
  const wide = (index) => {
    let sum = 0
    for (let t = 0; t < index.length; t += 3) {
      const [a, b, c] = [0, 1, 2].map((k) => s.points[index[t + k]].p)
      sum += Math.hypot(...cross(sub(b, a), sub(c, a)))
    }
    return sum
  }
  let index = whole
  for (let at = off; at > off / 100; at /= 2) {
    const [less] = MeshoptSimplifier.simplify(whole, flat, 3, 0, at, ['ErrorAbsolute'])
    if (wide(less) < 0.5 * wide(whole)) continue
    index = less
    break
  }
  const kept = [...new Set(index)]
  const at = new Map(kept.map((v, i) => [v, i]))
  const tris = []
  for (let t = 0; t < index.length; t += 3) tris.push([0, 1, 2].map((k) => at.get(index[t + k])))
  return { points: kept.map((v) => s.points[v]), tris, sheet: s.sheet, id: s.id }
}

const sub = (a, b) => a.map((x, k) => x - b[k])
const add = (a, b, s = 1) => a.map((x, k) => x + b[k] * s)
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const unit = (a) => {
  const l = Math.hypot(...a) || 1
  return a.map((x) => x / l)
}
const face = (piece, [a, b, c]) => {
  const [p, q, r] = [a, b, c].map((i) => piece.points[i].p)
  return cross(sub(q, p), sub(r, p))
}
const area = (piece) => piece.tris.reduce((sum, t) => sum + Math.hypot(...face(piece, t)) / 2, 0)

/** The piece's triangles turned to look where its normals do. */
function turned(piece) {
  let way = 0
  for (const t of piece.tris) way += dot(face(piece, t), piece.points[t[0]].n)
  if (way < 0) piece.tris = piece.tris.map(([a, b, c]) => [a, c, b])
  return piece
}

/** Is every edge of the piece walked as often one way as the other? Then it encloses room. */
function shut(piece) {
  const spot = (i) => piece.points[i].p.map((x) => Math.round(x * 1e4)).join()
  const walked = new Map()
  for (const t of piece.tris) {
    const [a, b, c] = t.map(spot)
    for (const [from, to] of [[a, b], [b, c], [c, a]]) {
      if (from === to) continue
      const [edge, way] = from < to ? [`${from} ${to}`, 1] : [`${to} ${from}`, -1]
      walked.set(edge, (walked.get(edge) ?? 0) + way)
    }
  }
  return [...walked.values()].every((n) => n === 0)
}

/**
 * A closed piece that the generator made inside out, light and all, turned round: one would look into it.
 * Where it is quite shut the room inside tells, for a ring as well as for a lump.
 */
function outside(piece) {
  const mid = piece.points.reduce((a, q) => add(a, q.p, 1 / piece.points.length), [0, 0, 0])
  const looks = piece.tris.map((t) => dot(face(piece, t), sub(piece.points[t[0]].p, mid)))
  const [out, all] = looks.reduce(([a, b], v) => [a + v, b + Math.abs(v)], [0, 0])
  if (piece.sheet || !(out < -(shut(piece) ? 0.02 : 0.6) * all)) return piece
  const points = piece.points.map((q) => ({ ...q, n: q.n.map((x) => -x) }))
  return { ...piece, points, tris: piece.tris.map(([a, b, c]) => [a, c, b]) }
}

/** The piece made to cover `more` times its area: a long one gets wider, any other larger. */
function widened(piece, more, swell = 2.6) {
  const n = piece.points.length
  const mid = piece.points.reduce((a, q) => add(a, q.p, 1 / n), [0, 0, 0])
  let axis = unit(sub(piece.points[n - 1].p, piece.points[0].p))
  for (let turn = 0; turn < 8; turn++) {
    let next = [0, 0, 0]
    for (const q of piece.points) next = add(next, sub(q.p, mid), dot(sub(q.p, mid), axis))
    if (Math.hypot(...next) > 1e-12) axis = unit(next)
  }
  let [along, across] = [0, 0]
  for (const q of piece.points) {
    const d = sub(q.p, mid)
    const a = dot(d, axis)
    along = Math.max(along, Math.abs(a))
    across = Math.max(across, Math.hypot(...add(d, axis, -a)))
  }
  const long = along > 3.5 * across
  const [l, w] = long ? [1, Math.min(more, 5, 2 * swell)] : [Math.min(Math.sqrt(more), swell), Math.min(Math.sqrt(more), swell)]
  const points = piece.points.map((q) => {
    const d = sub(q.p, mid)
    const a = dot(d, axis)
    return { ...q, p: add(add(mid, axis, a * l), add(d, axis, -a), w) }
  })
  return { ...piece, points }
}

/**
 * The pieces a level has triangles for. The larger a piece the surer it stays; each that stays stands for
 * those like it that go. The same pieces go first at every level.
 */
function thinned(pieces, share, seed, swell) {
  const cost = (q) => q.tris.length * (q.sheet ? 2 : 1)
  const spent = pieces.reduce((sum, q) => sum + cost(q), 0)
  if (spent <= share) return pieces
  const sizes = pieces.map((q) => Math.sqrt(area(q)) + 1e-6)
  const stays = (at) => sizes.map((s) => Math.min(1, s * at))
  let [lo, hi] = [0, 1 / Math.min(...sizes)]
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2
    const sum = stays(mid).reduce((a, k, j) => a + k * cost(pieces[j]), 0)
    if (sum > share) hi = mid
    else lo = mid
  }
  const keep = stays(lo)
  return pieces.flatMap((q, j) => (hash(seed * 31 + q.id * 7 + 3) < keep[j] ? [keep[j] < 0.97 ? widened(q, 1 / keep[j], swell) : q] : []))
}

/** A low cushion of sprigs round the middle, under what the generator drew of a plant that is all tiny leaves. */
function cushion([, n, long, high, colour], round, step, seed) {
  const some = Math.max(5, Math.round(n * [1, 0.45, 0.16][step]))
  const grown = Math.sqrt(n / some)
  return Array.from({ length: some }, (_, i) => {
    const r = [1, 2, 3, 4].map((k) => hash(seed * 211 + i * 13 + k) - 0.5)
    const [far, way] = [Math.sqrt((i + 0.4) / some), i * 2.39996 + r[0]]
    const out = [Math.cos(way) * far, 0, Math.sin(way) * far]
    const axis = unit(add(add(out, [0, 0.55, 0], 1), r, 0.7))
    const side = unit(cross(axis, unit([r[3], 0.2 + r[0], r[1]])))
    const size = long * grown * (1 + 0.6 * r[3])
    const foot = add([out[0] * round, high * (1 - far * far), out[2] * round], axis, -size * 0.45)
    foot[1] = Math.max(foot[1], -0.03)
    const n = unit([out[0] * 0.8, 1 - 0.4 * far, out[2] * 0.8])
    const tint = 0.25 + 0.5 * (r[1] + 0.5)
    return [[-0.5, 0], [0.5, 0], [0.5, 1], [-0.5, 1]].map(([a, b]) => ({
      p: add(add(foot, side, a * size), axis, b * size),
      n,
      c: colour,
      uv: [0.506 + 0.988 * a, 0.994 - 0.988 * b],
      live: [0, tint, 0.5 * (1 - b) + 0.25 * far],
    }))
  })
}

/** Points as plants.rs reads them, sorted by the cell they wear. */
class Level {
  parts = new Map()
  part(cell) {
    return this.parts.get(cell) ?? this.parts.set(cell, { p: [], n: [], c: [], uv: [], live: [], tris: [] }).get(cell)
  }
  put(cell, points, tris, sheet) {
    const m = this.part(cell)
    const base = m.p.length / 3
    for (const q of points) for (const k of ['p', 'n', 'c', 'uv', 'live']) m[k].push(...q[k])
    for (const [a, b, c] of tris) {
      m.tris.push(base + a, base + b, base + c)
      // The back is not drawn: a sheet gets one of its own.
      if (sheet) m.tris.push(base + a, base + c, base + b)
    }
  }
  get triangles() {
    return [...this.parts.values()].reduce((a, m) => a + m.tris.length / 3, 0)
  }
}

/** One plant of the generator: its pieces, how high and wide it is and what stops a walker. */
class Grown {
  constructor(plant, seed) {
    const species = plant.species ?? plant.name
    if (!presets[species] && !rules({ species }).asset) throw Error(`the generator knows no ${species}`)
    const recipe = plant.close
      ? rules({ species, seed, detail: 'closeup' })
      : rules({ species, seed, detail: 'balanced' })
    const { wood, foliage } = grow(recipe)
    Object.assign(this, { plant, wood, foliage })
    const size = plant.size ?? 1
    for (const g of [wood, foliage]) if (size !== 1) g.attributes.position.array.forEach((v, i, all) => (all[i] = v * size))
    let [height, reach] = [0, 0]
    for (const { array: p } of [wood.attributes.position, foliage.attributes.position])
      for (let i = 0; i < p.length; i += 3) {
        height = Math.max(height, p[i + 1])
        reach = Math.max(reach, Math.hypot(p[i], p[i + 2]))
      }
    Object.assign(this, { height, reach })
    if (!plant.bark && wood.attributes.position.count) throw Error(`${species} has wood: name its bark`)
    if (plant.bark) this.twigs = gridsOf(wood, true)
    if (plant.leaves) this.leaves = stripsOf(foliage)
    else if (plant.close) this.strips = stripsOf(foliage)
    else this.grids = gridsOf(foliage)
    this.stalk = this.stalkOf()
  }

  /** What stops a walker: a stalk that stands on the ground, as wide as at knee height. */
  stalkOf() {
    const p = (this.twigs ? this.wood : this.foliage).attributes.position.array
    return Math.max(0, ...(this.twigs ?? this.grids ?? []).filter((g) => g.wrap).map((g) => {
      const c = [0, 0]
      for (let i = 0; i < g.cols; i++) for (const k of [0, 1]) c[k] += p[(g.start + i) * 3 + k * 2] / g.cols
      const r = Math.hypot(p[g.start * 3] - c[0], p[g.start * 3 + 2] - c[1])
      return p[g.start * 3 + 1] < 0.1 && g.size > 1 && g.cols + 1 > 3 ? r : 0
    }))
  }

  /** How a point moves, its tint and how deep it lies: the first two follow the place alone, so no leaf parts from its stalk. */
  live(at, tint) {
    const flat = Math.hypot(at[0], at[2])
    const [up, away] = [Math.min(Math.max(at[1], 0) / this.height, 1), Math.min(flat / this.reach, 1)]
    const sway = Math.min(1, 0.05 + 0.4 * Math.hypot(at[1], flat) ** 0.7 * Math.max(up, away))
    return [this.plant.stiff ? 0 : Math.min(sway, 0.8), tint, 0.75 * (1 - up) ** 1.3 * (1 - 0.7 * away)]
  }

  /** The pieces of a plant without wood as one level draws them. */
  pieces({ off, least }) {
    const all = this.grids
      ? this.grids.filter((g) => g.size >= least).map((g) => drawnGrid(this.foliage, g, off))
      : this.strips.map((s) => drawnStrip(s, off))
    return all.map((q) => (q.points.some((v) => v.uv[0] > 1.001) ? wrapped(q) : q)).map(turned)
      .map((q) => (this.plant.closed ? outside(q) : q))
  }

  /** A piece's points with light and life. */
  finished(piece, seed) {
    const tint = 0.25 + 0.5 * hash(seed * 7919 + piece.id)
    return piece.points.map((q) => {
      let n = q.n
      if (piece.sheet) {
        // A leaf is one sheet: its normal looks up and out of the plant, and leans to the sky, for
        // the light of the whole sky comes through it.
        const flat = Math.hypot(q.p[0], q.p[2])
        if (n[1] * 1.5 + (n[0] * q.p[0] + n[2] * q.p[2]) / Math.max(flat, 1e-3) < 0) n = n.map((x) => -x)
        n = [n[0], n[1] + 0.45, n[2]]
      }
      return { p: q.p, n: unit(n), c: q.raw ? q.c : warmer(q.c), uv: q.uv, live: this.live(q.p, tint) }
    })
  }

  /** The wood of a level: the trunk, then the thickest and longest twigs, as many as its share holds. */
  addWood(level, { off }, share) {
    let left = share
    const p = this.wood.attributes.position.array
    for (const g of [...this.twigs].sort((a, b) => b.size - a.size)) {
      const piece = turned(drawnGrid(this.wood, g, off))
      left -= piece.tris.length
      if (left < 0 && level.triangles) break
      const w = piece.cols.length
      const at = (j) => p.subarray((g.start + piece.rows[j] * (g.cols + 1)) * 3)
      const ring = (j) => [0, 1, 2].map((k) => {
        let sum = 0
        for (let i = 0; i < g.cols; i++) sum += at(j)[i * 3 + k] / g.cols
        return sum
      })
      const r = Math.hypot(...sub([...at(0).subarray(0, 3)], ring(0)))
      const wraps = Math.max(1, Math.round((2 * Math.PI * r) / 0.55))
      const wide = (2 * Math.PI * Math.max(r, 0.02)) / wraps
      let v = hash(g.id + 5)
      piece.points.forEach((q, i) => {
        const [j, k] = [Math.floor(i / w), i % w]
        if (!k && j) v += Math.hypot(...sub(ring(j), ring(j - 1))) / (wide * 4)
        q.uv = [(piece.cols[k] / g.cols) * wraps, v]
        q.c = [1, 1, 1]
        q.live = this.live(q.p, 0)
        q.n = unit(q.n)
      })
      level.put(1000 + this.plant.bark, piece.points, piece.tris, false)
    }
  }

  /** The middle and the reach of the crown, for the light on its leaves. */
  crown() {
    if (this.round) return this.round
    const at = this.leaves.map((s) => s.points[1].p)
    const lo = [0, 1, 2].map((k) => at.reduce((a, p) => Math.min(a, p[k]), Infinity))
    const hi = [0, 1, 2].map((k) => at.reduce((a, p) => Math.max(a, p[k]), -Infinity))
    return (this.round = { mid: lo.map((v, k) => (v + hi[k]) / 2), half: lo.map((v, k) => Math.max((hi[k] - v) / 2, 1e-3)) })
  }

  /** A picture held at `foot`: lit as a part of the crown, its foot deeper in it than its tips. */
  card(level, cell, foot, axis, side, long, wide, tint) {
    const { mid, half } = this.crown()
    const heart = add(foot, axis, long / 2)
    const out = heart.map((v, k) => (v - mid[k]) / half[k])
    const round = unit(add(out.map((v, k) => v / half[k]).map((v) => v * Math.max(...half)), [0, 0.45, 0]))
    let plate = unit(cross(axis, side))
    if (dot(plate, round) < 0) plate = plate.map((x) => -x)
    const deep = 0.6 * Math.max(0, 1 - Math.hypot(...out)) ** 0.8
    const points = [[-0.5, 0], [0.5, 0], [0.5, 1], [-0.5, 1]].map(([a, b]) => {
      const p = add(add(foot, side, a * wide), axis, b * long)
      const n = add(add(add(round.map((x) => x * 0.78), plate, 0.22), side, a * 0.7), axis, (b - 0.5) * 0.7)
      const [sway, , low] = this.live(p, tint)
      const u = tint > 0.5 ? 0.5 - a : 0.5 + a
      return { p, n: unit(n), c: [1, 1, 1], uv: [0.006 + 0.988 * u, 0.994 - 0.988 * b], live: [sway, tint, Math.min(1, Math.max(deep, low * 0.8) + 0.4 * (1 - b))] }
    })
    level.put(cell, points, [[0, 1, 2], [0, 2, 3]], true)
  }

  addLeaves(level, step, share, seed) {
    const { cell, spray } = this.plant.leaves
    const by = (s) => hash(seed * 131 + s.id * 17 + 1)
    if (spray) {
      const [n, long] = spray
      const some = Math.min(n * [1, 0.42, 0.13][step], share / 4)
      const grown = (n / some) ** 0.42
      const { mid } = this.crown()
      for (const s of [...this.leaves].sort((a, b) => by(a) - by(b)).slice(0, Math.round(some))) {
        const p = s.points[1].p
        const r = [1, 2, 3, 4].map((k) => hash(seed * 577 + s.id * 29 + k) - 0.5)
        const low = this.height < 3
        const out = unit([p[0] - mid[0], low ? Math.max(p[1] * 0.5, 0) : p[1] - mid[1], p[2] - mid[2]])
        const axis = unit(add(add(out, [0, low ? 0.75 : 0.35, 0]), r, 0.8))
        const side = unit(cross(axis, unit([r[3], r[0], r[1]])))
        const size = long * grown * (1 + 0.5 * r[3])
        const foot = add(p, axis, -size * 0.62)
        foot[1] = Math.max(foot[1], -0.04)
        this.card(level, cell, foot, axis, side, size, size, 0.5 + r[0])
      }
      return
    }
    // Six points: three across the leaf's foot, three across its tip.
    const kept = Math.min(this.leaves.length, share / 4)
    const more = this.leaves.length / kept
    for (const s of [...this.leaves].sort((a, b) => by(a) - by(b)).slice(0, Math.round(kept))) {
      const [a, , b, c, , d] = s.points.map((q) => q.p)
      const [foot, tip] = [add(a, b).map((x) => x / 2), add(c, d).map((x) => x / 2)]
      const [axis, side] = [sub(tip, foot), sub(b, a)]
      const [long, wide] = [Math.hypot(...axis), Math.hypot(...side)]
      const tint = 0.25 + 0.5 * hash(seed + s.id * 13)
      this.card(level, cell, foot, unit(axis), unit(side), long * more ** 0.35, wide * more ** 0.65, tint)
    }
  }
}

/** A pad whose picture goes round it more than once wears it once: cells of the atlas do not repeat. */
function wrapped(piece) {
  const u = piece.points.map((q) => q.uv[0])
  const [lo, hi] = [Math.min(...u), Math.max(...u)]
  return { ...piece, points: piece.points.map((q) => ({ ...q, uv: [0.02 + (0.96 * (q.uv[0] - lo)) / (hi - lo), q.uv[1]] })) }
}

/** The copies of a patch: where, how turned and how large. The first plant of each seed stands in the middle. */
function copies([n, r], seed) {
  return Array.from({ length: n }, (_, i) => {
    const far = n > 1 ? r * Math.sqrt((i + 0.3) / n) : 0
    const way = i * 2.39996 + hash(seed + i) * 0.8
    return { x: Math.cos(way) * far, z: Math.sin(way) * far, yaw: hash(seed * 3 + i) * 6.2832 * (n > 1), size: n > 1 ? 0.75 + 0.4 * hash(seed * 5 + i) : 1 }
  })
}

function moved(points, { x, z, yaw, size }) {
  const [s, c] = [Math.sin(yaw), Math.cos(yaw)]
  const turn = ([a, b, d]) => [a * c + d * s, b, d * c - a * s]
  return points.map((q) => {
    const p = turn(q.p).map((v) => v * size)
    return { ...q, p: [p[0] + x, p[1], p[2] + z], n: turn(q.n) }
  })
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
/** The least and the span of each component. */
function span(values, width) {
  const [lo, hi] = [Array(width).fill(Infinity), Array(width).fill(-Infinity)]
  values.forEach((v, i) => {
    lo[i % width] = Math.min(lo[i % width], v)
    hi[i % width] = Math.max(hi[i % width], v)
  })
  return [lo, hi.map((v, k) => Math.max(v - lo[k], 1e-6))]
}

function write(level, name) {
  u32(level.parts.size)
  for (const [cell, m] of level.parts) {
    if (m.p.length / 3 > 65535) throw Error(`${name}: too many points for 16 bits`)
    const [lo, size] = span(m.p, 3)
    const [from, wide] = cell >= 1000 ? span(m.uv, 2) : [[0, 0], [1, 1]]
    u32(cell, m.p.length / 3, m.tris.length / 3)
    f32(...lo, ...size, ...from, ...wide)
    planes(m.p, 3, 2, (v, k) => (v - lo[k]) / size[k])
    planes(m.n, 3, 1, (v) => v * 0.5 + 0.5)
    // The root: dark greens keep their steps.
    planes(m.c, 3, 1, Math.sqrt)
    planes(m.uv, 2, 2, (v, k) => (v - from[k]) / wide[k])
    planes(m.live, 3, 1, (v) => v)
    planes(m.tris, 1, 2, (v) => v / 65535)
  }
}

function writeSkins() {
  for (const [cell, name] of Object.entries(WORN)) {
    const species = PLANTS.find((p) => p.name === name).species ?? name
    const tree = createTree(rules({ species, resolution: 512, detail: 'balanced' }))
    const { map, normalMap } = tree.children[1].material
    for (const [kind, { image }] of [['color', map], ['relief', normalMap]]) {
      const { width, height, data } = image
      if (width !== 512 || height !== 512 || data.length !== 512 * 512 * 4) throw Error(`${species}: an odd ${kind} map`)
      writeFileSync(join(out, `skin-${cell - SKIN}-${kind}.rgba`), data)
    }
    tree.dispose()
  }
}

mkdirSync(out, { recursive: true })
if (!only.length) writeSkins()
u32(only.length || PLANTS.length, LEVELS.length)
for (const [at, plant] of PLANTS.entries()) {
  if (only.length && !only.includes(plant.name)) continue
  const told = []
  const first = presets[plant.species ?? plant.name]?.seed ?? 1 + at * 97
  const variants = at < FREE ? 3 : 2
  u32(variants)
  for (let variant = 0; variant < variants; variant++) {
    const patch = copies(plant.patch ?? [1, 0], at * 100 + variant)
    // Two plants of each patch differ; the rest are the same turned.
    const grown = Array.from({ length: Math.min(patch.length, 2) }, (_, i) => new Grown(plant, first + (variant + i * 5) * 1013))
    const height = Math.max(...grown.map((g) => g.height))
    const reach = Math.max(...grown.map((g) => g.reach)) + (plant.patch?.[1] ?? 0)
    f32(height, reach, grown[0].stalk, plant.through ?? 0.7, plant.rough ?? (plant.leaves ? 0.78 : 0.55))
    const k = at < FREE || plant.bark ? Math.min(2, Math.max(0.5, height / 1.8)) : Math.min(2, Math.max(0.12, height / 1.8))
    LEVELS.forEach(({ off, least }, step) => {
      const share = at < FREE ? Infinity : (plant.share ?? SHARE)[step]
      const allowed = { off: off * k, least: at < FREE ? least * k : 0 }
      const level = new Level()
      if (plant.leaves) {
        // Twigs keep to a third: what is left over goes to the leaves.
        grown[0].addWood(level, allowed, share * 0.5)
        grown[0].addLeaves(level, step, share - level.triangles, at * 100 + variant)
      } else {
        const pieces = grown.map((g) => g.pieces(allowed))
        patch.forEach((copy, i) => {
          const g = grown[i % grown.length]
          const seed = at * 100 + variant + i * 1000
          for (const q of thinned(pieces[i % grown.length], share / patch.length, seed, plant.swell))
            level.put(plant.cell, moved(g.finished(q, seed), copy), q.tris, q.sheet)
          if (plant.mat)
            for (const card of cushion(plant.mat, g.reach, step, seed)) level.put(plant.mat[0], moved(card, copy), [[0, 1, 2], [0, 2, 3]], true)
        })
      }
      write(level, plant.name)
      if (!variant) told.push(level.triangles)
    })
    if (!variant) told.push(`${height.toFixed(2)} m high`, `${reach.toFixed(2)} m wide`, `stalk ${grown[0].stalk.toFixed(2)}`)
  }
  console.log(plant.name, told.join(' / '))
}
const raw = Buffer.concat(chunks)
const packed = deflateSync(raw, { level: 9 })
if (!only.length) writeFileSync(join(out, 'wild.bin'), packed)
console.log(`${raw.length} bytes, packed ${packed.length}`)
