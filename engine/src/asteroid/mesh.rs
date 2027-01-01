//! An asteroid's ground as triangles: a cube of it at a time.

use super::blocks::{Block, Class};
use super::shape::Ground;
use super::Asteroid;
use crate::custom_material::CustomMaterialId;
use crate::error::EngineResult;
use crate::mesh::Mesh;
use crate::pieces::{Piece, PieceCube, PieceSource};
use glam::{IVec3, Vec3};

/// Cells of ground along a cube's side.
const CELLS: usize = 32;
/// Sides of the finest cubes, metres, on a body large enough for it.
const FINEST_M: f32 = 4.0;
/// Blocks smaller than this do not stop a walker.
const LOOSE_M: f32 = 0.14;

/// What is in a box of space: the ground's surface, drawn over the box by a
/// cell on every side so that neighbours overlap, with its open edge bent
/// under.
struct Box3 {
    min: Vec3,
    cell: f32,
    cells: usize,
}

impl Box3 {
    fn corner(&self, at: [usize; 3]) -> Vec3 {
        self.min + Vec3::from_array(at.map(|i| i as f32)) * self.cell
    }
}

/// Finds the surface and lays one point into each cell it goes through.
fn surface(a: &Asteroid, b: &Box3, zero: Vec3, uv: [f32; 2], mesh: &mut Mesh) -> EngineResult<()> {
    let side = b.cells + 1;
    let index = |x: usize, y: usize, z: usize| x + side * (y + side * z);
    let mut over = vec![f32::NAN; side * side * side];
    // Blocks of cells the ground cannot be in are left out.
    const BLOCK: usize = 4;
    let half = b.cell * BLOCK as f32 * 0.5;
    for bz in 0..b.cells.div_ceil(BLOCK) {
        for by in 0..b.cells.div_ceil(BLOCK) {
            for bx in 0..b.cells.div_ceil(BLOCK) {
                let low = [bx, by, bz].map(|i| i * BLOCK);
                let middle = b.corner(low) + half;
                let far = a.shape.ground(a, middle, b.cell).over;
                if far.abs() > half * 1.732 * 2.1 + b.cell {
                    continue;
                }
                for z in low[2]..=(low[2] + BLOCK).min(b.cells) {
                    for y in low[1]..=(low[1] + BLOCK).min(b.cells) {
                        for x in low[0]..=(low[0] + BLOCK).min(b.cells) {
                            let at = index(x, y, z);
                            if over[at].is_nan() {
                                let p = b.corner([x, y, z]);
                                over[at] = a.shape.ground(a, p, b.cell).over;
                            }
                        }
                    }
                }
            }
        }
    }
    let cells = b.cells;
    let cell_at = |x: usize, y: usize, z: usize| x + cells * (y + cells * z);
    let mut points = vec![None; cells * cells * cells];
    for z in 0..cells {
        for y in 0..cells {
            for x in 0..cells {
                let mut v = [0.0f32; 8];
                for (i, v) in v.iter_mut().enumerate() {
                    *v = over[index(x + (i & 1), y + (i >> 1 & 1), z + (i >> 2))];
                }
                if v.iter().any(|v| v.is_nan()) {
                    continue;
                }
                let inside = v.iter().filter(|v| **v < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let p = b.corner([x, y, z]) + middle_of_crossings(&v) * b.cell;
                points[cell_at(x, y, z)] = Some(lay(a, p, b.cell, zero, uv, mesh)?);
            }
        }
    }
    // A square between the four cells round each edge the ground crosses.
    let mut edge_of_sheet = Vec::new();
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let here = over[index(x, y, z)];
                if here.is_nan() {
                    continue;
                }
                for axis in 0..3 {
                    let at = [x, y, z];
                    let mut next = at;
                    next[axis] += 1;
                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                    if next[axis] >= side
                        || at[u] == 0
                        || at[v] == 0
                        || at[u] >= cells
                        || at[v] >= cells
                    {
                        continue;
                    }
                    let there = over[index(next[0], next[1], next[2])];
                    if there.is_nan() || (here < 0.0) == (there < 0.0) {
                        continue;
                    }
                    let pick = |du: usize, dv: usize| {
                        let mut c = at;
                        c[u] -= du;
                        c[v] -= dv;
                        points[cell_at(c[0], c[1], c[2])]
                    };
                    let all = [pick(1, 1), pick(0, 1), pick(0, 0), pick(1, 0)];
                    let [Some(a0), Some(b0), Some(c0), Some(d0)] = all else {
                        continue;
                    };
                    let quad = if here < 0.0 {
                        [a0, b0, c0, d0]
                    } else {
                        [d0, c0, b0, a0]
                    };
                    mesh.add_triangle(quad[0], quad[1], quad[2])?;
                    mesh.add_triangle(quad[0], quad[2], quad[3])?;
                    edge_of_sheet.extend([
                        (quad[0], quad[1]),
                        (quad[1], quad[2]),
                        (quad[2], quad[3]),
                        (quad[3], quad[0]),
                    ]);
                }
            }
        }
    }
    hem(a, edge_of_sheet, b.cell, zero, uv, mesh)
}

/// The open edge of the sheet hangs down into the ground, so that no gap
/// shows beside a coarser cube.
fn hem(
    a: &Asteroid,
    edges: Vec<(crate::mesh::PointId, crate::mesh::PointId)>,
    cell: f32,
    zero: Vec3,
    uv: [f32; 2],
    mesh: &mut Mesh,
) -> EngineResult<()> {
    use crate::fast_map::{HashMap, HashSet};
    let all: HashSet<(u32, u32)> = edges.iter().map(|(p, q)| (p.index(), q.index())).collect();
    let open = edges
        .into_iter()
        .filter(|(p, q)| !all.contains(&(q.index(), p.index())));
    let mut under = HashMap::default();
    for (p, q) in open {
        let mut low = [p, q];
        for id in &mut low {
            *id = match under.get(&id.index()) {
                Some(u) => *u,
                None => {
                    let at = mesh.point(*id) + zero;
                    let n = mesh.point_normal(*id);
                    let u = lay_as(a, at - n * cell * 1.5, n, cell, zero, uv, mesh)?;
                    under.insert(id.index(), u);
                    u
                }
            };
        }
        mesh.add_triangle(q, p, low[0])?;
        mesh.add_triangle(q, low[0], low[1])?;
    }
    Ok(())
}

/// The mean of where the cell's edges meet the ground, in cells.
fn middle_of_crossings(v: &[f32; 8]) -> Vec3 {
    let corner = |i: usize| Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32);
    let (mut sum, mut n) = (Vec3::ZERO, 0.0);
    for i in 0..8 {
        for bit in [1, 2, 4] {
            let j = i | bit;
            if i & bit != 0 || (v[i] < 0.0) == (v[j] < 0.0) {
                continue;
            }
            sum += corner(i).lerp(corner(j), v[i] / (v[i] - v[j]));
            n += 1.0;
        }
    }
    sum / f32::max(n, 1.0)
}

fn lay(
    a: &Asteroid,
    p: Vec3,
    cell: f32,
    zero: Vec3,
    uv: [f32; 2],
    mesh: &mut Mesh,
) -> EngineResult<crate::mesh::PointId> {
    // The light sees detail half a cell fine.
    let n = a.shape.out(a, p, cell * 0.4, cell * 0.5);
    lay_as(a, p, n, cell, zero, uv, mesh)
}

fn lay_as(
    a: &Asteroid,
    p: Vec3,
    n: Vec3,
    cell: f32,
    zero: Vec3,
    uv: [f32; 2],
    mesh: &mut Mesh,
) -> EngineResult<crate::mesh::PointId> {
    let id = mesh.add_point(p - zero)?;
    mesh.set_point_normal(id, n)?;
    let Ground { fresh, .. } = a.shape.ground(a, p, cell);
    let lean = 1.0 - n.dot(a.up(p));
    let bare = crate::ease::smoothstep(0.12, 0.4, lean);
    let wave = f64::from(a.half_m.min_element()) * 0.3;
    let tone = crate::globe::noise::fbm(p.as_dvec3(), a.seed as u32 ^ 0xC01, wave, 9, 0.62, cell);
    mesh.set_point_color(id, a.ground_color(fresh, bare, tone))?;
    mesh.set_point_uv(id, uv)?;
    Ok(id)
}

/// How a block is told from the ground in the texture coordinates: 32 of 64.
const BLOCK_UV: f32 = 0.5;

/// Blocks no smaller than `least` metres in radius in a box.
pub(super) fn blocks_in(a: &Asteroid, min: Vec3, max: Vec3, finest: f32, least: f32) -> Vec<Block> {
    let mut all = Vec::new();
    // From cells an eighth of the finest cubes up to an eighth of the body.
    let most = a.half_m.min_element() * 0.24;
    let mut class = Class {
        cell: finest / 16.0,
        share: a.blocks,
        salt: a.seed as u32 ^ 0xB10C,
    };
    while class.cell < most {
        if class.largest() >= least {
            class.blocks(a, min, max, &mut all);
        }
        class.cell *= 2.0;
        // The larger, the fewer.
        class.share *= 0.9;
        class.salt = crate::rng::lowbias32(class.salt);
    }
    all
}

/// How fine a block of this radius is drawn on a grid of `cell` metres.
fn block_level(radius: f32, cell: f32) -> usize {
    match radius / cell {
        r if r > 12.0 => 0,
        r if r > 2.8 => 1,
        _ => 2,
    }
}

pub(super) struct AsteroidPieces {
    body: Asteroid,
    material: CustomMaterialId,
    finest: f32,
    /// How many times smaller than [`FINEST_M`], in halvings.
    halved: u32,
}

impl AsteroidPieces {
    pub fn new(body: Asteroid, material: CustomMaterialId) -> Self {
        // A small body has small cubes, or it would be one cube for good.
        let halved = (FINEST_M * 4.0 / body.shape.reach)
            .log2()
            .ceil()
            .clamp(0.0, 16.0) as u32;
        let finest = FINEST_M / (1u32 << halved) as f32;
        Self {
            body,
            material,
            finest,
            halved,
        }
    }
}

/// Which cube this is, for the material, which wants to know its place on
/// the whole body: whole numbers, in two floats that hold them exactly.
fn place_uv(cube: &PieceCube, halved: u32, block: bool) -> [f32; 2] {
    let at = cube.at.wrapping_mul(IVec3::splat(1 << cube.level)) & IVec3::splat(255);
    [
        (at.x + at.y * 256) as f32,
        at.z as f32 + halved as f32 / 64.0 + if block { BLOCK_UV } else { 0.0 },
    ]
}

impl PieceSource for AsteroidPieces {
    fn bounds(&self) -> (Vec3, Vec3) {
        let r = Vec3::splat(self.body.shape.reach);
        (-r, r)
    }

    fn finest_m(&self) -> f32 {
        self.finest
    }

    fn holds(&self, cube: &PieceCube) -> bool {
        let over = self.body.shape.smooth(cube.center());
        over.abs() * 0.5 < cube.size * 0.87 + self.body.rough_m
    }

    fn error_m(&self, cube: &PieceCube) -> f32 {
        cube.size / (CELLS as f32 * 4.0)
    }

    fn piece(&self, cube: &PieceCube) -> EngineResult<Option<Piece>> {
        let a = &self.body;
        let cell = cube.size / CELLS as f32;
        let b = Box3 {
            min: cube.min - cell,
            cell,
            cells: CELLS + 2,
        };
        let mut mesh = Mesh::new();
        surface(
            a,
            &b,
            cube.min,
            place_uv(cube, self.halved, false),
            &mut mesh,
        )?;
        // Nothing lies where there is no ground.
        if mesh.face_count() == 0 {
            return Ok(None);
        }
        let mut loose = Mesh::new();
        let uv = place_uv(cube, self.halved, true);
        let least = if cube.level == 0 { 0.0 } else { cell * 0.9 };
        for block in blocks_in(a, cube.min, cube.max(), self.finest, least) {
            let radius = block.size.max_element();
            let into = if radius < LOOSE_M {
                &mut loose
            } else {
                &mut mesh
            };
            block.build(
                &a.forms,
                block_level(radius, cell),
                cube.min,
                &a.look,
                uv,
                into,
            )?;
        }
        a.look.metal_on(&mut mesh);
        a.look.metal_on(&mut loose);
        Ok(Some(
            Piece::default()
                .with_material(mesh, self.material)
                .with_loose(loose, self.material)
                .solid(),
        ))
    }
}

/// All of it in one mesh.
pub(super) fn whole(a: &Asteroid, finest_m: f32) -> EngineResult<Mesh> {
    let reach = a.shape.reach * 0.9;
    let cells = ((reach * 2.0 / finest_m).ceil() as usize).clamp(6, 160);
    let cell = reach * 2.0 / cells as f32;
    let b = Box3 {
        min: Vec3::splat(-reach),
        cell,
        cells,
    };
    let mut mesh = Mesh::new();
    surface(a, &b, Vec3::ZERO, [0.0; 2], &mut mesh)?;
    let all = Vec3::splat(a.shape.reach);
    for block in blocks_in(a, -all, all, a.shape.reach * 0.25, cell * 1.1) {
        let level = block_level(block.size.max_element(), cell);
        block.build(
            &a.forms,
            level,
            Vec3::ZERO,
            &a.look,
            [0.0, BLOCK_UV],
            &mut mesh,
        )?;
    }
    a.look.metal_on(&mut mesh);
    Ok(mesh)
}

/// A block by itself; without a `level`, finer than any lies on a body.
pub(super) fn one_block(seed: u64, level: Option<usize>, look: &super::Look) -> EngineResult<Mesh> {
    let forms = match level {
        Some(_) => super::blocks::forms(seed),
        None => vec![super::blocks::close_form(seed)],
    };
    let level = level.unwrap_or(0);
    let mut mesh = Mesh::new();
    Block {
        at: Vec3::ZERO,
        turn: glam::Quat::IDENTITY,
        size: Vec3::ONE,
        form: 0,
        tone: 0.5,
    }
    .build(&forms, level, Vec3::ZERO, look, [0.0, BLOCK_UV], &mut mesh)?;
    look.metal_on(&mut mesh);
    Ok(mesh)
}
