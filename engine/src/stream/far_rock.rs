//! Sparse rock above the ordinary far terrain. A topmost height would seal
//! the arch. Only rectangles reported by the generator get a volume scan.
use super::{StreamSettings, WorldGenerator, MAX_CARVED};
use crate::fast_map::HashMap;
use crate::marching_cubes::{triangulate_cell, CornerValues};
use crate::voxel_terrain::{FarTileKey, FarTileMesh};
use glam::{Vec2, Vec3};

const N: usize = 16;
// The last surface-net vertex can sit a cell inside the near block.
// Continue the same solid past a tile edge, with one more sample for normals.
const LAP: usize = 2;
const W: usize = N + 2 * LAP + 3;
const MAX_PATCHES: usize = 64;
const MAX_VERTICES: usize = 96_000;

struct Patch {
    origin: Vec2,
    peak: f32,
}

/// Split only occupied branches. All levels normally land on the same
/// outer-voxel lattice, even with the reduced horizon height grid.
fn collect(
    gen: &dyn WorldGenerator,
    origin: Vec2,
    size: f32,
    depth: u8,
    patches: &mut Vec<Patch>,
) -> bool {
    let Some(peak) = gen
        .solid_above(origin, origin + Vec2::splat(size))
        .filter(|y| y.is_finite())
    else {
        return true;
    };
    if depth == 0 {
        patches.push(Patch { origin, peak });
        return patches.len() <= MAX_PATCHES;
    }
    let half = size * 0.5;
    [Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE]
        .into_iter()
        .all(|off| collect(gen, origin + off * half, half, depth - 1, patches))
}

pub(super) fn append(
    gen: &dyn WorldGenerator,
    settings: &StreamSettings,
    key: FarTileKey,
    mesh: &mut FarTileMesh,
) {
    let size = settings.block_size() * (1u32 << key.level) as f32;
    let origin = Vec2::new(mesh.origin.x, mesh.origin.z);
    let mut patches = Vec::new();
    let mut rock = Rock::default();
    // Bound broad or very fragmented generators. Retry the whole tile at
    // half resolution rather than leaving a half-built cliff.
    for depth in (0..=key.level + 1).rev() {
        patches.clear();
        if !collect(gen, origin, size, depth, &mut patches) {
            continue;
        }
        if patches.is_empty() {
            return;
        }
        let step = size / (N * (1 << depth)) as f32;
        rock.vertices.clear();
        rock.indices.clear();
        if patches.iter().all(|p| p.scan(gen, mesh, step, &mut rock)) {
            // What the generator raised over its land is bare rock; the
            // ground of a round place is its land.
            let round = gen.round_ground();
            let at = mesh.origin;
            let exposed = |p: Vec3| match round {
                Some(round) if !super::round_land::sample(round, at + p).1 => 0.0,
                _ => f32::from(crate::volume::MATERIAL_EXPOSED),
            };
            let base = mesh.vertex_count() as u32;
            for (p, normal) in rock.vertices {
                mesh.push_vertex(p, normal, exposed(p));
            }
            mesh.indices
                .extend(rock.indices.into_iter().map(|i| i + base));
            return;
        }
    }
}

/// Mutate only via Rock::layer while a tile is being built.
#[derive(Default)]
struct Rock {
    vertices: Vec<(Vec3, Vec3)>,
    indices: Vec<u32>,
}

impl Patch {
    fn scan(
        &self,
        gen: &dyn WorldGenerator,
        mesh: &FarTileMesh,
        step: f32,
        rock: &mut Rock,
    ) -> bool {
        let mut ground = [0.; W * W];
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let [x0, z0, x1, z1] = mesh.footprint;
        let range = |a: f32, b: f32, o: f32| {
            let from = if o < a + step * 0.5 { 0 } else { LAP };
            let to = if o + (N as f32 + 0.5) * step > b {
                N + 2 * LAP
            } else {
                N + LAP
            };
            from..to
        };
        let xs = range(x0, x1, self.origin.x);
        let zs = range(z0, z1, self.origin.y);
        let active = |i: usize| {
            let (x, z) = (i % W, i / W);
            x >= xs.start && x <= xs.end + 2 && z >= zs.start && z <= zs.end + 2
        };
        let at = |i: usize| {
            self.origin
                + (Vec2::new((i % W) as f32, (i / W) as f32) - Vec2::splat((LAP + 1) as f32)) * step
        };
        for (i, h) in ground.iter_mut().enumerate() {
            if !active(i) {
                continue;
            }
            let p = at(i);
            *h = gen.height(p.x, p.y);
            if !h.is_finite() {
                *h = 0.;
            }
            lo = lo.min(*h);
            hi = hi.max(*h);
        }
        // The base mesh already covers the ground. Extend a pier through
        // the sunken far surface without drawing another sheet of ground.
        let bottom = lo.min(mesh.min.y).max(lo - MAX_CARVED);
        let start = (bottom / step).floor() - 1.;
        let end = (self.peak.min(hi + MAX_CARVED) / step).ceil() + 1.;
        let rows = (end - start).max(0.) as usize;
        if rows > 640 {
            return false;
        }
        let fill = |row: &mut [f32; W * W], layer: f32| {
            for (i, d) in row.iter_mut().enumerate() {
                if !active(i) {
                    continue;
                }
                let xz = at(i);
                let h = ground[i];
                let p = Vec3::new(xz.x, (layer * step).max(h + 0.125 * step), xz.y);
                let sample = gen.density(p, h);
                *d = if sample.is_finite() && sample != 0. {
                    sample
                } else {
                    -1e-6
                };
            }
        };
        let mut slices = [[0.; W * W]; 4];
        for (i, slice) in slices.iter_mut().enumerate().take(3) {
            fill(slice, start + i as f32 - 1.);
        }
        let mut ids = HashMap::default();
        for row in 0..rows {
            let y = start + row as f32;
            fill(&mut slices[3], y + 2.);
            let origin = Vec3::new(self.origin.x, y * step, self.origin.y) - mesh.origin;
            rock.layer(origin, step, &slices, &mut ids, [&xs, &zs]);
            if rock.vertices.len() > MAX_VERTICES {
                return false;
            }
            slices.rotate_left(1);
        }
        true
    }
}

impl Rock {
    fn layer(
        &mut self,
        origin: Vec3,
        step: f32,
        slices: &[[f32; W * W]; 4],
        ids: &mut HashMap<[i32; 3], u32>,
        [xs, zs]: [&std::ops::Range<usize>; 2],
    ) {
        let gradient = |j: usize, k: usize| {
            let d = &slices[k];
            Vec3::new(
                d[j - 1] - d[j + 1],
                slices[k - 1][j] - slices[k + 1][j],
                d[j - W] - d[j + W],
            )
        };
        for z in zs.clone() {
            for x in xs.clone() {
                let i = (z + 1) * W + x + 1;
                let [_, a, b, _] = slices;
                let c = [
                    a[i],
                    a[i + 1],
                    a[i + 1 + W],
                    a[i + W],
                    b[i],
                    b[i + 1],
                    b[i + 1 + W],
                    b[i + W],
                ];
                if c.iter().all(|v| *v < 0.) || c.iter().all(|v| *v > 0.) {
                    continue;
                }
                let cell =
                    origin + Vec3::new(x as f32 - LAP as f32, 0., z as f32 - LAP as f32) * step;
                for tri in triangulate_cell(CornerValues(c), cell, step) {
                    let indices = tri.map(|p| {
                        let key = ((p - origin.with_y(0.)) * (4096. / step))
                            .round()
                            .as_ivec3()
                            .to_array();
                        *ids.entry(key).or_insert_with(|| {
                            let t = ((p - cell) / step).clamp(Vec3::ZERO, Vec3::ONE);
                            let side = |k| {
                                let line = |j| gradient(j, k).lerp(gradient(j + 1, k), t.x);
                                line(i).lerp(line(i + W), t.z)
                            };
                            let normal = side(1).lerp(side(2), t.y).normalize_or(Vec3::Y);
                            let id = self.vertices.len() as u32;
                            // Tuck the overlap inside the neighbouring
                            // mesh. Keep its actual boundary unchanged.
                            let local = (p - origin) / step;
                            let outside = (-local.x)
                                .max(-local.z)
                                .max(local.x.max(local.z) - N as f32)
                                .max(0.);
                            self.vertices
                                .push((p - normal * (outside * 0.26 * step), normal));
                            id
                        })
                    });
                    let [a, b, c] = indices;
                    if a != b && b != c && c != a {
                        self.indices.extend_from_slice(&indices);
                    }
                }
            }
        }
    }
}
