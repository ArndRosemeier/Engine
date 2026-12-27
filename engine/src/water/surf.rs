//! Surf: what a wave does between open water and dry sand.
//!
//! The simulation works on cells of a metre, far too coarse for a wave that
//! breaks, so the surf is drawn from a model of its own over the still sea:
//!
//! - A *shore field* is worked out once for a window, on the worker that
//!   builds it: the seconds a wave takes from each place to the beach (it
//!   travels at √(g·h), so crests bend round to lie along the shore), the
//!   depth of the bed, and how open the coast lies to the sea. Harbours,
//!   creeks and lakes stay calm by themselves.
//! - Every wave has a number. Its number gives it a height, a wavering
//!   crest line and higher and lower stretches, so no two are alike and
//!   the same wave is the same everywhere, for the card and for a swimmer.
//! - Coming in it slows, rises and narrows, its front steepens, the crest is
//!   thrown forward, and it tumbles on as a wall of whitewater that leaves
//!   lace behind. Its water runs up the sand in tongues and drains back.
//!
//! `surf.wgsl` is the twin of the formulas here.

use super::sim::{Water, G};
use crate::ease::smoothstep;
use crate::rng::{hash2i, unit_of_u32};
use glam::Vec2;
use rayon::prelude::*;

/// Waves that roll in and break on every open beach ([`super::Sea::with_surf`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surf {
    /// Typical crest to trough in open water, metres. A set has a taller wave.
    pub height: f32,
    /// Seconds between waves.
    pub period: f32,
}

impl Default for Surf {
    /// A lively beach with an occasional head-high set.
    fn default() -> Self {
        Self {
            height: 0.8,
            period: 7.0,
        }
    }
}

/// The formulas on the card.
pub(crate) const SURF_WGSL: &str = include_str!("surf.wgsl");

/// Depth from which open-water waves start to feel the bed (m).
const DEEP_M: f32 = 5.0;
/// Cells along a side of a patch the renderer draws finely near the eye.
pub(crate) const PATCH_CELLS: u32 = 8;
/// A patch holds sea that surf runs over.
pub(crate) const PATCH_SEA: u8 = 1;
/// A patch holds sand that surf runs up.
pub(crate) const PATCH_SAND: u8 = 2;
/// How far out the coast is looked at to tell a beach from a harbour (m).
const FETCH_M: f32 = 640.0;

/// Cells of the simulation along a side of the field's cells.
const CELLS_PER_NODE: u32 = 2;

/// See the module: one value per 2 m of the window.
pub(crate) struct SurfField {
    pub origin: Vec2,
    pub step: f32,
    pub nx: u32,
    pub nz: u32,
    /// Seconds to the beach, still depth (m, negative on land), openness, and
    /// the depth again without the unevenness of a few metres (the lie of
    /// the beach, which a sheet of water on it follows).
    pub nodes: Vec<[f32; 4]>,
    /// Per patch (row by row): `PATCH_SEA`, `PATCH_SAND`.
    pub patches: Vec<u8>,
    pub patches_x: u32,
    /// Changes with every field made.
    pub rev: u64,
}

/// The shore at one place.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Shore {
    pub tau: f32,
    pub depth: f32,
    pub open: f32,
}

impl SurfField {
    /// The field over `water`'s region. `land(x, z)` is the height of the
    /// ground outside it (`None`: it goes on as it is at the edge).
    pub fn build(
        water: &Water,
        level: f32,
        land: Option<&(dyn Fn(f32, f32) -> f32 + Sync)>,
    ) -> Self {
        let region = *water.region();
        let (nx, nz) = (
            region.cells_x.div_ceil(CELLS_PER_NODE).max(1),
            region.cells_z.div_ceil(CELLS_PER_NODE).max(1),
        );
        let step = region.cell_size * CELLS_PER_NODE as f32;
        let columns: Vec<f32> = crate::parallel::shared_out(|| {
            (0..region.column_count())
                .into_par_iter()
                .map(|c| column_depth(water, c, level))
                .collect()
        });
        let column = |x: u32, z: u32| {
            let (x, z) = (x.min(region.cells_x - 1), z.min(region.cells_z - 1));
            columns[(z * region.cells_x + x) as usize]
        };
        let depth: Vec<f32> = crate::parallel::shared_out(|| {
            (0..nx * nz)
                .into_par_iter()
                .map(|i| {
                    let (x, z) = (i % nx * CELLS_PER_NODE, i / nx * CELLS_PER_NODE);
                    (0..4)
                        .map(|k| column(x + k % 2, z + k / 2).clamp(-8.0, 60.0))
                        .sum::<f32>()
                        / 4.0
                })
                .collect()
        });
        let tau = travel_times(&depth, nx as usize, nz as usize, step);
        let outside = |x: f32, z: f32| -> f32 {
            let (lo, hi) = (region.min_xz, region.max_xz());
            if let Some(land) = land {
                if x < lo.x || z < lo.y || x > hi.x || z > hi.y {
                    return level - land(x, z);
                }
            }
            let q = (Vec2::new(x, z) - lo) / region.cell_size;
            column(q.x.max(0.0) as u32, q.y.max(0.0) as u32)
        };
        let open = openness(region.min_xz, region.max_xz(), nx, nz, step, &outside);
        let lie = blurred(&depth, nx as usize, nz as usize, 6, |_| true);
        let nodes: Vec<[f32; 4]> = (0..(nx * nz) as usize)
            .map(|i| [tau[i], depth[i], open[i], lie[i]])
            .collect();
        let (patches_x, patches_z) = (region.cells_x / PATCH_CELLS, region.cells_z / PATCH_CELLS);
        let mut field = Self {
            origin: region.min_xz,
            step,
            nx,
            nz,
            nodes,
            patches: Vec::new(),
            patches_x,
            rev: super::sim::next_rev(),
        };
        field.patches = (0..patches_x * patches_z)
            .map(|p| field.patch_kind(p % patches_x, p / patches_x))
            .collect();
        field
    }

    fn patch_kind(&self, px: u32, pz: u32) -> u8 {
        let n = PATCH_CELLS / CELLS_PER_NODE;
        let (mut lo, mut hi, mut open) = (f32::MAX, f32::MIN, 0.0f32);
        // One node more all round: the curve through the nodes reaches there.
        for z in (pz * n).saturating_sub(1)..=(pz * n + n).min(self.nz - 1) {
            for x in (px * n).saturating_sub(1)..=(px * n + n).min(self.nx - 1) {
                let [_, h, o, _] = self.nodes[(z * self.nx + x) as usize];
                (lo, hi, open) = (lo.min(h), hi.max(h), open.max(o));
            }
        }
        if open < 0.03 {
            return 0;
        }
        let mut kind = 0;
        if hi > -0.4 && lo < 7.0 {
            kind |= PATCH_SEA;
        }
        if hi > -1.3 && lo < 0.25 {
            kind |= PATCH_SAND;
        }
        kind
    }

    /// The shore at `p`: the smooth curve through the nodes the card draws.
    pub fn at(&self, p: Vec2) -> Shore {
        let extent = Vec2::new(self.nx as f32, self.nz as f32) * self.step;
        let local = p - self.origin;
        let edge = local.min(extent - local).min_element();
        if edge <= 0.0 {
            return Shore::default();
        }
        let q = local / self.step - 0.5;
        let i = (q + 0.5).floor();
        let d = q - i;
        let weights = |d: f32| {
            [
                0.5 * (0.5 - d) * (0.5 - d),
                0.75 - d * d,
                0.5 * (0.5 + d) * (0.5 + d),
            ]
        };
        let (wx, wz) = (weights(d.x), weights(d.y));
        let mut v = [0.0f32; 3];
        for (z, wz) in wz.iter().enumerate() {
            for (x, wx) in wx.iter().enumerate() {
                let at =
                    |c: f32, k: usize, n: u32| (c as i32 + k as i32 - 1).clamp(0, n as i32 - 1);
                let node = self.nodes
                    [(at(i.y, z, self.nz) * self.nx as i32 + at(i.x, x, self.nx)) as usize];
                for (v, s) in v.iter_mut().zip(node) {
                    *v += s * wx * wz;
                }
            }
        }
        Shore {
            tau: v[0],
            depth: v[1],
            open: v[2] * smoothstep(0.0, 24.0, edge),
        }
    }
}

/// The cell of column `c` that holds the sea's surface, or lies open above it.
fn sea_cell(water: &Water, c: usize, level: f32) -> Option<usize> {
    (water.col_start[c] as usize..water.col_start[c + 1] as usize)
        .rev()
        .take_while(|&i| water.ceil[i] > level)
        .last()
}

/// Still water over column `c`'s bed (m); minus the ground's height on land.
fn column_depth(water: &Water, c: usize, level: f32) -> f32 {
    sea_cell(water, c, level).map_or(-8.0, |i| level - water.floor[i])
}

/// [`sea_cell`] of every column, `u32::MAX` for none.
pub(crate) fn sea_cells(water: &Water, level: f32) -> Vec<u32> {
    crate::parallel::shared_out(|| {
        (0..water.region().column_count())
            .into_par_iter()
            .map(|c| sea_cell(water, c, level).map_or(u32::MAX, |i| i as u32))
            .collect()
    })
}

/// Seconds a wave takes from each node to the nearest beach, by a front that
/// spreads out from the shore at √(g·h).
fn travel_times(depth: &[f32], nx: usize, nz: usize, step: f32) -> Vec<f32> {
    const NEVER: f32 = 1.0e9;
    // Waves average the bed over their own length: small holes and bars do
    // not bend a crest.
    let soft = blurred(depth, nx, nz, 3, |_| true);
    let at = |x: usize, z: usize| depth[z * nx + x];
    let mut tau = vec![NEVER; nx * nz];
    let mut fixed = vec![false; nx * nz];
    for z in 0..nz {
        for x in 0..nx {
            let i = z * nx + x;
            let h = depth[i];
            if h <= 0.0 {
                tau[i] = 0.0;
                fixed[i] = true;
                continue;
            }
            let (x0, x1) = (x.saturating_sub(1), (x + 1).min(nx - 1));
            let (z0, z1) = (z.saturating_sub(1), (z + 1).min(nz - 1));
            if at(x0, z).min(at(x1, z)).min(at(x, z0)).min(at(x, z1)) <= 0.0 {
                // Beside the shore: up an even slope from here to dry land.
                let run = Vec2::new(at(x1, z) - at(x0, z), at(x, z1) - at(x, z0)) / (2.0 * step);
                let slope = run.length().max(0.02);
                let along = 2.0 * (h / G).sqrt() / slope;
                tau[i] = along.min(1.5 * step / (G * (0.5 * h).max(0.1)).sqrt());
                fixed[i] = true;
            }
        }
    }
    for sweep in 0..12 {
        for a in 0..nz {
            let z = if sweep & 1 == 0 { a } else { nz - 1 - a };
            for b in 0..nx {
                let x = if sweep & 2 == 0 { b } else { nx - 1 - b };
                let i = z * nx + x;
                if fixed[i] {
                    continue;
                }
                let along = |lo: Option<usize>, hi: Option<usize>| {
                    lo.map_or(NEVER, |i| tau[i])
                        .min(hi.map_or(NEVER, |i| tau[i]))
                };
                let u = along((x > 0).then(|| i - 1), (x + 1 < nx).then(|| i + 1));
                let v = along((z > 0).then(|| i - nx), (z + 1 < nz).then(|| i + nx));
                let cost = step / (G * soft[i].max(0.12)).sqrt();
                let t = if (u - v).abs() >= cost {
                    u.min(v) + cost
                } else {
                    0.5 * (u + v + (2.0 * cost * cost - (u - v) * (u - v)).sqrt())
                };
                tau[i] = tau[i].min(t);
            }
        }
    }
    for t in &mut tau {
        *t = t.min(600.0);
    }
    // Crest lines straighten with the distance from the shore.
    let near = blurred(&tau, nx, nz, 2, |i| depth[i] > 0.0);
    let far = blurred(&near, nx, nz, 12, |i| depth[i] > 0.0);
    (0..nx * nz)
        .map(|i| {
            let share = smoothstep(0.3, 2.5, depth[i]);
            near[i] + (far[i] - near[i]) * share
        })
        .collect()
}

/// `values` averaged with their neighbours `times` over, among the nodes that
/// `belong`.
fn blurred(
    values: &[f32],
    nx: usize,
    nz: usize,
    times: usize,
    belong: impl Fn(usize) -> bool + Sync,
) -> Vec<f32> {
    let mut now = values.to_vec();
    for _ in 0..times {
        let old = now;
        now = crate::parallel::shared_out(|| {
            (0..nx * nz)
                .into_par_iter()
                .with_min_len(4096)
                .map(|i| {
                    if !belong(i) {
                        return old[i];
                    }
                    let (x, z) = (i % nx, i / nx);
                    let (mut sum, mut count) = (0.0, 0.0);
                    for z in z.saturating_sub(1)..=(z + 1).min(nz - 1) {
                        for x in x.saturating_sub(1)..=(x + 1).min(nx - 1) {
                            let j = z * nx + x;
                            if belong(j) {
                                sum += old[j];
                                count += 1.0;
                            }
                        }
                    }
                    sum / count
                })
                .collect()
        });
    }
    now
}

/// How open each node lies to the sea, 0..1: how far one can sail from it in
/// each direction before land stops one. A straight beach has half the
/// compass open, a harbour next to nothing.
fn openness(
    lo: Vec2,
    hi: Vec2,
    nx: u32,
    nz: u32,
    step: f32,
    depth: &(dyn Fn(f32, f32) -> f32 + Sync),
) -> Vec<f32> {
    const COARSE_M: f32 = 32.0;
    const NODE_M: f32 = 16.0;
    const DIRECTIONS: usize = 16;
    let from = lo - Vec2::splat(FETCH_M + COARSE_M);
    let side =
        |a: f32, b: f32| ((b - a + 2.0 * (FETCH_M + COARSE_M)) / COARSE_M).ceil() as usize + 1;
    let (wide, long) = (side(lo.x, hi.x), side(lo.y, hi.y));
    let chart: Vec<f32> = crate::parallel::shared_out(|| {
        (0..wide * long)
            .into_par_iter()
            .map(|i| {
                let p = from + Vec2::new((i % wide) as f32, (i / wide) as f32) * COARSE_M;
                // The shallowest of four soundings: a narrow mouth lets no swell
                // in, wherever it lies between them.
                [(-8.0, -8.0), (8.0, -8.0), (-8.0, 8.0), (8.0, 8.0)]
                    .map(|(x, z)| depth(p.x + x, p.y + z))
                    .into_iter()
                    .fold(6.0, f32::min)
                    .max(-6.0)
            })
            .collect()
    });
    let bilinear = |grid: &[f32], w: usize, l: usize, q: Vec2| {
        let q = q.clamp(Vec2::ZERO, Vec2::new(w as f32 - 1.001, l as f32 - 1.001));
        let (x, z) = (q.x as usize, q.y as usize);
        let f = q.fract();
        let at = |x: usize, z: usize| grid[z.min(l - 1) * w + x.min(w - 1)];
        let near = at(x, z) + (at(x + 1, z) - at(x, z)) * f.x;
        let far = at(x, z + 1) + (at(x + 1, z + 1) - at(x, z + 1)) * f.x;
        near + (far - near) * f.y
    };
    let (gx, gz) = (
        ((hi.x - lo.x) / NODE_M).ceil() as usize + 1,
        ((hi.y - lo.y) / NODE_M).ceil() as usize + 1,
    );
    let coarse: Vec<f32> = crate::parallel::shared_out(|| {
        (0..gx * gz)
            .into_par_iter()
            .map(|i| {
                let p = lo + Vec2::new((i % gx) as f32, (i / gx) as f32) * NODE_M;
                let sum: f32 = (0..DIRECTIONS)
                    .map(|d| {
                        let angle = d as f32 / DIRECTIONS as f32 * std::f32::consts::TAU;
                        let dir = Vec2::from_angle(angle);
                        let mut far = 0.75 * COARSE_M;
                        while far < FETCH_M {
                            let q = (p + dir * far - from) / COARSE_M;
                            if bilinear(&chart, wide, long, q) <= 0.0 {
                                break;
                            }
                            far += 0.25 * COARSE_M;
                        }
                        let sail = (far / FETCH_M).min(1.0);
                        sail * sail
                    })
                    .sum();
                // Even a sound between islands sends its beaches a small surf.
                ((sum / DIRECTIONS as f32 - 0.015) / 0.15)
                    .clamp(0.0, 1.0)
                    .sqrt()
            })
            .collect()
    });
    (0..nx * nz)
        .map(|i| {
            let p = Vec2::new((i % nx) as f32 + 0.5, (i / nx) as f32 + 0.5) * step / NODE_M;
            bilinear(&coarse, gx, gz, p)
        })
        .collect()
}

fn noise(p: Vec2, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let (fx, fz) = (crate::ease::ease(f.x), crate::ease::ease(f.y));
    let (x, z) = (i.x as i32, i.y as i32);
    let at = |x: i32, z: i32| unit_of_u32(hash2i(seed, x, z));
    let near = at(x, z) + (at(x + 1, z) - at(x, z)) * fx;
    let far = at(x, z + 1) + (at(x + 1, z + 1) - at(x, z + 1)) * fx;
    near + (far - near) * fz
}

fn sech2(x: f32) -> f32 {
    1.0 / x.abs().min(12.0).cosh().powi(2)
}

fn late(p: Vec2, n: i32) -> f32 {
    let seed = (n as u32).wrapping_mul(7);
    (noise(p / 41.0, seed) - 0.5) * 0.17 + (noise(p / 9.0, seed.wrapping_add(1)) - 0.5) * 0.045
}

// One tall crest in each seven. Leave room on either side for its shoulders.
// The whole coast shares its number, so it travels intact around a headland.
// Keep this private to size. Its shader twin is checked on the card below.
fn set_height(n: i32) -> f32 {
    let group = n.div_euclid(7);
    let peak = 1 + (5.0 * unit_of_u32(hash2i(981, group, 0))) as i32;
    let roll = unit_of_u32(hash2i(977, n, 0));
    match (n.rem_euclid(7) - peak).abs() {
        0 => 1.76 + 0.4 * roll,
        1 => 1.02 + 0.3 * roll,
        _ => 0.72 + 0.43 * roll,
    }
}

fn size(p: Vec2, n: i32) -> f32 {
    let seed = (n as u32).wrapping_mul(7);
    let broad = 0.62 + 0.76 * noise(p / 33.0, seed.wrapping_add(2));
    let gaps = 0.76 + 0.48 * noise(p / 10.5, seed.wrapping_add(5));
    let height = set_height(n);
    // Keep the gaps, but don't let a lucky stretch double an already tall wave.
    let variation = 1.0 - 0.5 * smoothstep(1.3, 1.75, height);
    height * (1.0 + (broad * gaps - 1.0) * variation)
}

/// How far the water between two waves lies below the still level (m), for
/// waves `free` high over `h` metres: the mean of what they sink it by.
fn between(free: f32, h: f32) -> f32 {
    0.13 * free.min(0.6 * h + 0.05)
}

/// The surf's surface above the still level at `p`, `t` seconds on the sea's
/// clock (`surf_wave` in `surf.wgsl`), for waves `height` high in open water.
pub(crate) fn wave_height(p: Vec2, shore: Shore, t: f32, height: f32, period: f32) -> f32 {
    let tall = height * shore.open;
    if tall <= 0.001 || shore.depth < -1.5 {
        return 0.0;
    }
    let mix = |a: f32, b: f32, f: f32| a + (b - a) * f;
    let phi = (t + shore.tau) / period;
    let turn = (phi + 0.5).floor();
    let n = turn as i32;
    let s = phi - turn + late(p, n);
    let h = shore.depth.max(0.0);
    let shoal = (DEEP_M / shore.depth.clamp(0.3, 40.0)).powf(0.25);
    let scale = size(p, n);
    let free = tall * scale * shoal;
    let ratio = free / h.max(0.05);
    let broken = smoothstep(0.62, 1.0, ratio);
    // Keep some of the larger crest in the broken surge. The extra lift
    // vanishes with depth before it reaches the sand.
    let surge = 0.5 + 0.18 * smoothstep(1.3, 2.0, scale);
    let bore = free.min(surge * h + 0.1 * smoothstep(-0.25, 0.1, shore.depth));
    let high = mix(free.min(0.9 * h + 0.02), bore, broken);
    let c = (G * (h + 0.5 * high + 0.05)).sqrt();
    let round =
        (h * (1.3333 * h.max(0.05) / high.max(0.05)).sqrt() / (c * period)).clamp(0.02, 0.17);
    let steep = smoothstep(0.3, 0.62, ratio);
    let front = mix(
        round * (1.0 - 0.6 * steep),
        ((0.45 * high + 0.1) / (c * period)).clamp(0.004, 0.17),
        broken,
    );
    let back = mix(round * (1.0 + 0.4 * steep), 0.13, broken);
    let width = if s < 0.0 { front } else { back };
    let away = smoothstep(0.24, 0.38, s.abs());
    let profile = sech2(s / width) * (1.0 - away);
    // A wave sinks the water round it by what it lifts itself; where the
    // next one takes over, both have sunk it by the same.
    let sunk = mix(0.8 * high * (front + back), between(tall * shoal, h), away);
    high * profile - sunk
}

/// How much of the open sea's directional swell is left over a shore.
pub(crate) fn deep_share(shore: Shore) -> f32 {
    let deep = smoothstep(3.0, 9.0, shore.depth);
    1.0 + (deep - 1.0) * (shore.open * 4.0).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::water::{HeightMapTerrain, WaterRegion};

    const HEIGHT: f32 = 0.8;
    const PERIOD: f32 = 7.0;

    /// Sea to the west, a beach of 1 in 12 at x = 0 that runs north and
    /// south, and a basin dug into the land behind it with a narrow mouth.
    fn ground(x: f32, z: f32) -> f32 {
        let beach = (x / 12.0).clamp(-8.0, 3.0);
        let basin = x > 0.0 && (20.0..60.0).contains(&x) && (z - 64.0).abs() < 30.0;
        let mouth = (-8.0..=20.0).contains(&x) && (z - 64.0).abs() < 5.0;
        if basin || mouth {
            -3.0
        } else {
            beach
        }
    }

    fn field() -> SurfField {
        let region = WaterRegion::new(
            Vec2::new(-64.0, 0.0),
            Vec2::new(64.0, 256.0),
            1.0,
            -10.0,
            12.0,
        );
        let water = Water::new(region, &HeightMapTerrain(ground));
        SurfField::build(&water, 0.0, Some(&ground))
    }

    #[test]
    fn a_set_has_one_high_crest_and_room_for_both_shoulders() {
        let mut places = [false; 7];
        for group in -50..50 {
            let heights = std::array::from_fn::<_, 7, _>(|i| set_height(7 * group + i as i32));
            let peak = heights.iter().position(|&h| h > 1.7).unwrap();
            assert!((1..=5).contains(&peak));
            places[peak] = true;
            for (i, height) in heights.iter().enumerate() {
                let expected = match i.abs_diff(peak) {
                    0 => 1.76..=2.16,
                    1 => 1.02..=1.32,
                    _ => 0.72..=1.15,
                };
                assert!(expected.contains(height), "{heights:?}");
            }
        }
        assert!(places[1..6].iter().all(|&used| used));
        // The schedule is private to size on both sides. Surface, far foam,
        // swash and swimmers must never schedule their own set.
        assert_eq!(SURF_WGSL.matches("surf_set_height(").count(), 2);
        assert!(SURF_WGSL.contains("let height = surf_set_height(n);"));
    }

    #[test]
    fn no_wave_stands_higher_than_its_water_lets_it() {
        for step in 0..600 {
            let depth = step as f32 * 0.01 - 0.5;
            for k in 0..24 {
                let shore = Shore {
                    tau: 4.0,
                    depth,
                    open: 1.0,
                };
                let p = Vec2::new(k as f32 * 5.3, 11.0);
                let y = wave_height(p, shore, k as f32 * 0.31, HEIGHT, PERIOD);
                assert!(y.is_finite());
                assert!(y <= 0.9 * depth.max(0.0) + 0.13, "{y} m over {depth} m");
                assert!(y > -0.7 * HEIGHT, "a hollow of {y} m over {depth} m");
            }
        }
        let calm = Shore {
            tau: 4.0,
            depth: 1.0,
            open: 0.0,
        };
        assert_eq!(wave_height(Vec2::ZERO, calm, 1.0, HEIGHT, PERIOD), 0.0);
    }

    #[test]
    fn one_wave_hands_over_to_the_next_without_a_jump() {
        let p = Vec2::new(3.0, 40.0);
        for depth in [0.3f32, 0.9, 1.6, 3.0] {
            let shore = Shore {
                tau: 5.0,
                depth,
                open: 1.0,
            };
            let at = |i: i32| wave_height(p, shore, i as f32 * 0.002, HEIGHT, PERIOD);
            for i in 0..4000 {
                let jump = (at(i + 1) - at(i)).abs();
                assert!(jump < 0.06, "{jump} m in 2 ms over {depth} m");
            }
        }
    }

    /// The level of the water between two waves is the same for both. A step
    /// there of a few centimetres was a sharp edge along the whole trough,
    /// which glittered under a low sun.
    #[test]
    fn two_waves_agree_on_the_water_between_them() {
        for k in 0..400 {
            let p = Vec2::new((k % 20) as f32 * 7.7, (k / 20) as f32 * 13.1);
            let shore = Shore {
                tau: 5.0,
                depth: (k % 13) as f32 * 0.35 - 0.1,
                open: 1.0,
            };
            // Half a period after its crest a wave gives way to the next.
            let over = (k % 9) as f32 * PERIOD + 0.5 * PERIOD - shore.tau;
            let at = |t: f32| wave_height(p, shore, t, HEIGHT, PERIOD);
            let step = (at(over + 1e-4) - at(over - 1e-4)).abs();
            assert!(step < 1e-3, "{step} m over {} m", shore.depth);
        }
    }

    #[test]
    #[ignore = "full"]
    fn waves_run_for_an_open_beach_and_leave_a_basin_calm() {
        let field = field();
        let far = field.at(Vec2::new(-50.0, 200.0));
        let near = field.at(Vec2::new(-15.0, 200.0));
        assert!(
            far.tau > near.tau + 3.0,
            "{} s, then {} s",
            far.tau,
            near.tau
        );
        assert!((near.depth - 1.25).abs() < 0.1);
        assert!(near.open > 0.9, "a straight beach is open: {}", near.open);
        let basin = field.at(Vec2::new(40.0, 64.0));
        assert!(basin.depth > 2.0 && basin.open < 0.2, "{basin:?}");
        // The sea and the sand of the beach are drawn finely, the hill is not.
        let kind = |x: f32, z: f32| {
            let p = ((Vec2::new(x, z) - field.origin) / PATCH_CELLS as f32).as_uvec2();
            field.patches[(p.y * field.patches_x + p.x) as usize]
        };
        assert_eq!(kind(-20.0, 200.0), PATCH_SEA);
        assert_eq!(kind(-1.0, 200.0), PATCH_SEA | PATCH_SAND);
        assert_eq!(kind(44.0, 200.0), 0);
    }

    const POINTS: usize = 4096;

    /// Runs WGSL with the surf's formulas over points on the card. `body`
    /// reads and answers in `points[id.x]`; `wp.surf` is the surf of `HEIGHT`
    /// and `PERIOD` over `field`.
    fn on_card(field: &SurfField, points: &[[f32; 4]], body: &str) -> Vec<[f32; 4]> {
        use wgpu::util::DeviceExt;
        assert_eq!(points.len(), POINTS);
        let code = format!(
            "struct Wp {{ surf: vec4<f32>, surf_grid: vec4<f32> }};
            @group(0) @binding(0) var<uniform> wp: Wp;
            @group(0) @binding(1) var surf_tex: texture_2d<f32>;
            @group(0) @binding(2) var<storage, read_write> points: array<vec4<f32>>;
            {SURF_WGSL}
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
                let p = points[id.x];
                // (Every body reads the field, or its binding is left out.)
                let shore = shore_at(p.xy);
                {body}
            }}"
        );
        let instance = wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("device");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(code.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let wp = [
            HEIGHT,
            PERIOD,
            field.step,
            1.0,
            field.origin.x,
            field.origin.y,
            0.0,
            0.0,
        ];
        let buffer = |bytes: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage,
            })
        };
        let uniform = buffer(bytemuck::cast_slice(&wp), wgpu::BufferUsages::UNIFORM);
        let inout = buffer(
            bytemuck::cast_slice(points),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let texture = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: field.nx,
                    height: field.nz,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&field.nodes),
        );
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &texture.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: inout.as_entire_binding(),
                },
            ],
        });
        let back = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: inout.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((POINTS / 64) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&inout, 0, &back, 0, inout.size());
        queue.submit([encoder.finish()]);
        back.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("mapped"));
        let _ = device.poll(wgpu::PollType::Wait);
        let answers = bytemuck::cast_slice(&back.slice(..).get_mapped_range()).to_vec();
        answers
    }

    /// Points strewn over a part of the field, at any time (z).
    fn strewn(lo: Vec2, hi: Vec2) -> Vec<[f32; 4]> {
        (0..POINTS)
            .map(|i| {
                let unit = |k| unit_of_u32(hash2i(k, i as i32, 5));
                let p = lo + (hi - lo) * Vec2::new(unit(1), unit(2));
                [p.x, p.y, unit(3) * 900.0, 0.0]
            })
            .collect()
    }

    #[test]
    #[ignore = "full"]
    fn a_tall_breakers_wake_survives_the_handover() {
        let field = field();
        let points = strewn(Vec2::new(-24.0, 100.0), Vec2::new(-14.0, 190.0));
        let samples = on_card(
            &field,
            &points,
            "let n = i32(id.x) - 2048;
            let t = (f32(n) + 0.5) * wp.surf.y - shore.tau;
            let a = surf_wave(p.xy, shore, t - 0.001, wp.surf.x);
            let b = surf_wave(p.xy, shore, t + 0.001, wp.surf.x);
            let drift = surf_drift(p.xy, surf_run(shore), p.z);
            let next = surf_drift(p.xy, surf_run(shore), p.z + 1.0 / 60.0);
            points[id.x] = vec4<f32>(surf_size(p.xy, n), a.trail, b.trail, distance(drift, next));",
        );
        let mut tall = (0.0, 0);
        let mut ordinary = (0.0, 0);
        let mut moving = 0;
        for (i, [height, before, after, drift]) in samples.into_iter().enumerate() {
            let n = i as i32 - 2048;
            let p = Vec2::new(points[i][0], points[i][1]);
            let expected = size(p, n);
            assert!(
                (height - expected).abs() < 0.0001,
                "{n} at {p:?}: {height} vs {expected}"
            );
            assert!(
                (before - after).abs() < 0.001,
                "wake jumped {before} -> {after}"
            );
            assert!(drift < 0.02);
            moving += usize::from(drift > 0.001);
            let sample = if set_height(n) > 1.7 {
                &mut tall
            } else {
                &mut ordinary
            };
            sample.0 += before;
            sample.1 += 1;
        }
        assert!(moving > POINTS / 3);
        assert!(
            tall.0 / tall.1 as f32 > ordinary.0 / ordinary.1 as f32 + 0.02,
            "{tall:?} {ordinary:?}"
        );
    }

    /// The card's twin of [`wave_height`] and [`SurfField::at`], point by point.
    #[test]
    #[ignore = "full"]
    fn the_card_draws_the_waves_a_swimmer_rides() {
        let field = field();
        let points = strewn(Vec2::new(-62.0, 2.0), Vec2::new(62.0, 254.0));
        let drawn = on_card(
            &field,
            &points,
            "points[id.x] = vec4<f32>(surf_wave(p.xy, shore, p.z, wp.surf.x).eta, shore.tau, shore.depth, shore.open);",
        );
        let mut waves = 0;
        for (p, d) in points.iter().zip(&drawn) {
            let at = Vec2::new(p[0], p[1]);
            let shore = field.at(at);
            assert!(
                (shore.tau - d[1]).abs() < 0.02 && (shore.depth - d[2]).abs() < 0.01,
                "{p:?}"
            );
            assert!((shore.open - d[3]).abs() < 0.005, "{p:?}");
            let y = wave_height(at, shore, p[2], HEIGHT, PERIOD);
            assert!(
                (y - d[0]).abs() < 0.03,
                "{y} m here, {} m on the card at {p:?}",
                d[0]
            );
            waves += usize::from(y > 0.2);
        }
        assert!(waves > 50, "only {waves} points on a wave");
    }

    /// A broken front runs a quarter of the mesh's step each frame. What is
    /// drawn on it, and the vertices that carry it, must go with it: else it
    /// looks different in every frame.
    #[test]
    #[ignore = "full"]
    fn a_front_takes_its_foam_and_its_vertices_along() {
        let field = field();
        let points = strewn(Vec2::new(-24.0, 120.0), Vec2::new(-3.0, 240.0));
        let slipped = on_card(
            &field,
            &points,
            "let run = surf_run(shore);
            let now = surf_ride(p.xy, run, p.z);
            let next = surf_ride(p.xy + run * 0.0625, run, p.z + 0.0625);
            points[id.x] = vec4<f32>(
                // While one copy is set back only the other is seen.
                select(0.0, distance(now.a, next.a), min(now.wa, next.wa) > 0.05),
                select(0.0, distance(now.b, next.b), min(now.wb, next.wb) > 0.05), length(run), max(now.wa, now.wb));",
        );
        for (p, s) in points.iter().zip(&slipped) {
            assert!(s[0].max(s[1]) < 0.03, "the foam slips at {p:?}: {s:?}");
            assert!((0.3..9.0).contains(&s[2]), "a crest at {} m/s", s[2]);
        }
        let gaps = on_card(
            &field,
            &points,
            "let t = p.z;
            let ahead = normalize(surf_run(shore));
            let q = p.xy + ahead * 0.25;
            let there = shore_at(q);
            let w = surf_wave(p.xy, shore, t, wp.surf.x);
            let a = surf_gather(p.xy, shore, t, 0.25);
            let b = surf_gather(q, there, t, 0.25);
            points[id.x] = vec4<f32>(dot(b - a, ahead), abs(w.behind + 0.8 * w.front) * length(surf_run(shore)), 0.0, 0.0);",
        );
        // Never past each other, never far apart, and close at a front (where
        // a crest wavers two may share a place, or one stay empty).
        let share = |g: &[&[f32; 4]], over: f32| {
            g.iter().filter(|g| g[0] > over).count() as f32 / g.len() as f32
        };
        let all: Vec<_> = gaps.iter().collect();
        let at_front: Vec<_> = gaps.iter().filter(|g| g[1] < 0.2).collect();
        let (least, most) = all
            .iter()
            .fold((9.0f32, 0.0f32), |(a, b), g| (a.min(g[0]), b.max(g[0])));
        let wide = (share(&all, 0.4), share(&at_front, 0.17));
        assert!(least > -0.002 && most < 0.6, "gaps of {least} to {most} m");
        assert!(at_front.len() > 30, "only {} at a front", at_front.len());
        assert!(wide.0 < 0.02 && wide.1 < 0.15, "wide gaps: {wide:?}");
    }

    /// Catch a snap where a vertex hands over between rows. A single picture
    /// still shows the right shape when a whole row jumps between frames.
    #[test]
    #[ignore = "full"]
    fn a_breaker_spills_in_sections_and_changes_rows_continuously() {
        let field = field();
        let points = strewn(Vec2::new(-8.0, 120.0), Vec2::new(-4.0, 240.0));
        let samples = on_card(
            &field,
            &points,
            "let n = 10;
            let t = (f32(n) - surf_late(p.xy, n)) * wp.surf.y - shore.tau;
            let w = surf_wave(p.xy, shore, t, wp.surf.x);
            let speed = length(surf_run(shore));
            let handover = t - 0.8 * w.front + 0.125 / speed;
            let a = surf_gather(p.xy, shore, handover - 0.0005, 0.25);
            let b = surf_gather(p.xy, shore, handover + 0.0005, 0.25);
            let q = p.xy + surf_run(shore) / 60.0;
            let next = surf_wave(q, shore_at(q), t + 1.0 / 60.0, wp.surf.x);
            let before = surf_wave(p.xy, shore, t - 0.001, wp.surf.x);
            let after = surf_wave(p.xy, shore, t + 0.001, wp.surf.x);
            points[id.x] = vec4<f32>(distance(a, b), w.impact, next.impact, abs(before.trail - after.trail));",
        );
        let mut strong = 0;
        let mut weak = 0;
        for [step, hit, next, foam_step] in samples {
            assert!(step < 0.012, "a vertex jumped {step} m in 1 ms");
            assert!(foam_step < 0.005, "the wake flashed by {foam_step}");
            assert!((0.0..=1.0).contains(&hit));
            assert!(
                (hit - next).abs() < 0.22,
                "impact jumped from {hit} to {next}"
            );
            strong += usize::from(hit > 0.75);
            weak += usize::from(hit > 0.15 && hit < 0.35);
        }
        assert!(
            strong > 100 && weak > 100,
            "{strong} hard hits, {weak} soft"
        );
    }

    /// What rides with a front has to change all the time, or the wave slides
    /// in like one stiff piece, and never from one frame to the next, or it
    /// flickers.
    #[test]
    #[ignore = "full"]
    fn white_water_tumbles_without_flicker() {
        let field = field();
        let points = strewn(Vec2::new(-24.0, 120.0), Vec2::new(-3.0, 240.0));
        // How alike the heaps are at places that go with the wave: a frame, a
        // twelfth of a second and half a second later.
        let alike = |heap: &str| {
            let heaps = on_card(
                &field,
                &points,
                &format!(
                    "let run = surf_run(shore);
                    let f = array<f32, 4>(0.0, 0.0167, 0.083, 0.5);
                    for (var i = 0; i < 4; i++) {{
                        let q = p.xy + run * f[i];
                        let t = p.z + f[i];
                        points[id.x][i] = {heap}.x;
                    }}"
                ),
            );
            [1, 2, 3].map(|k| {
                let n = heaps.len() as f32;
                let mean = |f: &dyn Fn(&[f32; 4]) -> f32| heaps.iter().map(f).sum::<f32>() / n;
                let (a, b) = (mean(&|h| h[0]), mean(&|h| h[k]));
                let both = mean(&|h| (h[0] - a) * (h[k] - b));
                both / (mean(&|h| (h[0] - a).powi(2)) * mean(&|h| (h[k] - b).powi(2))).sqrt()
            })
        };
        let [frame, twelfth, half] = alike("surf_heap(q, run, t, 1.0)");
        // The fault this guards against: the wave runs through its pattern.
        let fixed = alike("heap_of(q, t, 1.0)");
        println!(
            "alike after 1/60, 1/12, 1/2 s: {frame} {twelfth} {half}, fixed in the world {fixed:?}"
        );
        assert!(frame > 0.93, "it flickers: {frame} alike after a frame");
        assert!(
            1.0 - frame < 0.5 * (1.0 - fixed[0]),
            "{frame} alike after a frame, {fixed:?} if it stood in the world"
        );
        assert!(half < 0.35, "it is stiff: {half} alike after half a second");
    }

    /// Far off the sea is drawn with a vertex a metre. Lines of them that
    /// catch a front here and miss it there drew it as a row of lumps.
    #[test]
    #[ignore = "full"]
    fn a_far_front_stands_in_its_place_in_every_line_of_vertices() {
        let field = field();
        let points = strewn(Vec2::new(-24.0, 120.0), Vec2::new(-3.0, 240.0));
        // Where the white begins, seen from ahead: in the wave itself, and
        // as the mesh draws it between its vertices.
        let begin = |place: &str| {
            format!(
                "let t = p.z;
                let ahead = normalize(surf_run(shore));
                var itself = 99.0;
                for (var i = 60; i >= -60 && itself > 90.0; i--) {{
                    let q = p.xy + ahead * f32(i) * 0.05;
                    if surf_wave(q, shore_at(q), t, wp.surf.x).white > 0.5 {{ itself = f32(i) * 0.05; }}
                }}
                var drawn = 99.0;
                var last = vec2<f32>(9.0, 0.0);
                for (var i = 7; i >= -7 && drawn > 90.0; i--) {{
                    let q = p.xy + ahead * f32(i);
                    let g = {place};
                    let here = vec2<f32>(dot(g - p.xy, ahead), surf_wave(g, shore_at(g), t, wp.surf.x).white);
                    if here.y > 0.5 {{ drawn = mix(last.x, here.x, (0.5 - last.y) / (here.y - last.y)); }}
                    last = here;
                }}
                points[id.x] = vec4<f32>(itself, drawn, 0.0, 0.0);"
            )
        };
        let off = |place: &str| {
            let lines = on_card(&field, &points, &begin(place));
            let mut off: Vec<f32> = lines
                .iter()
                .filter(|l| l[0].abs() < 2.5)
                .map(|l| (l[0] - l[1]).abs().min(9.0))
                .collect();
            off.sort_by(f32::total_cmp);
            assert!(off.len() > 30, "only {} fronts", off.len());
            off[off.len() * 9 / 10]
        };
        let gathered = off("surf_gather(q, shore_at(q), t, 1.0)");
        let still = off("q");
        println!("a front stands {gathered} m off its place, {still} m without");
        // (A crest wavers along its length, by its gaps too.)
        assert!(gathered < 0.25, "a front stands {gathered} m off its place");
        assert!(
            gathered < 0.6 * still,
            "{gathered} m, and {still} m without"
        );
    }

    /// Foam on the sheet that slides over the sand keeps its shape: two
    /// places close together ride on by nearly the same. Where they do not,
    /// its holes are drawn out into streaks with straight ends.
    #[test]
    #[ignore = "full"]
    fn foam_on_the_sand_rides_in_one_piece() {
        // A beach of 1 in 25, uneven by a hand's height every few metres.
        let uneven = |x: f32, z: f32| {
            (x / 25.0).clamp(-8.0, 3.0) + 0.05 * (x * 1.1).sin() * (z * 0.9 + x * 0.3).cos()
        };
        let region = WaterRegion::new(
            Vec2::new(-64.0, 0.0),
            Vec2::new(64.0, 256.0),
            1.0,
            -10.0,
            12.0,
        );
        let water = Water::new(region, &HeightMapTerrain(uneven));
        let field = SurfField::build(&water, 0.0, Some(&uneven));
        let points = strewn(Vec2::new(-4.0, 30.0), Vec2::new(8.0, 220.0));
        let rides = on_card(
            &field,
            &points,
            "let sheet = surf_swash(p.xy, shore, p.z, wp.surf.x);
            let a = swash_ride(shore, sheet);
            var most = 0.0;
            for (var k = 0; k < 2; k++) {
                let q = p.xy + select(vec2<f32>(0.0, 0.1), vec2<f32>(0.1, 0.0), k == 0);
                let there = shore_at(q);
                let other = surf_swash(q, there, p.z, wp.surf.x);
                // (Where the next wave overtakes the last one its edge lies.)
                if abs(other.since - sheet.since) < 0.5 {
                    most = max(most, distance(a, swash_ride(there, other)) / 0.1);
                }
            }
            points[id.x] = vec4<f32>(most, length(a), 0.0, 0.0);",
        );
        let mut pulled: Vec<f32> = rides.iter().map(|r| r[0]).collect();
        pulled.sort_by(f32::total_cmp);
        let (usual, worst) = (pulled[POINTS / 2], pulled[POINTS * 99 / 100]);
        assert!(rides.iter().any(|r| r[1] > 2.0), "nothing rides");
        assert!(
            usual < 0.25 && worst < 0.7,
            "pulled apart by {usual}, {worst}"
        );
    }

    /// On a flat beach the water once shot up the sand at 18 m/s.
    #[test]
    #[ignore = "full"]
    fn water_runs_up_a_flat_beach_no_faster_than_a_man() {
        let field = field();
        let points = strewn(Vec2::new(0.0, 0.0), Vec2::new(60.0, 60.0));
        for slope in ["0.03", "0.08", "0.2"] {
            let runs = on_card(
                &field,
                &points,
                &format!(
                    "var beach = shore;
                    beach.open = 1.0;
                    beach.lie = vec2<f32>({slope}, 0.0);
                    let now = surf_swash(p.xy, beach, p.z, wp.surf.x);
                    let next = surf_swash(p.xy, beach, p.z + 0.0625, wp.surf.x);
                    points[id.x] = vec4<f32>((next.reach - now.reach) / 0.0625 / {slope}, now.peak, 0.0, 0.0);"
                ),
            );
            let fastest = runs.iter().map(|r| r[0]).fold(0.0, f32::max);
            let highest = runs.iter().map(|r| r[1]).fold(0.0, f32::max);
            assert!(fastest < 8.0, "{fastest} m/s up a slope of {slope}");
            assert!(fastest > 1.5, "{fastest} m/s up a slope of {slope}");
            assert!(highest > 0.1, "{highest} m up a slope of {slope}");
        }
    }
}
