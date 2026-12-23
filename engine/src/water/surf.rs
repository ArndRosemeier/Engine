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
    /// Crest to trough in open water, metres. They rise as they come in.
    pub height: f32,
    /// Seconds between waves.
    pub period: f32,
}

impl Default for Surf {
    /// A lively but friendly beach: waves up to a grown-up's chest.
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
    /// Seconds to the beach, still depth (m, negative on land), openness.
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
    /// ground, there and beyond (`None`: the simulation's own floor, which
    /// goes on outside as it is at the edge).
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
        let columns: Vec<f32> = (0..region.column_count())
            .into_par_iter()
            .map(|c| column_depth(water, c, level))
            .collect();
        let column = |x: u32, z: u32| {
            let (x, z) = (x.min(region.cells_x - 1), z.min(region.cells_z - 1));
            columns[(z * region.cells_x + x) as usize]
        };
        let depth: Vec<f32> = (0..nx * nz)
            .into_par_iter()
            .map(|i| {
                let (x, z) = (i % nx * CELLS_PER_NODE, i / nx * CELLS_PER_NODE);
                let cells = (0..4)
                    .map(|k| column(x + k % 2, z + k / 2).clamp(-8.0, 60.0))
                    .sum::<f32>()
                    / 4.0;
                // The simulation knows its floor to half a cell, which on a
                // flat beach is metres of shoreline. The land knows better,
                // unless someone has dug or built there.
                let near = |land: &&(dyn Fn(f32, f32) -> f32 + Sync)| {
                    let at = region.min_xz + (Vec2::new((i % nx) as f32, (i / nx) as f32) + 0.5) * step;
                    level - land(at.x, at.y)
                };
                match land.filter(|_| cells.abs() < 3.0).as_ref().map(near) {
                    Some(exact) if (exact - cells).abs() < 1.2 * region.cell_size => exact,
                    _ => cells,
                }
            })
            .collect();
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
        let nodes: Vec<[f32; 4]> = (0..(nx * nz) as usize)
            .map(|i| [tau[i], depth[i], open[i], 0.0])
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
                let at = |c: f32, k: usize, n: u32| (c as i32 + k as i32 - 1).clamp(0, n as i32 - 1);
                let node =
                    self.nodes[(at(i.y, z, self.nz) * self.nx as i32 + at(i.x, x, self.nx)) as usize];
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
    (0..water.region().column_count())
        .into_par_iter()
        .map(|c| sea_cell(water, c, level).map_or(u32::MAX, |i| i as u32))
        .collect()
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
                    lo.map_or(NEVER, |i| tau[i]).min(hi.map_or(NEVER, |i| tau[i]))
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
        now = (0..nx * nz)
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
            .collect();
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
    let side = |a: f32, b: f32| ((b - a + 2.0 * (FETCH_M + COARSE_M)) / COARSE_M).ceil() as usize + 1;
    let (wide, long) = (side(lo.x, hi.x), side(lo.y, hi.y));
    let chart: Vec<f32> = (0..wide * long)
        .into_par_iter()
        .map(|i| {
            let p = from + Vec2::new((i % wide) as f32, (i / wide) as f32) * COARSE_M;
            depth(p.x, p.y).clamp(-6.0, 6.0)
        })
        .collect();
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
    let coarse: Vec<f32> = (0..gx * gz)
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
                        far += 0.75 * COARSE_M;
                    }
                    let sail = (far / FETCH_M).min(1.0);
                    sail * sail
                })
                .sum();
            // Even a sound between islands sends its beaches a small surf.
            ((sum / DIRECTIONS as f32 - 0.015) / 0.15).clamp(0.0, 1.0).sqrt()
        })
        .collect();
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

fn size(p: Vec2, n: i32) -> f32 {
    let seed = (n as u32).wrapping_mul(7).wrapping_add(2);
    (0.72 + 0.5 * unit_of_u32(hash2i(977, n, 0))) * (0.62 + 0.76 * noise(p / 33.0, seed))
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
    let free = tall * size(p, n) * shoal;
    let ratio = free / h.max(0.05);
    let broken = smoothstep(0.62, 1.0, ratio);
    let bore = free.min(0.5 * h + 0.1 * smoothstep(-0.25, 0.1, shore.depth));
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
    let profile = sech2(s / width) * (1.0 - smoothstep(0.24, 0.38, s.abs()));
    high * (profile - 0.8 * (front + back))
}

/// How much of the open sea's directional swell is left over a shore.
pub(crate) fn deep_share(shore: Shore) -> f32 {
    let deep = smoothstep(3.0, 9.0, shore.depth);
    1.0 + (deep - 1.0) * (shore.open * 4.0).min(1.0)
}
