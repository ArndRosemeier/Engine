//! Still water the game places: a pool in a cave, a cistern, a flooded
//! aisle, a spring's basin. It is drawn by the same water pass as the lakes
//! (refraction, reflections, absorption, shore foam, caustics), but it is
//! not simulated: its surface is flat at one level and nothing drains it, so
//! a pool in a cave stays full where the simulation would pour it down the
//! tunnels. Characters that swim ([`crate::physics::Swim`]) wade and float
//! in it.
//!
//! A sheet is a grid of corners over the floor. Water lies where the floor
//! is under the level; a ring of corners round it (the bank) carries the
//! sheet on under the ground, so the shoreline is where the water plane cuts
//! the ground, per pixel, and never the edge of a grid cell.
//!
//! ```
//! use engine::water::StillWater;
//! use glam::Vec2;
//!
//! // A round hollow 3 m deep in a flat floor at y = 0, filled to 1 m below
//! // the floor.
//! let floor = |x: f32, z: f32| Some(-3.0 + 0.4 * (x * x + z * z).sqrt());
//! let pool = StillWater::fill(-1.0, Vec2::splat(-8.0), Vec2::splat(8.0), 0.5, floor)
//!     .unwrap()
//!     .joined_to(Vec2::ZERO);
//! assert_eq!(pool.surface_at(0.0, 0.0), Some(-1.0));
//! assert_eq!(pool.surface_at(7.0, 0.0), None, "dry floor");
//! ```

use crate::error::{EngineError, EngineResult};
use glam::Vec2;

/// Identifies a still water body added with [`crate::world::World::add_still_water`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StillWaterId(pub(crate) u64);

/// Still water at one level over a floor (see the module).
#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct StillWater {
    level: f32,
    min_xz: Vec2,
    cell: f32,
    /// Corners along x and z (cells + 1).
    nx: usize,
    nz: usize,
    /// Level minus floor at each corner: positive under water, negative on
    /// dry ground, `None` where there is no floor (solid rock, outside).
    depth: Vec<Option<f32>>,
    /// Corners the sheet covers: the water and its bank.
    kept: Vec<bool>,
    bank_cells: i32,
    /// The surface at each corner when the game shapes it
    /// ([`StillWater::shaped`]); `None` for one flat level.
    surface: Option<Vec<f32>>,
    /// Optional visual current (signed X,Z in units of 8 m/s, foam, overlay weight).
    current: Option<Vec<[i8; 4]>>,
}

impl StillWater {
    /// Corners of the bank ring by default: two cells under the ground past
    /// the last wet corner, so the drawn shore follows the real one.
    pub const BANK_CELLS: i32 = 2;

    /// Water at `level` over the floor between `min_xz` and `max_xz`,
    /// sampled every `cell` metres: `floor(x, z)` is the height of the floor
    /// there, `None` where there is none (inside rock, beyond a wall). Water
    /// lies wherever the floor is under the level; see
    /// [`StillWater::joined_to`] to keep one body of it.
    pub fn fill(
        level: f32,
        min_xz: Vec2,
        max_xz: Vec2,
        cell: f32,
        floor: impl Fn(f32, f32) -> Option<f32>,
    ) -> EngineResult<Self> {
        if !(cell > 0.0 && cell.is_finite() && level.is_finite()) {
            return Err(EngineError::InvalidValue(
                "still water needs a finite level and a cell size > 0".into(),
            ));
        }
        let (nx, nz) = Self::grid(min_xz, max_xz, cell)?;
        let mut depth = Vec::with_capacity(nx * nz);
        for j in 0..nz {
            for i in 0..nx {
                let x = min_xz.x + i as f32 * cell;
                let z = min_xz.y + j as f32 * cell;
                depth.push(floor(x, z).filter(|f| f.is_finite()).map(|f| level - f));
            }
        }
        Ok(Self::from_corners(
            level,
            min_xz,
            cell,
            (nx, nz),
            depth,
            None,
        ))
    }

    /// Water whose surface the game shapes itself, corner by corner: a
    /// channel it simulates (a sluice's race, a weir's pour), a run of
    /// stepped basins. `sample(x, z)` gives the surface and the floor there,
    /// `None` where there is no water to draw (rock, beyond a wall). It is
    /// drawn and swum in like still water; to move it, add a new one and
    /// remove the old ([`crate::world::World::add_still_water`]).
    ///
    /// ```
    /// use engine::water::StillWater;
    /// use glam::Vec2;
    ///
    /// // A race 2 m wide falling 0.5 m over 10 m, 30 cm deep.
    /// let race = StillWater::shaped(Vec2::new(0.0, -1.0), Vec2::new(10.0, 1.0), 0.5, |x, _| {
    ///     let bed = -0.05 * x;
    ///     Some((bed + 0.3, bed))
    /// })
    /// .unwrap();
    /// assert!((race.surface_at(2.0, 0.0).unwrap() - 0.2).abs() < 1e-4);
    /// assert!((race.surface_at(8.0, 0.0).unwrap() + 0.1).abs() < 1e-4);
    /// ```
    pub fn shaped(
        min_xz: Vec2,
        max_xz: Vec2,
        cell: f32,
        sample: impl Fn(f32, f32) -> Option<(f32, f32)>,
    ) -> EngineResult<Self> {
        if !(cell > 0.0 && cell.is_finite()) {
            return Err(EngineError::InvalidValue(
                "shaped water needs a cell size > 0".into(),
            ));
        }
        let (nx, nz) = Self::grid(min_xz, max_xz, cell)?;
        let mut depth = Vec::with_capacity(nx * nz);
        let mut surface = Vec::with_capacity(nx * nz);
        for j in 0..nz {
            for i in 0..nx {
                let x = min_xz.x + i as f32 * cell;
                let z = min_xz.y + j as f32 * cell;
                let here = sample(x, z).filter(|(s, f)| s.is_finite() && f.is_finite());
                depth.push(here.map(|(s, f)| s - f));
                surface.push(here.map_or(f32::NAN, |(s, _)| s));
            }
        }
        let level = surface
            .iter()
            .copied()
            .filter(|s| s.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let level = if level.is_finite() { level } else { 0.0 };
        Ok(Self::from_corners(
            level,
            min_xz,
            cell,
            (nx, nz),
            depth,
            Some(surface),
        ))
    }

    /// Corners along x and z between `min_xz` and `max_xz`.
    fn grid(min_xz: Vec2, max_xz: Vec2, cell: f32) -> EngineResult<(usize, usize)> {
        let size = max_xz - min_xz;
        if !(size.x > 0.0 && size.y > 0.0 && size.is_finite()) {
            return Err(EngineError::InvalidValue(
                "still water needs max_xz beyond min_xz".into(),
            ));
        }
        let nx = (size.x / cell).ceil() as usize + 1;
        let nz = (size.y / cell).ceil() as usize + 1;
        if nx * nz > 4_000_000 {
            return Err(EngineError::InvalidValue(format!(
                "still water of {nx} x {nz} corners is too fine: use a larger cell"
            )));
        }
        Ok((nx, nz))
    }

    fn from_corners(
        level: f32,
        min_xz: Vec2,
        cell: f32,
        (nx, nz): (usize, usize),
        depth: Vec<Option<f32>>,
        surface: Option<Vec<f32>>,
    ) -> Self {
        let mut water = Self {
            level,
            min_xz,
            cell,
            nx,
            nz,
            depth,
            kept: Vec::new(),
            bank_cells: Self::BANK_CELLS,
            surface,
            current: None,
        };
        let wet: Vec<bool> = water
            .depth
            .iter()
            .map(|d| d.is_some_and(|d| d > 0.0))
            .collect();
        water.keep(&wet);
        water
    }

    /// Bake a visual current into the sheet, e.g. for rapids or a plunge
    /// pool. Sample once per corner, in world XZ. Supply horizontal velocity
    /// in m/s (each component clamps at ±8) and foam coverage in 0..=1.
    /// The water shader advects ripples and foam. Swimming is unchanged.
    pub fn with_surface_flow(self, sample: impl Fn(Vec2) -> (Vec2, f32)) -> EngineResult<Self> {
        self.with_surface_overlay(|p| {
            let (velocity, foam) = sample(p);
            (velocity, foam, 0.)
        })
    }

    /// Like `with_surface_flow`, but the last value (0..=1) hands the
    /// surface over to geometry already drawn at the same location, e.g.
    /// a waterfall crest. Keep the physical depth and swimming intact.
    pub fn with_surface_overlay(
        mut self,
        sample: impl Fn(Vec2) -> (Vec2, f32, f32),
    ) -> EngineResult<Self> {
        let mut current = Vec::with_capacity(self.depth.len());
        let pack = |v: f32| (v.clamp(-1., 1.) * 127.).round() as i8;
        for k in 0..self.depth.len() {
            let cell = Vec2::new((k % self.nx) as f32, (k / self.nx) as f32);
            let (v, foam, overlay) = sample(self.min_xz + cell * self.cell);
            if !v.is_finite() || !(0.0..=1.0).contains(&foam) || !(0.0..=1.0).contains(&overlay) {
                return Err(EngineError::InvalidValue(
                    "surface flow needs a finite velocity, foam and overlay in 0..=1".into(),
                ));
            }
            current.push([pack(v.x / 8.), pack(v.y / 8.), pack(foam), pack(overlay)]);
        }
        self.current = Some(current);
        Ok(self)
    }

    /// Keep only the water joined to `xz` (through wet corners side by
    /// side), starting from the wet corner nearest it: a hollow nearby whose
    /// floor lies under the level but behind dry rock stays dry.
    pub fn joined_to(mut self, xz: Vec2) -> Self {
        let mut wet = vec![false; self.depth.len()];
        let start = self.wet_corner_near(xz);
        let mut todo: Vec<(usize, usize)> = start.into_iter().collect();
        while let Some((i, j)) = todo.pop() {
            let k = j * self.nx + i;
            if wet[k] || !self.depth[k].is_some_and(|d| d > 0.0) {
                continue;
            }
            wet[k] = true;
            if i > 0 {
                todo.push((i - 1, j));
            }
            if j > 0 {
                todo.push((i, j - 1));
            }
            if i + 1 < self.nx {
                todo.push((i + 1, j));
            }
            if j + 1 < self.nz {
                todo.push((i, j + 1));
            }
        }
        self.keep(&wet);
        self
    }

    /// How many cells the sheet goes on under the ground past the last wet
    /// corner (default [`StillWater::BANK_CELLS`]). Wider when the floor
    /// samples are coarser than the drawn ground (a voxel cave), so the
    /// sheet's cells never show at the shore.
    pub fn with_bank(mut self, cells: u32) -> Self {
        let wet: Vec<bool> = self
            .kept
            .iter()
            .zip(&self.depth)
            .map(|(k, d)| *k && d.is_some_and(|d| d > 0.0))
            .collect();
        self.bank_cells = cells.min(64) as i32;
        self.keep(&wet);
        self
    }

    /// The surface's height (for a [`StillWater::shaped`] surface, its
    /// highest corner).
    pub fn level(&self) -> f32 {
        self.level
    }

    /// True when no corner is under water.
    pub fn is_empty(&self) -> bool {
        !self
            .kept
            .iter()
            .zip(&self.depth)
            .any(|(k, d)| *k && d.is_some_and(|d| d > 0.0))
    }

    /// The water's surface over (x, z), `None` where it is dry or beyond
    /// the sheet.
    pub fn surface_at(&self, x: f32, z: f32) -> Option<f32> {
        if self.depth_at(x, z)? <= 0.0 {
            return None;
        }
        let Some(surface) = &self.surface else {
            return Some(self.level);
        };
        let mut sum = 0.0;
        let mut weight = 0.0;
        for (k, w) in self.corners_at(x, z)? {
            if surface[k].is_finite() {
                sum += surface[k] * w;
                weight += w;
            }
        }
        (weight > 0.0).then(|| sum / weight)
    }

    /// The four corners round (x, z) with their weights, `None` beyond the
    /// grid.
    fn corners_at(&self, x: f32, z: f32) -> Option<[(usize, f32); 4]> {
        let u = (x - self.min_xz.x) / self.cell;
        let v = (z - self.min_xz.y) / self.cell;
        if !(u >= 0.0 && v >= 0.0) {
            return None;
        }
        let (i, j) = (u.floor() as usize, v.floor() as usize);
        if i + 1 >= self.nx || j + 1 >= self.nz {
            return None;
        }
        let (fu, fv) = (u - i as f32, v - j as f32);
        let k = |di: usize, dj: usize| (j + dj) * self.nx + i + di;
        Some([
            (k(0, 0), (1.0 - fu) * (1.0 - fv)),
            (k(1, 0), fu * (1.0 - fv)),
            (k(0, 1), (1.0 - fu) * fv),
            (k(1, 1), fu * fv),
        ])
    }

    /// Depth of the water over (x, z) by the floor samples (negative on the
    /// bank), `None` beyond the sheet.
    pub fn depth_at(&self, x: f32, z: f32) -> Option<f32> {
        let mut sum = 0.0;
        for (k, w) in self.corners_at(x, z)? {
            if !self.kept[k] {
                return None;
            }
            sum += self.depth[k]? * w;
        }
        Some(sum)
    }

    /// The sheet the water pass draws: corners (x, y, z, depth, packed Snorm8x4) and
    /// triangles.
    pub(crate) fn sheet(&self) -> (Vec<[f32; 5]>, Vec<u32>) {
        let mut index = vec![u32::MAX; self.depth.len()];
        let mut vertices = Vec::new();
        for (k, kept) in self.kept.iter().enumerate() {
            if !kept {
                continue;
            }
            let (i, j) = (k % self.nx, k / self.nx);
            index[k] = vertices.len() as u32;
            vertices.push([
                self.min_xz.x + i as f32 * self.cell,
                self.top(k),
                self.min_xz.y + j as f32 * self.cell,
                self.depth[k].unwrap_or(0.0).max(0.0),
                bytemuck::cast(self.current.as_ref().map_or([0; 4], |flow| flow[k])),
            ]);
        }
        let mut indices = Vec::new();
        for j in 0..self.nz - 1 {
            for i in 0..self.nx - 1 {
                let c = [
                    index[j * self.nx + i],
                    index[j * self.nx + i + 1],
                    index[(j + 1) * self.nx + i + 1],
                    index[(j + 1) * self.nx + i],
                ];
                if c.contains(&u32::MAX) {
                    continue;
                }
                indices.extend([c[0], c[2], c[1], c[0], c[3], c[2]]);
            }
        }
        (vertices, indices)
    }

    /// The surface at corner `k`; a bank corner of a shaped surface takes
    /// its nearest wet neighbour's, so the sheet runs on level under the
    /// ground.
    fn top(&self, k: usize) -> f32 {
        let Some(surface) = &self.surface else {
            return self.level;
        };
        if surface[k].is_finite() && self.depth[k].is_some_and(|d| d > 0.0) {
            return surface[k];
        }
        let (i, j) = ((k % self.nx) as i32, (k / self.nx) as i32);
        let b = self.bank_cells.max(1);
        let mut best = (i32::MAX, surface[k]);
        for dj in -b..=b {
            for di in -b..=b {
                let (a, c) = (i + di, j + dj);
                if a < 0 || c < 0 || a >= self.nx as i32 || c >= self.nz as i32 {
                    continue;
                }
                let q = (c * self.nx as i32 + a) as usize;
                let d = di * di + dj * dj;
                if d < best.0 && surface[q].is_finite() && self.depth[q].is_some_and(|d| d > 0.0) {
                    best = (d, surface[q]);
                }
            }
        }
        if best.1.is_finite() {
            best.1
        } else {
            self.level
        }
    }

    /// The wet corner nearest `xz`.
    fn wet_corner_near(&self, xz: Vec2) -> Option<(usize, usize)> {
        let at = (xz - self.min_xz) / self.cell;
        (0..self.depth.len())
            .filter(|&k| self.depth[k].is_some_and(|d| d > 0.0))
            .map(|k| (k % self.nx, k / self.nx))
            .min_by(|a, b| {
                let d = |c: &(usize, usize)| Vec2::new(c.0 as f32, c.1 as f32).distance_squared(at);
                d(a).total_cmp(&d(b))
            })
    }

    /// Keep the wet corners and the bank ring round them (corners with a
    /// floor within `bank_cells` of a wet one).
    fn keep(&mut self, wet: &[bool]) {
        let b = self.bank_cells;
        let (nx, nz) = (self.nx as i32, self.nz as i32);
        let mut kept = wet.to_vec();
        for (k, w) in wet.iter().enumerate() {
            if !w {
                continue;
            }
            let (i, j) = ((k % self.nx) as i32, (k / self.nx) as i32);
            for dj in -b..=b {
                for di in -b..=b {
                    let (a, c) = (i + di, j + dj);
                    if a >= 0 && c >= 0 && a < nx && c < nz {
                        // The bank is ground at or over the level: a hollow
                        // under it that the body does not reach stays dry.
                        let q = (c * nx + a) as usize;
                        if self.depth[q].is_some_and(|d| d <= 0.0) {
                            kept[q] = true;
                        }
                    }
                }
            }
        }
        self.kept = kept;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bowl() -> StillWater {
        // Two hollows 3 m deep, 8 m apart, with a rise between them.
        let floor = |x: f32, z: f32| {
            let a = (x * x + z * z).sqrt();
            let b = ((x - 8.0).powi(2) + z * z).sqrt();
            Some(-3.0 + 0.8 * a.min(b))
        };
        StillWater::fill(
            -1.0,
            Vec2::new(-6.0, -6.0),
            Vec2::new(14.0, 6.0),
            0.5,
            floor,
        )
        .unwrap()
    }

    #[test]
    fn water_lies_only_under_the_level_and_one_body_can_be_kept() {
        let both = bowl();
        assert_eq!(both.surface_at(0.0, 0.0), Some(-1.0));
        assert_eq!(both.surface_at(8.0, 0.0), Some(-1.0));
        assert_eq!(both.surface_at(4.0, 0.0), None, "the rise is dry");
        let one = both.joined_to(Vec2::new(-4.5, 0.0)); // from the dry floor beside it
        assert_eq!(one.surface_at(0.0, 0.0), Some(-1.0));
        assert_eq!(one.surface_at(8.0, 0.0), None, "the other hollow stays dry");
        let (v, i) = one.sheet();
        assert!(!v.is_empty() && i.len() % 3 == 0);
        // The sheet goes on under the bank (depth 0 there) but not far.
        assert!(v.iter().any(|c| c[3] == 0.0));
        assert!(v.iter().all(|c| (c[0] - 0.0).abs() < 4.5));
    }

    #[test]
    fn current_is_visual_and_survives_bank_selection() {
        let pool = bowl();
        assert!(pool.sheet().0.iter().all(|v| v[4] == 0.));
        assert!(pool.clone().with_surface_flow(|_| (Vec2::NAN, 0.)).is_err());
        let pool = pool
            .with_surface_flow(|p| (Vec2::new(-8., p.x), 0.5))
            .unwrap()
            .joined_to(Vec2::ZERO);
        assert_eq!(pool.surface_at(0., 0.), Some(-1.));
        let (vertices, _) = pool.sheet();
        for v in vertices {
            let packed: [i8; 4] = bytemuck::cast(v[4]);
            assert_eq!(packed, [-127, (v[0] * 127. / 8.).round() as i8, 64, 0]);
        }
    }

    #[test]
    #[ignore = "full"]
    fn overlay_blends_graphics_without_cutting_the_swimming_surface() {
        let water = bowl();
        let before = water.sheet();
        for bad in [-0.1, 1.1, f32::NAN] {
            assert!(water
                .clone()
                .with_surface_overlay(|_| (Vec2::ZERO, 0., bad))
                .is_err());
        }
        let joined = water
            .clone()
            .with_surface_overlay(|p| (Vec2::ZERO, 0., (p.x + 0.5).clamp(0., 1.)))
            .unwrap();
        let after = joined.sheet();
        assert_eq!(before.1, after.1);
        for (a, b) in before.0.iter().zip(after.0) {
            assert_eq!(a[..4], b[..4]);
            let current: [i8; 4] = bytemuck::cast(b[4]);
            assert_eq!(
                current[3],
                ((a[0] + 0.5).clamp(0., 1.) * 127.).round() as i8
            );
            assert_eq!(water.surface_at(a[0], a[2]), joined.surface_at(a[0], a[2]));
        }
    }

    /// A second hollow just past a narrow ridge, within the bank's reach,
    /// stays dry: the bank runs only under ground, so it never carries the
    /// sheet into water the body does not reach, and a wider bank does not
    /// spread the water there either.
    #[test]
    fn the_bank_never_floods_a_hollow_beside_the_ridge() {
        let floor = |x: f32, z: f32| {
            let a = (x * x + z * z).sqrt();
            let b = ((x - 3.0).powi(2) + z * z).sqrt();
            Some(-3.0 + 2.0 * a.min(b))
        };
        let both =
            StillWater::fill(-1.0, Vec2::splat(-4.0), Vec2::new(7.0, 4.0), 0.5, floor).unwrap();
        assert_eq!(both.surface_at(3.0, 0.0), Some(-1.0));
        let one = both.joined_to(Vec2::ZERO).with_bank(4);
        assert_eq!(one.surface_at(0.0, 0.0), Some(-1.0));
        assert_eq!(
            one.surface_at(3.0, 0.0),
            None,
            "the hollow past the ridge floods"
        );
        let (v, _) = one.sheet();
        assert!(
            v.iter().all(|c| c[0] < 2.01 || c[3] <= 0.0),
            "the sheet holds water in the other hollow"
        );
    }

    /// A shaped race slopes with its bed: the sheet's corners follow the
    /// surface, a swimmer reads the surface where it is, and the bank under
    /// the walls runs on at the nearest water's height.
    #[test]
    fn a_shaped_surface_follows_its_samples() {
        let race = StillWater::shaped(Vec2::new(0.0, -2.0), Vec2::new(10.0, 2.0), 0.5, |x, z| {
            let bed = -0.05 * x;
            Some((bed + 0.3, if z.abs() < 1.0 { bed } else { bed + 1.0 }))
        })
        .unwrap();
        assert!((race.level() - 0.3).abs() < 1e-5);
        assert!((race.surface_at(4.0, 0.0).unwrap() - 0.1).abs() < 1e-4);
        assert_eq!(race.surface_at(4.0, 1.8), None, "the wall is dry");
        let (v, i) = race.sheet();
        assert!(!i.is_empty());
        for c in &v {
            let expect = -0.05 * c[0] + 0.3;
            assert!(
                (c[1] - expect).abs() < 0.03,
                "corner at {c:?} off the surface"
            );
        }
        assert!(
            StillWater::shaped(Vec2::ZERO, Vec2::splat(2.0), 0.5, |_, _| None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn no_floor_means_no_sheet() {
        let w = StillWater::fill(0.0, Vec2::ZERO, Vec2::splat(4.0), 0.5, |_, _| None).unwrap();
        assert!(w.is_empty() && w.sheet().1.is_empty());
        assert!(StillWater::fill(0.0, Vec2::ZERO, Vec2::ZERO, 0.5, |_, _| Some(-1.0)).is_err());
    }
}
