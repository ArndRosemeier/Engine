//! Crisp glowing lines in the world: halos, sigils, crystal lattices,
//! runes on the ground, lightning.
//!
//! Spell art leans on thin, sharp geometry next to soft volumes: a
//! hairline halo over a healed head, the lattice of a charm, a rune circle
//! under a caster, a forked bolt. An [`FxLine`] is a polyline of light
//! drawn as a soft-edged ribbon that always faces the camera, `width`
//! metres wide, glowing `color` × `glow` (bloom starts around 1). The
//! [`shapes`] module makes the usual figures as point lists.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World) -> EngineResult<()> {
//! let halo = shapes::polygon(Vec3::new(0.0, 2.1, 0.0), Vec3::Y, 0.3, 7, 0.0);
//! let id = world.fx_lines_mut().spawn(FxLine::closed(halo, rgb(255, 220, 150)).glow(4.0))?;
//! world.fx_lines_mut().remove(id);
//! # Ok(()) }
//! ```
use crate::portal::SpaceId;
use crate::{Color, EngineError, EngineResult};
use glam::Vec3;

/// Most line segments drawn at once, over all lines.
pub const MAX_FX_LINE_SEGMENTS: usize = 8192;

/// A polyline of light.
#[derive(Clone, Debug, PartialEq)]
pub struct FxLine {
    pub points: Vec<Vec3>,
    /// Joins the last point back to the first.
    pub closed: bool,
    /// Line width in metres.
    pub width: f32,
    pub color: Color,
    /// Brightness in linear light.
    pub glow: f32,
    /// Fades the whole line (0 gone, 1 full).
    pub opacity: f32,
}

impl FxLine {
    pub fn open(points: Vec<Vec3>, color: Color) -> Self {
        Self {
            points,
            closed: false,
            width: 0.012,
            color,
            glow: 3.0,
            opacity: 1.0,
        }
    }
    pub fn closed(points: Vec<Vec3>, color: Color) -> Self {
        Self {
            closed: true,
            ..Self::open(points, color)
        }
    }
    pub fn width(mut self, w: f32) -> Self {
        self.width = w;
        self
    }
    pub fn glow(mut self, g: f32) -> Self {
        self.glow = g;
        self
    }
    pub fn opacity(mut self, o: f32) -> Self {
        self.opacity = o;
        self
    }

    /// The line's segments, end to end.
    pub fn segments(&self) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
        let n = self.points.len();
        let count = if self.closed && n > 2 {
            n
        } else {
            n.saturating_sub(1)
        };
        (0..count).map(move |i| (self.points[i], self.points[(i + 1) % n]))
    }

    pub fn validate(&self) -> EngineResult<()> {
        let finite = self.points.iter().all(|p| p.is_finite())
            && self.width.is_finite()
            && self.glow.is_finite()
            && self.opacity.is_finite();
        if !finite {
            return Err(EngineError::InvalidValue(
                "fx line: every number must be finite".into(),
            ));
        }
        if !(0.0005..=5.0).contains(&self.width) || self.glow < 0.0 {
            return Err(EngineError::InvalidValue(format!(
                "fx line width must be 0.0005 to 5 m and glow not negative, got {} and {}",
                self.width, self.glow
            )));
        }
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(EngineError::InvalidValue(format!(
                "fx line opacity must be 0 to 1, got {}",
                self.opacity
            )));
        }
        Ok(())
    }
}

/// A line made with [`FxLines::spawn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FxLineId(u64);

/// The world's glowing lines (`World::fx_lines_mut`).
#[derive(Debug, Default)]
pub struct FxLines {
    items: Vec<(FxLineId, FxLine, SpaceId)>,
    next: u64,
}

impl FxLines {
    pub fn spawn(&mut self, line: FxLine) -> EngineResult<FxLineId> {
        self.spawn_in(SpaceId::DEFAULT, line)
    }

    /// [`Self::spawn`] in `space`: drawn only in views of that space (the
    /// outdoor space's views draw every other space's too, unless a
    /// [`crate::world::ScreenView`] shows it).
    pub fn spawn_in(&mut self, space: SpaceId, line: FxLine) -> EngineResult<FxLineId> {
        line.validate()?;
        self.next += 1;
        let id = FxLineId(self.next);
        self.items.push((id, line, space));
        Ok(id)
    }
    /// Change a line in place (points, colour, fade). Checked when drawn:
    /// a bad one is skipped for that frame.
    pub fn get_mut(&mut self, id: FxLineId) -> Option<&mut FxLine> {
        self.items
            .iter_mut()
            .find(|(i, _, _)| *i == id)
            .map(|(_, v, _)| v)
    }
    pub fn get(&self, id: FxLineId) -> Option<&FxLine> {
        self.items
            .iter()
            .find(|(i, _, _)| *i == id)
            .map(|(_, v, _)| v)
    }
    pub fn remove(&mut self, id: FxLineId) -> bool {
        let before = self.items.len();
        self.items.retain(|(i, _, _)| *i != id);
        before != self.items.len()
    }
    pub fn clear(&mut self) {
        self.items.clear();
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    /// Those in a space `show` accepts.
    pub(crate) fn visible(&self, show: impl Fn(SpaceId) -> bool) -> impl Iterator<Item = &FxLine> {
        self.items
            .iter()
            .filter(move |(_, _, s)| show(*s))
            .map(|(_, v, _)| v)
            .filter(|v| v.opacity > 0.0 && v.glow > 0.0 && v.validate().is_ok())
    }
}

/// Figures for [`FxLine`]s, as point lists.
pub mod shapes {
    use glam::{Quat, Vec3};

    /// Two unit vectors at right angles to `normal`.
    fn basis(normal: Vec3) -> (Vec3, Vec3) {
        let n = normal.normalize_or(Vec3::Y);
        let up = if n.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let a = up.cross(n).normalize();
        (a, n.cross(a))
    }

    /// A regular polygon (`sides` ≥ 3) of `radius` around `center`, in
    /// the plane facing `normal`, turned by `turn` radians.
    pub fn polygon(center: Vec3, normal: Vec3, radius: f32, sides: u32, turn: f32) -> Vec<Vec3> {
        let (a, b) = basis(normal);
        let n = sides.max(3);
        (0..n)
            .map(|i| {
                let t = turn + i as f32 / n as f32 * std::f32::consts::TAU;
                center + (a * t.cos() + b * t.sin()) * radius
            })
            .collect()
    }

    /// A star polygon: every `step`-th corner of `points` corners joined
    /// ({7/2}, {7/3}, {8/3}): the figure of a rune or a seal.
    pub fn star(
        center: Vec3,
        normal: Vec3,
        radius: f32,
        points: u32,
        step: u32,
        turn: f32,
    ) -> Vec<Vec3> {
        let corners = polygon(center, normal, radius, points, turn);
        let n = corners.len();
        let step = (step.max(1) as usize) % n.max(1);
        let mut out = Vec::new();
        let mut i = 0;
        for _ in 0..n {
            out.push(corners[i]);
            i = (i + step.max(1)) % n;
        }
        out
    }

    /// The edges of an icosahedron of `radius` turned by `rotation`, as
    /// separate two-point lines: a crystal cage.
    pub fn lattice(center: Vec3, radius: f32, rotation: Quat) -> Vec<[Vec3; 2]> {
        let g = (1.0 + 5f32.sqrt()) * 0.5;
        let raw = [
            (-1.0, g, 0.0),
            (1.0, g, 0.0),
            (-1.0, -g, 0.0),
            (1.0, -g, 0.0),
            (0.0, -1.0, g),
            (0.0, 1.0, g),
            (0.0, -1.0, -g),
            (0.0, 1.0, -g),
            (g, 0.0, -1.0),
            (g, 0.0, 1.0),
            (-g, 0.0, -1.0),
            (-g, 0.0, 1.0),
        ];
        let v: Vec<Vec3> = raw
            .iter()
            .map(|&(x, y, z)| center + rotation * Vec3::new(x, y, z).normalize() * radius)
            .collect();
        let edge = 2.0 / (1.0 + g * g).sqrt() * radius;
        let mut out = Vec::new();
        for i in 0..v.len() {
            for j in i + 1..v.len() {
                if (v[i].distance(v[j]) - edge).abs() < edge * 0.1 {
                    out.push([v[i], v[j]]);
                }
            }
        }
        out
    }

    /// A forked bolt from `a` to `b`: a jagged main path of `steps`
    /// pieces kicked sideways by up to `jag` × its length, each piece
    /// broken again into three smaller kinks, from `seed`.
    pub fn lightning(a: Vec3, b: Vec3, steps: u32, jag: f32, seed: u32) -> Vec<Vec3> {
        let n = steps.max(2);
        let d = b - a;
        let (x, y) = basis(d);
        let len = d.length();
        let mut h = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let mut rnd = move || {
            h ^= h << 13;
            h ^= h >> 17;
            h ^= h << 5;
            (h as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let coarse: Vec<Vec3> = (0..=n)
            .map(|i| {
                let t = i as f32 / n as f32;
                let kick = if i == 0 || i == n {
                    0.0
                } else {
                    jag * len * (1.0 - (2.0 * t - 1.0).powi(4))
                };
                a + d * t + (x * rnd() + y * rnd()) * kick * 0.5
            })
            .collect();
        let piece = len / n as f32;
        let mut out = vec![coarse[0]];
        for w in coarse.windows(2) {
            for k in 1..=3 {
                let p = w[0].lerp(w[1], k as f32 / 3.0);
                let kick = if k == 3 { 0.0 } else { piece * 0.18 };
                out.push(p + (x * rnd() + y * rnd()) * kick);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn shapes_close_and_lattices_have_thirty_edges() {
        let ring = shapes::polygon(Vec3::ZERO, Vec3::Y, 1.0, 6, 0.0);
        assert_eq!(ring.len(), 6);
        assert!(ring
            .iter()
            .all(|p| (p.length() - 1.0).abs() < 1e-4 && p.y.abs() < 1e-4));
        let line = FxLine::closed(ring, Color::WHITE);
        assert_eq!(line.segments().count(), 6);
        assert_eq!(shapes::star(Vec3::ZERO, Vec3::Y, 1.0, 7, 3, 0.0).len(), 7);
        assert_eq!(
            shapes::lattice(Vec3::ZERO, 1.0, glam::Quat::IDENTITY).len(),
            30
        );
        let bolt = shapes::lightning(Vec3::ZERO, Vec3::X * 4.0, 8, 0.2, 3);
        assert_eq!(bolt.len(), 25);
        assert!(bolt[24].distance(Vec3::X * 4.0) < 1e-4);
        assert_eq!(bolt[0], Vec3::ZERO);
        assert!(FxLine::open(bolt, Color::WHITE)
            .width(0.0)
            .validate()
            .is_err());
    }
}
