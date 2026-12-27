//! Round masonry: towers, lighthouses, columns and spires of curved blocks
//! laid in courses round a dark core, whole, sheared clean along a slanted
//! plane, or snapped off with a ragged top.

use super::{add_block, finish, quad, Architecture, Layer, Masonry, Mesh, Rng};
use crate::error::{EngineError, EngineResult};
use crate::place::Place;
use glam::Vec3;

/// A round tower or column: its foot at `y = 0`, centred on x and z.
#[derive(Clone, Debug, PartialEq)]
pub struct Tower {
    /// Radius at the foot and at the full height (m): equal for a column,
    /// smaller at the top for a tapering tower.
    pub radius: [f32; 2],
    /// Full height (m), before any shear.
    pub height: f32,
    /// A top cut off along a slanted plane, if any.
    pub shear: Option<Shear>,
}

/// Where a tower ends: a plane from `low` on one side to `high` on the
/// other (heights at the foot's rim, metres). `toward_deg` is the yaw of the
/// high side (0 = +Z, 90 = +X). With `ragged` 0 the blocks are cut clean
/// along the plane (a sheared spire); above 0 whole blocks fall out up to
/// that far below it, so the top is broken (a snapped pillar).
#[derive(Clone, Debug, PartialEq)]
pub struct Shear {
    pub low: f32,
    pub high: f32,
    pub toward_deg: f32,
    pub ragged: f32,
}

impl Tower {
    /// A straight column of one radius.
    pub fn column(radius: f32, height: f32) -> Self {
        Self {
            radius: [radius, radius],
            height,
            shear: None,
        }
    }

    fn radius_at(&self, y: f32) -> f32 {
        let t = (y / self.height).clamp(0.0, 1.0);
        self.radius[0] + (self.radius[1] - self.radius[0]) * t
    }

    /// Height of the top at (x, z): the full height, or the shear plane.
    pub fn top_at(&self, x: f32, z: f32) -> f32 {
        match &self.shear {
            None => self.height,
            Some(s) => {
                let (sin, cos) = s.toward_deg.to_radians().sin_cos();
                let along = (x * sin + z * cos) / self.radius[0];
                let mid = (s.low + s.high) * 0.5;
                (mid + (s.high - s.low) * 0.5 * along).min(self.height)
            }
        }
    }

    fn validate(&self) -> EngineResult<()> {
        let [r0, r1] = self.radius;
        let mut ok = self.height.is_finite()
            && r0.is_finite()
            && r1.is_finite()
            && r0 >= 0.3
            && r1 >= 0.3
            && r0 <= 24.0
            && r1 <= 24.0
            && (0.5..=160.0).contains(&self.height);
        if let Some(s) = &self.shear {
            ok &= s.toward_deg.is_finite()
                && s.ragged.is_finite()
                && (0.0..=8.0).contains(&s.ragged)
                && s.low >= 0.3
                && s.high >= s.low
                && s.low <= self.height;
        }
        if ok {
            Ok(())
        } else {
            Err(EngineError::InvalidValue(format!(
                "masonry tower {self:?}: radii 0.3 to 24 m, height 0.5 to 160 m, shear inside it"
            )))
        }
    }
}

impl Architecture {
    /// A round masonry tower or column ([`Tower`]): curved blocks in courses
    /// that break joint, chamfered and chipped like the other masonry, over
    /// a dark core. Its solids are an octagon of two boxes up to the lowest
    /// point of the top.
    ///
    /// ```no_run
    /// use engine::prelude::*;
    /// # fn demo(world: &mut World) -> EngineResult<()> {
    /// let m = Masonry::default();
    /// // A lighthouse that narrows as it rises.
    /// let light = Architecture::tower(&Tower { radius: [4.5, 3.2], height: 28.0, shear: None }, &m, 1)?;
    /// // A spire cut clean along a slanted plane, 18 m on one side, 34 m on the other.
    /// let spire = Tower {
    ///     shear: Some(Shear { low: 18.0, high: 34.0, toward_deg: 120.0, ragged: 0.0 }),
    ///     ..Tower { radius: [5.0, 2.5], height: 40.0, shear: None }
    /// };
    /// let spire = Architecture::tower(&spire, &m, 2)?;
    /// world.spawn(light.into_mesh());
    /// world.spawn(spire.into_mesh());
    /// # Ok(()) }
    /// ```
    pub fn tower(t: &Tower, m: &Masonry, seed: u32) -> EngineResult<Self> {
        m.validate()?;
        t.validate()?;
        let mut l = Layer {
            m,
            rng: Rng::from(&["masonry", "tower"], seed),
            blocks: vec![],
        };
        let top_y = t.shear.as_ref().map_or(t.height, |s| s.high.min(t.height));
        let low_y = t.shear.as_ref().map_or(t.height, |s| s.low.min(t.height));
        let ragged = t.shear.as_ref().map_or(0.0, |s| s.ragged);
        let clean = t.shear.is_some() && ragged == 0.0;
        let courses = l.courses(0.0, top_y);
        let j = m.joint * 0.5;
        let mut drop = Rng::from(&["masonry", "tower", "ruin"], seed);
        let phase = [drop.range(0.0, 6.3), drop.range(0.0, 6.3)];
        let mean_block = (m.block[0] + m.block[1]) * 0.5;
        // Inside the shell, rings of blocks fill the top band, so a cut or
        // a break shows stone laid through, not a flat core. Below the band
        // the core stands, out of sight.
        let band = ragged + 1.0;
        let fill_below = if t.shear.is_some() {
            (low_y - band).max(0.0)
        } else {
            (t.height - m.course[1] * 1.5).max(0.0)
        };
        // A drum, wider than it is high, may lie on its side, and a cone may
        // jut over a tower as its roof: its foot shows stone laid through
        // like its top. Otherwise one looks into a shell.
        let drum = t.shear.is_none() && t.height < t.radius[0] * 2.5;
        let ring_w = (m.block[0] * 0.8).max(m.depth * 1.5);
        for (ci, &(y0, y1)) in courses.iter().enumerate() {
            let (r0, r1) = (t.radius_at(y0), t.radius_at(y1));
            // (outside radius at foot, at top, inside at foot, at top, shell)
            let mut rings = vec![(r0, r1, r0 - m.depth, r1 - m.depth, true)];
            let foot = drum && ci == 0;
            if y1 > fill_below || foot {
                let mut k = 0.0;
                loop {
                    let (o0, o1) = (r0 - m.depth - k * ring_w, r1 - m.depth - k * ring_w);
                    if o0.min(o1) <= 0.05 {
                        break;
                    }
                    let (i0, i1) = (o0 - ring_w, o1 - ring_w);
                    let last = i0.min(i1) < ring_w * 0.6;
                    rings.push((
                        o0,
                        o1,
                        if last { 0.0 } else { i0 },
                        if last { 0.0 } else { i1 },
                        false,
                    ));
                    if last {
                        break;
                    }
                    k += 1.0;
                }
            }
            for (o0, o1, i0, i1, shell) in rings {
                let rm = (o0 + o1) * 0.5;
                let mid_r = (rm + (i0 + i1) * 0.5) * 0.5;
                let n = ((std::f32::consts::TAU * rm / mean_block).round() as usize)
                    .max(if shell { 6 } else { 3 });
                let step = std::f32::consts::TAU / n as f32;
                let offset = l.rng.range(0.0, step);
                for i in 0..n {
                    let a0 = offset + step * i as f32;
                    let a1 = a0 + step;
                    let (ms, mc) = ((a0 + a1) * 0.5).sin_cos();
                    let plane = t.top_at(ms * mid_r, mc * mid_r);
                    if !shell && !foot && y1 < plane - band {
                        continue;
                    }
                    if t.shear.is_some() {
                        // A break wanders round the column, the same through
                        // every ring (the middle stands a little higher), with
                        // a little play block by block.
                        let a = (a0 + a1) * 0.5;
                        let wave = 0.5
                            + 0.32 * (2.0 * a + phase[0]).sin()
                            + 0.22 * (5.0 * a + phase[1]).sin()
                            + drop.range(-0.15, 0.15);
                        let inner = if shell { 1.0 } else { 0.75 };
                        let fall = ragged * wave.clamp(0.0, 1.0) * inner;
                        if y0 + 0.04 >= plane - fall {
                            continue;
                        }
                        if ragged > 0.0 && (y0 + y1) * 0.5 > plane - fall {
                            continue;
                        }
                    }
                    let last = ci + 1 == courses.len() || (t.shear.is_some() && y1 > low_y - band);
                    if shell && ci > 0 && !last && l.rng.chance(m.missing) {
                        continue;
                    }
                    let proud = if shell {
                        l.rng.range(-0.5, 1.0) * m.proud
                    } else {
                        0.0
                    };
                    let mut c = [Vec3::ZERO; 8];
                    for (k, cc) in c.iter_mut().enumerate() {
                        let up = k & 2 != 0;
                        let r_out = if up { o1 } else { o0 };
                        let r_in = if up { i1 } else { i0 };
                        let ja = j / r_out.max(0.2);
                        let a = if k & 1 == 0 { a0 + ja } else { a1 - ja };
                        let y = if up { y1 - j } else { y0 + j };
                        let rr = if k & 4 == 0 {
                            (r_in + j).min(r_out - 0.05).max(0.0)
                        } else {
                            r_out + proud - if shell { 0.0 } else { j }
                        };
                        let (s, co) = a.sin_cos();
                        *cc = Vec3::new(s * rr, y, co * rr);
                    }
                    if clean {
                        // The cut runs through the blocks: they end on it. A
                        // block whose foot is within a hand of the cut is
                        // left out and the one below reaches up to it, so
                        // the cut face is whole and has no slivers.
                        const HAND: f32 = 0.15;
                        let cut = |p: Vec3| t.top_at(p.x, p.z);
                        if [0usize, 1, 4, 5]
                            .iter()
                            .all(|&k| c[k].y + HAND >= cut(c[k]))
                        {
                            continue;
                        }
                        for k in [0usize, 1, 4, 5] {
                            let foot = c[k].y.min(cut(c[k]) - HAND);
                            c[k].y = foot;
                            let top = c[k | 2];
                            let h = cut(top);
                            c[k | 2].y =
                                if h - top.y < HAND { h } else { top.y.min(h) }.max(foot + 0.05);
                        }
                    }
                    l.block(c, shell);
                }
            }
        }
        let mut mesh = Mesh::new();
        for blk in &l.blocks {
            add_block(&mut mesh, blk, m, f32::INFINITY)?;
        }
        add_core(&mut mesh, t, m.depth, fill_below, drum)?;
        finish(&mut mesh, seed);
        // Two boxes turned 45 degrees apart: an octagon inside the round.
        let r = t.radius[0].max(t.radius[1]) * 0.92;
        let solid_h = low_y - ragged;
        let mut solids = vec![];
        if solid_h > 0.1 {
            for yaw in [0.0f32, 45.0] {
                solids.push((
                    Place::new(0.0, solid_h * 0.5, 0.0).with_yaw_deg(yaw),
                    Vec3::new(r * 0.83, solid_h * 0.5, r * 0.83),
                ));
            }
        }
        Ok(Self {
            mesh,
            solids,
            opening: None,
        })
    }
}

/// Push a quad so its normal points along `out`.
fn quad_out(mesh: &mut Mesh, mut p: [Vec3; 4], out: Vec3) -> EngineResult<()> {
    if (p[1] - p[0]).cross(p[2] - p[0]).dot(out) < 0.0 {
        p.reverse();
    }
    quad(mesh, p)
}

/// The dark core behind the blocks, up to `top` (under the filled band),
/// seen through joints and holes, with a cap. A `drum` shows its foot, so its
/// core is closed there too, a hand inside the first course.
fn add_core(mesh: &mut Mesh, t: &Tower, depth: f32, top: f32, drum: bool) -> EngineResult<()> {
    let segs = 40;
    let top = top.max(0.05);
    let core_r = |y: f32| (t.radius_at(y) - depth).max(0.05);
    let mut cap = vec![];
    for i in 0..segs {
        let a0 = std::f32::consts::TAU * i as f32 / segs as f32;
        let a1 = std::f32::consts::TAU * (i + 1) as f32 / segs as f32;
        let d0 = Vec3::new(a0.sin(), 0.0, a0.cos());
        let d1 = Vec3::new(a1.sin(), 0.0, a1.cos());
        let u0 = d0 * core_r(top) + Vec3::Y * top;
        let u1 = d1 * core_r(top) + Vec3::Y * top;
        quad_out(
            mesh,
            [d0 * core_r(0.0), d1 * core_r(0.0), u1, u0],
            (d0 + d1) * 0.5,
        )?;
        cap.push(u0);
    }
    let centre = Vec3::Y * top;
    for i in 0..cap.len() {
        let (a, b) = (cap[i], cap[(i + 1) % cap.len()]);
        quad_out(mesh, [centre, a, b, centre], Vec3::Y)?;
        if drum {
            let y = top.min(0.2);
            let at = |p: Vec3| Vec3::new(p.x, 0.0, p.z).normalize() * core_r(y) + Vec3::Y * y;
            let foot = Vec3::Y * y;
            quad_out(mesh, [foot, at(a), at(b), foot], Vec3::NEG_Y)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drum lying on its side shows its foot: no ray up through it may pass.
    #[test]
    fn a_drum_is_laid_through_at_both_ends() {
        let m = Masonry {
            course: [0.9, 1.2],
            block: [1.4, 2.4],
            ..Masonry::default()
        };
        let built = Architecture::tower(&Tower::column(2.7, 2.4), &m, 3).unwrap();
        let mesh = built.mesh().build();
        let faces_down = |x: f32, z: f32| {
            mesh.indices.chunks_exact(3).any(|f| {
                let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[f[k] as usize]);
                let n = (b - a).cross(c - a);
                let side = |p: Vec3, q: Vec3| (q.x - p.x) * (z - p.z) - (q.z - p.z) * (x - p.x);
                let s = [side(a, b), side(b, c), side(c, a)];
                let within = s.iter().all(|v| *v >= 0.0) || s.iter().all(|v| *v <= 0.0);
                within && n.y < 0.0 && a.y.max(b.y).max(c.y) < 0.3
            })
        };
        let spots = (0..60).map(|i| (i as f32 * 2.4, 0.3 + 2.0 * (i as f32 * 0.618).fract()));
        let open = spots
            .filter(|(a, r)| !faces_down(a.sin() * r, a.cos() * r))
            .count();
        assert!(open <= 6, "{open} of 60 rays pass the foot (joints may)");
    }

    #[test]
    #[ignore = "full"]
    fn towers_stay_inside_their_round_and_their_cut() {
        let m = Masonry::default();
        let whole = Tower {
            radius: [4.0, 3.0],
            height: 20.0,
            shear: None,
        };
        let a = Architecture::tower(&whole, &m, 4).unwrap();
        let (lo, hi) = a.mesh().bounds().unwrap();
        assert!(lo.y > -0.05 && hi.y < 20.1, "{lo} {hi}");
        assert!(hi.x < 4.1 && lo.z > -4.1, "{lo} {hi}");
        assert_eq!(a.solids().len(), 2);
        // Sheared clean: every point lies under the plane (blocks' proud
        // faces and chamfers allowed a few centimetres).
        let cut = Tower {
            shear: Some(Shear {
                low: 8.0,
                high: 16.0,
                toward_deg: 90.0,
                ragged: 0.0,
            }),
            ..whole.clone()
        };
        let s = Architecture::tower(&cut, &m, 4).unwrap();
        for tri in s.mesh().triangles() {
            for p in tri {
                assert!(p.y <= cut.top_at(p.x, p.z) + 0.15, "{p} over the cut");
            }
        }
        assert!(s.mesh().face_count() < a.mesh().face_count());
        // Snapped: ragged, so lower than the plane in places, and fewer blocks.
        let snapped = Tower {
            shear: Some(Shear {
                ragged: 2.0,
                ..cut.shear.clone().unwrap()
            }),
            ..whole.clone()
        };
        let r = Architecture::tower(&snapped, &m, 4).unwrap();
        let top = r.mesh().bounds().unwrap().1.y;
        assert!(top < 16.2 && top > 10.0, "{top}");
        assert!(Architecture::tower(&Tower::column(0.1, 3.0), &m, 1).is_err());
    }
}
