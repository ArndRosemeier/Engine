//! What moves in a city of some years ahead: hover cars, coaches, flyers and
//! freighters, made of curved shells with a glass canopy.
use crate::color::{rgb, Color};
use crate::error::EngineResult;
use crate::lod::LodLevel;
use crate::mesh::{Mesh, SurfaceMaterial};
use glam::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VehicleKind {
    /// A car for four that floats a hand above the lane.
    Car,
    /// A coach for thirty.
    Coach,
    /// A light craft with stub wings, for the lanes in the air.
    Flyer,
    /// A round shuttle under a dome.
    Disc,
    /// A long barge for goods, high over the roofs.
    Freighter,
}

/// The lines of a vehicle, in metres; it looks along +Z and floats `low` over
/// the ground.
struct Lines {
    long: f32,
    wide: f32,
    low: f32,
    /// Where the body ends and the glass begins.
    belt: f32,
    top: f32,
    /// How square the body is from above, and across.
    plan: f32,
    cross: f32,
    /// The canopy: its share of the width, and where it stands along.
    canopy: f32,
    from: f32,
    to: f32,
    /// Dark uprights in the glass, as shares along the canopy.
    posts: &'static [f32],
    /// How much of the canopy is roof, seen from the front.
    roof: f32,
    wings: f32,
}

/// The painted roof, along the canopy.
const ROOF: [f32; 2] = [0.34, 0.97];

impl Lines {
    /// Where the painted roof begins, around the canopy.
    fn roof_from(&self) -> f32 {
        PI * 0.5 * (1.0 - self.roof)
    }

    /// Both edges of each post, along the canopy.
    fn post_edges(&self, fine: u32) -> Vec<f32> {
        let thick = if fine > 0 { 0.006 } else { 0.0 };
        let posts = self.posts.iter();
        posts.flat_map(|&p| [p - thick, p + thick]).collect()
    }
}

impl VehicleKind {
    pub const ALL: [Self; 5] = [
        Self::Car,
        Self::Coach,
        Self::Flyer,
        Self::Disc,
        Self::Freighter,
    ];

    /// How long and how wide it is.
    #[cfg(test)]
    pub(super) fn size(self) -> glam::Vec2 {
        let l = self.lines();
        glam::Vec2::new(l.long, l.wide)
    }

    fn lines(self) -> Lines {
        let car = Lines {
            long: 4.9,
            wide: 2.0,
            low: 0.24,
            belt: 1.02,
            top: 1.66,
            plan: 3.6,
            cross: 2.7,
            canopy: 0.97,
            from: 0.13,
            to: 0.93,
            posts: &[0.4, 0.66],
            roof: 0.36,
            wings: 0.0,
        };
        match self {
            Self::Car => car,
            Self::Coach => Lines {
                long: 10.5,
                wide: 2.6,
                low: 0.28,
                belt: 1.25,
                top: 3.0,
                plan: 7.0,
                cross: 4.5,
                canopy: 0.97,
                from: 0.02,
                to: 0.98,
                posts: &[0.2, 0.36, 0.52, 0.68, 0.84],
                roof: 0.5,
                ..car
            },
            Self::Flyer => Lines {
                long: 7.2,
                wide: 2.5,
                low: -0.8,
                belt: 0.15,
                top: 0.95,
                plan: 2.3,
                cross: 2.3,
                canopy: 0.66,
                from: 0.14,
                to: 0.7,
                posts: &[0.5],
                roof: 0.14,
                wings: 2.3,
            },
            Self::Disc => Lines {
                long: 15.0,
                wide: 15.0,
                low: -1.5,
                belt: 0.0,
                top: 2.6,
                plan: 2.0,
                cross: 1.25,
                canopy: 0.42,
                from: 0.29,
                to: 0.71,
                posts: &[0.5],
                roof: 0.3,
                ..car
            },
            Self::Freighter => Lines {
                long: 34.0,
                wide: 9.0,
                low: -3.2,
                belt: 2.6,
                top: 4.4,
                plan: 5.0,
                cross: 5.0,
                canopy: 0.5,
                from: 0.04,
                to: 0.2,
                posts: &[0.5],
                roof: 0.3,
                wings: 3.0,
            },
        }
    }

    /// Its levels of detail. `paint` is its body's colour.
    pub fn lod_levels(self, paint: Color) -> EngineResult<Vec<LodLevel>> {
        let size = self.lines().long;
        Ok(vec![
            LodLevel::new(self.mesh(paint, 2)?, size * 8.0),
            LodLevel::new(self.mesh(paint, 1)?, size * 30.0),
            LodLevel::new(self.mesh(paint, 0)?, size * 260.0),
        ])
    }

    fn body(self, l: &Lines) -> Hull<'static> {
        Hull {
            z: [0.5 * l.long, -0.5 * l.long],
            half: 0.5 * l.wide,
            y: [l.low, l.belt],
            plan: l.plan,
            cross: l.cross,
            // The nose dips and the tail lifts a little.
            nose: if matches!(self, Self::Car | Self::Flyer) {
                0.55
            } else {
                1.0
            },
            sharp: if matches!(self, Self::Car | Self::Coach | Self::Freighter) {
                0.3
            } else {
                0.8
            },
            lean: 0.0,
            on: None,
        }
    }

    fn canopy<'a>(self, l: &Lines, body: &'a Hull<'a>) -> Hull<'a> {
        let at = |s: f32| (0.5 - s) * l.long;
        Hull {
            z: [at(l.from), at(l.to)],
            half: 0.5 * l.wide * l.canopy,
            // Its lower half hides in the body.
            y: [2.0 * l.belt - l.top - 0.1, l.top],
            plan: if matches!(self, Self::Coach) {
                7.0
            } else {
                2.4
            },
            cross: if matches!(self, Self::Coach) {
                5.0
            } else {
                2.7
            },
            nose: 1.0,
            sharp: 0.8,
            lean: if matches!(self, Self::Coach) {
                0.07
            } else {
                0.3
            },
            on: Some(body),
        }
    }

    /// Steps along and around a hull, for each fineness.
    const STEPS: [(usize, usize); 3] = [(10, 12), (20, 24), (44, 48)];

    /// Where the body's faces meet, along it and around it.
    fn body_cuts(self, fine: u32) -> (Vec<f32>, Vec<f32>) {
        let (nu, na) = Self::STEPS[fine.min(2) as usize];
        // A light from side to side, round the nose and round the tail.
        let bands = [0.1, 0.24, PI - 0.24, PI - 0.1];
        let seams = [0.05, 0.95, 0.395, 0.4, 0.665, 0.67];
        // A flat plate closes it at each end.
        let along = [&[-1.0][..], &cuts(nu, 0.0, 1.0, &seams), &[2.0]].concat();
        (along, cuts(na, 0.0, TAU, &bands))
    }

    /// The same for the canopy.
    fn canopy_cuts(self, l: &Lines, fine: u32) -> (Vec<f32>, Vec<f32>) {
        let (nu, na) = Self::STEPS[fine.min(2) as usize];
        let side = l.roof_from();
        let along = cuts(nu, 0.0, 1.0, &[&l.post_edges(fine)[..], &ROOF].concat());
        (along, cuts(na / 2, 0.0, PI, &[side, PI - side]))
    }

    /// Round its own middle, as it floats; `fine` 0 to 2.
    pub fn mesh(self, paint: Color, fine: u32) -> EngineResult<Mesh> {
        let l = self.lines();
        let mut all = Mesh::new();
        let body = self.body(&l);
        let (along, around) = self.body_cuts(fine);
        let trim = rgb(44, 46, 50);
        let has_doors = matches!(self, Self::Car | Self::Coach) && fine > 0;
        let part = |want: Skin| {
            body.shell(&along, &around, |u, a| {
                let up = a.sin();
                let band = a < PI && up > 0.1 && up < 0.24 && (0.0..1.0).contains(&u);
                let door = has_doors && ((0.395..0.4).contains(&u) || (0.665..0.67).contains(&u));
                let (skin, c) = if band && u < 0.05 {
                    (Skin::Lamp, rgb(255, 250, 238))
                } else if band && u > 0.95 {
                    (Skin::Lamp, rgb(255, 52, 36))
                } else if up < -0.72 {
                    (Skin::Trim, trim)
                } else if door && up > -0.5 {
                    (Skin::Trim, rgb(70, 72, 76))
                } else {
                    (Skin::Paint, paint)
                };
                (skin == want).then_some(c)
            })
        };
        for skin in [Skin::Paint, Skin::Trim, Skin::Lamp] {
            add(&mut all, part(skin)?, skin)?;
        }
        let canopy = self.canopy(&l, &body);
        let side = l.roof_from();
        let posts = l.post_edges(fine);
        let (along, around) = self.canopy_cuts(&l, fine);
        let part = |want: Skin| {
            canopy.shell(&along, &around, |u, a| {
                let over = a > side && a < PI - side && u > ROOF[0] && u < ROOF[1];
                let post = posts.chunks(2).any(|p| u > p[0] && u < p[1]);
                let (skin, c) = if over {
                    (Skin::Paint, paint)
                } else if post {
                    (Skin::Trim, trim)
                } else {
                    (Skin::Glass, rgb(64, 76, 84))
                };
                (skin == want).then_some(c)
            })
        };
        for skin in [Skin::Paint, Skin::Trim, Skin::Glass] {
            add(&mut all, part(skin)?, skin)?;
        }
        if l.wings > 0.0 {
            for side in [-1.0f32, 1.0] {
                add(&mut all, wing(&l, side, paint)?, Skin::Paint)?;
            }
        }
        Ok(all)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Skin {
    Paint,
    Trim,
    Glass,
    Lamp,
}

fn add(all: &mut Mesh, mut part: Mesh, skin: Skin) -> EngineResult<()> {
    if part.point_count() == 0 {
        return Ok(());
    }
    let (roughness, metallic, emission) = match skin {
        Skin::Paint => (0.26, 0.25, 0.0),
        Skin::Trim => (0.6, 0.2, 0.0),
        Skin::Glass => (0.04, 0.45, 0.0),
        Skin::Lamp => (0.3, 0.0, 2.2),
    };
    part.set_surface_material(SurfaceMaterial {
        roughness,
        metallic,
        emission,
        ..SurfaceMaterial::DEFAULT
    });
    all.append_translated(&part, Vec3::ZERO)
}

/// `n` even steps with some further lines among them.
fn cuts(n: usize, lo: f32, hi: f32, more: &[f32]) -> Vec<f32> {
    // A step beside a line of its own would be a sliver.
    let near = (hi - lo) / n as f32 * 0.3;
    let mut all: Vec<f32> = (0..=n)
        .map(|i| lo + (hi - lo) * i as f32 / n as f32)
        .filter(|&s| s == lo || s == hi || more.iter().all(|m| (m - s).abs() > near))
        .chain(more.iter().copied())
        .collect();
    all.sort_by(f32::total_cmp);
    all.dedup();
    all
}

fn power(v: f32, p: f32) -> f32 {
    v.abs().powf(p).copysign(v)
}

/// A closed rounded body between two ends.
struct Hull<'a> {
    z: [f32; 2],
    half: f32,
    y: [f32; 2],
    plan: f32,
    cross: f32,
    nose: f32,
    /// How blunt its ends are: 1 comes to a point, 0 is cut off.
    sharp: f32,
    /// How much narrower and shorter it is at its top.
    lean: f32,
    /// What its upper half stands on: its rim comes down to that wherever it
    /// would hang in the air.
    on: Option<&'a Hull<'a>>,
}

impl Hull<'_> {
    /// How high its skin is at a place, seen from above; `None` beside it.
    fn top_at(&self, x: f32, z: f32) -> Option<f32> {
        let u = (z - self.z[0]) / (self.z[1] - self.z[0]);
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let s = (1.0 - 2.0 * u).clamp(-1.0, 1.0).acos() / PI;
        let wide = self.at(s, 0.0).x;
        let c = (x.abs() / wide.max(1e-4)).powf(self.cross * 0.5);
        (c <= 1.0).then(|| self.at(s, c.acos()).y)
    }

    /// `s` along it from the front, 0 to 1; `a` around it, 0 at +X, upwards.
    fn at(&self, s: f32, a: f32) -> Vec3 {
        // Closer together where it rounds off.
        let u = 0.5 - 0.5 * (s.clamp(0.0, 1.0) * PI).cos();
        let blunt = if self.sharp < 0.5 { 0.9985 } else { 1.0 };
        let t = (2.0 * u - 1.0).clamp(-blunt, blunt);
        let e = (1.0 - t.abs().powf(self.plan))
            .max(0.0)
            .powf(1.0 / self.plan);
        let mid = 0.5 * (self.y[0] + self.y[1]);
        let tall = 0.5 * (self.y[1] - self.y[0]);
        let dip = 1.0 - (1.0 - self.nose) * crate::rng::smoothstep(0.62, 0.0, u);
        let lift = mid - tall * (1.0 - dip) * 0.55;
        let q = 2.0 / self.cross;
        let e = if (0.0..=1.0).contains(&s) { e } else { 0.0 };
        let up = e.powf(self.sharp) * power(a.sin(), q);
        let lean = 1.0 - self.lean * up.max(0.0).powi(2);
        // Ahead it leans back further than behind: a windscreen.
        let z = self.z[0] + (self.z[1] - self.z[0]) * u;
        let heart = self.z[0] * 0.4 + self.z[1] * 0.6;
        let mut p = Vec3::new(
            self.half * e * power(a.cos(), q) * lean,
            lift + tall * dip * up,
            heart + (z - heart) * lean,
        );
        if let Some(on) = self.on.filter(|_| (-0.01..PI + 0.01).contains(&a)) {
            // Measured under the rim, a little into the skin there.
            let rim = self.half * e * if a.cos() < 0.0 { -1.0 } else { 1.0 };
            let under = on.top_at(rim * a.cos().abs().min(1.0), z);
            let deep = 0.05 * (on.y[1] - on.y[0]);
            let base = under.map_or(mid, |y| y - deep).min(mid);
            p.y -= (mid - base) * (1.0 - up.clamp(0.0, 1.0));
        }
        p
    }

    fn normal(&self, s: f32, a: f32) -> Vec3 {
        if self.sharp < 0.5 && !(0.0..=1.0).contains(&s) {
            return Vec3::Z * (0.5 - s).signum();
        }
        let h = 0.004;
        let s = s.clamp(0.02, 0.98);
        let along = self.at(s + h, a) - self.at(s - h, a);
        // What stands on another ends at its rim: past that it runs on elsewhere.
        let (lo, hi) = match self.on {
            Some(_) => ((a - h * 4.0).max(0.0), (a + h * 4.0).min(PI)),
            None => (a - h * 4.0, a + h * 4.0),
        };
        let about = self.at(s, hi) - self.at(s, lo);
        along.cross(about).normalize_or(Vec3::Y)
    }

    fn shell(
        &self,
        along: &[f32],
        around: &[f32],
        pick: impl Fn(f32, f32) -> Option<Color>,
    ) -> EngineResult<Mesh> {
        let mut m = Mesh::new();
        for s in along.windows(2) {
            for a in around.windows(2) {
                let Some(c) = pick(0.5 * (s[0] + s[1]), 0.5 * (a[0] + a[1])) else {
                    continue;
                };
                let corners = [(s[0], a[0]), (s[1], a[0]), (s[1], a[1]), (s[0], a[1])];
                let p = corners.map(|(s, a)| self.at(s, a));
                // Towards an end a cell closes to a triangle.
                let mut ids = Vec::with_capacity(4);
                for (i, (s, a)) in corners.into_iter().enumerate() {
                    if p[..i].iter().any(|o| o.distance(p[i]) < 1e-4) {
                        continue;
                    }
                    let id = m.add_point(p[i])?;
                    m.set_point_color(id, c)?;
                    m.set_point_normal(id, self.normal(s, a))?;
                    ids.push(id);
                }
                match ids[..] {
                    [a, b, c] => m.add_triangle(a, b, c)?,
                    [a, b, c, d] => m.add_quad(a, b, c, d)?,
                    _ => {}
                }
            }
        }
        Ok(m)
    }
}

/// A short swept wing with a thick root.
fn wing(l: &Lines, side: f32, c: Color) -> EngineResult<Mesh> {
    let mut m = Mesh::new();
    let y = l.low + (l.belt - l.low) * 0.45;
    let (root, tip) = (l.wide * 0.4, l.wide * 0.5 + l.wings);
    // The outline of a section, as seen from the side: ahead, and up.
    let ring = |x: f32, z: f32, chord: f32, thick: f32| {
        [
            Vec2::new(0.5, 0.0),
            Vec2::new(0.1, 0.5),
            Vec2::new(-0.5, 0.05),
            Vec2::new(0.1, -0.5),
        ]
        .map(|p| Vec3::new(x * side, y + p.y * thick, z + p.x * chord))
    };
    let a = ring(root, -l.long * 0.12, l.long * 0.34, l.wings * 0.13);
    let b = ring(tip, -l.long * 0.24, l.long * 0.16, l.wings * 0.04);
    let mut face = |p: [Vec3; 4]| -> EngineResult<()> {
        let p = if side > 0.0 {
            p
        } else {
            [p[3], p[2], p[1], p[0]]
        };
        let ids = p.map(|v| m.add_point(v));
        let [a, b, c2, d] = ids;
        let ids = [a?, b?, c2?, d?];
        for i in ids {
            m.set_point_color(i, c)?;
        }
        m.add_quad(ids[0], ids[1], ids[2], ids[3])
    };
    for i in 0..4 {
        let j = (i + 1) % 4;
        face([a[i], b[i], b[j], a[j]])?;
    }
    face([b[0], b[3], b[2], b[1]])?;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether a place is within a closed mesh: an odd number of its faces lie
    /// over it.
    fn within(mesh: &crate::mesh::BuiltMesh, p: Vec3) -> bool {
        let over = mesh.indices.chunks_exact(3).filter(|t| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize] - p);
            let side = |a: Vec3, b: Vec3| a.x * b.z - a.z * b.x;
            let w = [side(b, c), side(c, a), side(a, b)];
            let sum: f32 = w.iter().sum();
            let about = w.iter().all(|w| *w > 0.0) || w.iter().all(|w| *w < 0.0);
            about && (w[0] * a.y + w[1] * b.y + w[2] * c.y) / sum > 0.0
        });
        over.count() % 2 == 1
    }

    /// As they are drawn: from flat faces, coarse ones from afar.
    #[test]
    #[ignore = "full"]
    fn a_canopys_rim_lies_within_its_body_all_the_way_round() {
        let mut faults = Vec::new();
        for kind in VehicleKind::ALL {
            let l = kind.lines();
            let body = kind.body(&l);
            let canopy = kind.canopy(&l, &body);
            for fine in 0..3 {
                let (along, around) = kind.body_cuts(fine);
                let skin = body.shell(&along, &around, |_, _| Some(Color::WHITE));
                let skin = skin.unwrap().build();
                let (rim, _) = kind.canopy_cuts(&l, fine);
                // Glass told to look inwards would show what is behind it.
                let inward = (rim.iter().flat_map(|s| [(*s, 0.0), (*s, PI)]))
                    .filter(|(s, _)| (0.1..0.9).contains(s))
                    .filter(|(s, a)| canopy.normal(*s, *a).x * a.cos() < 0.1)
                    .count();
                if inward > 0 {
                    faults.push(format!(
                        "{kind:?} {fine}: {inward} normals of its rim look inwards"
                    ));
                }
                let mut open = Vec::new();
                for s in rim.windows(2) {
                    for a in [0.0, PI] {
                        let (from, to) = (canopy.at(s[0], a), canopy.at(s[1], a));
                        for t in [0.03, 0.27, 0.51, 0.77, 0.97] {
                            let p = from.lerp(to, t);
                            // (The plane of symmetry runs along edges.)
                            if p.x.abs() > 0.02 && !within(&skin, p) {
                                open.push(p);
                            }
                        }
                    }
                }
                if let Some(first) = open.first() {
                    faults.push(format!("{kind:?} {fine}: {} open, {first}", open.len()));
                }
            }
        }
        assert!(faults.is_empty(), "{faults:#?}");
    }
}
