//! Fill the arcs between actual bridge ends. Only those arcs get railings.
//! The angular order is independent of the order in which streets were built.
use crate::{
    city::COURT,
    crossing::{rail, rib, Works},
    life, pavilion,
};
use engine::{prelude::*, vegetation::great_tree::TerraceSite};
use std::f32::consts::TAU;

pub struct Ring {
    pub center: Vec3,
    mouths: Vec<[Vec3; 2]>,
    inner: f32,
    stair: bool,
    anchor: Option<Vec3>,
}

fn angle(d: Vec3) -> f32 {
    d.x.atan2(d.z)
}
fn radial(a: f32) -> Vec3 {
    Vec3::new(a.sin(), 0., a.cos())
}

impl Ring {
    pub fn new(site: TerraceSite) -> Self {
        Self {
            center: site.center,
            mouths: vec![],
            inner: site.opening_radius + 0.45,
            stair: false,
            anchor: None,
        }
    }

    /// A leaning trunk can move several metres between the terrace
    /// and its braces. Start the brace inside the actual lower cross section.
    pub fn on_tree(site: &crate::city::Site, style: crate::Style) -> Self {
        let mut ring = Self::new(site.terrace);
        let y = ring.center.y
            - site.base.position.y
            - if style == crate::Style::Arbor {
                24.
            } else {
                16.
            };
        let trunk = &site.tree.limbs()[0].joints;
        let i = trunk
            .partition_point(|j| j.center.y < y)
            .clamp(1, trunk.len() - 1);
        let (a, b) = (trunk[i - 1].center, trunk[i].center);
        let t = ((y - a.y) / (b.y - a.y)).clamp(0., 1.);
        ring.anchor = Some(site.base.position + a.lerp(b, t));
        ring
    }

    pub fn connect(&mut self, mut edge: [Vec3; 2]) {
        if (edge[1] - edge[0]).dot(Vec3::Y.cross(edge[0] - self.center)) < 0. {
            edge.swap(0, 1);
        }
        self.mouths.push(edge);
    }
    /// Leave room on the inside of the promenade for the winding stair.
    pub fn reserve_stair(&mut self) -> (Vec3, f32) {
        let r = self.inner + 2.25;
        self.stair = true;
        (self.center, r)
    }

    fn lane_radius(&self) -> f32 {
        self.inner + if self.stair { 6.2 } else { 3.6 }
    }

    pub fn lane(&self, angle: f32) -> Vec3 {
        self.center + radial(angle) * self.lane_radius()
    }
    pub fn check(&self, clear: &impl Fn(Vec3) -> bool) -> bool {
        [-1.25, 0., 1.25].into_iter().all(|off| {
            (0..360).all(|i| {
                let a = (i as f32).to_radians();
                clear(self.lane(a) + radial(a) * off)
            }) && self.mouths.iter().all(|e| {
                let p = e[0].lerp(e[1], 0.5);
                let a = angle(p - self.center);
                let across = (e[1] - e[0]).normalize();
                (0..=96).all(|i| clear(self.lane(a).lerp(p, i as f32 / 96.) + across * off))
            })
        }) && !clear(self.center)
    }

    pub fn build(
        &mut self,
        deck: &mut Mesh,
        mut works: Option<&mut Works>,
        id: usize,
    ) -> EngineResult<()> {
        self.mouths
            .sort_by(|a, b| angle(a[0] - self.center).total_cmp(&angle(b[0] - self.center)));
        let inside = |p: Vec3| self.center + (p - self.center).normalize() * self.inner;
        let mut inner = Vec::new();
        for (i, &[a, b]) in self.mouths.iter().enumerate() {
            let next = self.mouths[(i + 1) % self.mouths.len()][0];
            slab(deck, [inside(a), a, b, inside(b)], true)?;
            inner.extend((0..4).map(|j| inside(a).lerp(inside(b), j as f32 / 4.)));
            let start = angle(b - self.center);
            let sweep = (angle(next - self.center) - start).rem_euclid(TAU);
            if sweep > 4.5 {
                return Err(EngineError::InvalidMesh(format!("terrace {id} has overlapping gates or an unsupported arc of {sweep:.2} radians")));
            }
            let steps = 4 * ((sweep * 3.4).ceil() as usize).max(1);
            let rim: Vec<_> = (0..=steps)
                .map(|k| {
                    let t = k as f32 / steps as f32;
                    let axis = radial(start + sweep * t);
                    let r0 = if t < 0.5 { b } else { next }.distance(self.center);
                    let outer = if self.stair { 37. } else { 34.5 };
                    let r = outer + (r0 - outer) * (1. - 2. * t).powi(4);
                    if k == 0 {
                        b
                    } else if k == steps {
                        next
                    } else {
                        self.center + axis * r
                    }
                })
                .collect();
            for pair in rim.windows(2) {
                let [p, q] = [pair[0], pair[1]];
                inner.push(inside(p));
                slab(deck, [inside(p), p, q, inside(q)], false)?;
            }
            let Some(w) = works.as_deref_mut() else {
                continue;
            };
            rail(w, &rim)?;
            for k in (0..steps).step_by(4) {
                let dir = (rim[k] - self.center).normalize();
                if w.design.style == crate::Style::Arbor {
                    let anchor = self
                        .anchor
                        .unwrap_or(self.center - Vec3::Y * 19. + dir * 2.);
                    crate::wood::bough(&mut w.timber, self.center, anchor, rim[k], dir)?;
                } else {
                    let anchor = self
                        .anchor
                        .unwrap_or(self.center - Vec3::Y * 12. + dir * 5.6);
                    support(&mut w.frame, anchor, rim[k], dir, k % 12 == 0)?;
                    if self.anchor.is_none() {
                        finial(&mut w.frame, anchor)?;
                    }
                }
                if k % 8 == 0 {
                    w.ivy.hang(&rim[k..=k + 4], dir);
                }
            }
            self.bays(w, id, i, start, sweep)?;
            life::border(w, self.center, &rim)?;
        }
        let Some(w) = works else { return Ok(()) };
        inner.push(inner[0]);
        rail(w, &inner)?;
        self.inlay(w)?;
        if !self.stair {
            life::gardens(w, self)?;
        }
        Ok(())
    }

    fn bays(
        &self,
        w: &mut Works,
        id: usize,
        arc: usize,
        start: f32,
        sweep: f32,
    ) -> EngineResult<()> {
        let n = if sweep > 2.42 {
            3
        } else if sweep > 1.55 {
            2
        } else if sweep > 0.71 {
            1
        } else {
            0
        };
        for j in 0..n {
            let a = start + sweep * (j as f32 + 0.5) / n as f32;
            let dir = radial(a);
            let center =
                self.center + dir * (self.lane_radius() + 5.85).max(self.inner + 11.).max(26.);
            let style = 17 * id + arc * 3 + j;
            if w.design.style == crate::Style::Arbor {
                w.aisles.push((self.lane(a), center + dir * 5.8));
                crate::wood::bower(w, center, dir, style)?;
            } else if id == COURT || (id >= 2 && style % 4 == 1) {
                crate::spire::needle(
                    w,
                    center,
                    dir,
                    if id == COURT {
                        21.
                    } else {
                        27. + (style % 3) as f32 * 4.
                    },
                )?;
            } else {
                w.aisles.push((self.lane(a), center + dir * 5.8));
                match id {
                    2 | 3 | 6 | 7 => crate::gardens::orchard(w, center, dir)?,
                    8 | 9 | 12 | 13 if j == 0 => crate::gardens::observatory(w, center, dir)?,
                    _ => {
                        pavilion::grow(w, center, dir, style)?;
                        life::market(w, center, dir, style)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn inlay(&self, w: &mut Works) -> EngineResult<()> {
        for offset in [-2.26, -2.07, 2.07, 2.26] {
            let path: Vec<_> = (0..=128)
                .map(|i| {
                    let a = TAU * i as f32 / 128.;
                    (
                        self.lane(a) + radial(a) * offset,
                        if offset.abs() > 2.2 { 0.05 } else { 0.028 },
                    )
                })
                .collect();
            rib(
                &mut w.frame,
                &path,
                if offset.abs() > 2.2 {
                    rgb(53, 106, 123)
                } else {
                    rgb(221, 173, 85)
                },
            )?;
        }
        Ok(())
    }
}

fn slab(mesh: &mut Mesh, corners: [Vec3; 4], mouth: bool) -> EngineResult<()> {
    let mut ids = Vec::new();
    for (depth, color) in [(0., rgb(194, 205, 217)), (0.61, rgb(121, 155, 179))] {
        for p in corners {
            let id = mesh.add_point(p - Vec3::Y * depth)?;
            mesh.set_point_color(id, color)?;
            ids.push(id);
        }
    }
    for [a, b, c, d] in [[0, 1, 2, 3], [7, 6, 5, 4], [3, 7, 4, 0], [1, 5, 6, 2]] {
        if mouth && a == 1 {
            continue;
        }
        mesh.add_quad(ids[a], ids[b], ids[c], ids[d])?;
    }
    Ok(())
}

/// Closes the foot of a brace that no trunk takes in, under the lantern of
/// the court: a drop that runs out into a point.
fn finial(out: &mut Mesh, foot: Vec3) -> EngineResult<()> {
    let y = Vec3::Y;
    rib(
        out,
        &[
            (foot + y * 0.4, 0.8),
            (foot - y * 0.2, 1.15),
            (foot - y * 1.1, 0.7),
            (foot - y * 3.6, 0.03),
        ],
        rgb(153, 196, 226),
    )
}

fn support(out: &mut Mesh, foot: Vec3, rim: Vec3, d: Vec3, major: bool) -> EngineResult<()> {
    let y = Vec3::Y;
    let rise = rim.y - foot.y;
    for sign in [-1., 1.] {
        let path: [_; 13] = std::array::from_fn(|j| {
            let t = j as f32 / 12.;
            let s = 1. - t;
            let p = foot.lerp(rim, t) - y * (rise * s.powi(3) - rise * s + 0.49)
                + y.cross(d) * sign * 4. * s * t;
            (p, 0.12 + 0.83 * s * s)
        });
        rib(out, &path, rgb(199, 211, 214))?;
    }
    if major {
        rib(
            out,
            // Its top ends inside the slab, never in the plane of the floor.
            &[
                (rim - y * 0.25, 0.29),
                (rim - y * 2., 0.91),
                (rim - y * 10., 0.025),
            ],
            rgb(153, 196, 226),
        )?;
    }
    Ok(())
}
