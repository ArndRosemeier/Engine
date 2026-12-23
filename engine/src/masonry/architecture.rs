//! Structural masonry. Each piece is built once, in local metres. The room
//! aperture bounds the sight lines, while motion uses the actual solids.

use super::{add_block, finish, quad, Layer, Masonry, Mesh, Rng};
use crate::error::{EngineError, EngineResult};
use crate::place::Place;
use glam::{Vec2, Vec3};

/// A cut-stone module. Mutate only via the Architecture constructors.
///
/// ```compile_fail
/// use engine::masonry::Architecture;
/// fn detach_collision(gate: &mut Architecture) {
///     gate.solids.clear();
/// }
/// ```
pub struct Architecture {
    pub(super) mesh: Mesh,
    pub(super) solids: Vec<(Place, Vec3)>,
    pub(super) opening: Option<[Vec3; 4]>,
}

impl Architecture {
    /// Local boxes (centre pose and half extents) for motion, sight and cover.
    /// A stair's top faces are its walking surfaces. Curves are rounded out.
    pub fn solids(&self) -> &[(Place, Vec3)] {
        &self.solids
    }

    /// The bounding quad of a pointed doorway or lancet, including the crown.
    /// Pass its transformed corners to Opening::door for conservative culling.
    pub fn opening(&self) -> Option<[Vec3; 4]> {
        self.opening
    }

    /// The detailed near mesh.
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// Take the near mesh after registering the solids and any opening.
    pub fn into_mesh(self) -> Mesh {
        self.mesh
    }

    /// A complete wall, centred in X and Z, with a two-centred Gothic arch.
    /// The jambs leave `span` clear from y = 0 to `spring`. The point stands
    /// another `rise` above that. Place a narrow one on a sill for a lancet.
    pub fn pointed(
        size: Vec3,
        span: f32,
        spring: f32,
        rise: f32,
        m: &Masonry,
        seed: u32,
    ) -> EngineResult<Self> {
        let half = span * 0.5;
        let shoulder = (size.x - span) * 0.5;
        let lintel = size.y - spring - rise;
        require(
            spring >= 0.1 && shoulder >= 0.19999 && lintel >= 0.19999,
            "insufficient room around arch",
        )?;
        let ring = (0.82 * shoulder.min(lintel)).min(m.course[1]);
        let mut b = Builder::new(size, m, seed)?;
        let top = spring + rise;
        let side = Vec3::X * half;
        b.piece.opening = Some([-side, side, side + Vec3::Y * top, -side + Vec3::Y * top]);
        let wall = size.x * 0.5;
        b.arch(half, rise, spring, ring, Some(wall))?;
        for sign in [-1., 1.] {
            b.wall(sign, half, wall, 0., spring);
            b.bounds(sign, half, wall, 0., spring);
        }
        b.wall(1., -wall, wall, top + ring, size.y);
        b.bounds(1., -wall, wall, top, size.y);
        b.finish(seed)
    }

    /// A pointed barrel vault centred in X and Z. Spring at y = 0. Match the
    /// span and rise of a pointed arch and translate it by the spring height.
    pub fn vault(
        span: f32,
        rise: f32,
        length: f32,
        thickness: f32,
        m: &Masonry,
        seed: u32,
    ) -> EngineResult<Self> {
        require(thickness >= 0.1, "vault thickness")?;
        let mut b = Builder::new(
            Vec3::new(span + 2. * thickness, rise + thickness, length),
            m,
            seed,
        )?;
        b.arch(span * 0.5, rise, 0., thickness, None)?;
        b.finish(seed)
    }

    /// A flat platform, landing or parapet section. Origin at the centre of
    /// the underside. Leave an actual gap by placing two separate sections.
    pub fn slab(size: Vec3, m: &Masonry, seed: u32) -> EngineResult<Self> {
        let mut b = Builder::new(size, m, seed)?;
        let half = size.x * 0.5;
        b.wall(1., -half, half, 0., size.y);
        b.bounds(1., -half, half, 0., size.y);
        b.finish(seed)
    }

    /// Solid-backed flight rising towards +Z. First riser at z = 0, centred on
    /// X. Join the landing at z = run, with its walking surface at y = rise.
    pub fn stair(
        width: f32,
        rise: f32,
        run: f32,
        steps: u32,
        m: &Masonry,
        seed: u32,
    ) -> EngineResult<Self> {
        let mut b = Builder::new(Vec3::new(width, rise, run), m, seed)?;
        let tread = run / steps as f32;
        check_steps(width, rise, steps, tread)?;
        for i in 0..steps {
            let at = |j| run * (j as f32 / steps as f32);
            let edge = |j| {
                [
                    Vec3::new(-width * 0.5, 0., at(j)),
                    Vec3::new(width * 0.5, 0., at(j)),
                ]
            };
            b.step(
                edge(i),
                edge(i + 1),
                rise * ((i + 1) as f32 / steps as f32),
                0.,
            );
        }
        b.finish(seed)
    }

    /// Solid-backed curved flight around Y, from +X towards +Z. The sweep
    /// is in degrees, up to 180. The inner edge must itself fit a foot.
    pub fn curved_stair(
        inner: f32,
        width: f32,
        rise: f32,
        sweep: f32,
        steps: u32,
        m: &Masonry,
        seed: u32,
    ) -> EngineResult<Self> {
        require(
            inner > 0. && sweep > 0. && sweep <= 180.,
            "curved stair radius or sweep",
        )?;
        let mut b = Builder::new(Vec3::new(width, rise, inner + width), m, seed)?;
        let turn = sweep.to_radians() / steps as f32;
        check_steps(width, rise, steps, 2. * inner * (turn * 0.5).sin())?;
        require(turn <= 0.4, "turn per step exceeds 0.4 radians")?;
        let edge = |i| {
            let (s, c) = (turn * i as f32).sin_cos();
            let ray = Vec3::new(c, 0., s);
            [inner * ray, (inner + width) * ray]
        };
        for i in 0..steps {
            b.step(
                edge(i),
                edge(i + 1),
                rise * ((i + 1) as f32 / steps as f32),
                -turn * (i as f32 + 0.5),
            );
        }
        b.finish(seed)
    }
}

fn require(condition: bool, why: &str) -> EngineResult<()> {
    if condition {
        Ok(())
    } else {
        Err(EngineError::InvalidValue(format!(
            "structural masonry: {why}"
        )))
    }
}

fn check_steps(width: f32, rise: f32, steps: u32, tread: f32) -> EngineResult<()> {
    require(
        width >= 0.8
            && steps > 0
            && (0.08..=0.25).contains(&(rise / steps as f32))
            && tread >= 0.24,
        "stairs require 0.8 m width, 8–25 cm risers and at least 24 cm of tread",
    )
}

/// How far the mortar stands behind the stones' nominal faces (m): behind
/// the joints' own set-back and the worn edges.
fn mortar_set_back(m: &Masonry) -> f32 {
    (m.joint * 0.5 + 0.01).max(0.016)
}

/// The least a stone's face stands in front of the mortar behind it (m):
/// more than the 4 mm within which two faces flicker.
const PROUD: f32 = 0.0045;

// Mutate only via Builder. Nominal stone corners are shared by the structural
// envelope and the detailed surface, before joints, chips and bevels.
struct Builder<'a> {
    piece: Architecture,
    layer: Layer<'a>,
    depth: f32,
}

impl<'a> Builder<'a> {
    fn new(size: Vec3, m: &'a Masonry, seed: u32) -> EngineResult<Self> {
        m.validate()?;
        require(
            size.is_finite()
                && size.min_element() >= 0.1
                && size.max_element() <= 64.
                && m.course[1].is_finite()
                && m.block[1].is_finite()
                && size.x * size.y * size.z / (m.course[0] * m.block[0].powi(2)) <= 20000.,
            "invalid dimensions or too many stones for one module",
        )?;
        Ok(Self {
            piece: Architecture {
                mesh: Mesh::new(),
                solids: Vec::new(),
                opening: None,
            },
            layer: Layer {
                m,
                rng: Rng::from(&["masonry", "architecture"], seed),
                blocks: Vec::new(),
            },
            depth: size.z,
        })
    }

    fn bounds(&mut self, sign: f32, left: f32, right: f32, low: f32, high: f32) {
        if high > low && right > left {
            self.piece.solids.push((
                Place::new(sign * (left + right) * 0.5, (low + high) * 0.5, 0.),
                Vec3::new(right - left, high - low, self.depth) * 0.5,
            ));
        }
    }

    // Extrude the XY profile, alternating the joints along the depth of a bay.
    fn course(&mut self, p: [Vec2; 4]) {
        let hd = self.depth * 0.5;
        for (z0, z1) in self.layer.runs(-hd, hd) {
            self.layer.block(
                std::array::from_fn(|k| p[k % 4].extend(if k < 4 { z0 } else { z1 })),
                false,
            );
        }
    }

    fn wall(&mut self, sign: f32, left: f32, right: f32, low: f32, high: f32) {
        for (a, b) in self.layer.courses(low, high) {
            self.row(sign, left, left, right, a, b);
        }
    }

    fn row(&mut self, sign: f32, start: f32, end: f32, right: f32, low: f32, high: f32) {
        let point = |x, y| Vec2::new(sign * x, y);
        for (x0, x1) in self.layer.runs(end, right) {
            let bottom = |x| start + (x - end) * (right - start) / (right - end);
            self.course([
                point(bottom(x0), low),
                point(bottom(x1), low),
                point(x0, high),
                point(x1, high),
            ]);
        }
    }

    // Two circular arcs, each tangent to its jamb and meeting at the point.
    // The same chord endpoints drive the voussoirs, spandrels and box strips.
    fn arch(
        &mut self,
        half: f32,
        rise: f32,
        spring: f32,
        ring: f32,
        wall: Option<f32>,
    ) -> EngineResult<()> {
        require(
            half >= 0.2 && rise > half && rise <= half * 6.,
            "pointed arch needs span >= 0.4 m and rise above half span, up to three spans",
        )?;
        let radius = (half * half + rise * rise) / (2. * half);
        let angle = rise.atan2(radius - half);
        let count = (angle * radius / self.layer.m.course[1])
            .ceil()
            .clamp(5., 96.) as usize;
        let edge = |i| {
            let (s, c) = (angle * (i as f32 / count as f32)).sin_cos();
            let inner = if i == count {
                Vec2::new(0., rise)
            } else {
                Vec2::new(half - radius * (1. - c), radius * s)
            };
            let outer = inner * Vec2::new(1. + ring / half, 1. + ring / rise);
            [inner, outer].map(|p| p + Vec2::Y * spring)
        };
        for s in [-1., 1.] {
            for i in 0..count {
                let [a, b] = edge(i);
                let [c, d] = edge(i + 1);
                self.course([a, b, c, d].map(|p| p * Vec2::new(s, 1.)));
                if let Some(width) = wall {
                    self.row(s, b.x, d.x, width, b.y, d.y);
                }
                // Span the whole chord with axis-aligned covers. Refine steep
                // slopes in X so arch shoulders stay close to the visible edge.
                let slices = ((a.x - c.x) / 0.12).ceil().max(1.) as usize;
                for j in 0..slices {
                    let t = j as f32 / slices as f32;
                    let u = (j + 1) as f32 / slices as f32;
                    let outer = wall.unwrap_or_else(|| b.lerp(d, t).x);

                    self.bounds(
                        s,
                        a.lerp(c, u).x,
                        outer,
                        a.lerp(c, t).y,
                        if wall.is_some() {
                            a.lerp(c, u).y
                        } else {
                            b.lerp(d, u).y
                        },
                    );
                }
            }
        }
        Ok(())
    }

    fn step(&mut self, front: [Vec3; 2], back: [Vec3; 2], h: f32, yaw: f32) {
        let footprint = [front[0], front[1], back[0], back[1]];
        // Split a wedge into radial bands so the outer corner's cover does
        // not steal tread depth from the narrow inner lane.
        let bands = if yaw == 0. { 1 } else { 4 };
        let rot = glam::Quat::from_rotation_y(yaw);
        for i in 0..bands {
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for edge in [front, back] {
                for j in [i, i + 1] {
                    let p = rot.inverse() * edge[0].lerp(edge[1], j as f32 / bands as f32);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
            hi.y = h;
            let position = rot * ((lo + hi) * 0.5);
            self.piece.solids.push((
                Place {
                    position,
                    yaw_degrees: yaw.to_degrees(),
                    ..Default::default()
                },
                (hi - lo) * 0.5,
            ));
        }
        for (low, high) in self.layer.courses(0., h) {
            self.layer.block(
                std::array::from_fn(|k| {
                    footprint[k % 4] + Vec3::Y * if k < 4 { low } else { high }
                }),
                false,
            );
        }
    }

    fn finish(mut self, seed: u32) -> EngineResult<Architecture> {
        let mesh = &mut self.piece.mesh;
        for block in &mut self.layer.blocks {
            let centre = block.c.iter().copied().sum::<Vec3>() / 8.;
            // Mortar fills the joints. Keep the structure watertight even
            // under the stairs and when looking up through a vault.
            for axis in 0..3 {
                let u = 1 << ((axis + 1) % 3);
                let v = 1 << ((axis + 2) % 3);
                for k in [0, 1 << axis] {
                    let mut face = [k, k + u, k + u + v, k + v].map(|i| block.c[i]);
                    let n = (face[1] - face[0]).cross(face[3] - face[0]);
                    if n.dot(face[0] - centre) < 0. {
                        face.reverse();
                    }
                    let shift = n.normalize_or_zero() * mortar_set_back(self.layer.m);
                    for p in &mut face {
                        *p -= shift * n.dot(*p - centre).signum();
                    }
                    quad(mesh, face)?;
                }
            }
            for p in &mut block.c {
                *p += (centre - *p).normalize_or_zero() * (self.layer.m.joint * 0.5);
            }
            // Worn edges stay in front of the mortar: deeper, the mortar
            // covered all of a block's face but its middle.
            let sink = mortar_set_back(self.layer.m) - self.layer.m.joint * 0.5 - PROUD;
            add_block(mesh, block, self.layer.m, sink.max(0.))?;
        }
        finish(mesh, seed);
        Ok(self.piece)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    fn blocked(part: &Architecture, p: Vec3) -> bool {
        part.solids().iter().any(|(place, half)| {
            let local = place.to_matrix().inverse().transform_point3(p);
            local.abs().cmple(*half + Vec3::splat(1e-5)).all()
        })
    }

    // Orthographic +Z ray through the actual rendered triangles.
    fn covered(part: &Architecture, p: Vec2) -> bool {
        part.mesh().triangles().any(|tri| {
            let [a, b, c] = tri.map(Vec3::truncate);
            let area = (b - a).perp_dot(c - a);
            if area.abs() < 1e-8 {
                return false;
            }
            let u = (p - a).perp_dot(c - a) / area;
            let v = (b - a).perp_dot(p - a) / area;
            u >= 0. && v >= 0. && u + v <= 1.
        })
    }

    #[test]
    fn arch_sight_and_motion_share_the_cut() {
        let gate = Architecture::pointed(
            Vec3::new(1.8, 3.4, 0.6),
            1.,
            2.,
            0.9,
            &Masonry::default(),
            5,
        )
        .unwrap();
        let [lo, _, hi, _] = gate.opening().unwrap();
        assert_eq!(lo, Vec3::new(-0.5, 0., 0.));
        assert_eq!(hi, Vec3::new(0.5, 2.9, 0.));
        for (x, y, solid) in [
            (-0.65, 1.15, true),
            (0.46, 1.15, false),
            (0.57, 1.15, true),
            (0., 2.45, false),
            (-0.47, 2.62, true),
            (0.02, 3.1, true),
        ] {
            let point = Vec2::new(x, y);
            assert_eq!(blocked(&gate, point.extend(0.)), solid, "solid {point}");
            assert_eq!(covered(&gate, point), solid, "mesh {point}");
        }
    }

    // A wall's face is its stones: the mortar shows only in the joints, never
    // over the worn edges of the blocks (it covered all but each block's
    // middle, a dark wall flecked with pale dots).
    #[test]
    #[ignore = "full"]
    fn mortar_stays_behind_the_stones() {
        for m in [
            Masonry::default(),
            Masonry {
                chamfer: 0.02,
                joint: 0.01,
                ..Masonry::default()
            },
        ] {
            let wall = Architecture::slab(Vec3::new(3., 2., 0.6), &m, 7).unwrap();
            let b = wall.mesh().build();
            let (mut stone, mut mortar) = (0, 0);
            for i in 0..40 {
                for j in 0..30 {
                    let p = Vec2::new(
                        -1.4 + 2.8 * (i as f32 + 0.5) / 40.,
                        0.1 + 1.8 * (j as f32 + 0.5) / 30.,
                    );
                    let mut top: Option<(f32, bool)> = None;
                    for t in b.indices.chunks(3) {
                        let [a, bb, c] = [0, 1, 2].map(|k| b.positions[t[k] as usize]);
                        let area = (bb - a).truncate().perp_dot((c - a).truncate());
                        if area <= 1e-9 {
                            continue; // back-facing or edge-on from +Z
                        }
                        let u = (p - a.truncate()).perp_dot((c - a).truncate()) / area;
                        let v = (bb - a).truncate().perp_dot(p - a.truncate()) / area;
                        if u < 0. || v < 0. || u + v > 1. {
                            continue;
                        }
                        let z = a.z + (c.z - a.z) * u + (bb.z - a.z) * v;
                        let col = b.colors[t[0] as usize];
                        let core = (col.x - super::super::CORE.r).abs() < 1e-4;
                        if top.is_none_or(|(tz, _)| z > tz) {
                            top = Some((z, core));
                        }
                    }
                    match top {
                        Some((_, true)) => mortar += 1,
                        Some((_, false)) => stone += 1,
                        None => {}
                    }
                }
            }
            let share = mortar as f32 / (stone + mortar) as f32;
            assert!(share < 0.12, "mortar on {:.0}% of the face", share * 100.);
        }
    }

    #[test]
    fn impossible_connections_rejected() {
        let m = &Masonry::default();
        for size in [Vec3::new(4.1, 7., 1.), Vec3::new(6., 5., 1.), Vec3::NAN] {
            assert!(Architecture::pointed(size, 4., 3., 3., m, 0).is_err());
        }
        // Reject bad spans before walking jamb courses with unbounded length.
        for span in [f32::NEG_INFINITY, -1.0, f32::NAN] {
            assert!(Architecture::pointed(Vec3::new(7., 7., 1.), span, 3., 3., m, 0).is_err());
        }
        assert!(Architecture::vault(4., 1.5, 2., 0.4, m, 1).is_err());
        assert!(Architecture::stair(2., 2., 3., 0, m, 2).is_err());
        assert!(Architecture::stair(2., 2., 3., 4, m, 2).is_err());
        assert!(Architecture::curved_stair(0.5, 1.8, 2., 90., 10, m, 2).is_err());
        assert!(Architecture::slab(Vec3::INFINITY, m, 0).is_err());
    }

    #[test]
    #[ignore = "full"]
    fn joined_gallery_has_a_dry_route_and_a_clear_lancet() -> EngineResult<()> {
        let m = &Masonry::default();
        let gate = Architecture::pointed(Vec3::new(7., 7., 1.), 4., 3., 3., m, 1)?;
        let roof = Architecture::vault(4., 3., 6., 0.5, m, 2)?;
        let flight = Architecture::stair(1.8, 3., 6., 15, m, 3)?;
        let landing = Architecture::slab(Vec3::new(2., 0.4, 2.), m, 4)?;
        let gallery = Architecture::slab(Vec3::new(4., 0.4, 2.), m, 5)?;
        let rail = Architecture::slab(Vec3::new(1.4, 1., 0.4), m, 6)?;
        let window = Architecture::pointed(Vec3::new(4., 4., 0.6), 1., 1.8, 1., m, 7)?;
        let pieces = [
            (&gate, Vec3::ZERO),
            (&roof, Vec3::new(0., 3., 3.5)),
            (&flight, Vec3::new(0., 0., 0.5)),
            (&landing, Vec3::new(0., 2.6, 7.5)),
            (&gallery, Vec3::new(3., 2.6, 7.5)),
            (&rail, Vec3::new(1.7, 3., 6.7)),
            (&rail, Vec3::new(4.3, 3., 6.7)),
            (&window, Vec3::new(3., 4., 8.5)),
        ];
        let occupied = |p| pieces.iter().any(|(part, at)| blocked(part, p - *at));
        for (piece, _) in pieces {
            assert!(piece
                .mesh()
                .triangles()
                .all(|tri| tri.iter().all(|p| p.is_finite())));
        }
        let clear = |x, y, z| {
            assert!(
                occupied(Vec3::new(x, y - 0.01, z)),
                "unsupported {x} {y} {z}"
            );
            for height in [0.03, 1., 2.] {
                assert!(
                    !occupied(Vec3::new(x, y + height, z)),
                    "blocked {x} {y} {z}"
                );
            }
        };
        for i in 0..15 {
            let h = (i + 1) as f32 * 0.2;
            for x in [-0.7, 0., 0.7] {
                for offset in [0.001, 0.399] {
                    let z = 0.5 + 0.4 * i as f32 + offset;
                    clear(x, h, z);
                    assert!(occupied(Vec3::new(x, 6., z)), "no overhead shelter");
                }
            }
        }
        for x in [0., 0.999, 1.001, 2.5, 4.9] {
            clear(x, 3., 7.5);
        }
        assert!(occupied(Vec3::new(1.65, 3.8, 6.7)));
        assert!(!occupied(Vec3::new(3., 3.8, 6.7)));
        assert!(!occupied(Vec3::new(3., 5., 8.5)));
        assert!(occupied(Vec3::new(4., 5., 8.5)));
        use crate::prelude::{Character, World};
        let mut world = World::new();
        for (piece, offset) in pieces {
            for &(mut pose, half) in piece.solids() {
                pose.position += offset;
                world.add_collider_box(pose, half)?;
            }
        }
        let walker = world.spawn_pivot(Place::new(0., 0., -1.));
        world.add_character(walker, Character::default())?;
        let feet = |w: &World| w.world_transform(walker).unwrap().w_axis.truncate();
        for _ in 0..300 {
            world.walk(walker, Vec3::Z * 3.)?;
            world.tick_physics(1. / 60.);
            if feet(&world).z >= 7.5 {
                break;
            }
        }
        let p = feet(&world);
        assert!(
            p.z >= 7.49 && (p.y - 3.).abs() < 0.1,
            "could not climb to landing {p}"
        );
        for _ in 0..60 {
            world.walk(walker, Vec3::X * 3.)?;
            world.tick_physics(1. / 60.);
        }
        let p = feet(&world);
        assert!(
            p.x > 2.8 && (p.y - 3.).abs() < 0.1,
            "could not turn onto gallery {p}"
        );
        let slit = Vec3::new(3., 5., 7.5);
        assert!(world.cast_ray_ignoring(slit, Vec3::Z, 2., walker).is_none());
        assert!(world
            .cast_ray_ignoring(slit + Vec3::X, Vec3::Z, 2., walker)
            .is_some());
        assert!(world
            .cast_ray_ignoring(Vec3::new(0., 2., 2.), Vec3::Y, 9., walker)
            .is_some());
        eprintln!(
            "gallery fixture: {} triangles, {} solids",
            pieces
                .iter()
                .map(|(p, _)| p.mesh().triangles().count())
                .sum::<usize>(),
            pieces.iter().map(|(p, _)| p.solids().len()).sum::<usize>()
        );
        Ok(())
    }

    #[test]
    #[ignore = "full"]
    fn turning_treads_keep_the_inner_lane_and_landing() -> EngineResult<()> {
        let m = &Masonry::default();
        let flight = Architecture::curved_stair(2., 1.5, 2., 90., 10, m, 0)?;
        let landing = Architecture::slab(Vec3::new(2., 0.4, 1.5), m, 0)?;
        for i in 0..10 {
            let h = (i + 1) as f32 * 0.2;
            for f in [0.1, 0.5, 0.75] {
                let (s, c) = (FRAC_PI_2 * ((i as f32 + f) / 10.)).sin_cos();
                for r in [2.05, 2.7, 3.45] {
                    let p = Vec3::new(c * r, h, s * r);
                    assert!(blocked(&flight, p));
                    assert!(!blocked(&flight, p + Vec3::Y * 0.02));
                }
            }
        }
        assert!(!blocked(&flight, Vec3::Y));
        assert!(blocked(&flight, Vec3::new(0., 2., 2.75)));
        assert!(blocked(
            &landing,
            Vec3::new(-0.001, 2., 2.75) - Vec3::new(-1., 1.6, 2.75)
        ));
        Ok(())
    }
}
