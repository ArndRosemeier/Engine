//! Follow the two bearing limbs. All rails and arches come off actual deck edges.
use engine::{
    architecture::{sweep, FloorIndex, Section, Walkway},
    prelude::*,
};
use std::f32::consts::{PI, TAU};

pub struct Bridge {
    deck: PreparedMesh,
    floor: FloorIndex,
    edges: PreparedMesh,
    panes: Vec<PreparedMesh>,
    lanterns: PreparedMesh,
    vines: PreparedMesh,
    feet: [Vec3; 2],
}

impl Bridge {
    pub fn install(self, world: &mut World) -> EngineResult<()> {
        world.check(
            "both landings reach the deck",
            self.feet.iter().all(|p| {
                self.floor
                    .height_at(p.x, p.z, p.y - 0.01, p.y + 0.01)
                    .is_some()
            }),
        );
        let floor = world.spawn_prepared(self.deck);
        world.add_body(floor, Body::fixed())?;
        world.spawn_prepared(self.edges);
        world.spawn_prepared(self.lanterns);
        let glass = world.add_material(
            CustomMaterial::new("Crown glass", include_str!("crystal.wgsl")).see_through(),
        )?;
        for pane in self.panes {
            let id = world.spawn_prepared(pane);
            world.set_custom_material(id, glass)?;
            world.set_casts_shadow(id, false)?;
        }
        for p in self.feet {
            world.add_lamp(Lamp::point(p + Vec3::Y * 5., rgb(255, 170, 72), 5., 12.))?;
        }
        world.spawn_prepared(self.vines);
        Ok(())
    }
}

pub(super) fn rib(out: &mut Mesh, path: &[(Vec3, f32)], color: Color) -> EngineResult<()> {
    let shape: [_; 8] = std::array::from_fn(|i| Vec2::from_angle(TAU * i as f32 / 8.));
    let samples: Vec<_> = path
        .iter()
        .map(|&(center, r)| Section {
            center,
            scale: Vec2::splat(r),
        })
        .collect();
    out.append_translated(&sweep(&shape, &samples, Vec3::Y, color)?, Vec3::ZERO)
}

pub(super) fn lancet(
    out: &mut Mesh,
    a: Vec3,
    b: Vec3,
    height: f32,
    width: f32,
) -> EngineResult<()> {
    let tip = (a + b) * 0.5 + Vec3::Y * height;
    for p in [a, b] {
        let control = p + Vec3::Y * (height * 0.68);
        let path: [_; 9] = std::array::from_fn(|i| {
            let t = i as f32 / 8.;
            (
                p.lerp(control, t).lerp(control.lerp(tip, t), t),
                width * (1.1 - t * 0.71),
            )
        });
        rib(out, &path, rgb(223, 225, 222))?;
    }
    Ok(())
}

fn trim(out: &mut Mesh, edge: &[Vec3]) -> EngineResult<()> {
    let gold = rgb(214, 186, 128);
    for (height, r, col) in [
        (-0.49, 0.12, gold),
        (-0.11, 0.19, rgb(172, 199, 210)),
        (1.13, 0.085, gold),
    ] {
        let path: Vec<_> = edge.iter().map(|p| (*p + Vec3::Y * height, r)).collect();
        rib(out, &path, col)?;
    }
    for pair in edge.windows(3).step_by(2) {
        lancet(out, pair[0], pair[2], 1.13, 0.083)?;
    }
    for i in [4, 12, 20, 28, 36] {
        let p = edge[i];
        rib(
            out,
            &[(p, 0.22), (p - Vec3::Y, 0.47), (p - Vec3::Y * 4., 0.022)],
            rgb(158, 194, 228),
        )?;
    }
    Ok(())
}

fn brace(out: &mut Mesh, foot: Vec3, span: Vec3) -> EngineResult<()> {
    let path: [_; 13] = std::array::from_fn(|i| {
        let t = i as f32 / 12.;
        let lift = (1. - t).powi(3) * 2.45 + 0.53;
        (foot.lerp(span, t * t) - Vec3::Y * lift, 0.24 - 0.15 * t)
    });
    rib(out, &path, rgb(184, 206, 214))
}

pub fn build(feet: [Vec3; 2]) -> EngineResult<Bridge> {
    let start = feet[0] - Vec3::X * 4.;
    let end = feet[1] + Vec3::X * 4.;
    let path: [_; 41] = std::array::from_fn(|i| {
        let t = i as f32 / 40.;
        let u = ((t - 0.1) / 0.8).clamp(0., 1.);
        let arch = (PI * u).sin().powi(2);
        let width = 4.4 + 7.8 * ((1. - 2. * t).powi(6));
        (start.lerp(end, t) + Vec3::new(0., 2.8, -3.3) * arch, width)
    });
    let route = Walkway::new(&path)?;
    let mut deck = route.mesh(0.61, rgb(194, 205, 217))?;
    deck.set_surface_material(SurfaceMaterial {
        metallic: 0.35,
        roughness: 0.16,
        ..Default::default()
    });
    let deck = deck.prepare();
    let floor =
        FloorIndex::new(&deck).ok_or_else(|| EngineError::InvalidMesh("bridge deck".into()))?;
    let mut out = Mesh::new();
    let mut ivy = IvyGrowth::new(
        Ivy {
            hang: 6.,
            ..Default::default()
        },
        13,
    );
    let edges: Vec<_> = route.edges().collect();
    let mut panes = Vec::new();
    for side in 0..2 {
        let edge: Vec<_> = edges.iter().map(|v| v[side]).collect();
        trim(&mut out, &edge)?;
        // One draw per side of the span, separate from the opaque frame.
        panes.push(rail_glass(&edge)?);
        for triple in edge[4..=36].windows(9).step_by(8) {
            for i in [0, 8] {
                brace(&mut out, triple[i], triple[4])?;
            }
        }
        let normal = (edge[0] - start).normalize();
        for i in [0, 10, 26, 36] {
            ivy.hang(&edge[i..=i + 4], normal);
        }
    }
    let mut glow = Mesh::new();
    for (back, entry) in [(0, 4), (40, 36)] {
        let [a, b] = edges[back];
        let rail: [_; 9] = std::array::from_fn(|i| a.lerp(b, i as f32 / 8.));
        rib(
            &mut out,
            &[(a + Vec3::Y * 1.13, 0.085), (b + Vec3::Y * 1.13, 0.085)],
            rgb(214, 186, 128),
        )?;
        for pair in rail.windows(2) {
            lancet(&mut out, pair[0], pair[1], 1.13, 0.07)?;
        }
        crate::gate::vault(&mut out, &mut glow, &mut panes, edges[back], edges[entry])?;
    }
    glow.set_surface_material(SurfaceMaterial {
        emission: 6.,
        ..Default::default()
    });
    inlay(&mut out, &edges)?;
    out.set_surface_material(SurfaceMaterial {
        metallic: 0.36,
        roughness: 0.32,
        ..Default::default()
    });
    Ok(Bridge {
        deck,
        floor,
        edges: out.prepare(),
        panes,
        lanterns: glow.prepare(),
        vines: ivy.build()?.near.prepare(),
        feet,
    })
}

fn inlay(out: &mut Mesh, edges: &[[Vec3; 2]]) -> EngineResult<()> {
    for s in [-1., 1.] {
        for (off, radius, col) in [
            (0.076, 0.052, rgb(81, 117, 127)),
            (0.105, 0.021, rgb(215, 159, 67)),
        ] {
            let path: Vec<_> = edges
                .iter()
                .map(|[a, b]| {
                    let p = a.lerp(*b, 0.5 + s * (0.5 - off));
                    (p + Vec3::Y * 0.006, radius)
                })
                .collect();
            rib(out, &path, col)?;
        }
    }
    Ok(())
}

fn rail_glass(edge: &[Vec3]) -> EngineResult<PreparedMesh> {
    let mut pane = Mesh::new();
    for pair in edge.windows(2) {
        let n = (pair[1] - pair[0]).cross(Vec3::Y).normalize();
        let mut ids = Vec::new();
        for (i, t) in [(0, 0.), (1, 0.), (1, 1.), (0, 1.)] {
            let id = pane.add_point(pair[i] + Vec3::Y * (0.04 + t * 1.03))?;
            pane.set_point_color(id, rgba(62, 132, 194, 31))?;
            pane.set_point_normal(id, n)?;
            pane.set_point_uv(id, [2. + t, i as f32])?;
            ids.push(id);
        }
        pane.add_face(&ids)?;
        ids.reverse();
        pane.add_face(&ids)?;
    }
    Ok(pane.prepare())
}
