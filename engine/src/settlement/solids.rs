//! What a town walls a walker in by, as boxes for physics: every building
//! (closed ones as their whole footprint up to the eaves; with insides,
//! [`enterable`] ones as their walls, floors, stairs, hearths and
//! furniture, open at the door), the yard and street fixtures, the town
//! wall with its towers, open at the gates, the farms' paddock fences and
//! haystacks, and ([`yard_fence_solids`]) the fences or hedges round the
//! back yards. Pure: the same plan gives the
//! same boxes; [`super::draw::spawn_town_solids`] adds them to a world.

use super::building::building_entrance;
use super::dress::{yard_fence_spans, FENCE_POST_TOP};
use super::farmland::{TownProp, RAIL_SPAN};
use super::fixtures::fixture_solid;
use super::interior::{
    enterable, interior_solids, plan_interior, InteriorFixtureKind, InteriorPlan, InteriorStair,
    InteriorUse, RAIL_H, STRING_T,
};
use super::town::{BuildingForm, FixtureKind, TownBuilding, TownPlan};
use super::town_wall::{stretch_stands, TownWall};
use crate::flat;

/// A box in the world: its middle, half its size along its own axes, and
/// its yaw (degrees, Engine's: 0 faces +Z, 90 faces +X).
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct SolidBox {
    pub center: [f64; 3],
    pub half: [f64; 3],
    pub yaw_deg: f64,
    /// Tilt about its own X axis (degrees; positive lifts its +Z end), for slopes.
    pub pitch_deg: f64,
}

/// How high a fixture stands (m), for its box.
fn fixture_height(kind: FixtureKind) -> f64 {
    use FixtureKind::*;
    match kind {
        Washline => 1.9,
        Crane => 4.0,
        Stall | Hayrack => 2.2,
        Cargo => 1.6,
        _ => 1.1,
    }
}

/// The boxes of `plan`. `interiors`: the [`enterable`] framed buildings are
/// open (drawn by `TownLook { interiors: true, .. }`), so a walker goes in
/// through the door and walks round the furniture and up the stairs.
pub fn town_solids(plan: &TownPlan, interiors: bool) -> Vec<SolidBox> {
    let mut out = vec![];
    if let Some(h) = &plan.harbour {
        h.add_solids(&mut out);
    }
    for b in &plan.buildings {
        if interiors && b.form == BuildingForm::Framed && enterable(b) {
            let inside = plan_interior(b, InteriorUse::Own);
            append_open_building_solids(b, &inside, &mut out);
        } else {
            closed_box(b, &mut out);
            if b.form == BuildingForm::Framed {
                entrance_boxes(b, &mut out);
            }
        }
    }
    for f in &plan.fixtures {
        let Some((ha, hb)) = fixture_solid(f.kind) else {
            continue;
        };
        if f.kind == FixtureKind::Washline {
            continue; // a line between two thin posts: nothing to bump into
        }
        let h = fixture_height(f.kind);
        let y = f.building.map_or(f64::NAN, |i| plan.buildings[i].ground_y);
        let y = if y.is_finite() {
            y
        } else {
            ground_near(plan, f.x, f.z)
        };
        let y = plan
            .harbour
            .as_ref()
            .and_then(|h| h.floor(f.x, f.z))
            .unwrap_or(y);
        // fixture_solid's first half runs along (cos yaw, sin yaw), the second across it.
        out.push(SolidBox {
            center: [f.x, y + h / 2.0 - 0.25, f.z],
            half: [ha, h / 2.0 + 0.25, hb],
            yaw_deg: (-f.yaw.sin()).atan2(f.yaw.cos()).to_degrees(),
            pitch_deg: 0.0,
        });
    }
    if let Some(w) = &plan.wall {
        wall_boxes(w, &mut out);
    }
    if let Some(f) = &plan.fortress {
        out.extend(f.solids());
    }
    // The farms' paddock fences (a box from post to post, open at the gate)
    // and the stacks of hay.
    for p in &plan.farmland.props {
        match p {
            TownProp::Fence { posts, .. } => {
                for w in posts.chunks_exact(3).collect::<Vec<_>>().windows(2) {
                    let (a, b) = ([w[0][0], w[0][1], w[0][2]], [w[1][0], w[1][1], w[1][2]]);
                    if flat::dist(b, a) <= RAIL_SPAN {
                        out.extend(span_box(a, b, 1.15, 0.08));
                    }
                }
            }
            TownProp::Haystack { x, y, z, r, h, .. } => out.push(SolidBox {
                center: [*x, y + h * 0.4 - 0.25, *z],
                half: [r * 0.7, h * 0.4 + 0.25, r * 0.7],
                yaw_deg: 0.0,
                pitch_deg: 0.0,
            }),
        }
    }
    out
}

/// [`town_solids`] and what needs the ground to place it
/// ([`yard_fence_solids`]): everything that stops a walker in a town drawn
/// dressed on `height`.
pub fn town_solids_on(
    plan: &TownPlan,
    interiors: bool,
    height: &dyn Fn(f64, f64) -> f64,
) -> Vec<SolidBox> {
    let mut out = town_solids(plan, interiors);
    out.extend(yard_fence_solids(plan, height));
    out
}

/// The fences or hedges round the back yards as boxes, on the ground
/// `height` gives (the plan does not know it between the houses): what
/// [`super::dress::yard_fences`] draws. Add them to [`town_solids`] for a
/// town drawn with `TownLook { dress: true, .. }`.
pub fn yard_fence_solids(plan: &TownPlan, height: &dyn Fn(f64, f64) -> f64) -> Vec<SolidBox> {
    // A hedge is a loaf of leaves a man's height or less; a fence two rails.
    let (top, half) = if plan.culture.hedges {
        (1.15, 0.4)
    } else {
        (FENCE_POST_TOP, 0.07)
    };
    yard_fence_spans(plan, &|_, _| true)
        .into_iter()
        .filter_map(|[x0, z0, x1, z1]| {
            span_box(
                [x0, height(x0, z0), z0],
                [x1, height(x1, z1), z1],
                top,
                half,
            )
        })
        .collect()
}

/// A stretch of fence between two points on the ground as an upright box:
/// `top` above the higher end, a foot into the ground under the lower one.
fn span_box(a: [f64; 3], b: [f64; 3], top: f64, half_thick: f64) -> Option<SolidBox> {
    let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
    let len = dx.hypot(dz);
    if len < 1e-3 {
        return None;
    }
    let (y0, y1) = (a[1].min(b[1]) - 0.3, a[1].max(b[1]) + top);
    Some(SolidBox {
        center: [(a[0] + b[0]) / 2.0, (y0 + y1) / 2.0, (a[2] + b[2]) / 2.0],
        // Its own Z runs along the fence.
        half: [half_thick, (y1 - y0) / 2.0, len / 2.0 + half_thick],
        yaw_deg: flat::yaw_of([dx, dz]),
        pitch_deg: 0.0,
    })
}

/// The ground near (x, z) when nothing else says: the lowest floor round about.
fn ground_near(plan: &TownPlan, x: f64, z: f64) -> f64 {
    plan.buildings
        .iter()
        .min_by(|a, b| {
            (a.cx - x)
                .hypot(a.cz - z)
                .total_cmp(&(b.cx - x).hypot(b.cz - z))
        })
        .map_or(0.0, |b| b.ground_y)
}

/// The yaw that turns a box's local +Z onto the building's v axis (its
/// local X then lies along u: a box is the same either way round).
fn yaw_of(b: &TownBuilding) -> f64 {
    flat::yaw_of([b.vx, b.vz])
}

fn closed_box(b: &TownBuilding, out: &mut Vec<SolidBox>) {
    let y0 = b.ground_y - 0.5;
    let y1 = b.floor_y + b.floors.max(1) as f64 * b.floor_h;
    if b.style.bow_m > 0. {
        b.crescent().boxes(
            b,
            out,
            [-b.hu, b.hu],
            [y0 - b.floor_y, y1 - b.floor_y],
            [-b.hv, b.hv],
        );
        return;
    }
    out.push(SolidBox {
        center: [b.cx, (y0 + y1) / 2.0, b.cz],
        half: [b.hu, (y1 - y0) / 2.0, b.hv],
        yaw_deg: yaw_of(b),
        pitch_deg: 0.0,
    });
}

/// A box in a building's frame (`a` across, `b` from the front, `y` over its floor).
fn frame_box(
    b: &TownBuilding,
    a0: f64,
    a1: f64,
    y0: f64,
    y1: f64,
    b0: f64,
    b1: f64,
) -> Option<SolidBox> {
    if a1 - a0 < 1e-3 || y1 - y0 < 1e-3 || b1 - b0 < 1e-3 {
        return None;
    }
    let (ux, uz) = (b.angle.cos(), b.angle.sin());
    let (a, bb) = ((a0 + a1) / 2.0, (b0 + b1) / 2.0);
    Some(SolidBox {
        center: [
            b.cx + ux * a + b.vx * bb,
            b.floor_y + (y0 + y1) / 2.0,
            b.cz + uz * a + b.vz * bb,
        ],
        half: [(a1 - a0) / 2.0, (y1 - y0) / 2.0, (b1 - b0) / 2.0],
        yaw_deg: yaw_of(b),
        pitch_deg: 0.0,
    })
}

/// The landing, steps and porch posts before the door, as the mesh draws them.
fn entrance_boxes(b: &TownBuilding, out: &mut Vec<SolidBox>) {
    let down = b.floor_y - b.ground_y + 0.3;
    let e = building_entrance(b);
    for f in e.floors.iter().chain(&e.posts) {
        out.extend(frame_box(b, f.u0, f.u1, -down, f.top, f.v0, f.v1));
    }
    // The flight as a slab sloping through the steps' noses, along the way it runs.
    if let Some(r) = e.ramp {
        out.push(slope_box(b, r.foot, r.head, r.half, 0.3));
    }
}

/// A slab in a building's frame whose top slopes from the middle of its
/// `foot` to the middle of its `head` (a, b, y over the floor), `half` its
/// width and `thick` metres through.
fn slope_box(b: &TownBuilding, foot: [f64; 3], head: [f64; 3], half: f64, thick: f64) -> SolidBox {
    let (du, dv, dy) = (head[0] - foot[0], head[1] - foot[1], head[2] - foot[2]);
    let run = du.hypot(dv);
    let len = run.hypot(dy);
    // The slab's middle: the slope's middle, half its thickness below
    // (straight down from the slope, so toward its foot on the ground).
    let (back, ny) = (-dy / len, run / len);
    let (mu, mv, my) = (
        (foot[0] + head[0]) / 2.0 - du / run * back * thick / 2.0,
        (foot[1] + head[1]) / 2.0 - dv / run * back * thick / 2.0,
        (foot[2] + head[2]) / 2.0 - ny * thick / 2.0,
    );
    let (ux, uz) = (b.angle.cos(), b.angle.sin());
    // Its local +Z along the way up.
    let (wx, wz) = (ux * du + b.vx * dv, uz * du + b.vz * dv);
    SolidBox {
        center: [
            b.cx + ux * mu + b.vx * mv,
            b.floor_y + my,
            b.cz + uz * mu + b.vz * mv,
        ],
        half: [half, thick / 2.0, len / 2.0],
        yaw_deg: flat::yaw_of([wx, wz]),
        pitch_deg: dy.atan2(run).to_degrees(),
    }
}

/// A flight inside: a slope through the front edges of its treads, which a
/// character walks smoothly (it catches on a long row of steps), and a rail
/// up each side that stands open.
fn flight_boxes(b: &TownBuilding, plan: &InteriorPlan, s: &InteriorStair, out: &mut Vec<SolidBox>) {
    let st = &plan.storeys[s.storey];
    let point = |x: f64, side: f64, y: f64| {
        let [a, bb] = s.at(x, side);
        [a, b.crescent().map(a, bb), st.y + y]
    };
    // (Across a crescent a flight bends with the house.)
    let pieces = if b.style.bow_m > 0. && s.da != 0.0 {
        8
    } else {
        1
    };
    let mut slab = |x0: f64, x1: f64, side: f64, over: f64, half: f64, thick: f64| {
        let line = |x: f64| point(x, side, s.riser * (x / s.tread + 1.0) + over);
        let step = (x1 - x0) / pieces as f64;
        for k in 0..pieces {
            let x = x0 + step * k as f64;
            out.push(slope_box(b, line(x), line(x + step), half, thick));
        }
    };
    slab(-s.tread, s.run() - s.tread, 0.0, 0.0, s.w / 2.0, 0.15);
    // A slab stands square to its slope: the foot of a rail lies this much
    // farther up than its top (so that none of it bars the way off the head).
    let len = s.riser.hypot(s.tread);
    let (level, steep) = (s.tread / len, s.riser / len);
    let high = RAIL_H * level;
    for (side, open) in [-1.0, 1.0].into_iter().zip(s.open_sides(st)) {
        if open {
            let at = side * (s.w - STRING_T) / 2.0;
            slab(
                0.0,
                s.run() - high * steep,
                at,
                RAIL_H,
                STRING_T / 2.0,
                high,
            );
        }
    }
}

/// Append collision for one walk-in building, including the porch and
/// approach. Pass the same plan used to draw its interior. Standalone sites
/// can open any framed building without adopting a town's trade policy.
pub fn append_open_building_solids(b: &TownBuilding, plan: &InteriorPlan, out: &mut Vec<SolidBox>) {
    let (ux, uz) = (b.angle.cos(), b.angle.sin());
    let yaw = yaw_of(b);
    let mut push = |a0: f64, a1: f64, y0: f64, y1: f64, b0: f64, b1: f64| {
        if a1 - a0 < 1e-3 || y1 - y0 < 1e-3 || b1 - b0 < 1e-3 {
            return;
        }
        if b.style.bow_m > 0. {
            b.crescent().boxes(b, out, [a0, a1], [y0, y1], [b0, b1]);
            return;
        }
        let (a, bb) = ((a0 + a1) / 2.0, (b0 + b1) / 2.0);
        out.push(SolidBox {
            center: [
                b.cx + ux * a + b.vx * bb,
                b.floor_y + (y0 + y1) / 2.0,
                b.cz + uz * a + b.vz * bb,
            ],
            half: [(a1 - a0) / 2.0, (y1 - y0) / 2.0, (b1 - b0) / 2.0],
            yaw_deg: yaw,
            pitch_deg: 0.0,
        });
    };
    // The plinth under the floor, down into the ground (on a slope it stands tall).
    let below = plan.storeys[0].y - 1.0;
    let ground = b.ground_y - b.floor_y - 0.5;
    if below > ground {
        super::interior::plinth_parts(b, 0., b.ground_opening(), |a0, a1, b0, b1| {
            push(a0, a1, ground, below, b0, b1);
        });
    }
    for q in interior_solids(plan) {
        push(q.a0, q.a1, q.y0, q.y1, q.b0, q.b1);
    }
    // The furniture one walks round (interior_solids has the walls, floors,
    // stairs, rails and hearths).
    use InteriorFixtureKind as K;
    for f in &plan.fixtures {
        if matches!(
            f.kind,
            K::Stair
                | K::Well
                | K::Fallen
                | K::Door
                | K::Rail
                | K::Hearth
                | K::Flue
                | K::Forge
                | K::Oven
                | K::Partition
        ) {
            continue;
        }
        let y = plan.storeys[f.storey].y;
        push(
            f.a - f.w / 2.0,
            f.a + f.w / 2.0,
            y,
            y + f.h.max(0.3),
            f.b - f.d / 2.0,
            f.b + f.d / 2.0,
        );
    }
    for s in &plan.stairs {
        flight_boxes(b, plan, s, out);
    }
    entrance_boxes(b, out);
}

fn wall_boxes(w: &TownWall, out: &mut Vec<SolidBox>) {
    let n = w.ring.len() / 2;
    // One box per stretch the wall's meshes build, by the same test
    // (town_wall::stretch_stands): what one sees is what one walks into.
    for i in (0..n).filter(|&i| stretch_stands(w, i)) {
        let j = (i + 1) % n;
        let (x0, z0, x1, z1) = (
            w.ring[i * 2],
            w.ring[i * 2 + 1],
            w.ring[j * 2],
            w.ring[j * 2 + 1],
        );
        let (y0, y1) = (w.ring_y[i], w.ring_y[j % w.ring_y.len()]);
        let len = (x1 - x0).hypot(z1 - z0);
        if len < 1e-6 {
            continue;
        }
        let lo = y0.min(y1) - 0.5;
        let hi = y0.max(y1) + w.height;
        out.push(SolidBox {
            center: [(x0 + x1) / 2.0, (lo + hi) / 2.0, (z0 + z1) / 2.0],
            half: [w.thick / 2.0, (hi - lo) / 2.0, len / 2.0],
            yaw_deg: (x1 - x0).atan2(z1 - z0).to_degrees(),
            pitch_deg: 0.0,
        });
    }
    for t in &w.towers {
        let h = w.tower_h.max(w.height);
        out.push(SolidBox {
            center: [t.x, t.y - 0.5 + (h + 0.5) / 2.0, t.z],
            half: [w.tower_half, (h + 0.5) / 2.0, w.tower_half],
            // in_tower measures along (cos angle, sin angle) and across it.
            yaw_deg: (-t.angle.sin()).atan2(t.angle.cos()).to_degrees(),
            pitch_deg: 0.0,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::interior::interior_blocked;
    use crate::settlement::town::{plan_town, TownSite};

    fn inside(bx: &SolidBox, p: [f64; 3]) -> bool {
        let dy = p[1] - bx.center[1];
        let [lx, lz] = flat::Frame::new(bx.center, bx.yaw_deg).to_own(p);
        lx.abs() <= bx.half[0] && dy.abs() <= bx.half[1] && lz.abs() <= bx.half[2]
    }

    #[test]
    fn ground_opening_cuts_both_floor_and_plinth_in_the_building_frame() {
        use crate::settlement::building::{open_building_mesh, BuildingMesh};
        use crate::settlement::interior::{interior_mesh, InteriorFloor};
        use crate::settlement::rng::Rng;
        use crate::settlement::town::{make_building, BuildingKind};
        let site = TownSite::new(7, 0., 0., 1., &|_, _| 0.);
        // Turn a quarter turn so that local (a, b) is world (-b, a).
        let mut b = make_building(
            0,
            BuildingKind::Barn,
            20.,
            -8.,
            0.,
            1.,
            -1.,
            0.,
            4.,
            4.,
            false,
            false,
            false,
            1,
            &site,
            &mut Rng::new(3),
        );
        b.floors = 1;
        b.ground_y = b.floor_y - 2.;
        let origin = [b.cx, b.floor_y, b.cz];
        let normal = plan_interior(&b, InteriorUse::Own);
        b.floor_opening = Some([-5., 1., 0., 1.]);
        assert_eq!(b.ground_opening(), None, "a cut through a wall is invalid");
        assert_eq!(normal, plan_interior(&b, InteriorUse::Own));

        b.floor_opening = Some([0.5, 2., -2., -1.]);
        let plan = plan_interior(&b, InteriorUse::Own);
        let mut boxes = vec![];
        append_open_building_solids(&b, &plan, &mut boxes);
        let free = InteriorFloor::new(&plan, 0);
        let floor = interior_mesh(&plan, &b, origin, false);
        let plinth = open_building_mesh(&b, origin, true, false);
        for (a, solid) in [(0., true), (1.25, false), (2.5, true)] {
            let at = |y| [b.cx + 1.5, b.floor_y + y, b.cz + a];
            assert_eq!(free.free(a, -1.5), solid);
            for y in [-0.25, -1.5] {
                assert_eq!(boxes.iter().any(|q| inside(q, at(y))), solid);
            }
            // Horizontal quads have axis-aligned bounds after this rotation.
            // A whole slab spanning the opening fails even if no vertex is in it.
            let covers = |m: &BuildingMesh, y: f64| {
                m.index.as_chunks::<3>().0.iter().any(|tri| {
                    let p = tri.map(|i| m.position[i as usize]);
                    p.iter().all(|v| (v[1] - y as f32).abs() < 1e-4)
                        && [(0, 1.5), (2, a as f32)].iter().all(|&(axis, x)| {
                            p.iter().any(|v| v[axis] <= x) && p.iter().any(|v| v[axis] >= x)
                        })
                })
            };
            assert_eq!(covers(&floor, plan.storeys[0].y), solid);
            assert_eq!(covers(&plinth, 0.), solid);
        }
    }

    #[test]
    #[ignore = "full"]
    fn crescent_wings_keep_their_wall_and_leave_the_door_open() {
        use crate::settlement::rng::Rng;
        use crate::settlement::town::{make_building, BuildingKind};
        let flat = |_: f64, _: f64| 0.0;
        let site = TownSite::new(7, 0.0, 0.0, 3.0, &flat);
        // A house turned on the map, so its frame is not the world's.
        let (ux, uz) = (0.6, 0.8);
        let mut b = make_building(
            0,
            BuildingKind::House,
            20.0,
            -8.0,
            ux,
            uz,
            -uz,
            ux,
            5.0,
            4.0,
            false,
            false,
            false,
            1,
            &site,
            &mut Rng::new(3),
        );

        b.bend(3.);
        let curve = b.crescent();
        assert_eq!(curve.map(1., -4.), -4.);
        assert!(b.poly.len() > 8);
        let mut walls = Vec::new();
        for wing in [[-5., -1.], [1., 5.]] {
            curve.boxes(&b, &mut walls, wing, [0., 3.], [-4.1, -3.9]);
        }
        let hit = |a: f64, z: f64| {
            walls.iter().any(|q| {
                inside(
                    q,
                    [
                        b.cx + ux * a - uz * z,
                        b.floor_y + 1.,
                        b.cz + uz * a + ux * z,
                    ],
                )
            })
        };
        for a in [-4.9, -2.5, 2.5, 4.9] {
            let z = curve.map(a, -4.);
            assert!((curve.inverse(a, z) + 4.).abs() < 1e-8);
            assert!(hit(a, z));
            assert!(!hit(a, z - 0.8));
        }
        assert!(!hit(0., -4.));
        let origin = [b.cx, 0., b.cz];
        let bent = crate::settlement::building::building_mesh(&b, origin, false);
        b.bend(0.);
        let straight = crate::settlement::building::building_mesh(&b, origin, false);
        assert!(bent.triangle_count() > straight.triangle_count());
        assert!(bent.position.iter().flatten().all(|v| v.is_finite()));
        assert!(bent.normal.iter().flatten().all(|v| v.is_finite()));
    }

    /// Door steps along the wall (`Style::side_steps`): the flight and its
    /// landing keep within a stride of the wall and on the house's own
    /// front, and the slab a walker climbs runs with them, from the ground
    /// at the foot to the floor at the landing.
    #[test]
    fn door_steps_along_the_wall_keep_to_the_house_and_carry_a_walker() {
        use crate::settlement::building::{
            door_risers, Entrance, WALL_FLIGHT_OUT, WALL_LANDING_HALF,
        };
        use crate::settlement::rng::Rng;
        use crate::settlement::town::{make_building, BuildingKind};
        let flat = |_: f64, _: f64| 0.0;
        let site = TownSite::new(7, 0.0, 0.0, 3.0, &flat);
        // A house turned on the map, so its frame is not the world's.
        let (ux, uz) = (0.6, 0.8);
        let mut b = make_building(
            0,
            BuildingKind::House,
            20.0,
            -8.0,
            ux,
            uz,
            -uz,
            ux,
            5.0,
            4.0,
            false,
            false,
            false,
            1,
            &site,
            &mut Rng::new(3),
        );
        b.floor_y = b.door_ground_y + 1.26;
        let hv = b.hv;
        let out = |e: &Entrance| {
            let boxes = e.floors.iter().chain(&e.steps);
            boxes.fold(0.0f64, |m, f| m.max(-hv - f.v0))
        };
        let straight = building_entrance(&b);
        assert_eq!(door_risers(&b), 7);
        assert!(out(&straight) > 1.7, "straight out: {}", out(&straight));
        assert!(straight.way.is_empty());
        // Tilted boxes: `inside` above reads upright ones only.
        let within = |bx: &SolidBox, p: [f64; 3]| {
            let dy = p[1] - bx.center[1];
            let [lx, lz] = flat::Frame::new(bx.center, bx.yaw_deg).to_own(p);
            let (ps, pc) = bx.pitch_deg.to_radians().sin_cos();
            let (y, z) = (dy * pc - lz * ps, lz * pc + dy * ps);
            lx.abs() <= bx.half[0] && y.abs() <= bx.half[1] && z.abs() <= bx.half[2]
        };
        for side in [1i8, -1] {
            b.style.side_steps = side;
            let s = side as f64;
            let e = building_entrance(&b);
            assert!(out(&e) <= WALL_FLIGHT_OUT + 1e-9);
            let mut boxes = e.floors.iter().chain(&e.steps);
            assert!(
                boxes.all(|f| f.u0 >= -b.hu && f.u1 <= b.hu),
                "on its own front"
            );
            assert_eq!(e.steps.len(), 6);
            // The landing lies before the door at the floor's height; the steps climb to it.
            let landing = e.floors[0];
            assert!(landing.u0 < -0.7 && landing.u1 > 0.7 && landing.top == 0.0);
            assert!(e.steps.windows(2).all(|w| w[0].top < w[1].top));
            assert!(e.steps.iter().all(|f| f.u0 * s >= 0.0 && f.u1 * s >= 0.0));
            let ramp = e.ramp.unwrap();
            let mid = -hv - (WALL_FLIGHT_OUT + 0.06) / 2.0;
            let foot = s * (WALL_LANDING_HALF + 0.3 * 7.0);
            assert!((ramp.top_at(foot, mid).unwrap() + 1.26).abs() < 1e-9);
            assert!(ramp.top_at(s * WALL_LANDING_HALF, mid).unwrap().abs() < 1e-9);
            assert_eq!(ramp.top_at(-s * 2.0, mid), None, "none on the other side");
            assert_eq!(ramp.top_at(s * 2.0, -hv - WALL_FLIGHT_OUT - 0.2), None);
            // The solids: under the slope there is something to stand on, over it nothing.
            let mut solids = Vec::new();
            entrance_boxes(&b, &mut solids);
            let at = |u: f64, y: f64, v: f64| {
                [
                    b.cx + ux * u - uz * v,
                    b.floor_y + y,
                    b.cz + uz * u + ux * v,
                ]
            };
            let hit = |p: [f64; 3]| solids.iter().any(|bx| within(bx, p));
            for k in 1..7 {
                let u = s * (WALL_LANDING_HALF + 0.3 * k as f64);
                let top = ramp.top_at(u, mid).unwrap();
                assert!(hit(at(u, top - 0.1, mid)), "side {side}: holds at step {k}");
                assert!(
                    !hit(at(u, top + 0.15, mid)),
                    "side {side}: clear over step {k}"
                );
            }
            assert!(hit(at(0.0, -0.1, mid)), "the landing holds");
            assert!(!hit(at(0.0, 0.2, mid)));
            // A walker's way: round to the foot, up the flight, across the landing.
            assert_eq!(e.way.len(), 3);
            assert!(e.way[0][1] < -hv - WALL_FLIGHT_OUT, "from the street");
            assert!((e.way[1][0] - foot).abs() < 1e-9 && (e.way[1][1] - mid).abs() < 1e-9);
            assert!(e.way[2][0] == 0.0 && (e.way[2][1] - mid).abs() < 1e-9);
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_town_walls_you_out_of_houses_and_lets_you_into_its_inn() {
        let flat = |_: f64, _: f64| 0.0;
        let plan = plan_town(&TownSite::new(7, 0.0, 0.0, 3.0, &flat));
        let solids = town_solids(&plan, true);
        let at = |b: &TownBuilding, a: f64, y: f64, bb: f64| {
            [
                b.cx + b.angle.cos() * a + b.vx * bb,
                b.floor_y + y,
                b.cz + b.angle.sin() * a + b.vz * bb,
            ]
        };
        let hit = |p: [f64; 3]| solids.iter().any(|s| inside(s, p));
        // A closed house: its middle is solid.
        let house = plan
            .buildings
            .iter()
            .find(|b| b.form == BuildingForm::Framed && !enterable(b))
            .expect("a house");
        assert!(
            hit(at(house, 0.0, 1.0, 0.0)),
            "inside a closed house is solid"
        );
        // An estate can open that same house without changing town policy.
        let inside_house = plan_interior(house, InteriorUse::Own);
        let mut standalone = Vec::new();
        append_open_building_solids(house, &inside_house, &mut standalone);
        let g = inside_house.storeys[0];
        let blocked = |p| standalone.iter().any(|s| inside(s, p));
        assert!(!blocked(at(house, 0.0, g.y + 1.0, g.b0 - 0.1)));
        assert!(blocked(at(house, g.a0 - 0.1, g.y + 1.0, 0.0)));
        assert!(blocked(at(house, 0.0, g.y - 0.3, 0.0)));
        // The inn: open floor inside and in the doorway, walls beside the door.
        let inn = plan
            .buildings
            .iter()
            .find(|b| b.form == BuildingForm::Framed && enterable(b))
            .expect("an open building");
        let inside_plan = plan_interior(inn, InteriorUse::Own);
        let g = inside_plan.storeys[0];
        let door = at(inn, 0.0, g.y + 1.0, g.b0 - 0.1);
        assert!(!hit(door), "the doorway is open");
        let side = at(inn, g.a0 - 0.1, g.y + 1.0, (g.b0 + g.b1) / 2.0);
        assert!(hit(side), "the side wall is solid");
        let under = at(inn, 0.0, g.y - 0.3, (g.b0 + g.b1) / 2.0);
        assert!(hit(under), "the floor holds you up");
        // Somewhere free to stand inside is free of boxes too.
        let mut free = None;
        'find: for i in 1..20 {
            for j in 1..20 {
                let a = g.a0 + (g.a1 - g.a0) * i as f64 / 20.0;
                let bb = g.b0 + (g.b1 - g.b0) * j as f64 / 20.0;
                if !interior_blocked(&inside_plan, a, bb, 0.4, 0, true) {
                    free = Some((a, bb));
                    break 'find;
                }
            }
        }
        let (a, bb) = free.expect("room to stand in the inn");
        assert!(
            !hit(at(inn, a, g.y + 1.0, bb)),
            "where one can stand is open"
        );
    }

    /// The paddock fences and yard fences were drawn only: the player
    /// walked through them (Arnd, 2026-12-07).
    #[test]
    #[ignore = "full"]
    fn paddock_and_yard_fences_are_solid_and_the_gate_is_open() {
        let flat = |_: f64, _: f64| 0.0;
        let mut site = TownSite::new(7, 0.0, 0.0, 2.0, &flat);
        site.farmland = true;
        let plan = plan_town(&site);
        let solids = town_solids(&plan, false);
        let hit = |p: [f64; 3]| solids.iter().any(|s| inside(s, p));
        let fence = plan
            .farmland
            .props
            .iter()
            .find_map(|p| match p {
                TownProp::Fence { posts, .. } => Some(posts.clone()),
                _ => None,
            })
            .expect("a paddock fence");
        let mut railed = 0;
        for w in fence.chunks_exact(3).collect::<Vec<_>>().windows(2) {
            let mid = [
                (w[0][0] + w[1][0]) / 2.0,
                (w[0][1] + w[1][1]) / 2.0 + 0.6,
                (w[0][2] + w[1][2]) / 2.0,
            ];
            assert!(hit(mid), "the fence is solid at {mid:?}");
            railed += 1;
        }
        assert!(railed > 10, "{railed} railed stretches");
        // The gate (between the fence's last post and its first) is open.
        for p in &plan.farmland.paddocks {
            let g = p.gate;
            assert!(!hit([g[0], 0.6, g[1]]), "the gate is open at {g:?}");
        }
        let stack = plan.farmland.props.iter().find_map(|p| match p {
            TownProp::Haystack { x, y, z, .. } => Some([*x, y + 0.8, *z]),
            _ => None,
        });
        assert!(stack.is_some_and(hit), "a haystack is solid");

        let yards = yard_fence_solids(&plan, &flat);
        let spans = yard_fence_spans(&plan, &|_, _| true);
        assert!(!spans.is_empty() && yards.len() == spans.len());
        let [x0, z0, x1, z1] = spans[0];
        let mid = [(x0 + x1) / 2.0, 0.6, (z0 + z1) / 2.0];
        assert!(
            yards.iter().any(|s| inside(s, mid)),
            "a yard fence is solid"
        );
        // Half a metre beside it one stands free.
        let (nx, nz) = (-(z1 - z0), x1 - x0);
        let l = nx.hypot(nz);
        let beside = [mid[0] + nx / l * 0.6, 0.6, mid[2] + nz / l * 0.6];
        assert!(
            !yards.iter().any(|s| inside(s, beside)),
            "beside it is free"
        );
    }

    #[test]
    #[ignore = "full"]
    fn a_walled_town_is_shut_but_at_its_gates() {
        let flat = |_: f64, _: f64| 0.0;
        let plan = plan_town(&TownSite::new(3, 0.0, 0.0, 4.0, &flat));
        let w = plan.wall.as_ref().expect("a capital is walled");
        let solids = town_solids(&plan, false);
        let hit = |p: [f64; 3]| solids.iter().any(|s| inside(s, p));
        let g = &w.gates[0];
        assert!(!hit([g.x, g.y + 1.0, g.z]), "the gate is open");
        // Halfway along a ring side away from the gates, the wall is solid.
        let n = w.ring.len() / 2;
        let mut found = false;
        for i in 0..n {
            let j = (i + 1) % n;
            let (x, z) = (
                (w.ring[i * 2] + w.ring[j * 2]) / 2.0,
                (w.ring[i * 2 + 1] + w.ring[j * 2 + 1]) / 2.0,
            );
            if w.gates
                .iter()
                .all(|g| flat::dist([x, z], [g.x, g.z]) > g.half + w.tower_half + 2.0)
            {
                assert!(
                    hit([x, w.ring_y[i] + 1.0, z]),
                    "the wall is solid at {x}, {z}"
                );
                found = true;
                break;
            }
        }
        assert!(found);
    }
}
