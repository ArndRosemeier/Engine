//! Bivouacs: the small open camp of a scouting party, bandits or hunters.
//! No palisade: a cook fire on trodden ground, hide lean-tos with bedrolls
//! on the sheltered side, logs to sit on round the fire, a bone totem, a
//! drying rack, spears stuck in the ground, firewood and gnawed bones.
//!
//! [`plan_bivouac`] lays one out from a seed as a [`CampPlan`] (no ring, no
//! gates), so [`camp_mesh`](super::camp_mesh) and
//! [`draw::spawn_camp`](super::super::draw::spawn_camp) draw it like a
//! war-camp, and [`CampPlan::spots`] says where its people sit, sleep and
//! stand watch.

use std::f64::consts::{PI, TAU};

use super::super::building::{wobble, BuildingMat as M, Out, Rgb, V3};
use super::super::rng::Rng;
use super::super::town::GroundFn;
use super::{
    add, at, shade, sheet, spike, sub, CampPiece, CampPlan, CampSpot, CampSpotKind, CampTent,
    CampThing, TentKind, BONE, HIDES, POLE, STONE, WOOD,
};

/// Where a bivouac goes and how many it sleeps.
pub struct BivouacSite<'a> {
    /// Seed: the same seed lays out the same bivouac.
    pub seed: u32,
    /// Its fire (m).
    pub x: f64,
    /// Its fire (m).
    pub z: f64,
    /// Lean-tos (1 to 6): two sleep under each.
    pub shelters: usize,
    /// Whether a bone totem stands at its edge.
    pub totem: bool,
    /// Uncut standing stones in an arc behind the totem (0 to 9): a place
    /// of rites. None without a totem.
    pub stones: usize,
    /// Ground height.
    pub height: GroundFn<'a>,
}

impl<'a> BivouacSite<'a> {
    /// A bivouac of `shelters` lean-tos round a fire at (x, z), with a totem.
    pub fn new(seed: u32, x: f64, z: f64, shelters: usize, height: GroundFn<'a>) -> Self {
        BivouacSite {
            seed,
            x,
            z,
            shelters,
            totem: true,
            stones: 0,
            height,
        }
    }
}

/// Lays out a bivouac. Its [`CampPlan::radius`] is the ground it takes up
/// (guards stand a little outside it).
pub fn plan_bivouac(site: &BivouacSite) -> CampPlan {
    let mut r = Rng::new(site.seed ^ 0xb1f0);
    let (cx, cz) = (site.x, site.z);
    let h = site.height;
    let shelters = site.shelters.clamp(1, 6);
    let rad = 5.0 + 0.7 * shelters as f64;
    let mut plan = CampPlan {
        seed: site.seed,
        centre: [cx, cz],
        radius: rad,
        ring: Vec::new(),
        gates: Vec::new(),
        tents: Vec::new(),
        pieces: Vec::new(),
        spots: Vec::new(),
        trodden: vec![[cx, cz, rad * 0.72]],
    };
    // Things already standing: (x, z, radius kept clear).
    let mut taken: Vec<(f64, f64, f64)> = vec![(cx, cz, 1.1)];
    let free = |taken: &[(f64, f64, f64)], x: f64, z: f64, need: f64| {
        taken
            .iter()
            .all(|&(tx, tz, tr)| (x - tx).hypot(z - tz) >= tr + need)
    };
    let face = |x: f64, z: f64, tx: f64, tz: f64| (tx - x).atan2(tz - z);
    let put = |plan: &mut CampPlan, kind: CampThing, x: f64, z: f64, yaw: f64, size: f64| {
        plan.pieces.push(CampPiece {
            kind,
            x,
            z,
            y: h(x, z),
            yaw,
            size,
        });
    };
    let spot = |plan: &mut CampPlan, kind: CampSpotKind, x: f64, z: f64, yaw: f64| {
        plan.spots.push(CampSpot {
            kind,
            x,
            z,
            y: h(x, z),
            yaw,
        });
    };
    // The cook fire in the middle, its spit turned any way.
    let spit_yaw = r.range(0.0, PI);
    put(&mut plan, CampThing::Spit, cx, cz, spit_yaw, 0.0);
    // The sheltered side: lean-tos on an arc behind the fire, open to it.
    // `back` is the bearing (atan2(z, x)) of the middle of that arc.
    let back = r.range(0.0, TAU);
    let arc = (0.55 * shelters as f64).min(2.4);
    for i in 0..shelters {
        let t = if shelters == 1 {
            0.0
        } else {
            i as f64 / (shelters - 1) as f64 - 0.5
        };
        let a = back + arc * t + r.range(-0.08, 0.08);
        let d = rad - 1.6 + r.range(-0.3, 0.3);
        let (x, z) = (cx + d * a.cos(), cz + d * a.sin());
        let (hw, hl, ht) = (r.range(1.25, 1.6), r.range(0.95, 1.2), r.range(1.45, 1.8));
        let yaw = face(x, z, cx, cz) + r.range(-0.2, 0.2);
        plan.tents.push(CampTent {
            x,
            z,
            y: h(x, z),
            yaw,
            kind: TentKind::LeanTo,
            half_w: hw,
            half_l: hl,
            height: ht,
            clan: 0,
        });
        taken.push((x, z, hw.max(hl) + 0.3));
        // Two beds under it, side by side, lying across the opening.
        for s in [-1.0, 1.0] {
            let b = at(x, 0.0, z, yaw, s * hw * 0.48, -hl * 0.15);
            put(
                &mut plan,
                CampThing::Bedroll,
                b[0],
                b[2],
                yaw + PI / 2.0,
                0.0,
            );
            spot(&mut plan, CampSpotKind::Sleep, b[0], b[2], yaw + PI / 2.0);
        }
    }
    // Whoever tends the spit crouches at its end.
    {
        let e = at(cx, 0.0, cz, spit_yaw, 1.65, 0.0);
        spot(
            &mut plan,
            CampSpotKind::Cook,
            e[0],
            e[2],
            face(e[0], e[2], cx, cz),
        );
    }
    // Logs to sit on round the fire, most on the open side; a seat on the
    // ground before each, facing the fire, and a free seat on either side
    // of the shelters where there is room.
    let logs = (shelters + 2).clamp(3, 5);
    let open = back + PI;
    let mut seats: Vec<(f64, f64)> = Vec::new();
    for i in 0..logs {
        let t = (i as f64 + 0.5) / logs as f64 - 0.5;
        let a = open + 2.7 * t + r.range(-0.08, 0.08);
        let d = 2.55 + r.range(-0.1, 0.2);
        let (x, z) = (cx + d * a.cos(), cz + d * a.sin());
        // The log lies across the line to the fire.
        let yaw = face(x, z, cx, cz) + r.range(-0.15, 0.15);
        let len = r.range(1.2, 1.8).min(2.7 / logs as f64 * d * 0.8);
        put(&mut plan, CampThing::Seat, x, z, yaw, len);
        taken.push((x, z, len * 0.5));
        seats.push((cx + (d - 0.62) * a.cos(), cz + (d - 0.62) * a.sin()));
    }
    for s in [-1.0, 1.0] {
        let a = back + s * (arc * 0.5 + 0.75);
        seats.push((cx + 1.9 * a.cos(), cz + 1.9 * a.sin()));
    }
    for (x, z) in seats {
        if plan
            .spots
            .iter()
            .all(|s| s.kind == CampSpotKind::Sleep || (s.x - x).hypot(s.z - z) > 0.85)
        {
            spot(&mut plan, CampSpotKind::Sit, x, z, face(x, z, cx, cz));
        }
    }
    for s in plan.spots.clone() {
        if s.kind != CampSpotKind::Sleep {
            taken.push((s.x, s.z, 0.45));
        }
    }
    // The totem at the edge, to one side of the open half; one chants before it.
    let side = if r.chance(0.5) { 1.0 } else { -1.0 };
    if site.totem {
        let a = open + side * r.range(0.9, 1.25);
        let d = rad - 0.6;
        let (x, z) = (cx + d * a.cos(), cz + d * a.sin());
        let yaw = face(x, z, cx, cz);
        put(&mut plan, CampThing::Totem, x, z, yaw, 0.0);
        taken.push((x, z, 0.9));
        let (sx, sz) = (cx + (d - 1.7) * a.cos(), cz + (d - 1.7) * a.sin());
        spot(&mut plan, CampSpotKind::Chant, sx, sz, face(sx, sz, x, z));
        taken.push((sx, sz, 0.5));
        // Standing stones behind it, an uneven arc open to the fire.
        let n = site.stones.min(9);
        let ring = 3.4 + 0.25 * n as f64;
        for i in 0..n {
            let t = if n > 1 {
                i as f64 / (n - 1) as f64 - 0.5
            } else {
                0.0
            };
            let b = a + t * (0.5 * n as f64).min(3.6) + r.range(-0.08, 0.08);
            let d = ring + r.range(-0.3, 0.3);
            let (mx, mz) = (sx + d * b.cos(), sz + d * b.sin());
            // One that would stand in a lean-to is left out.
            if free(&taken, mx, mz, 0.9) {
                put(
                    &mut plan,
                    CampThing::Megalith,
                    mx,
                    mz,
                    r.range(0.0, TAU),
                    0.0,
                );
                taken.push((mx, mz, 1.0));
            }
        }
        if n > 0 {
            // The ground before the stones is trodden too.
            plan.trodden
                .push([sx + 1.2 * a.cos(), sz + 1.2 * a.sin(), ring * 0.8]);
        }
    }
    // Gear, where there is room: a drying rack, spears, firewood, bones.
    let mut things = vec![
        (CampThing::Drying, 1.4, rad - 1.0),
        (CampThing::Spears, 0.5, rad - 2.2),
        (CampThing::Logs, 1.2, rad - 1.4),
        (CampThing::BonePile, 0.8, rad - 2.0),
    ];
    if shelters >= 3 {
        things.push((CampThing::Spears, 0.5, rad - 2.6));
        things.push((CampThing::BonePile, 0.8, rad - 1.2));
        things.push((CampThing::Rack, 1.2, rad - 1.2));
    }
    for (i, (kind, need, d)) in things.into_iter().enumerate() {
        for _ in 0..24 {
            // Not in the way in: the open side stays clear.
            let a = open + r.range(0.75, TAU - 0.75);
            let d = d + r.range(-0.6, 0.4);
            let (x, z) = (cx + d * a.cos(), cz + d * a.sin());
            if !free(&taken, x, z, need) {
                continue;
            }
            let yaw = if kind == CampThing::Drying {
                // Side on to the fire, so the hides face it.
                face(x, z, cx, cz)
            } else {
                r.range(0.0, TAU)
            };
            put(&mut plan, kind, x, z, yaw, i as f64);
            taken.push((x, z, need));
            break;
        }
    }
    // Skulls on stakes where one walks in (the open side).
    for s in [-1.0, 1.0] {
        let a = open + s * 0.38;
        let d = rad + 1.2;
        let (x, z) = (cx + d * a.cos(), cz + d * a.sin());
        put(&mut plan, CampThing::Skull, x, z, face(cx, cz, x, z), 0.0);
        taken.push((x, z, 0.4));
    }
    // Watch: one out on the open side, one behind the shelters, facing out.
    let posts = [
        open - side * r.range(0.5, 0.9),
        back + r.range(-0.4, 0.4),
        open + side * r.range(1.6, 2.0),
    ];
    for (i, &a) in posts.iter().enumerate() {
        if i == 2 && shelters < 3 {
            break;
        }
        // Clear of the standing stones: a little further round if need be.
        let mut a = a;
        let (mut x, mut z);
        loop {
            let d = rad + r.range(2.0, 3.5);
            (x, z) = (cx + d * a.cos(), cz + d * a.sin());
            if free(&taken, x, z, 0.6) {
                break;
            }
            a -= side * 0.3;
        }
        spot(&mut plan, CampSpotKind::Guard, x, z, face(cx, cz, x, z));
        taken.push((x, z, 0.6));
    }
    // Free ground to stand about on, between the fire and the edge.
    let mut made = 0;
    for _ in 0..60 {
        if made >= 2 + shelters {
            break;
        }
        let a = r.range(0.0, TAU);
        let d = r.range(2.6, rad - 0.8);
        let (x, z) = (cx + d * a.cos(), cz + d * a.sin());
        if !free(&taken, x, z, 0.7) {
            continue;
        }
        spot(&mut plan, CampSpotKind::Stand, x, z, r.range(0.0, TAU));
        taken.push((x, z, 0.7));
        made += 1;
    }
    plan
}

// ---------------------------------------------------------------- drawing

/// The red of rags and hand prints.
const RAG: Rgb = [150, 44, 34];

/// A lean-to: two forked posts at the front, a ridge pole across them,
/// rafters down to the ground at the back, hides laid over.
pub(super) fn lean_to(o: &mut Out, t: &CampTent, detail: bool) {
    let (x, y, z, yaw) = (t.x, t.y, t.z, t.yaw);
    let (hw, hl, h) = (t.half_w, t.half_l, t.height);
    let seed = (t.x * 31.0) as i64 as u32 ^ (t.z * 17.0) as i64 as u32;
    // Front posts, crossed pairs lashed at the top.
    for s in [-1.0, 1.0] {
        for lean in [-0.35, 0.35] {
            o.tube(
                at(x, y - 0.25, z, yaw, s * hw + lean, hl + 0.05),
                at(x, y + h + 0.3, z, yaw, s * hw - lean * 0.35, hl),
                0.045,
                5,
                0.08,
                seed,
                M::Oak,
                POLE,
            );
        }
    }
    // The ridge pole, and rafters from it down to the ground behind.
    o.tube(
        at(x, y + h + 0.02, z, yaw, -hw - 0.35, hl),
        at(x, y + h + 0.02, z, yaw, hw + 0.3, hl),
        0.05,
        5,
        0.06,
        seed + 1,
        M::Oak,
        POLE,
    );
    let rafters = if detail { 4 } else { 2 };
    for k in 0..rafters {
        let s = -hw + 2.0 * hw * k as f64 / (rafters - 1) as f64;
        o.tube(
            at(x, y + h + 0.08, z, yaw, s, hl + 0.12),
            at(x, y - 0.1, z, yaw, s * 1.05, -hl - 0.15),
            0.035,
            4,
            0.06,
            seed + 2 + k as u32,
            M::Oak,
            WOOD,
        );
    }
    // The cover: sagging between the rafters, its lower edge ragged.
    let (nl, nd) = if detail { (8, 5) } else { (3, 2) };
    let pts: Vec<Vec<V3>> = (0..=nd)
        .map(|i| {
            let d = i as f64 / nd as f64;
            (0..=nl)
                .map(|j| {
                    let u = j as f64 / nl as f64;
                    let s = (-hw - 0.12) + (2.0 * hw + 0.24) * u;
                    let sag = 0.07 * (PI * u * (rafters - 1) as f64).sin().abs() * (PI * d).sin();
                    let rag = if i == nd {
                        0.12 * wobble(j as u32 + 5, seed)
                    } else {
                        0.0
                    };
                    at(
                        x,
                        y + (h + 0.11) * (1.0 - d) + 0.03 * d - sag,
                        z,
                        yaw,
                        s,
                        hl + 0.14 - (2.0 * hl + 0.2 + rag) * d,
                    )
                })
                .collect()
        })
        .collect();
    let mid = at(x, y, z, yaw, 0.0, hl);
    sheet(o, &pts, mid, M::Hide, &|i, j| {
        HIDES[(wobble((i / 2 * 5 + j / 2) as u32, seed) * 2.49 + 2.5) as usize % 5]
    });
    // One side hung with a hide against the wind.
    let s = if seed & 1 == 0 { 1.0 } else { -1.0 };
    let wall = [
        at(x, y + h, z, yaw, s * (hw + 0.1), hl),
        at(x, y - 0.03, z, yaw, s * (hw + 0.12), hl * 0.6),
        at(x, y - 0.03, z, yaw, s * (hw + 0.1), -hl - 0.05),
    ];
    let n = at(0.0, 0.0, 0.0, yaw, s, 0.0);
    let uv = [[0.0, h], [0.4, 0.0], [2.0 * hl, 0.0]];
    o.tri(wall, n, uv, M::Hide, HIDES[3]);
    o.tri(
        wall,
        [-n[0], -n[1], -n[2]],
        uv,
        M::Hide,
        shade(HIDES[3], 0.6),
    );
}

/// A bone totem: a leaning post lashed with long bones, skulls up its
/// front, a horned skull on top, red rags from a cross arm, stones at its foot.
pub(super) fn totem(o: &mut Out, x: f64, y: f64, z: f64, yaw: f64, seed: u32, detail: bool) {
    let hgt = 2.7 + 0.35 * wobble(1, seed);
    let lean = [0.12 * wobble(2, seed), 0.0, 0.12 * wobble(3, seed)];
    let foot = [x, y - 0.4, z];
    let top = [x + lean[0], y + hgt, z + lean[2]];
    let up = |t: f64| -> V3 { [x + lean[0] * t, y + hgt * t, z + lean[2] * t] };
    o.tube(foot, top, 0.11, 7, 0.12, seed, M::Oak, shade(WOOD, 0.9));
    // Stones wedged round the foot.
    for k in 0..6u32 {
        let a = TAU * k as f64 / 6.0 + 0.4 * wobble(k + 20, seed);
        o.ball(
            [x + 0.27 * a.cos(), y + 0.07, z + 0.27 * a.sin()],
            [0.17, 0.13, 0.15],
            3,
            M::Rock,
            shade(STONE, 0.7 + 0.2 * wobble(k + 30, seed)),
        );
    }
    // Long bones lashed across it, knobbed at the ends.
    let rungs = if detail { 7 } else { 4 };
    for k in 0..rungs {
        let t = 0.22 + 0.62 * k as f64 / (rungs - 1) as f64;
        let c = up(t);
        let a = yaw + PI / 2.0 + 0.5 * wobble(k as u32 + 40, seed);
        let tilt = 0.12 * wobble(k as u32 + 50, seed);
        let len = 0.34 + 0.12 * wobble(k as u32 + 60, seed);
        let (dx, dz) = (a.sin() * len, a.cos() * len);
        let (p0, p1) = (
            [c[0] - dx, c[1] - tilt, c[2] - dz],
            [c[0] + dx, c[1] + tilt, c[2] + dz],
        );
        let col = shade(BONE, 0.82 + 0.14 * wobble(k as u32 + 70, seed));
        o.tube(p0, p1, 0.028, 4, 0.0, 0, M::Plaster, col);
        if detail {
            for e in [p0, p1] {
                o.ball(e, [0.05, 0.045, 0.05], 3, M::Plaster, col);
            }
        }
    }
    // Skulls up the front, the biggest on top with horns.
    let skull = |o: &mut Out, c: V3, k: f64, horns: bool| {
        o.ball(c, [0.12 * k, 0.13 * k, 0.14 * k], 4, M::Plaster, BONE);
        let snout = add(c, at(0.0, -0.07 * k, 0.0, yaw, 0.0, 0.12 * k));
        o.ball(
            snout,
            [0.075 * k, 0.06 * k, 0.1 * k],
            3,
            M::Plaster,
            shade(BONE, 0.9),
        );
        // Eye sockets.
        for s in [-1.0, 1.0] {
            o.ball(
                add(c, at(0.0, 0.02 * k, 0.0, yaw, s * 0.05 * k, 0.115 * k)),
                [0.03 * k, 0.03 * k, 0.02 * k],
                3,
                M::Rock,
                [40, 34, 30],
            );
        }
        if horns {
            for s in [-1.0, 1.0] {
                let root = add(c, at(0.0, 0.07 * k, 0.0, yaw, s * 0.09 * k, 0.0));
                let tip = add(c, at(0.0, 0.42 * k, 0.0, yaw, s * 0.34 * k, 0.05 * k));
                spike(o, root, tip, 0.035 * k, 5, M::Plaster, shade(BONE, 0.8));
            }
        }
    };
    skull(o, add(top, [0.0, 0.1, 0.0]), 1.35, true);
    for (k, t) in [0.42, 0.64].into_iter().enumerate() {
        let c = add(
            up(t),
            at(0.0, 0.0, 0.0, yaw, 0.03 * wobble(k as u32, seed), 0.17),
        );
        skull(o, c, 0.95, false);
    }
    // A cross arm under the top skull, red rags hanging from it.
    let arm_y = 0.86;
    let (a0, a1) = (
        add(up(arm_y), at(0.0, 0.0, 0.0, yaw, -0.62, 0.0)),
        add(up(arm_y), at(0.0, 0.05, 0.0, yaw, 0.58, 0.0)),
    );
    o.tube(a0, a1, 0.035, 5, 0.05, seed + 9, M::Oak, POLE);
    let rags = if detail { 4 } else { 2 };
    for k in 0..rags {
        let u = (k as f64 + 0.5) / rags as f64;
        let s = -0.55 + 1.1 * u + 0.05 * wobble(k as u32 + 80, seed);
        if s.abs() < 0.14 {
            continue;
        }
        let drop = 0.55 + 0.35 * (wobble(k as u32 + 90, seed) * 0.5 + 0.5);
        let w = 0.09;
        let c = up(arm_y);
        let pts: Vec<Vec<V3>> = (0..=3)
            .map(|i| {
                let t = i as f64 / 3.0;
                let wave = 0.05 * (t * 4.0 + k as f64).sin() * t;
                let taper = 1.0 - 0.55 * t;
                (0..=1)
                    .map(|j| {
                        let side = s + (j as f64 * 2.0 - 1.0) * w * taper;
                        add(c, at(0.0, -drop * t - 0.03, 0.0, yaw, side, 0.04 + wave))
                    })
                    .collect()
            })
            .collect();
        let col = shade(RAG, 0.85 + 0.15 * wobble(k as u32 + 95, seed));
        sheet(
            o,
            &pts,
            add(c, at(0.0, -0.3, 0.0, yaw, s, -1.0)),
            M::Hide,
            &|_, _| col,
        );
    }
}

/// A log to sit on, lying on the ground, its bark worn.
pub(super) fn seat(o: &mut Out, x: f64, y: f64, z: f64, yaw: f64, len: f64, seed: u32) {
    let len = if len > 0.2 { len } else { 1.5 };
    let r = 0.19 + 0.03 * wobble(4, seed);
    let (a, b) = (
        at(x, y + r * 0.82, z, yaw, -len / 2.0, 0.0),
        at(x, y + r * 0.82, z, yaw, len / 2.0, 0.0),
    );
    o.tube(a, b, r, 8, 0.1, seed, M::Oak, shade(WOOD, 1.25));
    // The stub of a branch.
    let c = at(x, y + r * 1.2, z, yaw, len * 0.2 * wobble(5, seed), 0.0);
    o.tube(
        c,
        add(c, at(0.0, 0.2, 0.0, yaw, 0.05, 0.16)),
        0.045,
        5,
        0.0,
        0,
        M::Oak,
        shade(WOOD, 1.1),
    );
}

/// A hide spread on the ground to sleep on: it follows the ground, its
/// edge uneven, a rolled fur at the head.
pub(super) fn bedroll(
    o: &mut Out,
    x: f64,
    z: f64,
    yaw: f64,
    height: GroundFn,
    seed: u32,
    detail: bool,
) {
    let (hw, hl) = (0.5, 0.95);
    let (nw, nl) = if detail { (4, 6) } else { (1, 2) };
    let fur = HIDES[(seed % 5) as usize];
    let pts: Vec<Vec<V3>> = (0..=nl)
        .map(|i| {
            let f = -hl + 2.0 * hl * i as f64 / nl as f64;
            (0..=nw)
                .map(|j| {
                    let s = -hw + 2.0 * hw * j as f64 / nw as f64;
                    let edge = i == 0 || i == nl || j == 0 || j == nw;
                    let k = if edge {
                        1.0 + 0.1 * wobble((i * 9 + j) as u32, seed)
                    } else {
                        1.0
                    };
                    let p = at(x, 0.0, z, yaw, s * k, f * k);
                    let lift = if edge { 0.035 } else { 0.06 };
                    [p[0], height(p[0], p[2]) + lift, p[2]]
                })
                .collect()
        })
        .collect();
    let mid = [x, height(x, z) - 1.0, z];
    sheet(o, &pts, mid, M::Hide, &|i, j| {
        shade(fur, 0.72 + 0.1 * wobble((i * 5 + j) as u32, seed))
    });
    // The rolled fur at the head.
    let y = height(x, z);
    o.tube(
        at(x, y + 0.13, z, yaw, -hw * 0.8, hl * 0.85),
        at(x, y + 0.13, z, yaw, hw * 0.8, hl * 0.85),
        0.11,
        6,
        0.1,
        seed,
        M::Hide,
        shade(fur, 0.6),
    );
}

/// Spears stuck in the ground, leaning together, a red rag on one.
pub(super) fn spears(o: &mut Out, x: f64, y: f64, z: f64, seed: u32) {
    let n = 2 + (seed % 2) as usize;
    for k in 0..n {
        let a = TAU * k as f64 / n as f64 + wobble(k as u32, seed);
        let foot = [x + 0.22 * a.cos(), y - 0.25, z + 0.22 * a.sin()];
        let len = 2.05 + 0.2 * wobble(k as u32 + 10, seed);
        let lean = 0.1 + 0.05 * wobble(k as u32 + 20, seed);
        let top = [
            x + 0.22 * a.cos() - lean * len * a.cos(),
            y + len,
            z + 0.22 * a.sin() - lean * len * a.sin(),
        ];
        o.tube(foot, top, 0.022, 5, 0.03, seed, M::Oak, POLE);
        let d = sub(top, foot);
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let tip = add(top, [d[0] / l * 0.3, d[1] / l * 0.3, d[2] / l * 0.3]);
        spike(o, top, tip, 0.04, 4, M::Iron, [150, 146, 140]);
        if k == 0 {
            let c = add(top, [0.0, -0.12, 0.0]);
            let pts: Vec<Vec<V3>> = (0..=2)
                .map(|i| {
                    let t = i as f64 / 2.0;
                    (0..=1)
                        .map(|j| {
                            let s = (j as f64 - 0.5) * 0.12 * (1.0 - 0.5 * t);
                            [
                                c[0] + s * a.sin() + 0.03 * t,
                                c[1] - 0.4 * t,
                                c[2] - s * a.cos() + 0.05 * t,
                            ]
                        })
                        .collect()
                })
                .collect();
            sheet(o, &pts, add(c, [1.0, -0.2, 0.0]), M::Hide, &|_, _| RAG);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flat;
    use crate::settlement::camp::camp_mesh;

    /// A bivouac has what its people need: a fire, a bed for two under each
    /// lean-to, seats facing the fire, a guard looking out, and nothing
    /// stands on anything else.
    #[test]
    #[ignore = "full"]
    fn bivouacs_have_fire_beds_seats_and_a_watch() {
        let height = |x: f64, z: f64| 1.5 * (x / 30.0).sin() + (z / 40.0).cos();
        for seed in 1..=12u32 {
            for shelters in 1..=5usize {
                // Every other one is a place of rites, with standing stones.
                let stones = if (seed + shelters as u32).is_multiple_of(2) {
                    5
                } else {
                    0
                };
                let mut site = BivouacSite::new(seed, 10.0, -5.0, shelters, &height);
                site.stones = stones;
                let plan = plan_bivouac(&site);
                let what = format!("seed {seed}, {shelters} shelters, {stones} stones");
                let megaliths = plan
                    .pieces
                    .iter()
                    .filter(|p| p.kind == CampThing::Megalith)
                    .count();
                assert!(
                    megaliths <= stones && megaliths + 1 >= stones,
                    "{what}: {megaliths}"
                );
                assert_eq!(plan.tents.len(), shelters, "{what}");
                assert_eq!(plan.fires().len(), 1, "{what}");
                let count = |k: CampSpotKind| plan.spots.iter().filter(|s| s.kind == k).count();
                assert_eq!(count(CampSpotKind::Sleep), 2 * shelters, "{what}");
                assert!(count(CampSpotKind::Sit) >= 3, "{what}");
                assert!(count(CampSpotKind::Guard) >= 2, "{what}");
                assert_eq!(count(CampSpotKind::Chant), 1, "{what}");
                let [cx, cz] = plan.centre;
                for s in &plan.spots {
                    let d = (s.x - cx).hypot(s.z - cz);
                    assert!(d > 1.2, "{what}: a {:?} spot in the fire", s.kind);
                    assert!(d < plan.radius + 4.0, "{what}: a spot far outside");
                    let to_fire = (cx - s.x).atan2(cz - s.z);
                    let off = (s.yaw - to_fire).rem_euclid(TAU);
                    let off = off.min(TAU - off);
                    match s.kind {
                        CampSpotKind::Sit | CampSpotKind::Cook => {
                            assert!(off < 0.1, "{what}: a seat looks away from the fire")
                        }
                        CampSpotKind::Guard => {
                            assert!(off > PI - 0.1, "{what}: a guard looks at the fire")
                        }
                        _ => {}
                    }
                }
                // Seats, cook and standing spots keep clear of each other.
                let people: Vec<&CampSpot> = plan
                    .spots
                    .iter()
                    .filter(|s| s.kind != CampSpotKind::Sleep)
                    .collect();
                for (i, a) in people.iter().enumerate() {
                    for b in &people[i + 1..] {
                        assert!(
                            flat::dist([a.x, a.z], [b.x, b.z]) > 0.7,
                            "{what}: {:?} and {:?} spots on each other",
                            a.kind,
                            b.kind
                        );
                    }
                }
                for (i, a) in plan.tents.iter().enumerate() {
                    for b in &plan.tents[i + 1..] {
                        assert!(
                            flat::dist([a.x, a.z], [b.x, b.z]) > a.half_w.min(b.half_w) * 1.6,
                            "{what}: lean-tos overlap"
                        );
                    }
                }
                // Nobody sits, sleeps or stands inside something solid.
                for s in &plan.spots {
                    for b in plan.solids() {
                        let d = flat::dist([s.x, s.z], b.foot);
                        assert!(
                            d > b.radius + 0.2,
                            "{what}: a {:?} spot {d:.2} m from a solid of radius {}",
                            s.kind,
                            b.radius
                        );
                    }
                }
                let near = camp_mesh(&plan, &height, [cx, height(cx, cz), cz], true);
                let far = camp_mesh(&plan, &height, [cx, height(cx, cz), cz], false);
                assert!(near.triangle_count() > far.triangle_count(), "{what}");
                assert!(far.triangle_count() > 100, "{what}");
            }
        }
    }
}
