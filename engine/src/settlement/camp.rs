//! War-camps: an orc warband's camp on open ground. A ring palisade of
//! sharpened stakes with a gate between chained standing stones and cage
//! braziers; a trodden muster ground with a bonfire and a fenced duelling
//! pit in the middle; hide tents in clan clusters round it, each with its
//! cook fire, banner and racks; pens against the palisade and a lashed
//! lookout tower at the back.
//!
//! [`plan_camp`] lays it out from a seed (pure, no window); [`camp_mesh`]
//! draws it as a [`BuildingMesh`] in the same materials as the towns, and
//! [`draw::spawn_camp`](super::draw::spawn_camp) spawns it.
//!
//! A bivouac ([`plan_bivouac`]) is the small open camp of a scouting party,
//! bandits or hunters: a cook fire on trodden ground, hide lean-tos with
//! bedrolls, logs to sit on, a bone totem, a drying rack, spears in the
//! ground. Both kinds of camp say where their people are ([`CampPlan::spots`]:
//! seats by the fire, beds, guard posts), so a game can put its creatures
//! where the camp was built for them.

mod bivouac;
pub use bivouac::{plan_bivouac, BivouacSite};

use std::f64::consts::{PI, TAU};

use super::building::{normalise, wobble, BuildingMat as M, BuildingMesh, Frame, Out, Rgb, V3};
use super::rng::Rng;
use super::town::GroundFn;

/// Where and how big a camp is.
pub struct CampSite<'a> {
    /// Seed: the same seed lays out the same camp.
    pub seed: u32,
    /// Its middle (m).
    pub x: f64,
    /// Its middle (m).
    pub z: f64,
    /// The palisade's mean radius (m); 14 for a raiding party, 28 for a war-camp.
    pub radius: f64,
    /// Gates in the palisade (1 or 2).
    pub gates: usize,
    /// Ground height.
    pub height: GroundFn<'a>,
}

impl<'a> CampSite<'a> {
    /// A camp of mean radius `radius` at (x, z), one gate.
    pub fn new(seed: u32, x: f64, z: f64, radius: f64, height: GroundFn<'a>) -> Self {
        CampSite {
            seed,
            x,
            z,
            radius,
            gates: 1,
            height,
        }
    }
}

/// How a tent is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TentKind {
    /// Hides over a ridge pole on two A-frames.
    Ridge,
    /// Hides over bent ribs that cross over the top.
    Dome,
    /// Hides over a few rafters leaning on a ridge pole: open at the front
    /// (the way it faces), down to the ground at the back.
    LeanTo,
}

/// A tent: its middle, the way its door faces (yaw, 0 = +z), its size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampTent {
    /// Middle (m).
    pub x: f64,
    /// Middle (m).
    pub z: f64,
    /// Ground under its middle.
    pub y: f64,
    /// The way the door faces (radians; 0 faces +z, PI/2 faces +x).
    pub yaw: f64,
    /// How it is built.
    pub kind: TentKind,
    /// Half its width (m).
    pub half_w: f64,
    /// Half its length, door to back (m); a dome's is its radius too.
    pub half_l: f64,
    /// Its height (m).
    pub height: f64,
    /// Which clan cluster it belongs to.
    pub clan: usize,
}

/// The other things in a camp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CampThing {
    /// The great fire in the middle.
    Bonfire,
    /// The duelling pit: a fenced ring with bone totems.
    Pit,
    /// A lashed timber lookout tower.
    Tower,
    /// A rail pen with hay.
    Pen,
    /// A banner pole with a ragged hide banner.
    Banner,
    /// A weapon rack.
    Rack,
    /// A frame with a hide stretched to dry.
    Drying,
    /// A cook fire with a beast on a spit.
    Spit,
    /// A war drum on its stand.
    Drum,
    /// Barrels.
    Barrels,
    /// A pile of logs.
    Logs,
    /// A skull on a stake.
    Skull,
    /// An uncut standing stone wrapped in chains, at a gate.
    Megalith,
    /// An iron-cage brazier.
    Brazier,
    /// A tall post lashed with bones, skulls and red rags.
    Totem,
    /// A log to sit on (`size`: its length).
    Seat,
    /// A hide spread on the ground to sleep on.
    Bedroll,
    /// Spears stuck in the ground.
    Spears,
    /// A heap of gnawed bones.
    BonePile,
}

/// What someone does at a [`CampSpot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CampSpotKind {
    /// Sits by a fire, facing it.
    Sit,
    /// Sleeps (on a bedroll, in a tent's mouth).
    Sleep,
    /// Stands watch at the edge, facing out.
    Guard,
    /// Tends the cook fire.
    Cook,
    /// Stands before the totem, facing it.
    Chant,
    /// Free ground to stand or pass time on.
    Stand,
}

/// A place in a camp where someone is: where, the way they face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampSpot {
    /// What one does here.
    pub kind: CampSpotKind,
    /// Where (m).
    pub x: f64,
    /// Where (m).
    pub z: f64,
    /// Ground there.
    pub y: f64,
    /// The way one faces (radians; 0 faces +z, PI/2 faces +x).
    pub yaw: f64,
}

/// A thing in the camp: where, the way it faces, a size (m) where it has one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampPiece {
    /// What.
    pub kind: CampThing,
    /// Where (m).
    pub x: f64,
    /// Where (m).
    pub z: f64,
    /// Ground there.
    pub y: f64,
    /// The way it faces (radians, as tents).
    pub yaw: f64,
    /// Its size (m): a pen's half length, the pit's radius.
    pub size: f64,
}

/// Something in a camp one cannot walk through, as an upright post: a
/// tent pole, the totem, a log, the fire. Posts in a row stand for a wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampSolid {
    /// Its foot (x, y, z).
    pub foot: [f64; 3],
    /// Its radius (m).
    pub radius: f64,
    /// Its height (m).
    pub height: f64,
}

/// A planned camp.
#[derive(Clone, Debug)]
pub struct CampPlan {
    /// Its seed.
    pub seed: u32,
    /// Its middle.
    pub centre: [f64; 2],
    /// Mean palisade radius.
    pub radius: f64,
    /// The palisade's line, closed (x, z every few degrees).
    pub ring: Vec<[f64; 2]>,
    /// Where the gates are: angles round the middle (radians, atan2(z, x)).
    pub gates: Vec<f64>,
    /// The tents.
    pub tents: Vec<CampTent>,
    /// Everything else.
    pub pieces: Vec<CampPiece>,
    /// Where its people are: seats by the fires, beds, guard posts.
    pub spots: Vec<CampSpot>,
    /// Ground worn bare by feet: circles (x, z, radius) for the ground's paint.
    pub trodden: Vec<[f64; 3]>,
}

/// Half a gate's opening (m).
pub const GATE_HALF: f64 = 1.9;

impl CampPlan {
    /// Where the palisade stands at angle `th` (x, z); the middle for a
    /// camp without one (a bivouac).
    pub fn ring_at(&self, th: f64) -> [f64; 2] {
        if self.ring.len() < 2 {
            return self.centre;
        }
        let n = self.ring.len() - 1;
        let t = (th.rem_euclid(TAU) / TAU) * n as f64;
        let i = (t.floor() as usize).min(n - 1);
        let f = t - i as f64;
        let (a, b) = (self.ring[i], self.ring[i + 1]);
        [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]
    }

    /// Where fires burn (x, y, z of the flames' foot): bonfire, cook fires,
    /// braziers. For particles and lamps.
    pub fn fires(&self) -> Vec<[f64; 3]> {
        self.pieces
            .iter()
            .filter_map(|p| match p.kind {
                CampThing::Bonfire => Some([p.x, p.y + 0.3, p.z]),
                CampThing::Spit => Some([p.x, p.y + 0.1, p.z]),
                CampThing::Brazier => Some([p.x, p.y + 1.0, p.z]),
                _ => None,
            })
            .collect()
    }
}

impl CampPlan {
    /// What one cannot walk through, as posts: the palisade (open at its
    /// gates), tents (a lean-to's corner poles and its low back, so its beds
    /// stay free), the fires, totems, logs, racks, pens and stones. Every
    /// [`CampPlan::spots`] entry lies clear of them.
    pub fn solids(&self) -> Vec<CampSolid> {
        let mut out = Vec::new();
        let mut post = |x: f64, y: f64, z: f64, radius: f64, height: f64| {
            out.push(CampSolid {
                foot: [x, y, z],
                radius,
                height,
            });
        };
        // The palisade: a post every 0.7 m, none in a gate.
        if self.ring.len() >= 2 {
            let gates: Vec<[f64; 2]> = self.gates.iter().map(|&g| self.ring_at(g)).collect();
            let mut carry = 0.0;
            for w in self.ring.windows(2) {
                let (a, b) = (w[0], w[1]);
                let len = (b[0] - a[0]).hypot(b[1] - a[1]);
                let mut d = carry;
                while d < len {
                    let (x, z) = (
                        a[0] + (b[0] - a[0]) * d / len,
                        a[1] + (b[1] - a[1]) * d / len,
                    );
                    if gates
                        .iter()
                        .all(|g| (x - g[0]).hypot(z - g[1]) > GATE_HALF + 0.2)
                    {
                        post(x, 0.0, z, 0.4, 3.5);
                    }
                    d += 0.7;
                }
                carry = d - len;
            }
        }
        for t in &self.tents {
            match t.kind {
                TentKind::LeanTo => {
                    for s in [-1.0, 1.0] {
                        let p = at(t.x, t.y, t.z, t.yaw, s * t.half_w, t.half_l);
                        post(p[0], p[1], p[2], 0.15, t.height);
                    }
                    let n = (2.0 * t.half_w / 0.5).ceil() as usize;
                    for k in 0..=n {
                        let s = -t.half_w + 2.0 * t.half_w * k as f64 / n as f64;
                        let p = at(t.x, t.y, t.z, t.yaw, s, -t.half_l * 0.8);
                        post(p[0], p[1], p[2], 0.3, 0.6);
                    }
                }
                TentKind::Ridge | TentKind::Dome => {
                    // The whole tent, as overlapping posts along its length.
                    let r = t.half_w.min(t.half_l);
                    let n = ((t.half_l - r) / (r * 0.6)).ceil().max(0.0) as i32;
                    for k in -n..=n {
                        let f = if n == 0 {
                            0.0
                        } else {
                            (t.half_l - r) * k as f64 / n as f64
                        };
                        let p = at(t.x, t.y, t.z, t.yaw, 0.0, f);
                        post(p[0], p[1], p[2], r, t.height);
                    }
                }
            }
        }
        for p in &self.pieces {
            let (x, y, z) = (p.x, p.y, p.z);
            // Posts along a thing `half` long lying across the way it faces.
            let mut row = |half: f64, radius: f64, height: f64| {
                let n = (half / radius).ceil().max(1.0) as i32;
                for k in -n..=n {
                    let q = at(x, y, z, p.yaw, half * k as f64 / n as f64, 0.0);
                    post(q[0], q[1], q[2], radius, height);
                }
            };
            match p.kind {
                CampThing::Bonfire => post(x, y, z, p.size + 0.2, 1.3),
                CampThing::Spit => post(x, y, z, 0.75, 1.0),
                CampThing::Pit => post(x, y, z, p.size + 0.6, 1.2),
                CampThing::Tower => post(x, y, z, 1.7, 7.5),
                CampThing::Pen => row(p.size, 1.2, 1.2),
                CampThing::Banner => post(x, y, z, 0.12, 6.0),
                CampThing::Rack | CampThing::Drying => row(1.1, 0.2, 1.9),
                CampThing::Drum => post(x, y, z, 0.55, 1.3),
                CampThing::Barrels => row(0.55, 0.35, 0.85),
                CampThing::Logs => row(1.1, 0.45, 0.7),
                CampThing::Skull => post(x, y, z, 0.1, 1.8),
                CampThing::Megalith => post(x, y, z, 0.7, 3.6),
                CampThing::Brazier => post(x, y, z, 0.35, 1.4),
                CampThing::Totem => post(x, y, z, 0.3, 2.9),
                CampThing::Seat => row(p.size.max(0.4) / 2.0, 0.2, 0.4),
                CampThing::Spears => post(x, y, z, 0.3, 2.0),
                CampThing::Bedroll | CampThing::BonePile => {}
            }
        }
        out
    }
}

fn angle_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(TAU);
    d.min(TAU - d)
}

/// Lays out a camp.
pub fn plan_camp(site: &CampSite) -> CampPlan {
    let mut r = Rng::new(site.seed ^ 0xca39);
    let (cx, cz, rad) = (site.x, site.z, site.radius.max(8.0));
    let h = site.height;
    // An oval, turned, its line wandering a little.
    let (ra, rb, turn) = (
        rad * r.range(1.0, 1.15),
        rad * r.range(0.85, 1.0),
        r.range(0.0, PI),
    );
    let (p1, p2) = (r.range(0.0, TAU), r.range(0.0, TAU));
    let steps = 180;
    let ring: Vec<[f64; 2]> = (0..=steps)
        .map(|i| {
            let th = TAU * i as f64 / steps as f64;
            let k = 1.0 + 0.04 * (3.0 * th + p1).sin() + 0.025 * (5.0 * th + p2).sin();
            let (x, z) = (ra * k * (th - turn).cos(), rb * k * (th - turn).sin());
            let (c, s) = (turn.cos(), turn.sin());
            [cx + x * c - z * s, cz + x * s + z * c]
        })
        .collect();
    let gate0 = r.range(0.0, TAU);
    let gates: Vec<f64> = (0..site.gates.clamp(1, 2))
        .map(|i| gate0 + PI * i as f64)
        .collect();
    let mut plan = CampPlan {
        seed: site.seed,
        centre: [cx, cz],
        radius: rad,
        ring,
        gates,
        tents: Vec::new(),
        pieces: Vec::new(),
        spots: Vec::new(),
        trodden: vec![[cx, cz, rad * 0.45]],
    };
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
    let face_in = |x: f64, z: f64| (cx - x).atan2(cz - z);
    // The middle: bonfire, the pit beyond it away from the gate.
    let back = gate0 + PI;
    let (bx, bz) = (cx + 1.5 * gate0.cos(), cz + 1.5 * gate0.sin());
    put(&mut plan, CampThing::Bonfire, bx, bz, 0.0, 1.3);
    let pit_r = (rad * 0.16).clamp(2.6, 4.2);
    let pit_at = back + r.range(-0.5, 0.5);
    let (px, pz) = (
        cx + (pit_r + 3.5) * pit_at.cos(),
        cz + (pit_r + 3.5) * pit_at.sin(),
    );
    put(&mut plan, CampThing::Pit, px, pz, 0.0, pit_r);
    for d in [-1.0, 1.0] {
        let a = pit_at + PI + d * 0.5;
        let (x, z) = (px + (pit_r + 1.4) * a.cos(), pz + (pit_r + 1.4) * a.sin());
        put(&mut plan, CampThing::Drum, x, z, face_in(x, z), 0.0);
    }
    // The gate: stones and braziers outside, skulls on stakes.
    for &g in &plan.gates.clone() {
        let [gx, gz] = plan.ring_at(g);
        let (ox, oz) = (g.cos(), g.sin());
        let (tx, tz) = (-oz, ox);
        for s in [-1.0, 1.0] {
            let w = GATE_HALF + 0.9;
            let (x, z) = (gx + tx * s * w + ox * 0.6, gz + tz * s * w + oz * 0.6);
            put(&mut plan, CampThing::Megalith, x, z, g, 0.0);
            let (x, z) = (x + ox * 1.6 - tx * s * 0.3, z + oz * 1.6 - tz * s * 0.3);
            put(&mut plan, CampThing::Brazier, x, z, g, 0.0);
            let (x, z) = (x + tx * s * 1.4 + ox * 0.8, z + tz * s * 1.4 + oz * 0.8);
            put(&mut plan, CampThing::Skull, x, z, g, 0.0);
        }
    }
    // Keep-outs round the ring: gates, tower, pens.
    let mut taken: Vec<(f64, f64)> = plan.gates.iter().map(|&g| (g, 0.45)).collect();
    let tower_at = if plan.gates.len() > 1 {
        gate0 + PI / 2.0
    } else {
        back + r.range(-0.4, 0.4)
    };
    {
        let [x, z] = plan.ring_at(tower_at);
        let (x, z) = (x + (cx - x) * 0.12, z + (cz - z) * 0.12);
        put(&mut plan, CampThing::Tower, x, z, face_in(x, z), 0.0);
        taken.push((tower_at, 0.3));
    }
    let pens = if rad > 18.0 { 2 } else { 1 };
    for i in 0..pens {
        let a = gate0 + if i == 0 { 1.9 } else { -1.9 } + r.range(-0.2, 0.2);
        let [x, z] = plan.ring_at(a);
        let len = 3.5;
        let (x, z) = (x + (cx - x) * (3.2 / rad), z + (cz - z) * (3.2 / rad));
        put(&mut plan, CampThing::Pen, x, z, face_in(x, z), len);
        taken.push((a, 0.4));
    }
    // Clans: clusters of tents round the middle, in the free sectors.
    let mut clans = Vec::new();
    let n_clans = ((rad / 5.5).round() as usize).clamp(3, 7);
    let mut a = gate0 + 0.6;
    while clans.len() < n_clans && a < gate0 + TAU - 0.5 {
        if taken.iter().all(|&(t, w)| angle_gap(a, t) > w) {
            clans.push(a);
            a += TAU / n_clans as f64 * r.range(0.85, 1.1);
        } else {
            a += 0.15;
        }
    }
    let mut spots: Vec<(f64, f64, f64)> = vec![(bx, bz, 3.5), (px, pz, pit_r + 1.6)];
    for p in &plan.pieces {
        if matches!(p.kind, CampThing::Tower | CampThing::Pen) {
            spots.push((p.x, p.z, if p.kind == CampThing::Pen { 4.5 } else { 3.0 }));
        }
    }
    let inside = |plan: &CampPlan, x: f64, z: f64, margin: f64| {
        let th = (z - cz).atan2(x - cx);
        let [rx, rz] = plan.ring_at(th);
        (x - cx).hypot(z - cz) < (rx - cx).hypot(rz - cz) - margin
    };
    for (clan, &ca) in clans.iter().enumerate() {
        let dist = rad * r.range(0.55, 0.68);
        let (kx, kz) = (cx + dist * ca.cos(), cz + dist * ca.sin());
        let want = 2 + (r.float() * 2.5) as usize;
        let mut made = 0;
        for k in 0..30 {
            if made >= want {
                break;
            }
            let kind = if r.chance(0.45) {
                TentKind::Dome
            } else {
                TentKind::Ridge
            };
            let (hw, hl, ht) = match kind {
                TentKind::Ridge | TentKind::LeanTo => {
                    (r.range(1.5, 2.1), r.range(2.2, 3.1), r.range(2.4, 3.0))
                }
                TentKind::Dome => {
                    let d = r.range(2.1, 2.9);
                    (d, d, r.range(2.3, 2.8))
                }
            };
            let reach = hw.max(hl);
            let ang = ca + PI / 2.0 + (k as f64 * 2.4) + r.range(-0.3, 0.3);
            let off = if k == 0 { 0.0 } else { r.range(5.6, 8.5) };
            let (x, z) = (kx + off * ang.cos(), kz + off * ang.sin());
            if !inside(&plan, x, z, reach + 1.2)
                || spots
                    .iter()
                    .any(|&(sx, sz, sr)| (x - sx).hypot(z - sz) < sr + reach + 0.4)
            {
                continue;
            }
            // Doors face the middle of the camp, give or take.
            let yaw = face_in(x, z) + r.range(-0.35, 0.35);
            plan.tents.push(CampTent {
                x,
                z,
                y: h(x, z),
                yaw,
                kind,
                half_w: hw,
                half_l: hl,
                height: ht,
                clan,
            });
            spots.push((x, z, reach));
            made += 1;
        }
        // The clan's fire, banner and gear, on the side towards the middle.
        let towards = ca + PI;
        let mut things = vec![CampThing::Spit, CampThing::Banner, CampThing::Barrels];
        things.push(if r.chance(0.5) {
            CampThing::Rack
        } else {
            CampThing::Drying
        });
        if r.chance(0.6) {
            things.push(CampThing::Logs);
        }
        if r.chance(0.5) {
            things.push(if r.chance(0.5) {
                CampThing::Rack
            } else {
                CampThing::Drying
            });
        }
        for (i, kind) in things.into_iter().enumerate() {
            for _ in 0..10 {
                let a = towards + r.range(-1.3, 1.3);
                let d = if i == 0 {
                    r.range(3.5, 4.5)
                } else {
                    r.range(2.5, 6.5)
                };
                let (x, z) = (kx + d * a.cos(), kz + d * a.sin());
                let need = match kind {
                    CampThing::Spit => 1.6,
                    CampThing::Banner => 0.6,
                    _ => 1.3,
                };
                if !inside(&plan, x, z, 1.5)
                    || spots
                        .iter()
                        .any(|&(sx, sz, sr)| (x - sx).hypot(z - sz) < sr + need)
                {
                    continue;
                }
                let yaw = face_in(x, z) + r.range(-0.6, 0.6);
                put(&mut plan, kind, x, z, yaw, 0.0);
                spots.push((x, z, need));
                break;
            }
        }
    }
    // Where its people are: guards inside each gate, seats by the cook
    // fires and the bonfire, beds in the tents' mouths.
    for &g in &plan.gates.clone() {
        let [gx, gz] = plan.ring_at(g);
        for s in [-1.0, 1.0] {
            let (x, z) = (
                gx - g.cos() * 1.8 - g.sin() * s * 1.3,
                gz - g.sin() * 1.8 + g.cos() * s * 1.3,
            );
            plan.spots.push(CampSpot {
                kind: CampSpotKind::Guard,
                x,
                z,
                y: h(x, z),
                yaw: g.cos().atan2(g.sin()),
            });
        }
    }
    for p in plan.pieces.clone() {
        let (n, d) = match p.kind {
            CampThing::Bonfire => (6, p.size + 1.6),
            CampThing::Spit => (3, 1.9),
            _ => continue,
        };
        for k in 0..n {
            let a = p.yaw + PI / 2.0 + TAU * (k as f64 + 0.5) / n as f64;
            let (x, z) = (p.x + d * a.cos(), p.z + d * a.sin());
            plan.spots.push(CampSpot {
                kind: CampSpotKind::Sit,
                x,
                z,
                y: h(x, z),
                yaw: (p.x - x).atan2(p.z - z),
            });
        }
    }
    for t in plan.tents.clone() {
        let (x, z) = (
            t.x + t.yaw.sin() * t.half_l * 0.3,
            t.z + t.yaw.cos() * t.half_l * 0.3,
        );
        plan.spots.push(CampSpot {
            kind: CampSpotKind::Sleep,
            x,
            z,
            y: h(x, z),
            yaw: t.yaw + PI / 2.0,
        });
    }
    plan
}

// ---------------------------------------------------------------- drawing

/// Fire-blackened wood of the stakes and frames.
const WOOD: Rgb = [84, 74, 68];
/// Pale peeled poles.
const POLE: Rgb = [190, 170, 140];
/// Logs burnt black in a fire (rock-like char).
const CHARRED: Rgb = [70, 58, 52];
const BONE: Rgb = [228, 218, 196];
const STONE: Rgb = [120, 112, 108];
const HAY: Rgb = [226, 196, 120];
/// Tones of hide, laid in patches.
const HIDES: [Rgb; 5] = [
    [236, 226, 212],
    [226, 214, 198],
    [244, 232, 216],
    [216, 206, 194],
    [232, 218, 200],
];
const BANNERS: [Rgb; 4] = [
    [196, 70, 56],
    [170, 60, 50],
    [214, 150, 100],
    [150, 120, 104],
];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn shade(c: Rgb, k: f64) -> Rgb {
    c.map(|v| (v as f64 * k).clamp(0.0, 255.0) as u8)
}

/// A point `side` across and `fwd` forward of (x, z) for a thing facing `yaw`, at height y.
fn at(x: f64, y: f64, z: f64, yaw: f64, side: f64, fwd: f64) -> V3 {
    let (s, c) = (yaw.sin(), yaw.cos());
    // Forward is (sin yaw, cos yaw); across (to its right seen from behind) is (cos yaw, -sin yaw).
    [x + s * fwd + c * side, y, z + c * fwd - s * side]
}

/// A cone from a round base at `a` to a point at `b`: a stake's sharpened tip.
fn spike(o: &mut Out, a: V3, b: V3, r: f64, sides: usize, m: M, c: Rgb) {
    let d = normalise(sub(b, a));
    let up = if d[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e1 = normalise(cross(d, up));
    let e2 = cross(e1, d);
    for k in 0..sides {
        let (t0, t1) = (
            TAU * k as f64 / sides as f64,
            TAU * (k + 1) as f64 / sides as f64,
        );
        let p0 = add(a, add(scale(e1, r * t0.cos()), scale(e2, r * t0.sin())));
        let p1 = add(a, add(scale(e1, r * t1.cos()), scale(e2, r * t1.sin())));
        let tm = (t0 + t1) / 2.0;
        let n = normalise(add(
            add(scale(e1, tm.cos()), scale(e2, tm.sin())),
            scale(d, r / sub(b, a).iter().map(|v| v * v).sum::<f64>().sqrt()),
        ));
        o.tri([p0, p1, b], n, [[0.0, 0.0], [r, 0.0], [r * 0.5, 0.4]], m, c);
    }
}

/// A sheet over a grid of points (rows of columns), drawn on both sides; `tint`
/// gives each cell's colour. The outside faces `out` of the middle `mid`.
fn sheet(o: &mut Out, pts: &[Vec<V3>], mid: V3, m: M, tint: &dyn Fn(usize, usize) -> Rgb) {
    let rows = pts.len();
    if rows < 2 {
        return;
    }
    let cols = pts[0].len();
    let normal = |i: usize, j: usize| -> V3 {
        let (i0, i1) = (i.saturating_sub(1), (i + 1).min(rows - 1));
        let (j0, j1) = (j.saturating_sub(1), (j + 1).min(cols - 1));
        let n = normalise(cross(
            sub(pts[i1][j], pts[i0][j]),
            sub(pts[i][j1], pts[i][j0]),
        ));
        let outw = sub(pts[i][j], mid);
        if n[0] * outw[0] + n[1] * outw[1] + n[2] * outw[2] < 0.0 {
            scale(n, -1.0)
        } else {
            n
        }
    };
    let ns: Vec<Vec<V3>> = (0..rows)
        .map(|i| (0..cols).map(|j| normal(i, j)).collect())
        .collect();
    let mut u = vec![vec![0.0; cols]; rows];
    for i in 0..rows {
        for j in 1..cols {
            let d = sub(pts[i][j], pts[i][j - 1]);
            u[i][j] = u[i][j - 1] + (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        }
    }
    let mut vv = vec![vec![0.0; cols]; rows];
    for i in 1..rows {
        for j in 0..cols {
            let d = sub(pts[i][j], pts[i - 1][j]);
            vv[i][j] = vv[i - 1][j] + (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        }
    }
    for i in 0..rows - 1 {
        for j in 0..cols - 1 {
            let q = [pts[i][j], pts[i][j + 1], pts[i + 1][j + 1], pts[i + 1][j]];
            let n = [ns[i][j], ns[i][j + 1], ns[i + 1][j + 1], ns[i + 1][j]];
            let uv = [
                [u[i][j], vv[i][j]],
                [u[i][j + 1], vv[i][j + 1]],
                [u[i + 1][j + 1], vv[i + 1][j + 1]],
                [u[i + 1][j], vv[i + 1][j]],
            ];
            let c = tint(i, j);
            o.quad_smooth(q, n, uv, m, c);
            o.quad_smooth(q, n.map(|v| scale(v, -1.0)), uv, m, shade(c, 0.6));
        }
    }
}

/// An uncut standing stone: a rough prism narrowing to a broken top.
fn megalith(o: &mut Out, x: f64, y: f64, z: f64, h: f64, w: f64, seed: u32) {
    let sides = 7;
    let levels = [0.0, 0.25, 0.55, 0.8, 1.0];
    let ring = |l: usize| -> Vec<V3> {
        let t = levels[l];
        let k = 1.0 - 0.3 * t;
        (0..=sides)
            .map(|s| {
                let s = s % sides;
                let th = TAU * s as f64 / sides as f64;
                let rr =
                    w * k * (0.6 + 0.55 * (wobble(s as u32 + l as u32 * 17, seed) * 0.5 + 0.5));
                // The stone leans and bellies, each its own way.
                let (lx, lz) = (
                    0.25 * w * t * wobble(l as u32 + 200, seed),
                    0.2 * w * t * wobble(l as u32 + 300, seed),
                );
                let top = if l == levels.len() - 1 {
                    0.35 * wobble(s as u32 + 99, seed)
                } else {
                    0.0
                };
                [
                    x + lx + rr * th.cos() * 0.8,
                    y - 0.3 + (h + 0.3) * t + top,
                    z + lz + rr * th.sin(),
                ]
            })
            .collect()
    };
    let rings: Vec<Vec<V3>> = (0..levels.len()).map(ring).collect();
    for l in 0..levels.len() - 1 {
        for s in 0..sides {
            let q = [
                rings[l][s],
                rings[l][s + 1],
                rings[l + 1][s + 1],
                rings[l + 1][s],
            ];
            let mid = [x, q[0][1], z];
            let n = normalise(sub(add(q[0], q[1]), scale(mid, 2.0)));
            let uv = [
                [s as f64 * 0.6, levels[l] * h],
                [(s + 1) as f64 * 0.6, levels[l] * h],
                [(s + 1) as f64 * 0.6, levels[l + 1] * h],
                [s as f64 * 0.6, levels[l + 1] * h],
            ];
            o.quad(
                q,
                [n[0], 0.15, n[2]],
                uv,
                M::Rock,
                shade(STONE, 0.9 + 0.15 * wobble(s as u32, seed)),
            );
        }
    }
    let top = &rings[levels.len() - 1];
    let c = [x, y + h + 0.1, z];
    for s in 0..sides {
        o.tri(
            [top[s], top[s + 1], c],
            [0.0, 1.0, 0.0],
            [[0.0, 0.0], [0.5, 0.0], [0.25, 0.4]],
            M::Rock,
            STONE,
        );
    }
    // Chains: iron bands wound round it, one crossing.
    for (hk, tilt) in [(0.3, 0.12), (0.62, -0.18)] {
        let yy = y + h * hk;
        let n = 14;
        for i in 0..n {
            let (t0, t1) = (TAU * i as f64 / n as f64, TAU * (i + 1) as f64 / n as f64);
            let rr = w * (1.0 - 0.3 * hk) * 1.02;
            let p = |t: f64| {
                [
                    x + rr * 0.8 * t.cos(),
                    yy + tilt * t.sin() * w,
                    z + rr * t.sin(),
                ]
            };
            o.tube(
                p(t0),
                p(t1),
                0.045,
                5,
                0.25,
                seed ^ i,
                M::Iron,
                [140, 120, 110],
            );
        }
    }
}

/// An iron-cage brazier on three legs, coals heaped in it.
fn brazier(o: &mut Out, x: f64, y: f64, z: f64, seed: u32) {
    let iron = [130, 120, 116];
    let (r0, y0, y1) = (0.36, y + 0.45, y + 1.15);
    for k in 0..3 {
        let a = TAU * k as f64 / 3.0;
        o.tube(
            [x + 0.45 * a.cos(), y - 0.1, z + 0.45 * a.sin()],
            [x + 0.2 * a.cos(), y0, z + 0.2 * a.sin()],
            0.03,
            5,
            0.0,
            0,
            M::Iron,
            iron,
        );
    }
    let bars = 9;
    for k in 0..bars {
        let a = TAU * k as f64 / bars as f64;
        o.tube(
            [x + r0 * 0.6 * a.cos(), y0, z + r0 * 0.6 * a.sin()],
            [x + r0 * a.cos(), y1, z + r0 * a.sin()],
            0.022,
            4,
            0.0,
            0,
            M::Iron,
            iron,
        );
    }
    for (rr, yy) in [(r0 * 0.6, y0), (r0 * 0.8, (y0 + y1) / 2.0), (r0, y1)] {
        for k in 0..bars {
            let (a0, a1) = (
                TAU * k as f64 / bars as f64,
                TAU * (k + 1) as f64 / bars as f64,
            );
            o.tube(
                [x + rr * a0.cos(), yy, z + rr * a0.sin()],
                [x + rr * a1.cos(), yy, z + rr * a1.sin()],
                0.025,
                4,
                0.0,
                0,
                M::Iron,
                iron,
            );
        }
    }
    for k in 0..6u32 {
        let (a, d) = (TAU * k as f64 / 6.0, 0.12 + 0.05 * wobble(k, seed));
        o.ball(
            [
                x + d * a.cos(),
                y0 + 0.2 + 0.05 * wobble(k + 9, seed),
                z + d * a.sin(),
            ],
            [0.1, 0.08, 0.1],
            3,
            M::Rock,
            [60, 40, 34],
        );
    }
}

/// A ridge tent: hides over a ridge pole between two A-frames, the door end
/// open with its flaps tied back, guy ropes.
fn ridge_tent(o: &mut Out, t: &CampTent, detail: bool) {
    let (x, y, z, yaw) = (t.x, t.y, t.z, t.yaw);
    let (hw, hl, h) = (t.half_w, t.half_l, t.height);
    let seed = (t.x * 31.0) as i64 as u32 ^ (t.z * 17.0) as i64 as u32;
    // Poles: A-frames at each end, the ridge across their tops.
    for f in [-hl, hl] {
        for s in [-1.0, 1.0] {
            o.tube(
                at(x, y - 0.2, z, yaw, s * (hw + 0.1), f),
                at(x, y + h + 0.35, z, yaw, -s * 0.12, f),
                0.06,
                6,
                0.06,
                seed,
                M::Oak,
                POLE,
            );
        }
    }
    o.tube(
        at(x, y + h + 0.05, z, yaw, 0.0, -hl - 0.3),
        at(x, y + h + 0.05, z, yaw, 0.0, hl + 0.3),
        0.07,
        6,
        0.05,
        seed + 1,
        M::Oak,
        POLE,
    );
    // The cover: rows down each slope, sagging between the ends.
    let (nl, nd) = if detail { (8, 4) } else { (3, 2) };
    for side in [-1.0, 1.0] {
        let pts: Vec<Vec<V3>> = (0..=nd)
            .map(|i| {
                let d = i as f64 / nd as f64;
                (0..=nl)
                    .map(|j| {
                        let f = -hl + 2.0 * hl * j as f64 / nl as f64;
                        let sag = 0.12 * (PI * j as f64 / nl as f64).sin() * (PI * d).sin();
                        let flare = 0.15 * d * d;
                        let across = side * (hw * d + flare) - side * sag * 0.7;
                        at(
                            x,
                            y + h * (1.0 - d) - sag * 0.5 - 0.05 * d,
                            z,
                            yaw,
                            across,
                            f,
                        )
                    })
                    .collect()
            })
            .collect();
        let mid = [x, y + h * 0.3, z];
        sheet(o, &pts, mid, M::Hide, &|i, j| {
            HIDES[(wobble((i * 7 + j / 2) as u32, seed ^ side as i32 as u32) * 2.49 + 2.5) as usize
                % 5]
        });
    }
    // The back closed; the door end: two flaps tied back.
    let back = [
        at(x, y - 0.05, z, yaw, -hw, -hl),
        at(x, y - 0.05, z, yaw, hw, -hl),
        at(x, y + h, z, yaw, 0.0, -hl),
    ];
    let n = at(0.0, 0.0, 0.0, yaw, 0.0, -1.0);
    o.tri(
        back,
        n,
        [[0.0, 0.0], [2.0 * hw, 0.0], [hw, h]],
        M::Hide,
        HIDES[1],
    );
    o.tri(
        back,
        scale(n, -1.0),
        [[0.0, 0.0], [2.0 * hw, 0.0], [hw, h]],
        M::Hide,
        shade(HIDES[1], 0.6),
    );
    for s in [-1.0, 1.0] {
        let flap = [
            at(x, y - 0.05, z, yaw, s * hw, hl),
            at(x, y + h * 0.95, z, yaw, s * 0.08, hl),
            at(x, y + 0.1, z, yaw, s * (hw * 0.55), hl + 0.35),
        ];
        let n = at(0.0, 0.0, 0.0, yaw, 0.0, 1.0);
        o.tri(
            flap,
            n,
            [[0.0, 0.0], [0.5, h], [hw * 0.5, 0.1]],
            M::Hide,
            HIDES[3],
        );
        o.tri(
            flap,
            scale(n, -1.0),
            [[0.0, 0.0], [0.5, h], [hw * 0.5, 0.1]],
            M::Hide,
            shade(HIDES[3], 0.6),
        );
    }
    if detail {
        // Guy ropes from the ridge ends to pegs.
        for f in [-1.0, 1.0] {
            let top = at(x, y + h + 0.2, z, yaw, 0.0, f * (hl + 0.3));
            let peg = at(x, y, z, yaw, 0.0, f * (hl + 1.6));
            o.tube(top, peg, 0.012, 3, 0.0, 0, M::Oak, [170, 150, 120]);
            o.tube(
                sub(peg, [0.0, 0.1, 0.0]),
                add(peg, [0.0, 0.2, 0.0]),
                0.03,
                4,
                0.0,
                0,
                M::Oak,
                WOOD,
            );
        }
    }
}

/// A dome tent: bent ribs crossing over the top, hides laid over them, a door.
fn dome_tent(o: &mut Out, t: &CampTent, detail: bool) {
    let (x, y, z, yaw) = (t.x, t.y, t.z, t.yaw);
    let (rr, h) = (t.half_w, t.height);
    let seed = (t.x * 29.0) as i64 as u32 ^ (t.z * 13.0) as i64 as u32;
    let ribs = 4;
    let rib_at = |k: usize| PI * k as f64 / ribs as f64 + 0.2;
    // The cover: a cap sagging between the ribs; the door sector left open low down.
    let (na, ne) = if detail { (32, 7) } else { (12, 3) };
    let door = (yaw - PI / 2.0).rem_euclid(TAU); // the door faces yaw: angle in the x-z plane
    let surf = |a: f64, e: f64| -> V3 {
        // a round the dome (radians in x-z, atan2(z,x)), e 0 at the foot .. 1 at the top.
        let near_rib = (0..ribs)
            .map(|k| angle_gap(a, rib_at(k)).min(angle_gap(a, rib_at(k) + PI)))
            .fold(f64::MAX, f64::min);
        let gap = PI / (2.0 * ribs as f64);
        let sag = 0.1 * (near_rib / gap).min(1.0) * (PI * e).sin();
        let el = e * PI / 2.0;
        let rad = rr * el.cos() * (1.0 - sag / rr) + 0.12 * (1.0 - e);
        [
            x + rad * a.cos(),
            y - 0.05 + h * el.sin() - sag * 0.6,
            z + rad * a.sin(),
        ]
    };
    let mut rows: Vec<Vec<V3>> = Vec::new();
    for i in 0..=ne {
        rows.push(
            (0..=na)
                .map(|j| surf(TAU * j as f64 / na as f64, i as f64 / ne as f64))
                .collect(),
        );
    }
    // Draw cell by cell to leave the door open.
    let mid = [x, y + h * 0.3, z];
    let tint = |i: usize, j: usize| {
        HIDES[(wobble((i / 2 * 31 + j / 3) as u32, seed) * 2.49 + 2.5) as usize % 5]
    };
    for i in 0..ne {
        for j in 0..na {
            let a = TAU * (j as f64 + 0.5) / na as f64;
            let e = (i as f64 + 0.5) / ne as f64;
            if angle_gap(a, door) < 0.32 && e < 0.62 {
                continue;
            }
            let cell = vec![
                vec![rows[i][j], rows[i][j + 1]],
                vec![rows[i + 1][j], rows[i + 1][j + 1]],
            ];
            sheet(o, &cell, mid, M::Hide, &|_, _| tint(i, j));
        }
    }
    // The ribs over the cover, crossing at the top.
    let steps = if detail { 10 } else { 4 };
    for k in 0..ribs {
        let a = rib_at(k);
        let pt = |s: f64| {
            let th = s * PI; // 0 .. PI over the top
            let (c, sn) = (th.cos(), th.sin());
            [
                x + (rr + 0.08) * c * a.cos(),
                y - 0.1 + (h + 0.08) * sn,
                z + (rr + 0.08) * c * a.sin(),
            ]
        };
        for i in 0..steps {
            o.tube(
                pt(i as f64 / steps as f64),
                pt((i + 1) as f64 / steps as f64),
                0.055,
                6,
                0.0,
                0,
                M::Oak,
                POLE,
            );
        }
    }
    // The door's frame and a flap hung to one side.
    let (dc, ds) = (door.cos(), door.sin());
    let foot = [x + rr * dc, y, z + rr * ds];
    let (tx, tz) = (-ds, dc);
    for s in [-1.0, 1.0] {
        let p = [foot[0] + tx * s * 0.75, y - 0.1, foot[2] + tz * s * 0.75];
        o.tube(
            p,
            [p[0] - dc * 0.35, y + h * 0.7, p[2] - ds * 0.35],
            0.05,
            5,
            0.0,
            0,
            M::Oak,
            POLE,
        );
    }
    let fl = [
        [foot[0] + tx * 0.75, y + h * 0.65, foot[2] + tz * 0.75],
        [
            foot[0] + tx * 1.3 + dc * 0.3,
            y + 0.05,
            foot[2] + tz * 1.3 + ds * 0.3,
        ],
        [
            foot[0] + tx * 0.8 + dc * 0.15,
            y + 0.05,
            foot[2] + tz * 0.8 + ds * 0.15,
        ],
    ];
    let n = [dc, 0.0, ds];
    o.tri(
        fl,
        n,
        [[0.0, 1.0], [0.5, 0.0], [0.0, 0.0]],
        M::Hide,
        HIDES[3],
    );
    o.tri(
        fl,
        scale(n, -1.0),
        [[0.0, 1.0], [0.5, 0.0], [0.0, 0.0]],
        M::Hide,
        shade(HIDES[3], 0.6),
    );
}

/// The palisade: sharpened stakes along the ring, rails and braces behind,
/// gates of two posts and a crossbar.
fn palisade(o: &mut Out, plan: &CampPlan, height: GroundFn, detail: bool) {
    if plan.ring.len() < 2 {
        return;
    }
    let [cx, cz] = plan.centre;
    let n = plan.ring.len() - 1;
    let mut len = 0.0;
    let mut marks = vec![0.0];
    for i in 0..n {
        let (a, b) = (plan.ring[i], plan.ring[i + 1]);
        len += (b[0] - a[0]).hypot(b[1] - a[1]);
        marks.push(len);
    }
    let point_at = |s: f64| -> [f64; 2] {
        let s = s.rem_euclid(len);
        let i = marks
            .partition_point(|&m| m <= s)
            .saturating_sub(1)
            .min(n - 1);
        let f = (s - marks[i]) / (marks[i + 1] - marks[i]).max(1e-9);
        let (a, b) = (plan.ring[i], plan.ring[i + 1]);
        [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]
    };
    let gates: Vec<[f64; 2]> = plan.gates.iter().map(|&g| plan.ring_at(g)).collect();
    let in_gate = |p: [f64; 2], w: f64| gates.iter().any(|g| (p[0] - g[0]).hypot(p[1] - g[1]) < w);
    let step = 0.3;
    let count = (len / step) as usize;
    let sides = if detail { 6 } else { 4 };
    for i in 0..count {
        let s = i as f64 * step + 0.05 * wobble(i as u32, plan.seed);
        let p = point_at(s);
        if in_gate(p, GATE_HALF) {
            continue;
        }
        let g = height(p[0], p[1]);
        let mut hgt = 2.7 + 0.45 * wobble(i as u32 + 7, plan.seed) + 0.25 * (s * 0.7).sin();
        // Now and then one broken short or driven in taller.
        let odd = wobble(i as u32 + 23, plan.seed);
        if odd > 0.88 {
            hgt *= 0.6;
        } else if odd < -0.9 {
            hgt += 0.6;
        }
        let r = 0.12 + 0.03 * wobble(i as u32 + 11, plan.seed);
        // Leaning out a little, each its own way.
        let (ox, oz) = (p[0] - cx, p[1] - cz);
        let ol = ox.hypot(oz).max(1e-6);
        let lean = 0.12 + 0.12 * wobble(i as u32 + 13, plan.seed);
        let side = 0.1 * wobble(i as u32 + 17, plan.seed);
        let top = [
            p[0] + ox / ol * lean - oz / ol * side,
            g + hgt,
            p[1] + oz / ol * lean + ox / ol * side,
        ];
        let c = shade(WOOD, 0.8 + 0.3 * wobble(i as u32 + 3, plan.seed));
        o.tube(
            [p[0], g - 0.4, p[1]],
            top,
            r,
            sides,
            0.05,
            plan.seed ^ i as u32,
            M::Oak,
            c,
        );
        let tip = [
            top[0] + ox / ol * 0.05,
            top[1] + 0.45 + 0.1 * wobble(i as u32 + 5, plan.seed),
            top[2] + oz / ol * 0.05,
        ];
        spike(o, top, tip, r, sides, M::Oak, shade(c, 0.8));
    }
    // Two rails lashed on the inside, braces every few metres.
    let seg = 2.4;
    let rails = (len / seg) as usize;
    for i in 0..rails {
        let (s0, s1) = (i as f64 * seg, (i + 1) as f64 * seg + 0.2);
        let (a, b) = (point_at(s0), point_at(s1));
        if in_gate(a, GATE_HALF + 0.3) || in_gate(b, GATE_HALF + 0.3) {
            continue;
        }
        let inward = |p: [f64; 2], d: f64| {
            let (ox, oz) = (cx - p[0], cz - p[1]);
            let l = ox.hypot(oz).max(1e-6);
            [p[0] + ox / l * d, p[1] + oz / l * d]
        };
        let (ia, ib) = (inward(a, 0.2), inward(b, 0.2));
        let (ga, gb) = (height(ia[0], ia[1]), height(ib[0], ib[1]));
        for hh in [0.9, 2.0] {
            o.tube(
                [ia[0], ga + hh, ia[1]],
                [ib[0], gb + hh + 0.05 * wobble(i as u32, 3), ib[1]],
                0.065,
                5,
                0.1,
                i as u32,
                M::Oak,
                WOOD,
            );
        }
        if detail && i % 2 == 0 {
            let foot = inward(a, 1.5);
            o.tube(
                [foot[0], height(foot[0], foot[1]) - 0.1, foot[1]],
                [ia[0], ga + 1.9, ia[1]],
                0.07,
                5,
                0.1,
                i as u32 + 77,
                M::Oak,
                WOOD,
            );
        }
    }
    // Gates: two tall posts and a crossbar, skulls on the posts.
    for &g in &plan.gates {
        let p = plan.ring_at(g);
        let (tx, tz) = (-g.sin(), g.cos());
        let gy = height(p[0], p[1]);
        let mut tops = Vec::new();
        for s in [-1.0, 1.0] {
            let q = [
                p[0] + tx * s * (GATE_HALF + 0.1),
                p[1] + tz * s * (GATE_HALF + 0.1),
            ];
            let top = [q[0], gy + 4.3, q[1]];
            o.tube([q[0], gy - 0.4, q[1]], top, 0.2, 8, 0.05, 5, M::Oak, WOOD);
            spike(
                o,
                top,
                add(top, [0.0, 0.5, 0.0]),
                0.2,
                8,
                M::Oak,
                shade(WOOD, 0.8),
            );
            o.ball(
                add(top, [g.cos() * 0.2, -0.35, g.sin() * 0.2]),
                [0.12, 0.14, 0.15],
                4,
                M::Plaster,
                BONE,
            );
            tops.push(top);
        }
        let bar = |t: V3, s: f64| [t[0] + tx * s * 0.5, t[1] - 0.6, t[2] + tz * s * 0.5];
        o.tube(
            bar(tops[0], -1.0),
            bar(tops[1], 1.0),
            0.13,
            7,
            0.08,
            9,
            M::Oak,
            WOOD,
        );
    }
}

/// A ragged hide banner on a pole with a spear tip and a crossbar.
fn banner(o: &mut Out, x: f64, y: f64, z: f64, yaw: f64, seed: u32) {
    let hgt = 6.0 + 0.8 * wobble(1, seed);
    let top = [x, y + hgt, z];
    o.tube([x, y - 0.3, z], top, 0.06, 6, 0.04, seed, M::Oak, POLE);
    spike(
        o,
        top,
        add(top, [0.0, 0.45, 0.0]),
        0.05,
        5,
        M::Iron,
        [150, 140, 130],
    );
    let w = 0.75;
    let (a, b) = (
        at(x, y + hgt - 0.35, z, yaw, -w, 0.08),
        at(x, y + hgt - 0.35, z, yaw, w, 0.08),
    );
    o.tube(a, b, 0.035, 5, 0.0, 0, M::Oak, POLE);
    let c = BANNERS[(seed % 4) as usize];
    let drop = 2.2 + 0.5 * wobble(2, seed);
    let cols = 6;
    let pts: Vec<Vec<V3>> = (0..=4)
        .map(|i| {
            let t = i as f64 / 4.0;
            (0..=cols)
                .map(|j| {
                    let s = -w * 0.95 + 1.9 * w * j as f64 / cols as f64;
                    // Torn at the foot: tails of different lengths.
                    let rag = if i == 4 {
                        0.5 * (wobble(j as u32 + 30, seed) * 0.5 + 0.5)
                    } else {
                        0.0
                    };
                    let wave = 0.12 * (t * 3.0 + s * 2.0 + seed as f64).sin() * t;
                    at(x, y + hgt - 0.4 - (drop - rag) * t, z, yaw, s, 0.1 + wave)
                })
                .collect()
        })
        .collect();
    sheet(
        o,
        &pts,
        at(x, y + hgt - 1.0, z, yaw, 0.0, -1.0),
        M::Hide,
        &|i, _| if i == 1 { shade(c, 0.6) } else { c },
    );
}

/// Bones and skulls dropped round the fires, the pit and the gate (near only).
fn bones(o: &mut Out, plan: &CampPlan, height: GroundFn, detail: bool) {
    if !detail {
        return;
    }
    let mut k = 0u32;
    for p in &plan.pieces {
        let (n, spread) = match p.kind {
            CampThing::Bonfire => (14, 3.2),
            CampThing::Spit => (6, 2.0),
            CampThing::Pit => (10, p.size + 2.0),
            CampThing::Megalith => (5, 2.5),
            CampThing::BonePile => (16, 0.75),
            CampThing::Totem => (7, 1.6),
            _ => continue,
        };
        for _ in 0..n {
            k += 1;
            let a = PI * wobble(k, plan.seed ^ 0xb0);
            let d = spread * (0.45 + 0.55 * (wobble(k + 1000, plan.seed) * 0.5 + 0.5));
            let (x, z) = (p.x + d * a.cos(), p.z + d * a.sin());
            let y = height(x, z);
            let c = shade(BONE, 0.85 + 0.15 * wobble(k + 7, plan.seed));
            if wobble(k + 3, plan.seed) > 0.55 {
                // A skull (a beast's long one now and then).
                let long = wobble(k + 5, plan.seed) > 0.0;
                let r = if long {
                    [0.11, 0.08, 0.2]
                } else {
                    [0.1, 0.09, 0.11]
                };
                o.ball([x, y + r[1] * 0.7, z], r, 4, M::Plaster, c);
            } else {
                // A long bone with knobbed ends.
                let yaw = PI * wobble(k + 9, plan.seed);
                let len = 0.25 + 0.2 * (wobble(k + 11, plan.seed) * 0.5 + 0.5);
                let (dx, dz) = (yaw.cos() * len / 2.0, yaw.sin() * len / 2.0);
                let (a0, a1) = ([x - dx, y + 0.03, z - dz], [x + dx, y + 0.03, z + dz]);
                o.tube(a0, a1, 0.022, 4, 0.0, 0, M::Plaster, c);
                for e in [a0, a1] {
                    o.ball(e, [0.04, 0.035, 0.04], 3, M::Plaster, c);
                }
            }
        }
    }
}

/// One camp's triangles, positions relative to `origin`.
pub fn camp_mesh(
    plan: &CampPlan,
    height: GroundFn,
    origin: [f64; 3],
    detail: bool,
) -> BuildingMesh {
    let mut o = Out {
        t: Frame {
            cx: 0.0,
            cz: 0.0,
            ux: 1.0,
            uz: 0.0,
            vx: 0.0,
            vz: 1.0,
            y: 0.0,
            o: origin,
        },
        m: BuildingMesh::default(),
        dress: true,
        open: false,
    };
    palisade(&mut o, plan, height, detail);
    bones(&mut o, plan, height, detail);
    for t in &plan.tents {
        match t.kind {
            TentKind::Ridge => ridge_tent(&mut o, t, detail),
            TentKind::Dome => dome_tent(&mut o, t, detail),
            TentKind::LeanTo => bivouac::lean_to(&mut o, t, detail),
        }
    }
    for (i, p) in plan.pieces.iter().enumerate() {
        let seed = plan.seed ^ (i as u32).wrapping_mul(0x9e37);
        let (x, y, z, yaw) = (p.x, p.y, p.z, p.yaw);
        let o = &mut o;
        match p.kind {
            CampThing::Totem => bivouac::totem(o, x, y, z, yaw, seed, detail),
            CampThing::Seat => bivouac::seat(o, x, y, z, yaw, p.size, seed),
            CampThing::Bedroll => bivouac::bedroll(o, x, z, yaw, height, seed, detail),
            CampThing::Spears => bivouac::spears(o, x, y, z, seed),
            CampThing::BonePile => {}
            CampThing::Megalith => megalith(o, x, y, z, 3.6 + 0.6 * wobble(1, seed), 0.75, seed),
            CampThing::Brazier => brazier(o, x, y, z, seed),
            CampThing::Skull => {
                o.tube(
                    [x, y - 0.3, z],
                    [x, y + 1.7, z],
                    0.04,
                    5,
                    0.0,
                    0,
                    M::Oak,
                    WOOD,
                );
                o.ball([x, y + 1.78, z], [0.11, 0.13, 0.14], 4, M::Plaster, BONE);
                o.ball(
                    at(x, y + 1.66, z, yaw, 0.0, 0.08),
                    [0.07, 0.05, 0.07],
                    3,
                    M::Plaster,
                    shade(BONE, 0.9),
                );
            }
            CampThing::Bonfire => {
                let n = 14;
                for k in 0..n {
                    let a = TAU * k as f64 / n as f64;
                    let rr = p.size;
                    o.ball(
                        [x + rr * a.cos(), y + 0.08, z + rr * a.sin()],
                        [0.22, 0.16, 0.2],
                        4,
                        M::Rock,
                        shade(STONE, 0.6 + 0.2 * wobble(k, seed)),
                    );
                }
                o.ball(
                    [x, y - 0.02, z],
                    [p.size * 0.85, 0.06, p.size * 0.85],
                    6,
                    M::Rock,
                    [50, 44, 40],
                );
                for k in 0..7 {
                    let a = TAU * k as f64 / 7.0 + 0.3 * wobble(k, seed);
                    o.tube(
                        [x + 0.85 * a.cos(), y, z + 0.85 * a.sin()],
                        [x + 0.1 * a.cos(), y + 1.3, z + 0.1 * a.sin()],
                        0.08,
                        5,
                        0.1,
                        k,
                        M::Rock,
                        CHARRED,
                    );
                }
            }
            CampThing::Pit => {
                let rr = p.size;
                let n = 16;
                // A low bank of earth and stones, a rail fence on it, bone totems.
                for k in 0..n {
                    let (a0, a1) = (TAU * k as f64 / n as f64, TAU * (k + 1) as f64 / n as f64);
                    let q = |a: f64, d: f64, hh: f64| [x + d * a.cos(), y + hh, z + d * a.sin()];
                    o.tube(
                        q(a0, rr + 0.3, 0.1),
                        q(a1, rr + 0.3, 0.1),
                        0.35,
                        6,
                        0.25,
                        seed ^ k,
                        M::Rock,
                        [150, 128, 110],
                    );
                    o.tube(
                        q(a0, rr + 0.55, -0.4),
                        q(a0, rr + 0.55, 1.25),
                        0.07,
                        5,
                        0.05,
                        k,
                        M::Oak,
                        WOOD,
                    );
                    for hh in [0.65, 1.15] {
                        o.tube(
                            q(a0, rr + 0.55, hh),
                            q(a1, rr + 0.55, hh),
                            0.05,
                            5,
                            0.1,
                            k + 40,
                            M::Oak,
                            WOOD,
                        );
                    }
                    if k % 4 == 1 {
                        let b = q(a0, rr + 0.9, 0.0);
                        o.tube(
                            sub(b, [0.0, 0.3, 0.0]),
                            add(b, [0.0, 2.2, 0.0]),
                            0.06,
                            5,
                            0.1,
                            k,
                            M::Oak,
                            WOOD,
                        );
                        o.ball(
                            add(b, [0.0, 2.3, 0.0]),
                            [0.12, 0.14, 0.15],
                            4,
                            M::Plaster,
                            BONE,
                        );
                        o.tube(
                            add(b, [0.0, 1.9, 0.0]),
                            add(b, [0.3 * a0.cos(), 2.4, 0.3 * a0.sin()]),
                            0.035,
                            4,
                            0.0,
                            0,
                            M::Plaster,
                            BONE,
                        );
                    }
                }
                o.ball(
                    [x, y - 0.03, z],
                    [rr * 0.98, 0.05, rr * 0.98],
                    8,
                    M::Rock,
                    [176, 140, 110],
                );
            }
            CampThing::Tower => {
                let (hh, half) = (7.5, 1.3);
                let deck = 6.0;
                let mut corners = Vec::new();
                for (sa, sf) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let foot = at(x, y - 0.4, z, yaw, sa * half * 1.25, sf * half * 1.25);
                    let top = at(x, y + hh, z, yaw, sa * half, sf * half);
                    o.tube(foot, top, 0.14, 7, 0.06, seed, M::Oak, WOOD);
                    spike(
                        o,
                        top,
                        add(top, [0.0, 0.4, 0.0]),
                        0.14,
                        7,
                        M::Oak,
                        shade(WOOD, 0.8),
                    );
                    corners.push((sa, sf));
                }
                // Cross braces on each face, the deck, a rail, a ladder.
                for k in 0..4 {
                    let (a0, f0) = corners[k];
                    let (a1, f1) = corners[(k + 1) % 4];
                    for (y0, y1) in [(0.3, 3.0), (3.0, 0.3), (3.2, 5.8), (5.8, 3.2)] {
                        let w0 = half * (1.25 - 0.25 * y0 / hh);
                        let w1 = half * (1.25 - 0.25 * y1 / hh);
                        o.tube(
                            at(x, y + y0, z, yaw, a0 * w0, f0 * w0),
                            at(x, y + y1, z, yaw, a1 * w1, f1 * w1),
                            0.06,
                            5,
                            0.05,
                            k as u32,
                            M::Oak,
                            WOOD,
                        );
                    }
                    let w = half * (1.25 - 0.25 * (deck + 1.0) / hh) + 0.05;
                    o.tube(
                        at(x, y + deck + 1.0, z, yaw, a0 * w, f0 * w),
                        at(x, y + deck + 1.0, z, yaw, a1 * w, f1 * w),
                        0.05,
                        5,
                        0.05,
                        k as u32,
                        M::Oak,
                        WOOD,
                    );
                }
                let w = half * (1.25 - 0.25 * deck / hh) + 0.25;
                let (c0, c1) = (at(x, y, z, yaw, -w, -w), at(x, y, z, yaw, w, w));
                o.cube(
                    c0[0].min(c1[0]),
                    c0[0].max(c1[0]),
                    y + deck - 0.15,
                    y + deck,
                    c0[2].min(c1[2]),
                    c0[2].max(c1[2]),
                    M::Oak,
                    WOOD,
                    true,
                );
                for s in [-0.3, 0.3] {
                    o.tube(
                        at(x, y - 0.1, z, yaw, s, half * 1.25 + 1.6),
                        at(x, y + deck, z, yaw, s, half * 1.05 + 0.1),
                        0.04,
                        5,
                        0.0,
                        0,
                        M::Oak,
                        POLE,
                    );
                }
                for k in 1..16 {
                    let t = k as f64 / 16.0;
                    let f = half * 1.25 + 1.6 + (half * 1.05 + 0.1 - half * 1.25 - 1.6) * t;
                    o.tube(
                        at(x, y + deck * t, z, yaw, -0.3, f),
                        at(x, y + deck * t, z, yaw, 0.3, f),
                        0.025,
                        4,
                        0.0,
                        0,
                        M::Oak,
                        POLE,
                    );
                }
                // A hide roof over the deck.
                let roof = CampTent {
                    x,
                    z,
                    y: y + hh - 0.6,
                    yaw,
                    kind: TentKind::Ridge,
                    half_w: half + 0.2,
                    half_l: half + 0.1,
                    height: 1.3,
                    clan: 0,
                };
                ridge_tent(o, &roof, false);
            }
            CampThing::Pen => {
                let (hl, hw) = (p.size, 2.6);
                let corners: [(f64, f64); 5] =
                    [(-hw, -hl), (hw, -hl), (hw, hl), (-hw, hl), (-hw, -hl)];
                for k in 0..4 {
                    let (a0, f0) = corners[k];
                    let (a1, f1) = corners[k + 1];
                    let len = (a1 - a0).hypot(f1 - f0);
                    let posts = (len / 1.8).ceil() as usize;
                    for j in 0..posts {
                        let (t0, t1) = (j as f64 / posts as f64, (j + 1) as f64 / posts as f64);
                        // A gap for the gate, facing the camp.
                        if k == 2 && j == posts / 2 {
                            continue;
                        }
                        let pa = at(x, y, z, yaw, a0 + (a1 - a0) * t0, f0 + (f1 - f0) * t0);
                        let pb = at(x, y, z, yaw, a0 + (a1 - a0) * t1, f0 + (f1 - f0) * t1);
                        o.tube(
                            sub(pa, [0.0, 0.3, 0.0]),
                            add(pa, [0.0, 1.35, 0.0]),
                            0.07,
                            5,
                            0.05,
                            j as u32,
                            M::Oak,
                            WOOD,
                        );
                        for hh in [0.45, 0.85, 1.25] {
                            o.tube(
                                add(pa, [0.0, hh, 0.0]),
                                add(pb, [0.0, hh, 0.0]),
                                0.045,
                                5,
                                0.1,
                                j as u32 + 5,
                                M::Oak,
                                POLE,
                            );
                        }
                    }
                }
                for k in 0..3u32 {
                    let c = at(
                        x,
                        y,
                        z,
                        yaw,
                        -1.2 + 1.2 * k as f64,
                        -hl + 0.8 + 0.4 * wobble(k, seed),
                    );
                    o.cube(
                        c[0] - 0.45,
                        c[0] + 0.45,
                        y,
                        y + 0.45,
                        c[2] - 0.3,
                        c[2] + 0.3,
                        M::Thatch,
                        HAY,
                        false,
                    );
                }
            }
            CampThing::Banner => banner(o, x, y, z, yaw, seed),
            CampThing::Rack => {
                for s in [-1.0, 1.0] {
                    let foot0 = at(x, y - 0.1, z, yaw, s * 1.0, -0.35);
                    let foot1 = at(x, y - 0.1, z, yaw, s * 1.0, 0.35);
                    let top = at(x, y + 1.4, z, yaw, s * 1.0, 0.0);
                    o.tube(foot0, top, 0.05, 5, 0.0, 0, M::Oak, WOOD);
                    o.tube(foot1, top, 0.05, 5, 0.0, 0, M::Oak, WOOD);
                }
                o.tube(
                    at(x, y + 1.35, z, yaw, -1.1, 0.0),
                    at(x, y + 1.35, z, yaw, 1.1, 0.0),
                    0.05,
                    5,
                    0.0,
                    0,
                    M::Oak,
                    WOOD,
                );
                for k in 0..5u32 {
                    let s = -0.8 + 0.4 * k as f64;
                    let foot = at(x, y, z, yaw, s, 0.35);
                    let lean = at(x, y + 1.35, z, yaw, s + 0.05, 0.05);
                    if k % 2 == 0 {
                        // A spear.
                        let tip = add(lean, scale(normalise(sub(lean, foot)), 0.9));
                        o.tube(foot, tip, 0.025, 4, 0.0, 0, M::Oak, POLE);
                        spike(
                            o,
                            tip,
                            add(tip, scale(normalise(sub(lean, foot)), 0.35)),
                            0.04,
                            4,
                            M::Iron,
                            [150, 140, 130],
                        );
                    } else {
                        // An axe: haft and a heavy head.
                        let top = add(lean, scale(normalise(sub(lean, foot)), 0.25));
                        o.tube(foot, top, 0.03, 4, 0.0, 0, M::Oak, WOOD);
                        let hd = at(top[0], top[1] - 0.15, top[2], yaw, 0.0, 0.12);
                        o.cube(
                            hd[0] - 0.05,
                            hd[0] + 0.05,
                            hd[1] - 0.12,
                            hd[1] + 0.12,
                            hd[2] - 0.14,
                            hd[2] + 0.14,
                            M::Iron,
                            [140, 132, 126],
                            true,
                        );
                    }
                }
            }
            CampThing::Drying => {
                for s in [-1.0, 1.0] {
                    o.tube(
                        at(x, y - 0.3, z, yaw, s * 1.1, 0.0),
                        at(x, y + 2.0, z, yaw, s * 1.1, 0.0),
                        0.06,
                        5,
                        0.05,
                        1,
                        M::Oak,
                        WOOD,
                    );
                }
                o.tube(
                    at(x, y + 1.9, z, yaw, -1.3, 0.0),
                    at(x, y + 1.9, z, yaw, 1.3, 0.0),
                    0.05,
                    5,
                    0.05,
                    2,
                    M::Oak,
                    WOOD,
                );
                o.tube(
                    at(x, y + 0.35, z, yaw, -1.1, 0.0),
                    at(x, y + 0.35, z, yaw, 1.1, 0.0),
                    0.04,
                    5,
                    0.05,
                    3,
                    M::Oak,
                    WOOD,
                );
                let pts: Vec<Vec<V3>> = (0..=3)
                    .map(|i| {
                        let t = i as f64 / 3.0;
                        (0..=4)
                            .map(|j| {
                                let s = -0.95 + 1.9 * j as f64 / 4.0;
                                let pinch = 0.15 * (1.0 - (2.0 * t - 1.0).abs()) * (s * 2.0).abs();
                                at(
                                    x,
                                    y + 1.85 - 1.4 * t,
                                    z,
                                    yaw,
                                    s * (1.0 - pinch),
                                    0.03 * (t * 7.0 + s).sin(),
                                )
                            })
                            .collect()
                    })
                    .collect();
                sheet(
                    o,
                    &pts,
                    at(x, y + 1.0, z, yaw, 0.0, -1.0),
                    M::Hide,
                    &|_, _| [206, 170, 140],
                );
            }
            CampThing::Spit => {
                let n = 9;
                for k in 0..n {
                    let a = TAU * k as f64 / n as f64;
                    o.ball(
                        [x + 0.6 * a.cos(), y + 0.06, z + 0.6 * a.sin()],
                        [0.15, 0.11, 0.14],
                        3,
                        M::Rock,
                        shade(STONE, 0.6),
                    );
                }
                o.ball([x, y - 0.02, z], [0.5, 0.05, 0.5], 5, M::Rock, [50, 44, 40]);
                for s in [-1.0, 1.0] {
                    let base = at(x, y - 0.2, z, yaw, s * 0.95, 0.0);
                    let fork = at(x, y + 0.95, z, yaw, s * 0.95, 0.0);
                    o.tube(base, fork, 0.04, 5, 0.0, 0, M::Oak, WOOD);
                    o.tube(
                        fork,
                        add(fork, at(0.0, 0.25, 0.0, yaw, 0.0, 0.15)),
                        0.03,
                        4,
                        0.0,
                        0,
                        M::Oak,
                        WOOD,
                    );
                    o.tube(
                        fork,
                        add(fork, at(0.0, 0.25, 0.0, yaw, 0.0, -0.15)),
                        0.03,
                        4,
                        0.0,
                        0,
                        M::Oak,
                        WOOD,
                    );
                }
                o.tube(
                    at(x, y + 1.0, z, yaw, -1.2, 0.0),
                    at(x, y + 1.0, z, yaw, 1.2, 0.0),
                    0.025,
                    4,
                    0.0,
                    0,
                    M::Iron,
                    [130, 120, 116],
                );
                o.ball(
                    [x, y + 0.95, z],
                    [0.45, 0.2, 0.2],
                    5,
                    M::Hide,
                    [150, 80, 60],
                );
                for k in 0..3 {
                    let a = TAU * k as f64 / 3.0;
                    o.tube(
                        [x + 0.4 * a.cos(), y, z + 0.4 * a.sin()],
                        [x - 0.1 * a.cos(), y + 0.25, z - 0.1 * a.sin()],
                        0.06,
                        5,
                        0.1,
                        k,
                        M::Rock,
                        CHARRED,
                    );
                }
            }
            CampThing::Drum => {
                let (a, b) = (
                    at(x, y + 0.85, z, yaw, -0.35, 0.0),
                    at(x, y + 0.85, z, yaw, 0.35, 0.0),
                );
                o.tube(a, b, 0.5, 12, 0.0, 0, M::Oak, [150, 110, 80]);
                for (e, d) in [(a, -1.0), (b, 1.0)] {
                    let n = at(0.0, 0.0, 0.0, yaw, d, 0.0);
                    o.tube(
                        e,
                        add(e, scale(n, 0.02)),
                        0.52,
                        12,
                        0.0,
                        0,
                        M::Hide,
                        HIDES[2],
                    );
                }
                for s in [-1.0, 1.0] {
                    for f in [-0.3, 0.3] {
                        o.tube(
                            at(x, y - 0.1, z, yaw, s * 0.3, f),
                            at(x, y + 0.5, z, yaw, s * 0.25, f * 0.5),
                            0.04,
                            4,
                            0.0,
                            0,
                            M::Oak,
                            WOOD,
                        );
                    }
                }
            }
            CampThing::Barrels => {
                for k in 0..3u32 {
                    if wobble(k + 70, seed) < -0.5 {
                        continue;
                    }
                    let c = at(x, y, z, yaw, -0.55 + 0.55 * k as f64, 0.2 * wobble(k, seed));
                    o.tube(
                        c,
                        add(c, [0.0, 0.85, 0.0]),
                        0.3,
                        10,
                        0.0,
                        0,
                        M::Oak,
                        [170, 130, 96],
                    );
                    for hh in [0.15, 0.7] {
                        o.tube(
                            add(c, [0.0, hh, 0.0]),
                            add(c, [0.0, hh + 0.05, 0.0]),
                            0.315,
                            10,
                            0.0,
                            0,
                            M::Iron,
                            [120, 110, 104],
                        );
                    }
                }
            }
            CampThing::Logs => {
                for k in 0..6u32 {
                    let row = if k < 3 {
                        0.0
                    } else if k < 5 {
                        1.0
                    } else {
                        2.0
                    };
                    let off = [-0.32, 0.0, 0.32, -0.16, 0.16, 0.0][k as usize];
                    let a = at(x, y + 0.16 + row * 0.27, z, yaw, -1.1, off);
                    let b = at(
                        x,
                        y + 0.16 + row * 0.27,
                        z,
                        yaw,
                        1.1 + 0.15 * wobble(k, seed),
                        off,
                    );
                    o.tube(a, b, 0.15, 7, 0.06, k, M::Oak, POLE);
                }
            }
        }
    }
    o.m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camp keeps its tents inside the palisade, apart from each other and
    /// clear of the gate; it has a bonfire, a pit, a tower and gear for every clan.
    #[test]
    #[ignore = "full"]
    fn camps_lay_out_inside_their_palisade() {
        let height = |x: f64, z: f64| 1.5 * (x / 30.0).sin() + (z / 40.0).cos();
        for seed in 1..=6u32 {
            let plan = plan_camp(&CampSite::new(seed, 10.0, -5.0, 22.0, &height));
            assert!(
                plan.tents.len() >= 6,
                "seed {seed}: {} tents",
                plan.tents.len()
            );
            for (i, a) in plan.tents.iter().enumerate() {
                for b in &plan.tents[i + 1..] {
                    let d = (a.x - b.x).hypot(a.z - b.z);
                    assert!(
                        d > a.half_w.min(a.half_l) + b.half_w.min(b.half_l),
                        "seed {seed}: tents overlap"
                    );
                }
                for &g in &plan.gates {
                    let [gx, gz] = plan.ring_at(g);
                    assert!(
                        (a.x - gx).hypot(a.z - gz) > 4.0,
                        "seed {seed}: a tent blocks the gate"
                    );
                }
            }
            for k in [
                CampThing::Bonfire,
                CampThing::Pit,
                CampThing::Tower,
                CampThing::Megalith,
            ] {
                assert!(
                    plan.pieces.iter().any(|p| p.kind == k),
                    "seed {seed}: no {k:?}"
                );
            }
            let m = camp_mesh(&plan, &height, [10.0, 0.0, -5.0], true);
            assert!(m.index.iter().all(|&i| (i as usize) < m.position.len()));
            assert!(m.position.iter().flatten().all(|v| v.is_finite()));
            let far = camp_mesh(&plan, &height, [10.0, 0.0, -5.0], false);
            assert!(far.triangle_count() < m.triangle_count());
        }
    }
}
