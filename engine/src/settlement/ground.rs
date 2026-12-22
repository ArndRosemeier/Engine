//! The ground of a planned town, for streamed and painted ground: which
//! surface lies where (cobbles, gravel, trodden earth, muddy ruts), where
//! grass may grow, and the level pads the buildings stand on.
//!
//! A [`TownGround`] is made once from a [`TownPlan`] and then answers per
//! point, cheaply and from any thread, so a
//! [`crate::stream::WorldGenerator`] can ask it inside
//! [`paint`](crate::stream::WorldGenerator::paint),
//! [`ground_cover`](crate::stream::WorldGenerator::ground_cover) and
//! [`height`](crate::stream::WorldGenerator::height):
//!
//! - [`TownGround::paint`] gives the weight of four surfaces at a point,
//!   for four of the ground's texture sets
//!   ([`crate::ground_paint::GroundLayers`]), and how much grass may grow
//!   there. Streets are surfaced by kind ([`TownGroundStyle`]): paved edge
//!   to edge; gravel on the wheel lines with grass down the middle; or bare
//!   earth with the wheel lines worn into ruts. Doors, wells, stalls,
//!   troughs and work places have a patch of trodden earth round them.
//! - [`TownGround::height`] pulls the land's own height flat under each
//!   building and eases it back over a few metres round it (plot pads), so
//!   a house on a slope stands on a level terrace instead of a stilt of
//!   foundation. Draw the town with that same height
//!   ([`super::draw::spawn_town`]), so fixtures and steps sit on it.

use crate::fast_map::HashMap;

use super::farmland::CropKind;
use super::geom2::{dist_point_poly_edge, dist_sq_point_seg, point_in_poly, Poly};
use super::town::{BuildingForm, FixtureKind, StreetKind, TownPlan};

/// How a street or square is surfaced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    /// Cobbles or setts edge to edge.
    Paved,
    /// Gravel on the wheel lines, a strip of grass down the middle.
    Gravel,
    /// Bare trodden earth, the wheel lines worn into muddy ruts.
    Earth,
    /// Not surfaced: the street is grass (it stays in the plan).
    Grass,
}

/// Which surface each part of a town gets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TownGroundStyle {
    /// Roads out (6 m).
    pub road: Surface,
    /// Lanes between (4 m).
    pub lane: Surface,
    /// The edge track (3 m).
    pub track: Surface,
    /// Farm tracks out in the fields.
    pub path: Surface,
    /// The market place.
    pub market: Surface,
    /// Radius of the trodden earth before a door, m (wells and stalls get
    /// more, small work places less); 0 for none.
    pub worn: f64,
}

impl TownGroundStyle {
    /// The usual surfaces for a plan: a halfling hamlet has gravel lanes
    /// with grass down the middle; a village earth roads with ruts and a
    /// paved market; a town (over 75 m across its radius at real house
    /// sizes, [`HOUSE_SCALE`](super::town::HOUSE_SCALE) times that here) paved roads and
    /// lanes as well.
    pub fn for_plan(plan: &TownPlan) -> Self {
        if plan.culture.homes == BuildingForm::Burrow {
            return Self {
                road: Surface::Gravel,
                lane: Surface::Gravel,
                track: Surface::Gravel,
                path: Surface::Grass,
                market: Surface::Gravel,
                worn: 1.8,
            };
        }
        let town = plan.radius > 75.0 * super::town::HOUSE_SCALE;
        Self {
            road: if town { Surface::Paved } else { Surface::Earth },
            lane: if town { Surface::Paved } else { Surface::Earth },
            track: Surface::Earth,
            path: Surface::Gravel,
            market: Surface::Paved,
            worn: 2.2,
        }
    }

    fn of(&self, kind: StreetKind) -> Surface {
        match kind {
            StreetKind::Road => self.road,
            StreetKind::Lane => self.lane,
            StreetKind::Track => self.track,
            StreetKind::Path => self.path,
        }
    }
}

/// What a town lays on the ground at a point: the weight of each surface
/// (0..1, together at most 1) and how much grass may grow there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TownPaint {
    /// Cobbles or setts.
    pub paved: f32,
    /// Gravel.
    pub gravel: f32,
    /// Trodden earth.
    pub earth: f32,
    /// Muddy ruts in the wheel lines of earth roads.
    pub ruts: f32,
    /// How much grass may grow here: 1 where the town lays nothing, 0 on a
    /// surface, the strip down the middle of a gravel lane in between.
    /// Multiply the land's own green by it.
    pub green: f32,
    /// Ripe grain standing here (a field of wheat, rye, barley or oats),
    /// 0..1: answer it from
    /// [`grain`](crate::stream::WorldGenerator::grain).
    pub grain: f32,
    /// Uncut ground (a hay meadow, a fallow strip), 0..1: answer it from
    /// [`wild`](crate::stream::WorldGenerator::wild).
    pub wild: f32,
}

impl Default for TownPaint {
    fn default() -> Self {
        Self {
            paved: 0.0,
            gravel: 0.0,
            earth: 0.0,
            ruts: 0.0,
            green: 1.0,
            grain: 0.0,
            wild: 0.0,
        }
    }
}

impl TownPaint {
    /// The four weights in order (paved, gravel, earth, ruts), to lay into
    /// a generator's [`paint`](crate::stream::WorldGenerator::paint) answer.
    pub fn weights(&self) -> [f32; 4] {
        [self.paved, self.gravel, self.earth, self.ruts]
    }
}

struct Seg {
    a: [f64; 2],
    b: [f64; 2],
    half: f64,
    surface: Surface,
    /// A strip of grass down the middle (gravel lanes, tracks and paths).
    mid_grass: bool,
}

struct Pad {
    poly: Poly,
    y: f64,
}

struct Spot {
    x: f64,
    z: f64,
    r: f64,
    /// How bare it is worn, 0..1.
    k: f64,
}

/// Grid cell for looking things up, m.
const CELL: f64 = 12.0;
/// How far a pad eases back into the land round its footprint, m.
const PAD_EASE: f64 = 3.5;
/// Bare soil along a wall's foot (the drip line), m.
const DRIP: f64 = 0.5;
/// Half the track of a cart's wheels, m.
const WHEEL: f64 = 0.7;

/// A field of the farmland, for the ground.
struct FieldShape {
    poly: Poly,
    crop: CropKind,
    /// The rows' direction (unit x, z).
    ux: f64,
    uz: f64,
}

/// Grid cell for looking up fields, m.
const FIELD_CELL: f64 = 24.0;
/// The grass edge of a strip (the balk) fades into the crop over this, m.
const FIELD_EDGE: f64 = 0.6;
/// The plough's lands: ridges and furrows this far apart, m. (Wider than
/// real furrows: the paint is read every half metre near the eye.)
const FURROW: f64 = 1.8;
/// Rows of beans, cabbages and flax, m (as wide, for the same reason).
const CROP_ROW: f64 = 2.0;

/// What grows at a point of the farmland.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldAt {
    /// The crop.
    pub crop: CropKind,
    /// How far inside the strip (m): its grass edge is the first decimetres.
    pub inside: f64,
    /// Across the rows (m, from an arbitrary line): furrows and crop rows
    /// repeat along it.
    pub across: f64,
}

/// The ground of one planned town; see the [module](self).
pub struct TownGround {
    seed: u32,
    style: TownGroundStyle,
    segs: Vec<Seg>,
    market: Poly,
    pads: Vec<Pad>,
    spots: Vec<Spot>,
    /// Cell -> indices into segs, pads and spots.
    grid: HashMap<(i32, i32), Near>,
    fields: Vec<FieldShape>,
    /// Field cell -> indices into fields.
    field_grid: HashMap<(i32, i32), Vec<u32>>,
}

/// What lies near one grid cell: street segments (u32::MAX: the market),
/// pads and worn spots, as indices.
type Near = (Vec<u32>, Vec<u32>, Vec<u32>);

fn cell_of(x: f64, z: f64) -> (i32, i32) {
    ((x / CELL).floor() as i32, (z / CELL).floor() as i32)
}

/// Cells a box touches.
fn cells(min: [f64; 2], max: [f64; 2]) -> impl Iterator<Item = (i32, i32)> {
    let (a, b) = (cell_of(min[0], min[1]), cell_of(max[0], max[1]));
    (a.0..=b.0).flat_map(move |i| (a.1..=b.1).map(move |j| (i, j)))
}

fn poly_box(p: &[f64], grow: f64) -> ([f64; 2], [f64; 2]) {
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for v in p.chunks_exact(2) {
        min = [min[0].min(v[0]), min[1].min(v[1])];
        max = [max[0].max(v[0]), max[1].max(v[1])];
    }
    (
        [min[0] - grow, min[1] - grow],
        [max[0] + grow, max[1] + grow],
    )
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash(i: i64, j: i64, seed: u32) -> f64 {
    let mut h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (seed as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Smooth value noise, -1..1, features about `1 / f` metres.
fn noise(x: f64, z: f64, f: f64, seed: u32) -> f64 {
    let (x, z) = (x * f, z * f);
    let (i, j) = (x.floor(), z.floor());
    let (tx, tz) = (x - i, z - j);
    let (sx, sz) = (tx * tx * (3.0 - 2.0 * tx), tz * tz * (3.0 - 2.0 * tz));
    let (i, j) = (i as i64, j as i64);
    let a = hash(i, j, seed);
    let b = hash(i + 1, j, seed);
    let c = hash(i, j + 1, seed);
    let d = hash(i + 1, j + 1, seed);
    let v = a + (b - a) * sx + (c - a) * sz + (a - b - c + d) * sx * sz;
    v * 2.0 - 1.0
}

impl TownGround {
    /// The ground of `plan`, surfaced as `style` says.
    pub fn new(plan: &TownPlan, style: TownGroundStyle) -> Self {
        let mut g = Self {
            seed: plan.seed ^ 0x6A0D,
            style,
            segs: Vec::new(),
            market: plan.market.clone(),
            pads: Vec::new(),
            spots: Vec::new(),
            grid: HashMap::default(),
            fields: Vec::new(),
            field_grid: HashMap::default(),
        };
        for f in &plan.farmland.fields {
            let id = g.fields.len() as u32;
            let (min, max) = poly_box(&f.poly, 0.0);
            let (a, b) = (
                (
                    (min[0] / FIELD_CELL).floor() as i32,
                    (min[1] / FIELD_CELL).floor() as i32,
                ),
                (
                    (max[0] / FIELD_CELL).floor() as i32,
                    (max[1] / FIELD_CELL).floor() as i32,
                ),
            );
            for i in a.0..=b.0 {
                for j in a.1..=b.1 {
                    g.field_grid.entry((i, j)).or_default().push(id);
                }
            }
            g.fields.push(FieldShape {
                poly: f.poly.clone(),
                crop: f.crop,
                ux: f.rows.cos(),
                uz: f.rows.sin(),
            });
        }
        for st in &plan.streets {
            let surface = style.of(st.kind);
            if surface == Surface::Grass {
                continue;
            }
            let mid_grass = surface == Surface::Gravel
                || matches!(st.kind, StreetKind::Track | StreetKind::Path);
            let n = st.pts.len() / 2;
            let mut pairs: Vec<(usize, usize)> = (1..n).map(|i| (i - 1, i)).collect();
            if st.closed && n > 2 {
                pairs.push((n - 1, 0));
            }
            for (i, j) in pairs {
                let a = [st.pts[i * 2], st.pts[i * 2 + 1]];
                let b = [st.pts[j * 2], st.pts[j * 2 + 1]];
                let half = st.width * 0.5;
                let id = g.segs.len() as u32;
                let grow = half + 1.0;
                let min = [a[0].min(b[0]) - grow, a[1].min(b[1]) - grow];
                let max = [a[0].max(b[0]) + grow, a[1].max(b[1]) + grow];
                for c in cells(min, max) {
                    g.grid.entry(c).or_default().0.push(id);
                }
                g.segs.push(Seg {
                    a,
                    b,
                    half,
                    surface,
                    mid_grass,
                });
            }
        }
        for b in &plan.buildings {
            // A hill home is dug into its mound: no pad, the land is its roof.
            if b.form == BuildingForm::Burrow {
                continue;
            }
            let id = g.pads.len() as u32;
            let (min, max) = poly_box(&b.poly, PAD_EASE + 0.5);
            for c in cells(min, max) {
                g.grid.entry(c).or_default().1.push(id);
            }
            g.pads.push(Pad {
                poly: b.poly.clone(),
                y: b.door_ground_y,
            });
        }
        let worn = style.worn;
        let seed = g.seed;
        let mut spot_k = |x: f64, z: f64, r: f64, k: f64| {
            if r <= 0.0 {
                return;
            }
            let id = g.spots.len() as u32;
            let reach = r * 1.4;
            for c in cells([x - reach, z - reach], [x + reach, z + reach]) {
                g.grid.entry(c).or_default().2.push(id);
            }
            g.spots.push(Spot { x, z, r, k });
        };
        // Paddocks: the stock wears the ground bare inside the gate, and
        // scuffs patches where it stands about (the trough is a fixture,
        // below).
        for p in &plan.farmland.paddocks {
            let [gx, gz, into] = p.gate;
            let (ix, iz) = (into.cos(), into.sin());
            spot_k(gx + ix * 1.6, gz + iz * 1.6, 2.4 * worn / 1.8, 0.95);
            let (min, max) = poly_box(&p.poly, 0.0);
            let mut placed = 0;
            for i in 0..40u32 {
                if placed >= 6 {
                    break;
                }
                let h = |k: u32| hash(p.id as i64, (i * 4 + k) as i64, seed ^ 0x5CAF);
                let (x, z) = (
                    min[0] + (max[0] - min[0]) * h(0),
                    min[1] + (max[1] - min[1]) * h(1),
                );
                if point_in_poly(&p.poly, x, z) && dist_point_poly_edge(&p.poly, x, z) > 1.5 {
                    spot_k(x, z, 0.8 + 1.1 * h(2), 0.45 + 0.4 * h(3));
                    placed += 1;
                }
            }
        }
        let mut spot = |x: f64, z: f64, r: f64| spot_k(x, z, r, 0.95);
        for b in &plan.buildings {
            spot(b.door[0], b.door[1], worn);
        }
        for f in &plan.fixtures {
            let r = match f.kind {
                FixtureKind::Well => 1.6,
                FixtureKind::Stall | FixtureKind::Fishstall => 1.2,
                FixtureKind::Trough | FixtureKind::Hayrack => 1.0,
                FixtureKind::Forge
                | FixtureKind::Anvil
                | FixtureKind::Quench
                | FixtureKind::Oven => 1.1,
                FixtureKind::Woodpile | FixtureKind::Chopblock | FixtureKind::Workbench => 0.8,
                FixtureKind::Chickens => 1.4,
                FixtureKind::Crane | FixtureKind::Cargo => 1.0,
                _ => 0.0,
            };
            spot(f.x, f.z, r * worn);
        }
        if !g.market.is_empty() {
            let (min, max) = poly_box(&g.market, 2.0);
            let id = u32::MAX;
            for c in cells(min, max) {
                g.grid.entry(c).or_default().0.push(id);
            }
        }
        g
    }

    /// The style it was made with.
    pub fn style(&self) -> TownGroundStyle {
        self.style
    }

    /// The field at (x, z), if the farmland has one there.
    pub fn field(&self, x: f64, z: f64) -> Option<FieldAt> {
        let key = (
            (x / FIELD_CELL).floor() as i32,
            (z / FIELD_CELL).floor() as i32,
        );
        let ids = self.field_grid.get(&key)?;
        ids.iter().find_map(|&id| {
            let f = &self.fields[id as usize];
            point_in_poly(&f.poly, x, z).then(|| FieldAt {
                crop: f.crop,
                inside: dist_point_poly_edge(&f.poly, x, z),
                across: -x * f.uz + z * f.ux,
            })
        })
    }

    /// What lies on the ground at (x, z): the town's surfaces and, round
    /// it, the crops of its fields (furrows on ploughed land, rows of beans
    /// and cabbages, standing grain, uncut meadows).
    pub fn paint(&self, x: f64, z: f64) -> TownPaint {
        let mut p = self.street_paint(x, z);
        if let Some(f) = self.field(x, z) {
            let laid = p.paved + p.gravel + p.earth + p.ruts;
            let t = ((1.0 - laid) as f64).max(0.0)
                * smoothstep(
                    0.0,
                    FIELD_EDGE,
                    f.inside + noise(x, z, 1.3, self.seed ^ 19) * 0.2,
                );
            if t > 0.0 {
                let wave =
                    |spacing: f64| 0.5 + 0.5 * (f.across * std::f64::consts::TAU / spacing).sin();
                let (mut earth, mut ruts, mut green) = (0.0, 0.0, 1.0);
                match f.crop {
                    c if c.is_grain() => {
                        p.grain = p.grain.max(t as f32);
                    }
                    // The stripes ride on an even mix, so where the ground
                    // is read coarsely (far off) they blur, not speckle.
                    CropKind::Ploughed => {
                        let furrow = wave(FURROW);
                        ruts = (0.2 + 0.25 * furrow) * t;
                        earth = t - ruts;
                        green = 1.0 - t;
                    }
                    CropKind::Beans | CropKind::Cabbage | CropKind::Flax => {
                        let between = smoothstep(0.3, 0.7, wave(CROP_ROW));
                        earth = (0.45 + 0.4 * between) * t;
                        green = 1.0 - (0.4 + 0.5 * between) * t;
                    }
                    CropKind::Fallow => p.wild = p.wild.max((0.5 * t) as f32),
                    CropKind::Meadow => p.wild = p.wild.max(t as f32),
                    _ => {}
                }
                p.earth += earth as f32;
                p.ruts += ruts as f32;
                p.green = (p.green as f64 * green) as f32;
                let total = p.paved + p.gravel + p.earth + p.ruts;
                if total > 1.0 {
                    p.paved /= total;
                    p.gravel /= total;
                    p.earth /= total;
                    p.ruts /= total;
                }
            }
        }
        p
    }

    /// The town's own surfaces at (x, z).
    fn street_paint(&self, x: f64, z: f64) -> TownPaint {
        let Some((segs, pads, spots)) = self.grid.get(&cell_of(x, z)) else {
            return TownPaint::default();
        };
        let seed = self.seed;
        // Ragged edges: a street's edge wanders a few decimetres.
        let ragged = noise(x, z, 0.7, seed) * 0.25 + noise(x, z, 2.3, seed ^ 7) * 0.12;
        let mut w = [0.0f64; 4];
        let mut mid = 0.0f64;
        let mut cover = 0.0f64;
        let mut lay = |surface: Surface, inside: f64, d: f64, mid_grass: bool, w: &mut [f64; 4]| {
            if inside <= 0.0 {
                return;
            }
            match surface {
                Surface::Paved => w[0] = w[0].max(inside),
                Surface::Gravel => w[1] = w[1].max(inside),
                Surface::Earth => {
                    // Wheel lines worn into ruts, broken where carts swerved.
                    let rut = (-((d - WHEEL) / 0.2).powi(2)).exp()
                        * smoothstep(-0.6, 0.1, noise(x, z, 0.25, seed ^ 3));
                    w[2] = w[2].max(inside * (1.0 - 0.85 * rut));
                    w[3] = w[3].max(inside * 0.85 * rut);
                }
                Surface::Grass => {}
            }
            if mid_grass {
                // The middle strip between the wheel lines grows grass.
                let strip = 1.0 - smoothstep(0.18, 0.45, d + ragged * 0.3);
                mid = mid.max(strip * inside);
            }
        };
        for &id in segs {
            if id == u32::MAX {
                // The market place.
                let d = dist_point_poly_edge(&self.market, x, z);
                let into = if point_in_poly(&self.market, x, z) {
                    d
                } else {
                    -d
                };
                let inside = smoothstep(-0.4, 0.4, into + ragged);
                lay(self.style.market, inside, 99.0, false, &mut w);
                cover = cover.max(inside);
                continue;
            }
            let s = &self.segs[id as usize];
            let d = dist_sq_point_seg(x, z, s.a[0], s.a[1], s.b[0], s.b[1]).sqrt();
            let edge = s.half + ragged;
            let inside = 1.0 - smoothstep(edge - 0.35, edge + 0.25, d);
            lay(s.surface, inside, d, s.mid_grass, &mut w);
            cover = cover.max(inside);
        }
        // Trodden earth round doors, wells, stalls and work places.
        for &id in spots {
            let s = &self.spots[id as usize];
            let d = ((x - s.x).powi(2) + (z - s.z).powi(2)).sqrt();
            let r = s.r * (1.0 + 0.35 * noise(x, z, 0.9, seed ^ 11));
            let trod = (1.0 - smoothstep(r * 0.45, r, d)) * s.k;
            if trod > 0.0 {
                // Over a paved or gravel street the surface stays; earth
                // takes the rest.
                let free = 1.0 - w[0].max(w[1]);
                w[2] = w[2].max(trod * free);
                cover = cover.max(trod);
            }
        }
        // Bare soil under and along the walls of a building.
        for &id in pads {
            let p = &self.pads[id as usize];
            let inside = if point_in_poly(&p.poly, x, z) {
                1.0
            } else {
                let d = dist_point_poly_edge(&p.poly, x, z);
                1.0 - smoothstep(DRIP * 0.4, DRIP * (1.0 + 0.6 * ragged.abs() * 4.0), d)
            };
            if inside > 0.0 {
                let free = 1.0 - w[0].max(w[1]);
                w[2] = w[2].max(inside * free);
                cover = cover.max(inside);
            }
        }
        // Where surfaces meet, paving lies over gravel and gravel over
        // earth (a cobbled market over the earth roads running into it).
        w[1] *= 1.0 - w[0];
        let hard = w[0].max(w[1]);
        w[2] *= 1.0 - hard;
        w[3] *= 1.0 - hard;
        // The grass strip down the middle takes the place of the surface.
        if mid > 0.0 {
            for v in &mut w {
                *v *= 1.0 - mid;
            }
        }
        let total = w.iter().sum::<f64>();
        if total > 1.0 {
            for v in &mut w {
                *v /= total;
            }
        }
        TownPaint {
            paved: w[0] as f32,
            gravel: w[1] as f32,
            earth: w[2] as f32,
            ruts: w[3] as f32,
            green: (1.0 - cover * (1.0 - mid)).clamp(0.0, 1.0) as f32,
            ..Default::default()
        }
    }

    /// The ground height at (x, z), given the land's own height there
    /// (`base`): level under each framed building (at the ground before its
    /// door), easing back to the land over a few metres round it.
    pub fn height(&self, x: f64, z: f64, base: f64) -> f64 {
        let Some((_, pads, _)) = self.grid.get(&cell_of(x, z)) else {
            return base;
        };
        let mut best = 0.0;
        let mut y = base;
        for &id in pads {
            let p = &self.pads[id as usize];
            let w = if point_in_poly(&p.poly, x, z) {
                1.0
            } else {
                1.0 - smoothstep(0.6, PAD_EASE, dist_point_poly_edge(&p.poly, x, z))
            };
            if w > best {
                best = w;
                y = base + (p.y - base) * w;
            }
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{plan_town, Culture, TownSite};

    fn hill(x: f64, z: f64) -> f64 {
        0.08 * x + 0.03 * z
    }

    fn village(culture: Culture) -> TownPlan {
        let mut site = TownSite::new(3, 0.0, 0.0, 2.0, &hill);
        site.culture = culture;
        plan_town(&site)
    }

    #[test]
    #[ignore = "full"]
    fn streets_are_surfaced_and_buildings_stand_level() {
        let plan = village(Culture::human());
        let style = TownGroundStyle::for_plan(&plan);
        let g = TownGround::new(&plan, style);
        // The market is paved and grows no grass.
        let [mx, mz] = plan.centre;
        let p = g.paint(mx, mz);
        assert!(p.paved > 0.9 && p.green < 0.1, "{p:?}");
        // Far outside the town nothing is laid.
        assert_eq!(g.paint(5000.0, 5000.0), TownPaint::default());
        // An earth road: earth or ruts on it, and the weights never pass 1.
        let road = plan
            .streets
            .iter()
            .find(|s| s.kind == StreetKind::Road)
            .expect("a road");
        // Halfway out along the road, well clear of the market.
        let k = road.pts.len() / 4 * 2;
        let (x, z) = (road.pts[k], road.pts[k + 1]);
        let p = g.paint(x, z);
        assert!(p.earth + p.ruts > 0.5, "{p:?}");
        for i in 0..400 {
            let (x, z) = (
                mx + (i % 20) as f64 * 3.1 - 30.0,
                mz + (i / 20) as f64 * 3.1 - 30.0,
            );
            let p = g.paint(x, z);
            assert!(p.weights().iter().sum::<f32>() <= 1.001 && (0.0..=1.0).contains(&p.green));
        }
        // A framed building's footprint is level at its door's ground.
        let b = plan
            .buildings
            .iter()
            .find(|b| b.form == BuildingForm::Framed)
            .expect("a house");
        assert!((g.height(b.cx, b.cz, hill(b.cx, b.cz)) - b.door_ground_y).abs() < 1e-9);
        // Far from any building the land keeps its own height.
        assert_eq!(g.height(5000.0, 5000.0, 7.0), 7.0);
    }

    #[test]
    #[ignore = "full"]
    fn halfling_lanes_are_gravel_with_grass_down_the_middle() {
        let plan = village(Culture::halfling());
        let g = TownGround::new(&plan, TownGroundStyle::for_plan(&plan));
        let lane = plan
            .streets
            .iter()
            .find(|s| matches!(s.kind, StreetKind::Lane | StreetKind::Road))
            .expect("a lane");
        // The middle of a segment: grass; a wheel line beside it: gravel.
        let (ax, az, bx, bz) = (lane.pts[0], lane.pts[1], lane.pts[2], lane.pts[3]);
        let (cx, cz) = ((ax + bx) * 0.5, (az + bz) * 0.5);
        let len = ((bx - ax).powi(2) + (bz - az).powi(2)).sqrt();
        let (nx, nz) = (-(bz - az) / len, (bx - ax) / len);
        let mid = g.paint(cx, cz);
        let wheel = g.paint(cx + nx * 0.9, cz + nz * 0.9);
        assert!(mid.green > 0.6, "{mid:?}");
        assert!(wheel.gravel > 0.5, "{wheel:?}");
    }
}
