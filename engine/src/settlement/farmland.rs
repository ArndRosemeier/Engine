//! The land that feeds a town ([`super::town::plan_town`] calls this last,
//! when [`super::town::TownSite::farmland`] is on): farmsteads on the roads
//! out, each a farmhouse, a barn and a stable round a yard with a fenced
//! paddock beside it; open fields of long strips in furlongs, out to a
//! distance that grows with the town (a hamlet tills a ring of a hundred
//! metres, a big town several hundred); tracks between the furlongs that
//! lead out to them; meadows with haystacks at the far edge and on slopes,
//! kitchen crops (cabbages, beans, flax) next to the houses.
//!
//! Which animals graze a paddock is not decided here: a paddock only says
//! how many (the game picks the kind). Pure, a port of AssetGenerator's
//! `farmland.ts` and `props.ts`.

use crate::flat;
use std::f64::consts::PI;

use super::building::{cross, normalise, sub, BuildingMat, BuildingMesh, Frame, Out, Rgb, V3};
use super::clip::{
    difference, intersection, offset, shape_area, shapes_to_polys, stroke_polylines, Cap, Join,
};
use super::geom2::{
    closest_on_polyline, ensure_ccw, min_area_rect, point_in_poly, poly_bounds, poly_centroid,
    polys_meet, Poly,
};
use super::rng::{derive_seed, seat_height, Noise, Rng};
use super::streets::organic_cuts;
use super::town::{
    make_building, rect, too_steep, BuildingKind, FixtureKind, RoofCover, RoofKind, StreetKind,
    TownBuilding, TownSite, TownStreet, WallKind, HOUSE_SCALE,
};
use super::town_wall::{lane_clear, TownWall};
use super::wet::{edge_wet, poly_wet};

/// What grows on a field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CropKind {
    /// Winter corn.
    Wheat,
    /// Winter corn.
    Rye,
    /// Spring corn.
    Barley,
    /// Spring corn.
    Oats,
    /// Spring crop in rows.
    Beans,
    /// A kitchen crop in rows.
    Flax,
    /// A kitchen crop in rows.
    Cabbage,
    /// Bare ploughed earth.
    Ploughed,
    /// Resting: weeds and grass.
    Fallow,
    /// Hay: long grass and flowers.
    Meadow,
    /// Grazed short.
    Pasture,
}

impl CropKind {
    /// Every crop, in a fixed order (games index textures and colours by it).
    pub const ALL: [CropKind; 11] = [
        CropKind::Wheat,
        CropKind::Rye,
        CropKind::Barley,
        CropKind::Oats,
        CropKind::Beans,
        CropKind::Flax,
        CropKind::Cabbage,
        CropKind::Ploughed,
        CropKind::Fallow,
        CropKind::Meadow,
        CropKind::Pasture,
    ];

    /// Standing grain (golden stalks when ripe).
    pub fn is_grain(self) -> bool {
        matches!(
            self,
            CropKind::Wheat | CropKind::Rye | CropKind::Barley | CropKind::Oats
        )
    }
}

/// A strip of a furlong (or a paddock's pasture).
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    /// Its index.
    pub id: usize,
    /// The strip's outline (counter-clockwise).
    pub poly: Poly,
    /// What grows on it.
    pub crop: CropKind,
    /// Which way the furrows and rows run (radians, atan2(z, x)).
    pub rows: f64,
    /// The farm that works it.
    pub farm: Option<usize>,
    /// A paddock's own pasture: the paddock's index.
    pub paddock: Option<usize>,
}

/// A fenced paddock beside a farmstead.
#[derive(Clone, Debug, PartialEq)]
pub struct Paddock {
    /// Its index.
    pub id: usize,
    /// The fence line (counter-clockwise).
    pub poly: Poly,
    /// Its farm.
    pub farm: usize,
    /// How many animals graze in it (the game decides which).
    pub animals: i64,
    /// The gate: its middle (x, z) and the yaw facing into the paddock.
    pub gate: [f64; 3],
}

/// A farmstead.
#[derive(Clone, Debug, PartialEq)]
pub struct Farm {
    /// Its index.
    pub id: usize,
    /// The farmhouse's building index (people live and work there).
    pub house: usize,
    /// The barn's.
    pub barn: usize,
    /// The stable's.
    pub stable: usize,
    /// The yard between them.
    pub yard: Poly,
    /// Its paddock.
    pub paddock: usize,
    /// Its fields, nearest first.
    pub fields: Vec<usize>,
}

/// Things standing in the fields that are not buildings.
#[derive(Clone, Debug, PartialEq)]
pub enum TownProp {
    /// Posts along the ground (x, ground y, z per post), rails between
    /// neighbours; open at the gate.
    Fence {
        /// x, y, z per post.
        posts: Vec<f64>,
        /// Its look.
        seed: u32,
    },
    /// A stack of hay, its foot on the ground at (x, y, z).
    Haystack {
        /// Foot.
        x: f64,
        /// Foot.
        y: f64,
        /// Foot.
        z: f64,
        /// Radius.
        r: f64,
        /// Height.
        h: f64,
        /// Its look.
        seed: u32,
    },
}

impl TownProp {
    /// Where it stands (a fence: its first post).
    pub fn at(&self) -> [f64; 2] {
        match self {
            TownProp::Fence { posts, .. } => [
                posts.first().copied().unwrap_or(0.0),
                posts.get(2).copied().unwrap_or(0.0),
            ],
            TownProp::Haystack { x, z, .. } => [*x, *z],
        }
    }
}

/// The fields, farmsteads and paddocks round a town.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Farmland {
    /// The outer edge of the farmland (fields stop short of it).
    pub edge: Poly,
    /// Furlongs: the blocks of land between the tracks the strips were cut
    /// from (open ground, no trees).
    pub furlongs: Vec<Poly>,
    /// The strips and pastures.
    pub fields: Vec<Field>,
    /// The paddocks.
    pub paddocks: Vec<Paddock>,
    /// The farmsteads.
    pub farms: Vec<Farm>,
    /// Fences and haystacks.
    pub props: Vec<TownProp>,
}

/// Adds a fixture (it refuses water and buildings): kind, x, z, yaw, building.
pub(crate) type FixFn<'f> = &'f mut dyn FnMut(&[TownBuilding], FixtureKind, f64, f64, f64, usize);

/// What plan_town hands over.
pub(crate) struct FarmlandInput<'a, 'b> {
    pub site: &'a TownSite<'a>,
    pub rng: Rng,
    pub cx: f64,
    pub cz: f64,
    /// The town's outline (or its wall's ring).
    pub outline: &'b Poly,
    pub wall: Option<&'b TownWall>,
    /// A port has occupied ground outside the wall too.
    pub quay: Option<&'b Poly>,
    /// The roads out (centre lines, long enough to reach the fields' edge).
    pub roads: &'b [Poly],
    /// The town's typical radius (m).
    pub radius: f64,
    /// Everyone living in the town.
    pub people: i64,
    pub buildings: &'b mut Vec<TownBuilding>,
    pub streets: &'b mut Vec<TownStreet>,
    pub fix: FixFn<'b>,
    pub wet: &'b dyn Fn(f64, f64) -> bool,
    pub road_width: f64,
}

/// Farmland reaches about this far (m) beyond the outline of a town of
/// outline radius `radius`.
pub fn farmland_reach(radius: f64) -> f64 {
    (90.0 + 2.2 * radius).clamp(110.0, 420.0)
}

/// How many farmsteads a town of `people` has round it.
pub fn farm_count(people: i64) -> usize {
    (1.0 + people as f64 / 45.0).round().clamp(2.0, 12.0) as usize
}

const PATH_W: f64 = 3.0;

/// A field cut can reach towards the edge track, but that track may be
/// behind a wall. Reserve the entire painted path plus its field margin
/// before accepting a cut or a farmstead. Never punch a gate for a rut.
fn farm_path(wall: Option<&TownWall>, pts: Poly) -> Option<TownStreet> {
    if wall.is_some_and(|w| !lane_clear(w, &pts, PATH_W / 2.0 + 0.6)) {
        return None;
    }
    Some(TownStreet {
        kind: StreetKind::Path,
        pts,
        width: PATH_W,
        closed: false,
    })
}

const KITCHEN: [CropKind; 4] = [
    CropKind::Cabbage,
    CropKind::Beans,
    CropKind::Flax,
    CropKind::Cabbage,
];
const OUTFIELD: [CropKind; 4] = [
    CropKind::Meadow,
    CropKind::Meadow,
    CropKind::Pasture,
    CropKind::Fallow,
];
const ROTATION: [&[CropKind]; 3] = [
    &[CropKind::Wheat, CropKind::Wheat, CropKind::Rye],
    &[CropKind::Barley, CropKind::Oats, CropKind::Beans],
    &[CropKind::Fallow, CropKind::Ploughed],
];
const ODD: [CropKind; 6] = [
    CropKind::Wheat,
    CropKind::Barley,
    CropKind::Oats,
    CropKind::Fallow,
    CropKind::Ploughed,
    CropKind::Rye,
];
/// Grass between two strips (m).
const BALK: f64 = 1.4;
/// How far (m) a farmstead keeps from the edge of any street.
const STREET_CLEAR: f64 = 1.0;
/// How much (m) the ground under a farmhouse and before its door may rise.
const HOUSE_RISE: f64 = 1.0;

type Bounds = [f64; 4];

pub(crate) fn plan_farmland(input: FarmlandInput) -> Farmland {
    let FarmlandInput {
        site,
        rng,
        cx,
        cz,
        outline,
        wall,
        quay,
        roads,
        radius,
        people,
        buildings,
        streets,
        fix,
        wet,
        road_width,
    } = input;
    let w_reach = farmland_reach(radius);
    let mut props = vec![];
    let mut farms: Vec<Farm> = vec![];
    let mut paddocks = vec![];
    let mut fields: Vec<Field> = vec![];

    // 1. The edge: round the outline, W out (give or take), stopping short of water.
    let edge = farm_edge(
        &Noise::new(derive_seed(site.seed, &["farmland".into()])),
        cx,
        cz,
        outline,
        w_reach,
        wet,
    );
    let in_edge = |x: f64, z: f64| point_in_poly(&edge, x, z);
    let mut town = shapes_to_polys(&offset(
        std::slice::from_ref(outline),
        5.0,
        Join::Round,
        2.5,
    ));
    // The stone quay can stand well inland of the first wet sample.
    // Protect it like the town, before choosing farms, crops and haystacks.
    if let Some(q) = quay {
        town.extend(shapes_to_polys(&offset(
            std::slice::from_ref(q),
            5.,
            Join::Round,
            2.5,
        )));
    }
    let in_town = |x: f64, z: f64| town.iter().any(|p| point_in_poly(p, x, z));

    // 2. Farmsteads along the roads out, spread over the roads and kept apart.
    let mut fr = rng.fork(&["farmsteads".into()]);
    let want = farm_count(people);
    let mut sites: Vec<FarmSite> = vec![];
    for (ri, road) in roads.iter().enumerate() {
        let Some(start) = leave_index(road, &in_town) else {
            continue;
        };
        let mut s = 0.0;
        let mut k = start;
        while k + 3 < road.len() {
            s += (road[k + 2] - road[k]).hypot(road[k + 3] - road[k + 1]);
            if (30.0..=w_reach * 0.8).contains(&s) {
                for side in [-1.0, 1.0] {
                    sites.push(FarmSite {
                        road: ri,
                        k,
                        side,
                        score: fr.float() * 0.6 + s / w_reach,
                    });
                }
            }
            k += 2;
        }
    }
    sites.sort_by(|a, b| a.score.total_cmp(&b.score));
    let mut taken: Vec<(f64, f64, usize)> = vec![];
    let mut footprints: Vec<Poly> = vec![];
    for pass in 0..2 {
        if farms.len() >= want {
            break;
        }
        for st in &sites {
            if farms.len() >= want {
                break;
            }
            // First pass: one farm per road before a second on any.
            if pass == 0 && taken.iter().any(|t| t.2 == st.road) {
                continue;
            }
            let mut lr = fr.fork(&["farm".into(), farms.len().into()]);
            let Some(lay) = lay_farm(st, &roads[st.road], road_width, &mut lr) else {
                continue;
            };
            let [fx, fz] = poly_centroid(&lay.footprint);
            if taken.iter().any(|t| (t.0 - fx).hypot(t.1 - fz) < 75.0) {
                continue;
            }
            if !farm_fits(&lay, site, streets, wet, &town, &in_edge, &footprints) {
                continue;
            }
            let [ex, ez] = lay.at(0.0, lay.yard.v);
            let [sx, sz] = lay.at(0.0, -1.0);
            let Some(path) = farm_path(wall, vec![lay.rx, lay.rz, sx, sz, ex, ez]) else {
                continue;
            };
            streets.push(path);
            taken.push((fx, fz, st.road));
            footprints.push(lay.footprint.clone());
            add_farm(
                &lay,
                site,
                buildings,
                fix,
                &mut farms,
                &mut paddocks,
                &mut props,
                &mut fields,
                &mut fr,
            );
        }
    }

    // 3. The fields: the ring between the town and the edge, less roads and
    // farmsteads, cut into furlongs by tracks and the furlongs into strips.
    let mut blocked: Vec<Poly> = town.clone();
    blocked.extend(piece_strokes(roads, road_width / 2.0 + 1.5));
    blocked.extend(shapes_to_polys(&offset(&footprints, 4.0, Join::Miter, 2.5)));
    let ring = difference(std::slice::from_ref(&edge), &blocked);
    let mut lr = rng.fork(&["furlongs".into()]);
    let mut tracks: Vec<Poly> = vec![];
    let mut furlongs: Vec<Poly> = vec![];
    let near_farms = shapes_to_polys(&offset(&footprints, 1.0, Join::Miter, 2.5));
    for piece in &ring {
        if shape_area(piece) < 1500.0 {
            continue;
        }
        let cuts = organic_cuts(&piece.outer, (80.0, 150.0), &mut lr, 30.0);
        for ch in &cuts.cuts {
            // A track along the cut, reaching on to the road or the town's edge track at either end.
            let [ax, az, bx, bz] = *ch;
            let l = (bx - ax).hypot(bz - az);
            let (ux, uz) = ((bx - ax) / l, (bz - az) / l);
            // (Farmsteads standing in the fields are not seen by the cuts: no track through them.)
            if !footprints.is_empty() {
                let stroke = shapes_to_polys(&stroke_polylines(
                    &[vec![
                        ax - ux * 4.0,
                        az - uz * 4.0,
                        bx + ux * 4.0,
                        bz + uz * 4.0,
                    ]],
                    PATH_W,
                    Join::Round,
                    Cap::Butt,
                ));
                if !intersection(&stroke, &near_farms).is_empty() {
                    continue;
                }
            }
            let (j1, j2) = (lr.range(-2.0, 2.0), lr.range(-2.0, 2.0));
            if let Some(path) = farm_path(
                wall,
                vec![
                    ax - ux * 4.0,
                    az - uz * 4.0,
                    (ax + bx) / 2.0 + j1 * uz,
                    (az + bz) / 2.0 - j2 * ux,
                    bx + ux * 4.0,
                    bz + uz * 4.0,
                ],
            ) {
                tracks.push(path.pts.clone());
                streets.push(path);
            }
        }
        furlongs.extend(cuts.pieces);
    }
    let mut cut = blocked;
    cut.extend(piece_strokes(&tracks, PATH_W / 2.0 + 0.6));
    let cut_bounds: Vec<Bounds> = cut.iter().map(|p| poly_bounds(p)).collect();
    let mut cr = rng.fork(&["crops".into()]);
    let mut out_furlongs: Vec<Poly> = vec![];
    for fl in &furlongs {
        // The furlong's own crop, its strips' run and width.
        let o = min_area_rect(fl);
        let along = (if o.hu >= o.hv {
            o.angle
        } else {
            o.angle + PI / 2.0
        }) + cr.range(-0.08, 0.08);
        let [fcx, fcz] = poly_centroid(fl);
        let out = dist_out(outline, &edge, cx, cz, fcx, fcz);
        let garden = out < 0.18;
        let sw = if garden {
            cr.range(6.0, 9.0)
        } else {
            cr.range(11.0, 19.0)
        };
        let main_crop = if garden {
            *cr.pick(&KITCHEN)
        } else if out > 0.82 {
            *cr.pick(&OUTFIELD)
        } else {
            let k = cr.int(0, 2) as usize;
            *cr.pick(ROTATION[k])
        };
        let pieces = difference(
            std::slice::from_ref(fl),
            &near(&cut, &cut_bounds, poly_bounds(fl)),
        );
        for piece in &pieces {
            if shape_area(piece) < 300.0 {
                continue;
            }
            out_furlongs.push(piece.outer.clone());
            // Strips: long rectangles along the run, side by side across it, grass between.
            let (ux, uz) = (along.cos(), along.sin());
            let (vx, vz) = (-uz, ux);
            let [x0, z0, x1, z1] = poly_bounds(&piece.outer);
            let span = (x1 - x0).hypot(z1 - z0);
            let [pcx, pcz] = poly_centroid(&piece.outer);
            // Grass along the furlong's edge too.
            let inner = shapes_to_polys(&offset(
                &shapes_to_polys(std::slice::from_ref(piece)),
                -BALK / 2.0,
                Join::Miter,
                2.5,
            ));
            let mut v = -span / 2.0;
            while v < span / 2.0 {
                let w = sw * cr.range(0.8, 1.2);
                let strip = rect(
                    pcx - ux * span - vx * -v,
                    pcz - uz * span - vz * -v,
                    ux,
                    uz,
                    vx,
                    vz,
                    span * 2.0,
                    w,
                );
                for s in intersection(&[ensure_ccw(strip)], &inner) {
                    if !s.holes.is_empty() || shape_area(&s) < 250.0 || poly_wet(&s.outer, wet) {
                        continue;
                    }
                    let mut crop = if cr.chance(0.8) {
                        main_crop
                    } else if garden {
                        *cr.pick(&KITCHEN)
                    } else {
                        *cr.pick(&ODD)
                    };
                    // Steep strips and those by the water are left to grass: hay meadows.
                    if steep(&s.outer, site.height) || water_near(&s.outer, wet, 30.0) {
                        crop = CropKind::Meadow;
                    }
                    fields.push(Field {
                        id: fields.len(),
                        poly: s.outer,
                        crop,
                        rows: along,
                        farm: None,
                        paddock: None,
                    });
                }
                v += w + BALK;
            }
        }
    }

    // 4. Each field belongs to the nearest farm; a farm's nearest fields get work spots.
    for f in fields.iter_mut() {
        if f.paddock.is_some() {
            continue;
        }
        let [x, z] = poly_centroid(&f.poly);
        let mut best = None;
        let mut bd = f64::INFINITY;
        for fm in &farms {
            let [yx, yz] = poly_centroid(&fm.yard);
            let d = (yx - x).hypot(yz - z);
            if d < bd {
                bd = d;
                best = Some(fm.id);
            }
        }
        f.farm = best;
    }
    let mut hr = rng.fork(&["field work".into()]);
    for fm in farms.iter_mut() {
        let [yx, yz] = poly_centroid(&fm.yard);
        let dist = |f: &Field| {
            let [x, z] = poly_centroid(&f.poly);
            (x - yx).hypot(z - yz)
        };
        let mut mine: Vec<&Field> = fields
            .iter()
            .filter(|f| f.farm == Some(fm.id) && f.paddock.is_none())
            .collect();
        mine.sort_by(|a, b| dist(a).total_cmp(&dist(b)));
        fm.fields = mine.iter().map(|f| f.id).collect();
        let mut n = 0;
        for f in mine {
            if n >= 5 || dist(f) > 260.0 {
                break;
            }
            if matches!(f.crop, CropKind::Meadow | CropKind::Pasture) {
                continue;
            }
            for _ in 0..2 {
                if let Some([x, z]) = inside_point(&f.poly, &mut hr, 2.5) {
                    let yaw = f.rows + if hr.chance(0.5) { 0.0 } else { PI };
                    fix(buildings, FixtureKind::Field, x, z, yaw, fm.house);
                }
            }
            n += 1;
        }
    }
    // Haystacks on the meadows.
    for f in &fields {
        if f.crop != CropKind::Meadow || !hr.chance(0.45) {
            continue;
        }
        for _ in 0..hr.int(1, 3) {
            if let Some([x, z]) = inside_point(&f.poly, &mut hr, 3.0) {
                props.push(haystack(x, z, site, &mut hr));
            }
        }
    }
    Farmland {
        edge,
        furlongs: out_furlongs,
        fields,
        paddocks,
        farms,
        props,
    }
}

// ---------------------------------------------------------------- the edge

/// The farmland's edge: rays from the middle, W beyond the outline with
/// noise, cut short before water.
fn farm_edge(
    n: &Noise,
    cx: f64,
    cz: f64,
    outline: &[f64],
    w: f64,
    wet: &dyn Fn(f64, f64) -> bool,
) -> Poly {
    const N: usize = 72;
    let dir = |i: usize| {
        let a = (i as f64 / N as f64) * PI * 2.0;
        (a.cos(), a.sin())
    };
    let r0s: Vec<f64> = (0..N)
        .map(|i| {
            let (dx, dz) = dir(i);
            ray_out(outline, cx, cz, dx, dz)
        })
        .collect();
    // Round the town's own spikes (it reaches out along its roads), so the fields end in a soft line.
    let soft = smooth_ring(&smooth_ring(&smooth_ring(&r0s)));
    let rs: Vec<f64> = (0..N)
        .map(|i| {
            let (dx, dz) = dir(i);
            (r0s[i] + 30.0)
                .max(soft[i] + w * (0.8 + 0.4 * n.fbm2(dx * 1.1 + 7.3, dz * 1.1 - 2.1, 2)))
        })
        .collect();
    let mut out = Vec::with_capacity(N * 2);
    for (i, r) in smooth_ring(&rs).into_iter().enumerate() {
        let (dx, dz) = dir(i);
        let mut rr = r;
        let mut t = r0s[i] + 6.0;
        while t < rr {
            if wet(cx + dx * t, cz + dz * t) {
                rr = (r0s[i] + 4.0).max(t - 8.0);
                break;
            }
            t += 8.0;
        }
        out.push(cx + dx * rr);
        out.push(cz + dz * rr);
    }
    ensure_ccw(out)
}

/// Each value of a ring averaged with its neighbours.
fn smooth_ring(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    (0..n)
        .map(|i| (v[(i + n - 1) % n] + 2.0 * v[i] + v[(i + 1) % n]) / 4.0)
        .collect()
}

/// How far a ray from (cx, cz) runs before it leaves the polygon (its
/// farthest crossing).
fn ray_out(p: &[f64], cx: f64, cz: f64, dx: f64, dz: f64) -> f64 {
    let n = p.len() / 2;
    let mut best: f64 = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        let (ax, az) = (p[i * 2] - cx, p[i * 2 + 1] - cz);
        let (bx, bz) = (p[j * 2] - cx, p[j * 2 + 1] - cz);
        let (ex, ez) = (bx - ax, bz - az);
        let den = dx * ez - dz * ex;
        if den.abs() < 1e-9 {
            continue;
        }
        let t = (ax * ez - az * ex) / den;
        let s = (ax * dz - az * dx) / den;
        if t > 0.0 && (0.0..=1.0).contains(&s) {
            best = best.max(t);
        }
    }
    best
}

/// How far out a point lies: 0 at the outline, 1 at the edge.
fn dist_out(outline: &[f64], edge: &[f64], cx: f64, cz: f64, x: f64, z: f64) -> f64 {
    let d = (x - cx).hypot(z - cz);
    let d1 = if d == 0.0 { 1.0 } else { d };
    let (dx, dz) = ((x - cx) / d1, (z - cz) / d1);
    let r0 = ray_out(outline, cx, cz, dx, dz);
    let r1 = ray_out(edge, cx, cz, dx, dz);
    ((d - r0) / (r1 - r0).max(1.0)).clamp(0.0, 1.0)
}

/// The index (into the flat array) of the first road point outside the town.
fn leave_index(road: &[f64], in_town: &dyn Fn(f64, f64) -> bool) -> Option<usize> {
    (0..road.len() / 2)
        .map(|i| i * 2)
        .find(|&k| !in_town(road[k], road[k + 1]))
}

// ---------------------------------------------------------------- farmsteads

struct FarmSite {
    road: usize,
    k: usize,
    side: f64,
    score: f64,
}

/// A rectangle in the farm's frame: middle (u, v), half sizes, and its door
/// side (unit, in u/v).
#[derive(Clone, Copy)]
struct FBox {
    u: f64,
    v: f64,
    hu: f64,
    hv: f64,
    du: f64,
    dv: f64,
}

/// A farmstead laid out beside a road, as rectangles in the farm's frame
/// (origin on the road's edge, u along the road, v away from it).
struct FarmLay {
    ox: f64,
    oz: f64,
    ux: f64,
    uz: f64,
    vx: f64,
    vz: f64,
    /// Where on the road it joins.
    rx: f64,
    rz: f64,
    house: FBox,
    barn: FBox,
    stable: FBox,
    yard: FBox,
    paddock: FBox,
    footprint: Poly,
}

impl FarmLay {
    fn at(&self, u: f64, v: f64) -> [f64; 2] {
        [
            self.ox + self.ux * u + self.vx * v,
            self.oz + self.uz * u + self.vz * v,
        ]
    }
    /// A box's corners in world x, z.
    fn poly(&self, b: &FBox) -> Poly {
        let mut out = vec![];
        for (u, v) in [
            (b.u - b.hu, b.v - b.hv),
            (b.u + b.hu, b.v - b.hv),
            (b.u + b.hu, b.v + b.hv),
            (b.u - b.hu, b.v + b.hv),
        ] {
            out.extend(self.at(u, v));
        }
        out
    }
}

fn lay_farm(st: &FarmSite, road: &[f64], road_width: f64, r: &mut Rng) -> Option<FarmLay> {
    let k = st.k;
    let (tx, tz) = (road[k + 2] - road[k], road[k + 3] - road[k + 1]);
    let tl = tx.hypot(tz);
    if tl < 1e-6 {
        return None;
    }
    let (ux, uz) = (tx / tl * st.side, tz / tl * st.side);
    // v: away from the road.
    let (vx, vz) = (-uz, ux);
    let off = road_width / 2.0 + r.range(4.0, 9.0);
    let (ox, oz) = (road[k] + vx * off, road[k + 1] + vz * off);
    let flip = if r.chance(0.5) { 1.0 } else { -1.0 };
    // The farm's buildings and yard are as big as the town's houses; the paddock stays a paddock.
    let kk = HOUSE_SCALE;
    let (hhu, hhv) = (r.range(4.6, 6.0) * kk, r.range(3.4, 4.4) * kk);
    let (bhu, bhv) = (r.range(6.5, 8.5) * kk, r.range(4.2, 5.4) * kk);
    let (shu, shv) = (r.range(3.6, 4.6) * kk, r.range(2.8, 3.4) * kk);
    // The yard is wide enough that the track up its middle passes the house.
    let yw = 2.0 * hhu + r.range(3.0, 5.0);
    let yd = r.range(15.0, 19.0) * kk;
    // The house at the front facing the road, the barn across the back facing the yard, the stable at the side.
    let house = FBox {
        u: -flip * (yw - hhu),
        v: hhv + 1.0,
        hu: hhu,
        hv: hhv,
        du: 0.0,
        dv: -1.0,
    };
    let barn = FBox {
        u: flip * r.range(-1.5, 1.5),
        v: yd + bhv,
        hu: bhu,
        hv: bhv,
        du: 0.0,
        dv: -1.0,
    };
    // The stable's door faces into the yard: its depth runs along u.
    let stable = FBox {
        u: flip * (yw - shv),
        v: shu + 3.0,
        hu: shv,
        hv: shu,
        du: -flip,
        dv: 0.0,
    };
    let yard = FBox {
        u: 0.0,
        v: yd / 2.0 + 0.5,
        hu: yw,
        hv: yd / 2.0 + 0.5,
        du: 0.0,
        dv: -1.0,
    };
    let (pw, pd) = (r.range(13.0, 19.0), r.range(12.0, 17.0));
    let paddock = FBox {
        u: flip * (yw + 2.0 + pw),
        v: pd + 1.0,
        hu: pw,
        hv: pd,
        du: -flip,
        dv: 0.0,
    };
    let mut lay = FarmLay {
        ox,
        oz,
        ux,
        uz,
        vx,
        vz,
        rx: road[k],
        rz: road[k + 1],
        house,
        barn,
        stable,
        yard,
        paddock,
        footprint: vec![],
    };
    let u0 = (-yw - 1.0).min(paddock.u - pw) - 1.0;
    let u1 = (yw + 1.0).max(paddock.u + pw) + 1.0;
    let v1 = (barn.v + bhv).max(paddock.v + pd) + 7.0; // room behind the barn for the stacks
    lay.footprint = ensure_ccw(lay.poly(&FBox {
        u: (u0 + u1) / 2.0,
        v: v1 / 2.0,
        hu: (u1 - u0) / 2.0,
        hv: v1 / 2.0,
        du: 0.0,
        dv: -1.0,
    }));
    Some(lay)
}

/// Dry, gentle, clear of the town, its streets and other farms, and inside
/// the farmland.
fn farm_fits(
    l: &FarmLay,
    site: &TownSite,
    streets: &[TownStreet],
    wet: &dyn Fn(f64, f64) -> bool,
    town: &[Poly],
    in_edge: &dyn Fn(f64, f64) -> bool,
    others: &[Poly],
) -> bool {
    let f = &l.footprint;
    let fb = poly_bounds(f);
    // The cheap checks first: the ground is slow to ask.
    if others.iter().any(|p| polys_meet(f, p)) || town.iter().any(|p| polys_meet(f, p)) {
        return false;
    }
    // No street through the farm (its own road runs along the front, farther off than this).
    for st in streets {
        if street_near(st, fb).iter().any(|p| polys_meet(f, p)) {
            return false;
        }
    }
    if edge_wet(f, wet, super::wet::WET_STEP).is_some() {
        return false;
    }
    let [x0, z0, x1, z1] = fb;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..=4 {
        for j in 0..=4 {
            let x = x0 + (x1 - x0) * i as f64 / 4.0;
            let z = z0 + (z1 - z0) * j as f64 / 4.0;
            if !point_in_poly(f, x, z) {
                continue;
            }
            if wet(x, z) || !in_edge(x, z) {
                return false;
            }
            let h = (site.height)(x, z);
            lo = lo.min(h);
            hi = hi.max(h);
        }
    }
    if hi - lo > 3f64.max(0.12 * (x1 - x0).hypot(z1 - z0)) {
        return false;
    }
    // The barn and the stable on ground their plinths take up, as any house in the town.
    for b in [&l.barn, &l.stable] {
        if too_steep(&l.poly(b), site.height) {
            return false;
        }
    }
    // The house and the ground before its door nearly level.
    let h = l.house;
    let hb = l.poly(&FBox {
        v: h.v - 1.5,
        hv: h.hv + 1.5,
        ..h
    });
    let (mut hlo, mut hhi) = (f64::INFINITY, f64::NEG_INFINITY);
    for k in 0..4 {
        let (a, b) = (hb[k * 2], hb[k * 2 + 1]);
        let (c, d) = (hb[((k + 1) % 4) * 2], hb[((k + 1) % 4) * 2 + 1]);
        for t in [0.0, 0.25, 0.5, 0.75] {
            let g = (site.height)(a + (c - a) * t, b + (d - b) * t);
            hlo = hlo.min(g);
            hhi = hhi.max(g);
        }
    }
    hhi - hlo <= HOUSE_RISE
}

#[allow(clippy::too_many_arguments)]
fn add_farm(
    l: &FarmLay,
    site: &TownSite,
    buildings: &mut Vec<TownBuilding>,
    fix: FixFn,
    farms: &mut Vec<Farm>,
    paddocks: &mut Vec<Paddock>,
    props: &mut Vec<TownProp>,
    fields: &mut Vec<Field>,
    r: &mut Rng,
) {
    let id = farms.len();
    let make = |b: &FBox, k: usize, buildings: &mut Vec<TownBuilding>, r: &mut Rng| {
        // make_building's u runs along the front, v away from the door.
        let (dvx, dvz) = (l.ux * b.du + l.vx * b.dv, l.uz * b.du + l.vz * b.dv); // door side
        let (bvx, bvz) = (-dvx, -dvz);
        let (bux, buz) = (-bvz, bvx);
        let across = b.du != 0.0;
        let [x, z] = l.at(b.u, b.v);
        let (hu, hv) = if across { (b.hv, b.hu) } else { (b.hu, b.hv) };
        let mut bb = make_building(
            buildings.len(),
            BuildingKind::Cottage,
            x,
            z,
            bux,
            buz,
            bvx,
            bvz,
            hu,
            hv,
            false,
            false,
            true,
            -1,
            site,
            r,
        );
        bb.seed = derive_seed(site.seed, &["farm".into(), id.into(), k.into()]);
        buildings.push(bb);
        buildings.len() - 1
    };
    let house = make(&l.house, 0, buildings, r);
    {
        let b = &mut buildings[house];
        b.kind = BuildingKind::Farmhouse;
        b.trade = "farmer".into();
        b.household = r.int(3, 6);
        b.floors = if r.chance(0.3) { 2 } else { 1 };
    }
    let barn = make(&l.barn, 1, buildings, r);
    {
        let b = &mut buildings[barn];
        b.kind = BuildingKind::Barn;
        b.household = 0;
        b.floors = 1;
        b.floor_h = r.range(4.2, 5.0);
        b.ridge_along_u = true;
        b.roof = RoofKind::Gable;
        b.wall = if r.chance(0.6) {
            WallKind::Timber
        } else {
            WallKind::Stone
        };
        b.cover = if r.chance(0.7) {
            RoofCover::Thatch
        } else {
            RoofCover::Shingle
        };
        b.pitch = if b.cover == RoofCover::Thatch {
            r.range(1.05, 1.25)
        } else {
            r.range(0.8, 1.0)
        };
    }
    let stable = make(&l.stable, 2, buildings, r);
    {
        let b = &mut buildings[stable];
        b.kind = BuildingKind::Stable;
        b.household = 0;
        b.floors = 1;
        b.floor_h = r.range(2.7, 3.1);
        b.wall = if r.chance(0.5) {
            WallKind::Timber
        } else {
            WallKind::Plaster
        };
        b.ridge_along_u = true;
    }
    // Barn and stable have earthen floors at the level of the ground before
    // their doors: a wagon or a horse walks straight in, no steps.
    for i in [barn, stable] {
        let b = &mut buildings[i];
        b.floor_y = b.floor_y.min((site.height)(b.door[0], b.door[1]) + 0.12);
    }
    // The paddock, its fence (a gate gap on the yard side) and its pasture.
    let p_poly = ensure_ccw(l.poly(&l.paddock));
    let gv = (l.paddock.v - l.paddock.hv + 4.0).min(l.stable.v);
    let gate_u = l.paddock.u + l.paddock.du * l.paddock.hu; // its side towards the yard
    let [gx, gz] = l.at(gate_u, gv);
    let into = (-(l.uz * l.paddock.du)).atan2(-(l.ux * l.paddock.du));
    let pid = paddocks.len();
    paddocks.push(Paddock {
        id: pid,
        poly: p_poly.clone(),
        farm: id,
        animals: r.int(2, 4),
        gate: [gx, gz, into],
    });
    props.push(TownProp::Fence {
        posts: fence_posts(&p_poly, gx, gz, 1.6, site.height),
        seed: derive_seed(site.seed, &["fence".into(), id.into()]),
    });
    fields.push(Field {
        id: fields.len(),
        poly: p_poly,
        crop: CropKind::Pasture,
        rows: l.uz.atan2(l.ux),
        farm: Some(id),
        paddock: Some(pid),
    });
    // The yard's things: a trough by the gate, the paddock's gate, hay for
    // the stable, a well, wood, hens, a garden.
    let p = l.paddock;
    let s = l.stable;
    let h = l.house;
    let g_in = l.at(gate_u - p.du * 1.2, gv + 3.0);
    let [x, z] = l.at(gate_u - p.du * 1.6, gv);
    fix(buildings, FixtureKind::Paddock, x, z, into, house);
    fix(
        buildings,
        FixtureKind::Trough,
        g_in[0],
        g_in[1],
        into + PI / 2.0,
        house,
    );
    let [x, z] = l.at(s.u + s.du * (s.hu + 1.0), s.v + s.hv * 0.6);
    let yaw = (-l.uz * s.du).atan2(-l.ux * s.du);
    fix(buildings, FixtureKind::Hayrack, x, z, yaw, house);
    let (a, b) = (r.range(-3.0, 3.0), r.range(-2.0, 2.0));
    let [x, z] = l.at(a, l.yard.v + b);
    let yaw = r.range(-PI, PI);
    fix(buildings, FixtureKind::Well, x, z, yaw, house);
    let back = (-l.vz).atan2(-l.vx);
    let [x, z] = l.at(h.u, h.v + h.hv + 1.2);
    fix(buildings, FixtureKind::Woodpile, x, z, back, house);
    let [x, z] = l.at(h.u + 2.5, h.v + h.hv + 2.4);
    fix(buildings, FixtureKind::Chopblock, x, z, back, house);
    let [x, z] = l.at(h.u * 0.4, l.yard.v + 3.0);
    let yaw = r.range(-PI, PI);
    fix(buildings, FixtureKind::Chickens, x, z, yaw, house);
    let sign = if h.u == 0.0 { 1.0 } else { h.u.signum() };
    let side_u = h.u + sign * (h.hu + 4.0);
    let along = l.uz.atan2(l.ux);
    let [x, z] = l.at(side_u, h.v);
    fix(buildings, FixtureKind::Garden, x, z, along, house);
    if r.chance(0.6) {
        let [x, z] = l.at(side_u, h.v + 4.0);
        fix(buildings, FixtureKind::Washline, x, z, along, house);
    }
    // Haystacks behind the barn.
    for _ in 0..r.int(1, 3) {
        let (a, b) = (r.range(-l.barn.hu, l.barn.hu), r.range(2.5, 4.5));
        let [x, z] = l.at(l.barn.u + a, l.barn.v + l.barn.hv + b);
        props.push(haystack(x, z, site, r));
    }
    farms.push(Farm {
        id,
        house,
        barn,
        stable,
        yard: ensure_ccw(l.poly(&l.yard)),
        paddock: pid,
        fields: vec![],
    });
}

/// Fence posts round a closed polygon, about 2.5 m apart, leaving a gate of
/// `gate` m at (gx, gz).
fn fence_posts(
    poly: &[f64],
    gx: f64,
    gz: f64,
    gate: f64,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
) -> Vec<f64> {
    let n = poly.len() / 2;
    let mut pts = vec![];
    for i in 0..n {
        let j = (i + 1) % n;
        let (ax, az, bx, bz) = (poly[i * 2], poly[i * 2 + 1], poly[j * 2], poly[j * 2 + 1]);
        let l = (bx - ax).hypot(bz - az);
        let m = (l / 2.5).round().max(1.0) as usize;
        for k in 0..m {
            let t = k as f64 / m as f64;
            pts.push(ax + (bx - ax) * t);
            pts.push(az + (bz - az) * t);
        }
    }
    pts.push(pts[0]);
    pts.push(pts[1]);
    // Open the ring at the gate: the posts run from one side of the gate round to the other.
    let c = closest_on_polyline(&pts, gx, gz);
    let m = pts.len() / 2;
    let mut out = vec![];
    for k in 0..m - 1 {
        let i = (c.seg + 1 + k) % (m - 1);
        let (x, z) = (pts[i * 2], pts[i * 2 + 1]);
        if (x - gx).hypot(z - gz) < gate {
            continue;
        }
        out.extend([x, height(x, z), z]);
    }
    out
}

fn haystack(x: f64, z: f64, site: &TownSite, r: &mut Rng) -> TownProp {
    // Set on the lowest ground under its round foot, so its downhill side does not float.
    let rad = r.range(1.5, 2.1);
    let h = r.range(2.4, 3.2);
    TownProp::Haystack {
        x,
        y: seat_height(site.height, x, z, rad, rad, 0.0, 0.1),
        z,
        r: rad,
        h,
        seed: (r.float() * 2f64.powi(31)).floor() as u32,
    }
}

// ---------------------------------------------------------------- helpers

/// The pieces of a street, stroked STREET_CLEAR past its edges, whose bounds
/// overlap `b`. Only pieces that can reach it are stroked: this is asked for
/// every street at every place a farm might stand.
fn street_near(st: &TownStreet, b: Bounds) -> Vec<Poly> {
    let mut line = st.pts.clone();
    if st.closed && line.len() >= 2 {
        line.push(st.pts[0]);
        line.push(st.pts[1]);
    }
    let half = st.width / 2.0 + STREET_CLEAR;
    // (A stroke with round ends keeps within `half` of its line; the rest is rounding.)
    let reach = half + 0.1;
    let mut out: Vec<Poly> = pieces(&line)
        .filter(|piece| {
            let [x0, z0, x1, z1] = poly_bounds(piece);
            overlap([x0 - reach, z0 - reach, x1 + reach, z1 + reach], b)
        })
        .flat_map(|piece| stroke_piece(piece, half))
        .collect();
    out.retain(|p| overlap(poly_bounds(p), b));
    out
}

/// A polyline in short pieces, each running a point into the next.
fn pieces(line: &Poly) -> impl Iterator<Item = &[f64]> {
    (0..line.len().saturating_sub(3))
        .step_by(16)
        .map(|k| &line[k..(k + 18).min(line.len())])
}

fn stroke_piece(piece: &[f64], half: f64) -> Vec<Poly> {
    shapes_to_polys(&stroke_polylines(
        &[piece.to_vec()],
        half,
        Join::Round,
        Cap::Round,
    ))
}

/// Polylines stroked in short pieces (each its own polygon, so `near` can
/// pass over most of them).
fn piece_strokes(lines: &[Poly], half: f64) -> Vec<Poly> {
    lines
        .iter()
        .flat_map(pieces)
        .flat_map(|piece| stroke_piece(piece, half))
        .collect()
}

fn overlap(a: Bounds, b: Bounds) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}

/// The polygons whose bounds overlap `b`.
fn near(polys: &[Poly], bounds: &[Bounds], b: Bounds) -> Vec<Poly> {
    polys
        .iter()
        .zip(bounds)
        .filter(|(_, q)| overlap(**q, b))
        .map(|(p, _)| p.clone())
        .collect()
}

/// Water within `reach` m of the polygon's middle.
fn water_near(p: &[f64], wet: &dyn Fn(f64, f64) -> bool, reach: f64) -> bool {
    let [x, z] = poly_centroid(p);
    (0..6).any(|a| {
        let t = a as f64 * PI / 3.0;
        wet(x + t.cos() * reach, z + t.sin() * reach)
    })
}

/// Too steep to plough (left as meadow): the ground rises more than 1 in 5
/// across the strip.
fn steep(p: &[f64], height: &(dyn Fn(f64, f64) -> f64 + Sync)) -> bool {
    let [cx, cz] = poly_centroid(p);
    let hc = height(cx, cz);
    p.chunks_exact(2).any(|q| {
        let d = (q[0] - cx).hypot(q[1] - cz);
        d > 1.0 && (height(q[0], q[1]) - hc).abs() / d > 0.2
    })
}

/// A seeded point inside the polygon, at least `margin` m from its edge.
fn inside_point(p: &[f64], r: &mut Rng, margin: f64) -> Option<[f64; 2]> {
    let [x0, z0, x1, z1] = poly_bounds(p);
    let n = p.len() / 2;
    for _ in 0..24 {
        let (x, z) = (r.range(x0, x1), r.range(z0, z1));
        if !point_in_poly(p, x, z) {
            continue;
        }
        let ok = (0..n).all(|i| {
            let j = (i + 1) % n;
            let (ax, az) = (p[i * 2], p[i * 2 + 1]);
            let (dx, dz) = (p[j * 2] - ax, p[j * 2 + 1] - az);
            let l2 = dx * dx + dz * dz;
            let l2 = if l2 == 0.0 { 1.0 } else { l2 };
            let t = (((x - ax) * dx + (z - az) * dz) / l2).clamp(0.0, 1.0);
            (ax + dx * t - x).hypot(az + dz * t - z) >= margin
        });
        if ok {
            return Some([x, z]);
        }
    }
    None
}

// ---------------------------------------------------------------- props as meshes

/// Weathered fence wood, from silver to brown.
const WOODS: [Rgb; 3] = [[150, 136, 120], [128, 108, 88], [112, 96, 82]];
/// Hay, sun-bleached to fresh.
const HAYS: [Rgb; 3] = [[255, 238, 176], [246, 226, 160], [255, 246, 196]];
/// Rails only join posts nearer than this (the gate is a wider gap).
pub(crate) const RAIL_SPAN: f64 = 4.0;

/// A prop as a mesh relative to `origin`: post-and-rail fences round the
/// paddocks, stacks of hay. `detail` false gives the far version (every
/// other post, one rail; a coarser stack).
pub fn prop_mesh(p: &TownProp, origin: V3, detail: bool) -> BuildingMesh {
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
        dress: false,
        open: false,
    };
    match p {
        TownProp::Fence { posts, seed } => {
            let c = *Rng::new(*seed).pick(&WOODS);
            fence(&mut o, posts, c, detail);
        }
        TownProp::Haystack {
            x,
            y,
            z,
            r,
            h,
            seed,
        } => {
            let c = *Rng::new(*seed).pick(&HAYS);
            haystack_mesh(&mut o, [*x, *y, *z], *r, *h, *seed, c, detail);
        }
    }
    o.m
}

fn fence(o: &mut Out, posts: &[f64], c: Rgb, detail: bool) {
    let n = posts.len() / 3;
    let w = 0.07;
    for i in 0..n {
        if !detail && i % 2 == 1 && i != n - 1 {
            continue;
        }
        let (x, y, z) = (posts[i * 3], posts[i * 3 + 1], posts[i * 3 + 2]);
        o.cube(
            x - w,
            x + w,
            y - 0.3,
            y + 1.25,
            z - w,
            z + w,
            BuildingMat::Oak,
            c,
            false,
        );
    }
    for i in 0..n.saturating_sub(1) {
        let (a, b) = (i * 3, i * 3 + 3);
        if (posts[b] - posts[a]).hypot(posts[b + 2] - posts[a + 2]) > RAIL_SPAN {
            continue;
        }
        let hs: &[f64] = if detail { &[0.5, 1.02] } else { &[0.8] };
        for &h in hs {
            rail(
                o,
                [posts[a], posts[a + 1] + h, posts[a + 2]],
                [posts[b], posts[b + 1] + h, posts[b + 2]],
                c,
            );
        }
    }
}

/// A rail (8 by 12 cm) from one post to the next: its four long faces.
fn rail(o: &mut Out, a: V3, b: V3, c: Rgb) {
    let l = flat::dist(b, a);
    let l = if l == 0.0 { 1.0 } else { l };
    let (nx, nz) = (-(b[2] - a[2]) / l, (b[0] - a[0]) / l);
    let (s, t) = (0.04, 0.06);
    let p = |e: bool, side: f64, up: f64| {
        let q = if e { b } else { a };
        [q[0] + nx * s * side, q[1] + up * t, q[2] + nz * s * side]
    };
    let uv = [[0.0, 0.0], [l, 0.0], [l, 0.12], [0.0, 0.12]];
    let m = BuildingMat::Oak;
    o.quad(
        [
            p(false, 1.0, -1.0),
            p(true, 1.0, -1.0),
            p(true, 1.0, 1.0),
            p(false, 1.0, 1.0),
        ],
        [nx, 0.0, nz],
        uv,
        m,
        c,
    );
    o.quad(
        [
            p(false, -1.0, -1.0),
            p(true, -1.0, -1.0),
            p(true, -1.0, 1.0),
            p(false, -1.0, 1.0),
        ],
        [-nx, 0.0, -nz],
        uv,
        m,
        c,
    );
    o.quad(
        [
            p(false, -1.0, 1.0),
            p(true, -1.0, 1.0),
            p(true, 1.0, 1.0),
            p(false, 1.0, 1.0),
        ],
        [0.0, 1.0, 0.0],
        uv,
        m,
        c,
    );
    o.quad(
        [
            p(false, -1.0, -1.0),
            p(true, -1.0, -1.0),
            p(true, 1.0, -1.0),
            p(false, 1.0, -1.0),
        ],
        [0.0, -1.0, 0.0],
        uv,
        m,
        c,
    );
}

/// A round stack built up by hand round a pole: hay spilled about its foot,
/// sides a third of the way up, then a dome with the pole's end standing out.
/// No two sides of it are alike. It is lit as one round thing: with a face
/// for every ring the lowest, which leans out, was a dark band round the foot.
fn haystack_mesh(o: &mut Out, at: V3, rr: f64, hh: f64, seed: u32, c: Rgb, detail: bool) {
    let (seg, bands) = if detail { (16, 6) } else { (8, 2) };
    let lumps = Noise::new(seed);
    // The profile from the foot (a little in the ground) to the top: (radius, height).
    let mut prof: Vec<(f64, f64)> =
        vec![(rr * 1.24, -0.2), (rr * 1.06, hh * 0.09), (rr, hh * 0.35)];
    for i in 1..=bands {
        let t = (i as f64 / bands as f64) * (PI / 2.0);
        prof.push((rr * t.cos(), hh * 0.35 + hh * 0.65 * t.sin()));
    }
    let last = prof.len() - 1;
    let ring = |i: usize, k: usize| -> V3 {
        let (r, h) = prof[i];
        let a = (k % seg) as f64 / seg as f64 * PI * 2.0;
        // Most uneven where it was spilled. It changes slowly up the side, or
        // the foot would lean out under a lump.
        let much = if i < 2 { 0.1 } else { 0.07 };
        let r = r * (1.0 + much * lumps.n2(a.cos() * 1.7 + h * 0.1, a.sin() * 1.7 - h * 0.1));
        [at[0] + a.cos() * r, at[1] + h, at[2] + a.sin() * r]
    };
    // Across the ring and up the side, from the points beside this one.
    let normal = |i: usize, k: usize| -> V3 {
        if i == last {
            return [0.0, 1.0, 0.0];
        }
        let round = sub(ring(i, k + 1), ring(i, k + seg - 1));
        let up = sub(ring(i + 1, k), ring(i.saturating_sub(1), k));
        normalise(cross(up, round))
    };
    let m = BuildingMat::Thatch;
    let wide = rr * PI * 2.0 / seg as f64;
    let mut up = 0.0;
    for i in 0..last {
        let (a, b) = (prof[i], prof[i + 1]);
        let next = up + (b.0 - a.0).hypot(b.1 - a.1);
        for k in 0..seg {
            let (s0, s1) = (wide * k as f64, wide * (k + 1) as f64);
            o.quad_smooth(
                [
                    ring(i, k),
                    ring(i, k + 1),
                    ring(i + 1, k + 1),
                    ring(i + 1, k),
                ],
                [
                    normal(i, k),
                    normal(i, k + 1),
                    normal(i + 1, k + 1),
                    normal(i + 1, k),
                ],
                [[s0, up], [s1, up], [s1, next], [s0, next]],
                m,
                c,
            );
        }
        up = next;
    }
    if detail {
        let lean = [lumps.n2(3.1, 0.7) * 0.3, lumps.n2(0.7, 3.1) * 0.3];
        let foot = [at[0], at[1] + hh * 0.8, at[2]];
        let end = [at[0] + lean[0], at[1] + hh + 0.45, at[2] + lean[1]];
        o.tube(
            foot,
            end,
            0.05,
            6,
            0.1,
            seed,
            BuildingMat::Oak,
            WOODS[seed as usize % WOODS.len()],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::geom2::dist_sq_point_seg;
    use crate::settlement::town::{plan_town, TownPlan};

    fn rolling(x: f64, z: f64) -> f64 {
        (x * 0.011).sin() * 3.0 + (z * 0.008).cos() * 2.5
    }

    fn farmed(seed: u32, size: f64) -> TownPlan {
        let mut site = TownSite::new(seed, 0.0, 0.0, size, &rolling);
        site.farmland = true;
        plan_town(&site)
    }

    /// The lowest ring of a stack leaned out and was lit as if it faced the
    /// ground: a hard dark band round its foot.
    #[test]
    fn a_haystack_is_lit_as_one_round_thing() {
        for detail in [true, false] {
            let stack = TownProp::Haystack {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                r: 1.8,
                h: 2.8,
                seed: 7,
            };
            let mesh = prop_mesh(&stack, [0.0; 3], detail);
            let hay = |i: &usize| mesh.position[*i][0].hypot(mesh.position[*i][2]) > 0.4;
            for i in (0..mesh.position.len()).filter(hay) {
                let (p, n) = (mesh.position[i], mesh.normal[i]);
                assert!(n[1] > -0.05, "{p:?} faces down: {n:?}");
                assert!(p[0] * n[0] + p[2] * n[2] > 0.0, "{p:?} faces in: {n:?}");
                for j in (0..i).filter(|&j| mesh.position[j] == p) {
                    assert_eq!(mesh.normal[j], n, "a hard edge at {p:?}");
                }
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn farms_have_their_buildings_paddock_and_fields() {
        for (seed, size) in [(3, 2.0), (11, 3.0)] {
            let plan = farmed(seed, size);
            let land = &plan.farmland;
            assert!(land.farms.len() >= 2, "{} farms", land.farms.len());
            assert!(land.fields.len() > 20 * land.farms.len() / 3);
            for f in &land.farms {
                assert_eq!(plan.buildings[f.house].kind, BuildingKind::Farmhouse);
                assert_eq!(plan.buildings[f.barn].kind, BuildingKind::Barn);
                assert_eq!(plan.buildings[f.stable].kind, BuildingKind::Stable);
                assert_eq!(land.paddocks[f.paddock].farm, f.id);
                assert!(!f.fields.is_empty());
                assert!(plan
                    .fixtures
                    .iter()
                    .any(|x| x.kind == FixtureKind::Paddock && x.building == Some(f.house)));
            }
            // Fields keep off the roads, the buildings and each other.
            for f in land.fields.iter().filter(|f| f.paddock.is_none()) {
                let [x, z] = poly_centroid(&f.poly);
                for b in &plan.buildings {
                    assert!(!point_in_poly(&b.poly, x, z), "a field under a building");
                }
                for st in plan.streets.iter().filter(|s| s.kind == StreetKind::Road) {
                    for k in (2..st.pts.len()).step_by(2) {
                        let d = dist_sq_point_seg(
                            x,
                            z,
                            st.pts[k - 2],
                            st.pts[k - 1],
                            st.pts[k],
                            st.pts[k + 1],
                        )
                        .sqrt();
                        assert!(d > st.width / 2.0, "a field's middle on a road");
                    }
                }
            }
            for (i, a) in land.fields.iter().enumerate() {
                let [x, z] = poly_centroid(&a.poly);
                for b in land.fields.iter().skip(i + 1) {
                    assert!(!point_in_poly(&b.poly, x, z), "two fields overlap");
                }
            }
            // The props mesh soundly, the far ones lighter.
            for p in &land.props {
                let (n, f) = (prop_mesh(p, [0.0; 3], true), prop_mesh(p, [0.0; 3], false));
                assert!(n.triangle_count() > 0 && f.triangle_count() <= n.triangle_count());
                assert!(n.position.iter().flatten().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn reach_and_farms_grow_with_the_town() {
        assert!(farmland_reach(140.0) > farmland_reach(45.0));
        assert!(farmland_reach(1000.0) <= 420.0);
        assert_eq!(farm_count(0), 2);
        assert_eq!(farm_count(10_000), 12);
    }
}
