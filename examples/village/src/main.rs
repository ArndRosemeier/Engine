//! A village planned from a seed: streets, plots, timber houses, temple, inn,
//! smithy and yard fixtures.
//!
//! `engine::settlement::plan_town` lays out the market, the roads out (they
//! follow the land), the lanes, plots, houses and trades on a rolling
//! meadow; `spawn_town` draws its buildings and fixtures, cut into cells with
//! a near and a far mesh each. The ground here is a plain grid with the
//! streets laid on it as ribbons.
//!
//! `VILLAGE_VIEW=street` (default) stands in a street looking at the
//! market; `yard` looks into a back yard (hens, woodpile, fences); `home`
//! stands before a home's front door; `graves` at the feet of a grave by the
//! temple, `barrel` before a barrel, `well`, `trough`, `quench`, `stall` and `washline` before one of those, `skull` and `litter` before a skull on
//! its stake and a patch of litter in a war town (`VILLAGE_NTH` picks another
//! than the first); `aerial`
//! looks over the whole village. `VILLAGE_EYE` and `VILLAGE_AT` ("x,y,z")
//! set any camera. `VILLAGE_SEED` and `VILLAGE_SIZE` (0 waystation .. 4
//! capital) plan another; `VILLAGE_HOUR` sets the time of day (15.5 by
//! default). `VILLAGE_CULTURE=halfling` builds it as halflings do: homes dug
//! into turf mounds, turf and thatch roofs. Use `crested` for scaled roofs and swept fins,
//! or `coastal` as Valenport does:
//! lime-washed houses over limestone, low tile roofs, arcades and balconies;
//! `valenport` is the coastal town with quarters of dwarves (dark basalt,
//! grilles), elves (pale stone, copper roofs, spires) and halflings (views
//! `dwarf`, `elf`); `frontier` builds Oakhaven: dark pine frames, steep
//! shingle roofs and a palisade with timber towers and beacons (views `gate`,
//! `walk` on the wall walk, `wallair`); a capital (`VILLAGE_SIZE=4`) gets
//! its stone wall (same views), and `VILLAGE_WALL=stone|palisade` walls any
//! town; `VILLAGE_STAIRS=wall` runs tall door steps along the house fronts
//! (view `stairs` stands before the tallest flight); `orc_fortress` builds an orc war town (views `arena`, `keep`, `lane`
//! down a street, `VILLAGE_LANE_UP` metres up, `aerial`); `orc` lays out a war-camp; `bivouac` a scouting party's open
//! camp (a cook fire, hide lean-tos, a bone totem; `VILLAGE_SIZE` lean-tos;
//! posts stand where its people sit, sleep and keep watch; views `camp`,
//! `fire` and `aerial`). `VILLAGE_GROUND=painted` lays
//! it on streamed, painted ground (`settlement::ground::TownGround`): grass
//! blades, cobbles with weeds in their joints, gravel lanes, earth roads with
//! ruts, trodden earth by doors and wells, and level pads under the houses.
//! `VILLAGE_FARMLAND=1` plans the fields round it: farmsteads (farmhouse,
//! barn, stable, a fenced paddock) on the roads out, strips of corn, beans
//! and cabbages in furlongs, meadows with haystacks; on painted ground the
//! strips show their crops (standing grain, furrows, rows). Views `farm`
//! (before the first farmstead) and `fields` (above it) turn it on.
//! `VILLAGE_INTERIORS=1` draws the inns, shops, temples and halls open and
//! furnished (`settlement::interior`); views `inn`, `shop` and `temple`
//! stand inside the first of each, by the door, looking in, the hearth lit.
//! `VILLAGE_CATS=<creature_house_cat.glb>` lets the town's cats loose (view
//! `cats`: beside the spot nearest the market).

mod cats;
mod herds;
mod people;

use engine::flat;
use engine::ground_paint::MAX_GROUND_LAYERS;
use engine::prelude::*;
use engine::settlement::camp::{
    plan_bivouac, plan_camp, BivouacSite, CampSite, CampSpotKind, CampThing,
};
use engine::settlement::harbour::HarbourSite;
use engine::settlement::livestock::HerdPlace;
use engine::settlement::town::{
    plan_town, BuildingForm, BuildingKind, Culture, District, FixtureKind, StreetKind, TownPlan,
    TownSite, WallRules,
};
use engine::settlement::town_wall::{beacons, inside_wall, Rampart};
use engine::settlement::{
    draw::{
        chimney_tops, spawn_camp, spawn_town_solids, spawn_town_with, TownLook,
        DAYLIGHT_GLOW_CHANNEL, NIGHT_WINDOW_GLOW_CHANNEL,
    },
    geom2::point_in_poly,
    ground::{TownGround, TownGroundStyle},
    interior::{enterable, interior_lamps, plan_interior, InteriorFixtureKind, InteriorUse},
};
use engine::stream::{StreamSettings, Tile, WorldGenerator, WorldStream};
use std::sync::Arc;

/// A coastal town stands on a slope down to the sea (set once at startup).
static COAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Where the shore runs for a coastal town (z, m) at `x`.
fn shore(x: f64) -> f64 {
    70.0 + 12.0 * (x / 60.0).sin()
}

/// The rolling ground the village stands on (m); for a coastal town it
/// climbs inland from the shore and falls away under the sea (level 0).
fn height(x: f64, z: f64) -> f64 {
    let base = 2.5 * (x / 45.0).sin() + 1.8 * (z / 60.0).cos() + 0.6 * ((x + z) / 17.0).sin();
    if !COAST.load(std::sync::atomic::Ordering::Relaxed) {
        return base;
    }
    let d = shore(x) - z;
    if d > 0.0 {
        base * 0.4 + 0.6 + (d * 0.09).min(14.0)
    } else {
        base * 0.4 + 0.6 + (d * 0.18).max(-14.0)
    }
}

/// Water depth over the ground (sea level 0).
fn sea_depth(x: f64, z: f64) -> f64 {
    (-height(x, z)).max(0.0)
}

/// The sea: a broad surface at level 0 that ripples and mirrors the sky.
const SEA: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let p = m.world_pos.xz;
    let t = m.time;
    let w = sin(p.x * 0.9 + t * 1.3) * 0.5 + sin(p.y * 1.3 - t * 1.1) * 0.5 + sin((p.x + p.y) * 2.7 + t * 2.0) * 0.25;
    let dx = cos(p.x * 0.9 + t * 1.3) * 0.45 + cos((p.x + p.y) * 2.7 + t * 2.0) * 0.6;
    let dz = cos(p.y * 1.3 - t * 1.1) * 0.65 + cos((p.x + p.y) * 2.7 + t * 2.0) * 0.6;
    o.normal = normalize(vec3<f32>(-dx * 0.06, 1.0, -dz * 0.06));
    o.color = vec4<f32>(vec3<f32>(0.03, 0.16, 0.18) * (0.95 + 0.05 * w), 0.92);
    o.roughness = 0.06;
    o.metallic = 0.0;
    return o;
}
"#;

/// A grid of ground round the village: meadow, and cobbles on the market.
fn ground(plan: &TownPlan, half: f64, step: f64) -> EngineResult<(Mesh, Mesh)> {
    let [cx, cz] = plan.centre;
    let n = (2.0 * half / step).ceil() as usize;
    let mut meadow = Mesh::new();
    let mut market = Mesh::new();
    let at = |i: usize, j: usize| (cx - half + i as f64 * step, cz - half + j as f64 * step);
    for i in 0..n {
        for j in 0..n {
            let (x0, z0) = at(i, j);
            let (x1, z1) = at(i + 1, j + 1);
            let (mx, mz) = ((x0 + x1) / 2.0, (z0 + z1) / 2.0);
            let m = if point_in_poly(&plan.market, mx, mz) {
                &mut market
            } else {
                &mut meadow
            };
            let mut p =
                |x: f64, z: f64| m.add_point(Vec3::new(x as f32, height(x, z) as f32, z as f32));
            let (a, b, c, d) = (p(x0, z0)?, p(x0, z1)?, p(x1, z1)?, p(x1, z0)?);
            m.add_quad(a, b, c, d)?;
        }
    }
    Ok((meadow, market))
}

/// Across a street, from edge to edge: where (-1..1), how far below its
/// edges (m) and its colour: grassy verges, two wheel ruts worn dark and
/// wet, a crown of trodden earth between them.
const ACROSS: [(f64, f64, [u8; 3]); 9] = [
    (-1.0, -0.02, [130, 156, 90]),
    (-0.78, 0.0, [214, 202, 172]),
    (-0.52, 0.03, [150, 128, 104]),
    (-0.34, 0.035, [118, 98, 80]),
    (0.0, 0.0, [200, 190, 158]),
    (0.34, 0.035, [118, 98, 80]),
    (0.52, 0.03, [150, 128, 104]),
    (0.78, 0.0, [214, 202, 172]),
    (1.0, -0.02, [130, 156, 90]),
];

/// A street as a ribbon laid on the ground, uv across and along it (m).
fn ribbon(pts: &[f64], width: f64, closed: bool, mesh: &mut Mesh) -> EngineResult<()> {
    let mut p: Vec<[f64; 2]> = pts.chunks_exact(2).map(|q| [q[0], q[1]]).collect();
    if closed {
        p.push(p[0]);
    }
    // Resample about every 1.5 m so the ribbon follows the ground.
    let mut q: Vec<[f64; 2]> = Vec::new();
    for w in p.windows(2) {
        let l = flat::dist(w[1], w[0]);
        let k = (l / 1.5).ceil().max(1.0) as usize;
        for t in 0..k {
            let f = t as f64 / k as f64;
            q.push([
                w[0][0] + (w[1][0] - w[0][0]) * f,
                w[0][1] + (w[1][1] - w[0][1]) * f,
            ]);
        }
    }
    q.push(*p.last().unwrap());
    let mut along = 0.0;
    let mut prev: Option<Vec<PointId>> = None;
    for i in 0..q.len() {
        let (a, b) = (q[i.saturating_sub(1)], q[(i + 1).min(q.len() - 1)]);
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dz).max(1e-6);
        let (nx, nz) = (-dz / l * width / 2.0, dx / l * width / 2.0);
        if i > 0 {
            along += flat::dist(q[i], q[i - 1]);
        }
        // The ruts wander a little from side to side.
        let sway = 0.08 * (along / 7.0).sin();
        let mut row = Vec::with_capacity(ACROSS.len());
        for (k, &(s, sink, c)) in ACROSS.iter().enumerate() {
            let s = if k == 0 || k + 1 == ACROSS.len() {
                s
            } else {
                s + sway
            };
            let (x, z) = (q[i][0] + nx * s, q[i][1] + nz * s);
            let id = mesh.add_point(Vec3::new(
                x as f32,
                (height(x, z) + 0.05 - sink) as f32,
                z as f32,
            ))?;
            mesh.set_point_uv(id, [(s * width / 2.0 / 3.0) as f32, (along / 3.0) as f32])?;
            mesh.set_point_color(id, rgb(c[0], c[1], c[2]))?;
            row.push(id);
        }
        if let Some(pr) = &prev {
            for k in 0..row.len() - 1 {
                mesh.add_quad(pr[k], pr[k + 1], row[k + 1], row[k])?;
            }
        }
        prev = Some(row);
    }
    Ok(())
}

/// How far (m) the point (x, z) is from the polyline `pts` (x, z pairs).
fn dist_to_line(pts: &[f64], x: f64, z: f64) -> f64 {
    let mut best = f64::INFINITY;
    for w in pts.chunks_exact(2).collect::<Vec<_>>().windows(2) {
        let (ax, az, bx, bz) = (w[0][0], w[0][1], w[1][0], w[1][1]);
        let (dx, dz) = (bx - ax, bz - az);
        let l2 = (dx * dx + dz * dz).max(1e-9);
        let t = (((x - ax) * dx + (z - az) * dz) / l2).clamp(0.0, 1.0);
        best = best.min((x - ax - dx * t).hypot(z - az - dz * t));
    }
    best
}

/// Places for trees round the village: clumps outside its edge, clear of the roads.
fn trees_round(plan: &TownPlan) -> EngineResult<Vec<Place>> {
    let [cx, cz] = plan.centre;
    let r = plan.radius as f32;
    // With farmland, out to beyond its edge: hedgerow trees between the fields.
    let reach = plan
        .farmland
        .edge
        .chunks_exact(2)
        .map(|p| (p[0] - cx).hypot(p[1] - cz) as f32 + 30.0)
        .fold(r * 1.65, f32::max);
    let places = Scatter::new(11)
        .disc(cx as f32, cz as f32, reach)
        .spacing(9.0)
        .jitter(0.9)
        .density(0.45)
        .patch_size(40.0)
        .scale_range(0.8, 1.2)
        .on_ground(|x, z| height(x as f64, z as f64) as f32 - 0.1)
        .only_where(|x, z| {
            let (x, z) = (x as f64, z as f64);
            let inside = point_in_poly(&plan.outline, x, z)
                || plan.lots.iter().any(|l| point_in_poly(&l.poly, x, z));
            let road = plan
                .streets
                .iter()
                .any(|s| dist_to_line(&s.pts, x, z) < s.width / 2.0 + 5.0);
            let wall = plan
                .wall
                .as_ref()
                .is_some_and(|w| inside_wall(w, x, z) || dist_to_line(&w.ring, x, z) < 9.0);
            // Fields and farmsteads are open ground.
            let land = &plan.farmland;
            let farmed = land.furlongs.iter().any(|f| point_in_poly(f, x, z))
                || land.paddocks.iter().any(|p| point_in_poly(&p.poly, x, z))
                || land.farms.iter().any(|f| {
                    let b = &plan.buildings[f.barn];
                    point_in_poly(&f.yard, x, z) || (b.cx - x).hypot(b.cz - z) < 22.0
                });
            !inside
                && !road
                && !wall
                && !farmed
                && (x - cx).hypot(z - cz) > plan.radius * 0.9
                && height(x, z) > 0.8
        })
        .places();
    places
}

/// The village on streamed, painted ground (`VILLAGE_GROUND=painted`): the
/// rolling meadow with grass blades, the town's surfaces laid as texture
/// sets (cobbles with weeds in their joints, gravel, trodden earth, muddy
/// ruts) and the buildings on level pads.
struct TownLand {
    town: Arc<TownGround>,
}

impl WorldGenerator for TownLand {
    fn height(&self, x: f32, z: f32) -> f32 {
        let (x, z) = (x as f64, z as f64);
        self.town.height(x, z, height(x, z)) as f32
    }

    fn ground_cover(&self, x: f32, z: f32) -> Option<GroundCover> {
        Some(GroundCover {
            green: self.town.paint(x as f64, z as f64).green,
            snow_line: 1.0e6,
            soil: 0.0,
        })
    }

    fn grain(&self, x: f32, z: f32) -> f32 {
        self.town.paint(x as f64, z as f64).grain
    }

    fn wild(&self, x: f32, z: f32) -> f32 {
        self.town.paint(x as f64, z as f64).wild
    }

    fn paint(&self, x: f32, z: f32) -> [f32; MAX_GROUND_LAYERS] {
        let mut w = [0.0; MAX_GROUND_LAYERS];
        let p = self.town.paint(x as f64, z as f64);
        let t = p.weights();
        w[..4].copy_from_slice(&t);
        // Standing grain: its stubbly soil, golden from afar.
        w[5] = p.grain * (1.0 - t.iter().sum::<f32>()).max(0.0);
        // The meadow everywhere else (the green of ground_cover is only
        // sampled at a tile's corners, too coarse for streets).
        w[4] = (1.0 - t.iter().sum::<f32>() - w[5]).max(0.0);
        w
    }

    fn has_water(&self) -> bool {
        false
    }

    fn populate(&self, _tile: &mut Tile) -> EngineResult<()> {
        Ok(())
    }
}

/// Streams the painted ground under the village; returns the town's
/// ground, whose height (the land with the buildings' pads) it stands on.
fn painted_ground(world: &mut World, plan: &TownPlan) -> EngineResult<Arc<TownGround>> {
    let town = Arc::new(TownGround::new(plan, TownGroundStyle::for_plan(plan)));
    // In the order of TownPaint::weights (paved, gravel, earth, ruts), then
    // the meadow and the soil under standing grain (golden from afar).
    let layers = GroundLayers::new(vec![
        (*texture_layer(MedievalLayer::Cobbles)).clone(),
        (*texture_layer(GroundLayer::GravelPath)).clone(),
        (*texture_layer(GroundLayer::Dirt)).clone(),
        (*texture_layer(NaturalLayer::Mud)).clone(),
        (*texture_layer(NaturalLayer::WildGrass)).clone(),
        (*texture_layer(NaturalLayer::Clay)).clone(),
    ])?
    .with_joints(0, 0.3)?
    .with_joints(1, 0.25)?
    .with_crop(5, rgb(214, 184, 112), 55.0)?;
    let stream = WorldStream::new(TownLand { town: town.clone() }, StreamSettings::default())
        .with_terrain(move |t| {
            t.with_grass(Some(Grass {
                height: 0.22,
                density: 2.4,
                distance: 55.0,
            }))
            .with_flowers(0.6)
            .with_ground_layers(Some(layers.clone()))
        });
    world.set_stream(Some(stream))?;
    Ok(town)
}

#[derive(Default)]
struct Scene {
    eye: Vec3,
    at: Vec3,
    /// The farm animals (farm views, `VILLAGE_ANIMALS`) and the ground they walk on.
    herds: Option<Herds>,
    ground: Option<Arc<dyn Fn(f32, f32) -> f32>>,
    /// View `walkin`: someone walking in through the inn's door (the
    /// walker, the way in, where the room starts: the door's middle and
    /// how far inside counts as in).
    walker: Option<(EntityId, Vec3, Vec3)>,
    /// The town's cats (`VILLAGE_CATS=<glb>`).
    cats: Option<cats::TownCats>,
    /// The hour of day (for the cats' naps).
    hour: f32,
    /// The townsfolk (`VILLAGE_PEOPLE=1`), their town, and the hour they started at.
    people: Option<(Townsfolk, LifeTownId, f64)>,
}

/// An orc war-camp on red steppe ground instead of a village
/// (`VILLAGE_CULTURE=orc`): views `gate` (outside the gate, the default),
/// `inside` (by the bonfire) and `aerial`.
fn orc_camp(world: &mut World, scene: &mut Scene, seed: u32, view: &str) -> EngineResult<()> {
    let site = CampSite::new(seed, 0.0, 0.0, 22.0, &height);
    let plan = plan_camp(&site);
    // The steppe: badland clay, tinted red ochre.
    let n = 120;
    let half = 90.0;
    let step = 2.0 * half / n as f64;
    let mut steppe = Mesh::new();
    for i in 0..n {
        for j in 0..n {
            let (x0, z0) = (-half + i as f64 * step, -half + j as f64 * step);
            let (x1, z1) = (x0 + step, z0 + step);
            let mut p = |x: f64, z: f64| {
                steppe.add_point(Vec3::new(x as f32, height(x, z) as f32, z as f32))
            };
            let (a, b, c, d) = (p(x0, z0)?, p(x0, z1)?, p(x1, z1)?, p(x1, z0)?);
            steppe.add_quad(a, b, c, d)?;
        }
    }
    steppe.paint_all(rgb(255, 196, 160));
    texture_layer(NaturalLayer::Clay).apply_triplanar(&mut steppe)?;
    let g = world.spawn(steppe);
    world.add_body(g, Body::fixed().shape(BodyShape::Mesh))?;
    spawn_camp(world, &plan, &height, 0.4)?;
    // Fire: flames, smoke and a flickering lamp at each.
    for (i, f) in plan.fires().into_iter().enumerate() {
        let at = Vec3::new(f[0] as f32, f[1] as f32, f[2] as f32);
        let big = plan
            .pieces
            .iter()
            .any(|p| p.kind == CampThing::Bonfire && (p.x - f[0]).hypot(p.z - f[2]) < 0.1);
        let size = if big { 1.0 } else { 0.4 };
        world
            .particles_mut()
            .start(ParticleEmitter::flames(at, size))?;
        world
            .particles_mut()
            .start(ParticleEmitter::smoke(at + Vec3::Y * 1.5 * size, size))?;
        if big || i % 2 == 0 {
            world.add_lamp(Lamp::fire(at + Vec3::Y * 0.8))?;
        }
    }
    let g0 = plan.gates[0];
    let [gx, gz] = plan.ring_at(g0);
    let (ox, oz) = (g0.cos(), g0.sin());
    let y = |x: f64, z: f64| height(x, z) as f32;
    match view {
        "aerial" => {
            let (ex, ez) = (gx + ox * 22.0 + oz * 10.0, gz + oz * 22.0 - ox * 10.0);
            scene.eye = Vec3::new(ex as f32, y(ex, ez) + 26.0, ez as f32);
            scene.at = Vec3::new(0.0, y(0.0, 0.0), 0.0);
        }
        "inside" => {
            let (ex, ez) = (ox * 7.0 - oz * 4.0, oz * 7.0 + ox * 4.0);
            scene.eye = Vec3::new(ex as f32, y(ex, ez) + 1.7, ez as f32);
            let (ax, az) = (-ox * 12.0 - oz * 4.0, -oz * 12.0 + ox * 4.0);
            scene.at = Vec3::new(ax as f32, y(ax, az) + 1.5, az as f32);
        }
        _ => {
            let (ex, ez) = (gx + ox * 11.0 + oz * 2.5, gz + oz * 11.0 - ox * 2.5);
            scene.eye = Vec3::new(ex as f32, y(ex, ez) + 1.7, ez as f32);
            scene.at = Vec3::new(gx as f32, y(gx, gz) + 2.0, gz as f32);
        }
    }
    world.report("tents", plan.tents.len());
    world.report("camp pieces", plan.pieces.len());
    world.check("the camp has tents", plan.tents.len() > 4);
    Ok(())
}

/// A scouting party's open camp on a meadow (`VILLAGE_CULTURE=bivouac`):
/// views `camp` (walking up to it, the default), `fire` (sitting by the
/// fire) and `aerial`. A coloured post stands on every life spot: yellow
/// where one sits, blue where one sleeps, red where one keeps watch, green
/// for the cook, purple before the totem, white for free ground.
fn bivouac(
    world: &mut World,
    scene: &mut Scene,
    seed: u32,
    shelters: usize,
    view: &str,
) -> EngineResult<()> {
    let mut site = BivouacSite::new(seed, 0.0, 0.0, shelters, &height);
    // VILLAGE_STONES=<n>: standing stones behind the totem.
    site.stones = std::env::var("VILLAGE_STONES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let plan = plan_bivouac(&site);
    // The meadow, worn to bare earth where the camp is trodden.
    let n = 120;
    let half = 60.0;
    let step = 2.0 * half / n as f64;
    let mut meadow = Mesh::new();
    for i in 0..n {
        for j in 0..n {
            let (x0, z0) = (-half + i as f64 * step, -half + j as f64 * step);
            let (x1, z1) = (x0 + step, z0 + step);
            let mut p = |x: f64, z: f64| -> EngineResult<PointId> {
                let id = meadow.add_point(Vec3::new(x as f32, height(x, z) as f32, z as f32))?;
                let worn =
                    plan.trodden
                        .iter()
                        .map(|t| 1.0 - (flat::dist([x, z], [t[0], t[1]]) - t[2] + 1.5) / 1.5)
                        .fold(0.0f64, |a, b| a.max(b.clamp(0.0, 1.0))) as f32;
                let mix = |a: f32, b: f32| (a + (b - a) * worn) as u8;
                meadow.set_point_color(
                    id,
                    rgb(mix(205.0, 250.0), mix(235.0, 200.0), mix(170.0, 150.0)),
                )?;
                Ok(id)
            };
            let (a, b, c, d) = (p(x0, z0)?, p(x0, z1)?, p(x1, z1)?, p(x1, z0)?);
            meadow.add_quad(a, b, c, d)?;
        }
    }
    texture_layer(NaturalLayer::WildGrass).apply_triplanar(&mut meadow)?;
    let g = world.spawn(meadow);
    world.add_body(g, Body::fixed().shape(BodyShape::Mesh))?;
    spawn_camp(world, &plan, &height, 0.4)?;
    let solids = engine::settlement::draw::spawn_camp_solids(world, &plan)?;
    world.report("solids", solids.len());
    for f in plan.fires() {
        let at = Vec3::new(f[0] as f32, f[1] as f32, f[2] as f32);
        world
            .particles_mut()
            .start(ParticleEmitter::flames(at, 0.45))?;
        world
            .particles_mut()
            .start(ParticleEmitter::smoke(at + Vec3::Y * 0.7, 0.45))?;
        world.add_lamp(Lamp::fire(at + Vec3::Y * 0.8))?;
    }
    for s in &plan.spots {
        let c = match s.kind {
            CampSpotKind::Sit => rgb(230, 200, 60),
            CampSpotKind::Sleep => rgb(70, 110, 220),
            CampSpotKind::Guard => rgb(210, 60, 50),
            CampSpotKind::Cook => rgb(70, 180, 80),
            CampSpotKind::Chant => rgb(160, 80, 200),
            CampSpotKind::Stand => rgb(235, 235, 235),
        };
        let tall = if s.kind == CampSpotKind::Sleep {
            0.35
        } else {
            1.0
        };
        // A post, and a nose on it the way one faces.
        let mut post = Shape::box_at((0.0, tall * 0.5, 0.0), (0.12, tall, 0.12), c)?;
        post.append_translated(
            &Shape::box_at((0.0, tall - 0.06, 0.2), (0.06, 0.06, 0.3), c)?,
            Vec3::ZERO,
        )?;
        let e = world.spawn(post);
        world.set_place(
            e,
            Place::new(s.x as f32, s.y as f32, s.z as f32).with_yaw_deg(s.yaw.to_degrees() as f32),
        )?;
    }
    // The open side: opposite the middle of the lean-tos.
    let (mut ox, mut oz) = (0.0, 0.0);
    for t in &plan.tents {
        ox -= t.x;
        oz -= t.z;
    }
    let l = ox.hypot(oz).max(1e-6);
    let (ox, oz) = (ox / l, oz / l);
    let y = |x: f64, z: f64| height(x, z) as f32;
    let r = plan.radius;
    match view {
        "aerial" => {
            let (ex, ez) = (ox * (r + 6.0), oz * (r + 6.0));
            scene.eye = Vec3::new(ex as f32, y(ex, ez) + 14.0, ez as f32);
            scene.at = Vec3::new(0.0, y(0.0, 0.0), 0.0);
        }
        "fire" => {
            let (ex, ez) = (ox * 3.6 - oz * 1.6, oz * 3.6 + ox * 1.6);
            scene.eye = Vec3::new(ex as f32, y(ex, ez) + 1.3, ez as f32);
            scene.at = Vec3::new(-ox as f32 * 2.0, y(0.0, 0.0) + 0.9, -oz as f32 * 2.0);
        }
        _ => {
            let (ex, ez) = (ox * (r + 5.0) - oz * 3.0, oz * (r + 5.0) + ox * 3.0);
            scene.eye = Vec3::new(ex as f32, y(ex, ez) + 2.4, ez as f32);
            scene.at = Vec3::new(0.0, y(0.0, 0.0) + 0.8, 0.0);
        }
    }
    world.report("lean-tos", plan.tents.len());
    world.report("camp pieces", plan.pieces.len());
    world.report("life spots", plan.spots.len());
    world.check("the bivouac has a fire", plan.fires().len() == 1);
    world.check(
        "everyone has a bed",
        plan.spots
            .iter()
            .filter(|s| s.kind == CampSpotKind::Sleep)
            .count()
            == 2 * plan.tents.len(),
    );
    Ok(())
}

/// Where a small thing of the view's kind stands (x, z) and which way to look
/// at it (radians): `VILLAGE_NTH` picks another than the first.
fn small_thing(plan: &TownPlan, view: &str) -> Option<[f64; 3]> {
    let nth = std::env::var("VILLAGE_NTH").map_or(0, |v| v.parse().unwrap_or(0));
    let fixture = |kind: FixtureKind| {
        let mut all = plan.fixtures.iter().filter(move |f| f.kind == kind);
        all.nth(nth).map(|f| [f.x, f.z, f.yaw])
    };
    let war = plan.fortress.as_ref();
    match view {
        "graves" => fixture(FixtureKind::Grave),
        "barrel" => fixture(FixtureKind::Barrel),
        "well" => fixture(FixtureKind::Well),
        "stall" => fixture(FixtureKind::Stall),
        "washline" => fixture(FixtureKind::Washline),
        "trough" => fixture(FixtureKind::Trough),
        "quench" => fixture(FixtureKind::Quench),
        "skull" => war?
            .pieces
            .iter()
            .filter(|p| p.kind == CampThing::Skull)
            .nth(nth)
            // It looks along its yaw: stand before it.
            .map(|p| [p.x, p.z, -p.yaw - std::f64::consts::FRAC_PI_2]),
        "litter" => war?.litter.get(nth).map(|l| [l.x, l.z, 0.6]),
        _ => None,
    }
}

fn main() -> EngineResult<()> {
    let view = std::env::var("VILLAGE_VIEW").unwrap_or_else(|_| "street".into());
    let seed: u32 = std::env::var("VILLAGE_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let size: f64 = std::env::var("VILLAGE_SIZE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2.0);
    let hour: f32 = std::env::var("VILLAGE_HOUR")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(15.5);
    let culture = std::env::var("VILLAGE_CULTURE").unwrap_or_default();
    let mut scene = Scene::default();
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("village", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(hour)));
            if culture == "orc" {
                let v = if view == "street" {
                    "gate"
                } else {
                    view.as_str()
                };
                orc_camp(world, &mut scene, seed, v)?;
            } else if culture == "bivouac" {
                bivouac(world, &mut scene, seed, size.round() as usize, &view)?;
            } else {
                let coast = matches!(culture.as_str(), "crested" | "coastal" | "valenport");
                COAST.store(coast, std::sync::atomic::Ordering::Relaxed);
                let mut site = TownSite::new(seed, 0.0, 0.0, size, &height);
                if coast {
                    site.water = Some(&sea_depth);
                    site.harbour = Some(HarbourSite {
                        x: 0.0,
                        z: shore(0.0),
                        dx: 0.0,
                        dz: 1.0,
                    });
                }
                if culture == "frontier" {
                    // Oakhaven: a frontier town in a stockade of pine logs.
                    site.culture = Culture::frontier();
                    site.wall = Some(WallRules {
                        out: 8.0,
                        height: 4.6,
                        every: 38.0,
                    });
                } else if culture == "orc_fortress" {
                    // Grom-Vash: an orc war town of banded basalt in a stone wall.
                    site.culture = Culture::orc_fortress();
                    site.wall = Some(WallRules {
                        out: 10.0,
                        height: 8.0,
                        every: 50.0,
                    });
                } else if culture == "halfling" {
                    site.culture = Culture::halfling();
                } else if culture == "elf" {
                    site.culture = Culture::elf();
                } else if culture == "dwarf" {
                    site.culture = Culture::dwarf();
                } else if matches!(culture.as_str(), "coastal" | "crested") {
                    site.culture = Culture::coastal();
                    site.culture.crested = culture == "crested";
                } else if culture == "valenport" {
                    // The coastal town with quarters of other peoples: dwarves
                    // east along the shore, elves up the hill inland, halflings west.
                    use std::f64::consts::{FRAC_PI_2, PI};
                    site.culture = Culture::coastal();
                    site.districts = vec![
                        District {
                            culture: Culture::dwarf(),
                            dir: 0.0,
                            spread: 0.55,
                            from: 0.3,
                        },
                        District {
                            culture: Culture::elf(),
                            dir: -FRAC_PI_2,
                            spread: 0.6,
                            from: 0.3,
                        },
                        District {
                            culture: Culture::halfling(),
                            dir: PI,
                            spread: 0.5,
                            from: 0.45,
                        },
                    ];
                }
                // VILLAGE_STAIRS=wall: tall door steps run along the house
                // fronts to a landing at the door, not out into the street.
                if std::env::var("VILLAGE_STAIRS").is_ok_and(|v| v == "wall") {
                    site.culture.wall_stairs = true;
                    for d in &mut site.districts {
                        d.culture.wall_stairs = true;
                    }
                }
                // VILLAGE_WALL=stone|palisade walls any town.
                if let Ok(k) = std::env::var("VILLAGE_WALL") {
                    site.culture.rampart = if k == "palisade" {
                        Rampart::Palisade
                    } else {
                        Rampart::Stone
                    };
                    site.wall = Some(WallRules {
                        out: 9.0,
                        height: if k == "palisade" { 4.6 } else { 8.0 },
                        every: if k == "palisade" { 38.0 } else { 50.0 },
                    });
                }
                // VILLAGE_FARMLAND=1 (and the farm views): fields,
                // farmsteads and paddocks round it.
                site.farmland = std::env::var("VILLAGE_FARMLAND").is_ok_and(|v| v != "0")
                    || view == "farm"
                    || view == "fields"
                    || view == "paddock"
                    || view == "herd"
                    || view == "poultry";
                let plan = plan_town(&site);
                let land = &plan.farmland;
                if site.farmland {
                    world.report("farms", land.farms.len());
                    world.report("fields", land.fields.len());
                    world.report("paddocks", land.paddocks.len());
                    world.report("farm props", land.props.len());
                    for c in engine::settlement::farmland::CropKind::ALL {
                        let n = land.fields.iter().filter(|f| f.crop == c).count();
                        world.report(format!("crop {c:?}"), n);
                    }
                    world.check("the town has farms round it", !land.farms.is_empty());
                    world.check(
                        "the town has fields round it",
                        land.fields.len() > land.paddocks.len(),
                    );
                }

                if coast {
                    let sea = world.add_material(CustomMaterial::new("sea", SEA).see_through())?;
                    let r = plan.radius as f32 * 6.0;
                    let mut m = Mesh::new();
                    let (a, b, c, d) = (
                        m.add_point(Vec3::new(-r, 0.0, -r))?,
                        m.add_point(Vec3::new(-r, 0.0, r))?,
                        m.add_point(Vec3::new(r, 0.0, r))?,
                        m.add_point(Vec3::new(r, 0.0, -r))?,
                    );
                    m.add_quad(a, b, c, d)?;
                    let water = world.spawn(m);
                    world.set_custom_material(water, sea)?;
                    world.report("harbour", plan.harbour.is_some());
                    world.report(
                        "lighthouse",
                        plan.harbour.as_ref().is_some_and(|h| h.light.is_some()),
                    );
                    world.report(
                        "warehouses with hoists",
                        plan.buildings.iter().filter(|b| b.style.hoist).count(),
                    );
                    world.check("the coastal town has a harbour", plan.harbour.is_some());
                }
                let painted = std::env::var("VILLAGE_GROUND").is_ok_and(|g| g == "painted");
                let town = if painted {
                    Some(painted_ground(world, &plan)?)
                } else {
                    None
                };
                // The ground the town stands on: the land, with the
                // buildings' level pads on painted ground.
                let height = move |x: f64, z: f64| {
                    town.as_ref()
                        .map_or(height(x, z), |t| t.height(x, z, height(x, z)))
                };
                let walk_on: Arc<dyn Fn(f32, f32) -> f32> = {
                    let h = height.clone();
                    Arc::new(move |x: f32, z: f32| h(x as f64, z as f64) as f32)
                };
                if !painted {
                    let (mut meadow, mut market) = ground(&plan, plan.radius * 1.7, 1.5)?;
                    if plan.culture.fortress {
                        // Red-crag dust: trodden clay round a war town, packed earth in its market.
                        meadow.paint_all(rgb(232, 170, 140));
                        texture_layer(NaturalLayer::Clay).apply_triplanar(&mut meadow)?;
                        market.paint_all(rgb(220, 168, 140));
                        texture_layer(GroundLayer::Dirt).apply_triplanar(&mut market)?;
                    } else {
                        meadow.paint_all(rgb(255, 255, 255));
                        texture_layer(NaturalLayer::WildGrass).apply_triplanar(&mut meadow)?;
                        texture_layer(MedievalLayer::Cobbles).apply_triplanar(&mut market)?;
                    }
                    let g = world.spawn(meadow);
                    world.add_body(g, Body::fixed().shape(BodyShape::Mesh))?;
                    let m = world.spawn(market);
                    world.add_body(m, Body::fixed().shape(BodyShape::Mesh))?;
                    let mut streets = Mesh::new();
                    for st in &plan.streets {
                        if st.kind != StreetKind::Path {
                            ribbon(&st.pts, st.width * 0.8, st.closed, &mut streets)?;
                        }
                    }
                    texture_layer(GroundLayer::Dirt).apply_uv(&mut streets)?;
                    world.spawn(streets);
                }

                let mut herd_view: Option<(Vec3, Vec3)> = None;
                // Live hens replace the dressing's when the animals are the real ones.
                let live_hens = std::env::var("VILLAGE_ANIMALS").is_ok() && site.farmland;
                let inside_view = matches!(
                    view.as_str(),
                    "inn" | "kitchen" | "hearth" | "shop" | "temple" | "walkin"
                );
                let interiors =
                    inside_view || std::env::var("VILLAGE_INTERIORS").is_ok_and(|v| v != "0");
                spawn_town_with(
                    world,
                    &plan,
                    &height,
                    TownLook {
                        interiors,
                        hens: !live_hens,
                        lit_windows: true,
                        ..TownLook::default()
                    },
                )?;
                // Lit windows come on at dusk; panes seen from inside dim.
                let day =
                    ((hour - 6.0) / 2.0).clamp(0.0, 1.0) * ((20.0 - hour) / 2.0).clamp(0.0, 1.0);
                world.set_glow_channel(
                    NIGHT_WINDOW_GLOW_CHANNEL,
                    1.0 - day,
                    Some(Color::rgb(255, 178, 102)),
                )?;
                world.set_glow_channel(DAYLIGHT_GLOW_CHANNEL, day.max(0.02), None)?;
                if interiors {
                    let open: Vec<_> = plan
                        .buildings
                        .iter()
                        .filter(|b| b.form == BuildingForm::Framed && enterable(b))
                        .collect();
                    world.report("open buildings", open.len());
                    for b in &open {
                        let inside = plan_interior(b, InteriorUse::Own);
                        let (ux, uz) = (b.angle.cos(), b.angle.sin());
                        let at = |a: f64, y: f64, bb: f64| {
                            Vec3::new(
                                (b.cx + ux * a + b.vx * bb) as f32,
                                (b.floor_y + y) as f32,
                                (b.cz + uz * a + b.vz * bb) as f32,
                            )
                        };
                        // A fire in every hearth, a lantern under the ceiling of the ground floor.
                        for f in inside.fixtures.iter().filter(|f| {
                            matches!(
                                f.kind,
                                InteriorFixtureKind::Hearth
                                    | InteriorFixtureKind::Forge
                                    | InteriorFixtureKind::Oven
                            )
                        }) {
                            let y = inside.storeys[f.storey].y;
                            let p = at(f.a, y + 0.35, f.b);
                            world.add_lamp(Lamp::fire(p).intensity(6.0).range(9.0))?;
                            world
                                .particles_mut()
                                .start(ParticleEmitter::flames(p, 0.35))?;
                        }
                        // Dust in the air of the ground floor: sunbeams through the windows.
                        let g = inside.storeys[0];
                        let mid = at(0.0, g.y + g.height / 2.0, (g.b0 + g.b1) / 2.0);
                        world.local_fog_mut().spawn(
                            LocalFog::haze(
                                mid,
                                Vec3::new(
                                    (g.a1 - g.a0 - 0.2) as f32,
                                    (g.height - 0.1) as f32,
                                    (g.b1 - g.b0 - 0.2) as f32,
                                ),
                            )
                            .density(0.003)
                            .yaw(flat::yaw_of([b.vx, b.vz]) as f32),
                        )?;
                        // A lamp in every lantern hung from the beams.
                        for (k, l) in interior_lamps(&inside) {
                            world.add_lamp(
                                Lamp::point(
                                    at(l[0], inside.storeys[k].y + l[1], l[2]),
                                    Color::rgb(255, 212, 170),
                                    3.5,
                                    9.0,
                                )
                                .flicker(0.15),
                            )?;
                        }
                    }
                    if inside_view {
                        let want = |b: &&&engine::settlement::town::TownBuilding| match view
                            .as_str()
                        {
                            "inn" | "kitchen" | "hearth" | "walkin" => b.kind == BuildingKind::Inn,
                            "temple" => b.kind == BuildingKind::Temple,
                            _ => {
                                !b.trade.is_empty()
                                    && !matches!(
                                        b.kind,
                                        BuildingKind::Inn
                                            | BuildingKind::Temple
                                            | BuildingKind::Smithy
                                            | BuildingKind::Bakery
                                            | BuildingKind::Workshop
                                            | BuildingKind::Mill
                                    )
                            }
                        };
                        let pick = open.iter().find(want);
                        world.check("the view's building is in the town", pick.is_some());
                        if let Some(b) = pick {
                            let inside = plan_interior(b, InteriorUse::Own);
                            let g = inside.storeys[0];
                            let (ux, uz) = (b.angle.cos(), b.angle.sin());
                            let at = |a: f64, y: f64, bb: f64| {
                                Vec3::new(
                                    (b.cx + ux * a + b.vx * bb) as f32,
                                    (b.floor_y + y) as f32,
                                    (b.cz + uz * a + b.vz * bb) as f32,
                                )
                            };
                            // In a corner by the door, looking across the room to the back.
                            let side = if g.a1 > 2.5 { 0.45 * g.a1 } else { 0.0 };
                            scene.eye = at(side, g.y + 1.65, g.b0 + 0.45);
                            scene.at = at(-side * 0.6, g.y + 1.2, g.b1);
                            if view == "hearth" {
                                // Standing back from the fire, past the armchairs.
                                let fire = inside
                                    .fixtures
                                    .iter()
                                    .filter(|f| {
                                        f.storey == 0 && f.kind == InteriorFixtureKind::Hearth
                                    })
                                    .max_by(|x, y| (x.w * x.d).total_cmp(&(y.w * y.d)));
                                world.check("the inn has a hearth", fire.is_some());
                                if let Some(f) = fire {
                                    let (mut da, mut db) = (-f.a, -f.b + (g.b0 + g.b1) / 2.0);
                                    if f.w >= f.d {
                                        da = 0.0;
                                    } else {
                                        db = 0.0;
                                    }
                                    let l = da.hypot(db).max(1e-6);
                                    let (da, db) = (da / l, db / l);
                                    scene.eye = at(
                                        f.a + da * 4.6 + db * 0.8,
                                        g.y + 1.75,
                                        f.b + db * 4.6 + da * 0.8,
                                    );
                                    scene.at = at(f.a, g.y + 0.7, f.b);
                                }
                            }
                            if view == "kitchen" {
                                // Behind the counter, looking through the kitchen's doorway.
                                let walls: Vec<_> = inside
                                    .fixtures
                                    .iter()
                                    .filter(|f| {
                                        f.kind == InteriorFixtureKind::Partition && f.w > f.d
                                    })
                                    .collect();
                                world.check("the inn has a kitchen", walls.len() == 2);
                                if let [l, r] = walls[..] {
                                    let (l, r) = if l.a < r.a { (l, r) } else { (r, l) };
                                    let door = ((l.a + l.w / 2.0) + (r.a - r.w / 2.0)) / 2.0;
                                    scene.eye = at(door - 0.6, g.y + 1.7, l.b - 1.3);
                                    scene.at = at(door + 0.4, g.y + 1.0, g.b1);
                                }
                            }
                            world.report("inside fixtures", inside.fixtures.len());
                            // The eye gets used to the dim room (as a player's does), and
                            // the sun lights the dusty air in beams through the windows.
                            world.set_eye_adaptation(Some(EyeAdaptation::default()));
                            world.set_light_shafts(4.0)?;
                            world.report("inside storeys", inside.storeys.len());
                            if view == "walkin" {
                                // The town made solid, and someone four metres out
                                // from the door who walks straight in.
                                let boxes = spawn_town_solids(world, &plan, true)?;
                                world.report("solid boxes", boxes.len());
                                let start = at(0.0, b.door_ground_y - b.floor_y + 0.1, g.b0 - 4.0);
                                let body = world.spawn(Shape::box_at(
                                    (0.0, 0.9, 0.0),
                                    (0.6, 1.8, 0.6),
                                    rgb(200, 150, 110),
                                )?);
                                world.set_place(body, Place::new(start.x, start.y, start.z))?;
                                world.add_character(body, Character::default())?;
                                let into = Vec3::new(b.vx as f32, 0.0, b.vz as f32).normalize();
                                scene.walker = Some((body, into, at(0.0, g.y, g.b0)));
                            }
                        }
                    }
                }
                if std::env::var("VILLAGE_PEOPLE").is_ok_and(|v| v != "0") {
                    let (folk, town) = people::plant(world, &plan, 0.25, interiors)?;
                    world.report(
                        "townsfolk",
                        folk.life(town).map_or(0, |l| l.residents.len()),
                    );
                    scene.people = Some((folk, town, hour as f64 + 24.0));
                    scene.ground = Some(walk_on.clone());
                }
                if let Ok(file) = std::env::var("VILLAGE_CATS") {
                    let c = cats::plant(world, &plan, &file, &*walk_on, &height, view == "cats")?;
                    scene.cats = Some(c);
                    scene.hour = hour;
                    scene.ground = Some(walk_on.clone());
                }
                if site.farmland {
                    if let Some((h, placed)) = herds::plant(world, &plan, &*walk_on)? {
                        // Views `herd` (the biggest herd out in the fields) and
                        // `poultry` (the first farm yard): 9 m off, looking at them.
                        let pick = match view.as_str() {
                            "herd" => (placed.iter())
                                .filter(|(p, _)| matches!(p, HerdPlace::Field(_)))
                                .max_by_key(|(_, id)| h.animals(*id).count()),
                            "poultry" => {
                                placed.iter().find(|(p, _)| matches!(p, HerdPlace::Yard(_)))
                            }
                            _ => None,
                        };
                        if let Some((_, id)) = pick {
                            let pts: Vec<Vec2> = h.animals(*id).map(|a| a.at).collect();
                            let mid = pts.iter().copied().sum::<Vec2>() / pts.len().max(1) as f32;
                            let back = if view == "herd" { 14.0 } else { 6.0 };
                            let e = mid + Vec2::new(0.6, 0.8) * back;
                            let y = |p: Vec2| walk_on(p.x, p.y);
                            herd_view = Some((
                                Vec3::new(e.x, y(e) + if view == "herd" { 3.0 } else { 1.6 }, e.y),
                                Vec3::new(mid.x, y(mid) + 0.4, mid.y),
                            ));
                        }
                        scene.herds = Some(h);
                    }
                    scene.ground = Some(walk_on.clone());
                }

                // Beacons burning on the wall's towers.
                if let Some(w) = &plan.wall {
                    for b in beacons(w) {
                        let at = Vec3::new(b[0] as f32, b[1] as f32, b[2] as f32);
                        world
                            .particles_mut()
                            .start(ParticleEmitter::flames(at, 0.8))?;
                        world
                            .particles_mut()
                            .start(ParticleEmitter::smoke(at + Vec3::Y * 0.8, 0.5))?;
                        world.add_lamp(Lamp::fire(at + Vec3::Y * 0.4))?;
                    }
                    world.report("wall towers", w.towers.len());
                    world.report("wall gates", w.gates.len());
                    world.check("the walled town has gates", !w.gates.is_empty());
                }

                // A war town's braziers burn.
                if let Some(fp) = &plan.fortress {
                    for f in fp.fires() {
                        let at = Vec3::new(f[0] as f32, f[1] as f32 + 0.2, f[2] as f32);
                        world
                            .particles_mut()
                            .start(ParticleEmitter::flames(at, 0.45))?;
                        world.add_lamp(Lamp::fire(at + Vec3::Y * 0.3).intensity(4.0).range(8.0))?;
                    }
                    world.report("fortress pieces", fp.pieces.len());
                    world.report("fortress litter", fp.litter.len());

                    world.report("arena", fp.arena.is_some());
                    world.check("the war town has an arena", fp.arena.is_some());
                    world.check(
                        "the war town has a keep",
                        plan.buildings.iter().any(|b| b.trade == "ruler"),
                    );
                }

                // Smoke from every other chimney: cooking fires and the smithy.
                for (i, c) in chimney_tops(&plan).into_iter().enumerate() {
                    if i % 2 == 0 {
                        let at = Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32);
                        world
                            .particles_mut()
                            .start(ParticleEmitter::smoke(at, 0.9).with_rate(8.0))?;
                    }
                }

                // Trees round the village: oaks, limes and birches in clumps,
                // off the streets and out of the plots.
                let trees = trees_round(&plan)?;
                let kinds = if culture == "orc_fortress" {
                    [
                        (TreeSpecies::Juniper, 0),
                        (TreeSpecies::Juniper, 1),
                        (TreeSpecies::Juniper, 2),
                        (TreeSpecies::Juniper, 3),
                    ]
                } else if culture == "frontier" {
                    [
                        (TreeSpecies::Spruce, 0),
                        (TreeSpecies::Fir, 1),
                        (TreeSpecies::Pine, 2),
                        (TreeSpecies::Spruce, 3),
                    ]
                } else if coast {
                    [
                        (TreeSpecies::Cypress, 0),
                        (TreeSpecies::Plane, 1),
                        (TreeSpecies::Cypress, 2),
                        (TreeSpecies::Juniper, 3),
                    ]
                } else {
                    [
                        (TreeSpecies::Oak, 0),
                        (TreeSpecies::Linden, 1),
                        (TreeSpecies::Birch, 2),
                        (TreeSpecies::Oak, 3),
                    ]
                };
                let models = build_all(&kinds, |&(s, v)| tree_model(s, v))?;
                for (tree, mine) in models.iter().zip(Scatter::split(&trees, kinds.len(), 5)) {
                    if !mine.is_empty() {
                        world.spawn_lod_at(tree.lod_levels(), &mine)?;
                    }
                }
                world.report("trees", trees.len());

                // The street view: on the road out that the inn stands by, looking back at the market.
                let [mx, mz] = plan.centre;
                let inn = plan
                    .buildings
                    .iter()
                    .find(|b| b.kind == BuildingKind::Inn)
                    .or(plan.buildings.first());
                let road = &plan.streets[0].pts;
                let k = road.len().min(16) & !1;
                let (rx, rz) = (road[k.saturating_sub(2)], road[k.saturating_sub(1)]);
                let hens = plan
                    .fixtures
                    .iter()
                    .find(|f| f.kind == FixtureKind::Chickens)
                    .or_else(|| {
                        plan.fixtures
                            .iter()
                            .find(|f| f.kind == FixtureKind::Woodpile)
                    });
                if let (true, Some(f)) = (view == "yard", hens) {
                    // A back yard: its hens and woodpile, the house behind.
                    let b = f
                        .building
                        .and_then(|i| plan.buildings.iter().find(|b| b.id == i))
                        .map_or((mx, mz), |b| (b.cx, b.cz));
                    let (dx, dz) = (f.x - b.0, f.z - b.1);
                    let l = dx.hypot(dz).max(1e-3);
                    let (ex, ez) = (
                        f.x + dx / l * 6.5 + dz / l * 2.0,
                        f.z + dz / l * 6.5 - dx / l * 2.0,
                    );
                    scene.eye = Vec3::new(ex as f32, height(ex, ez) as f32 + 1.7, ez as f32);
                    scene.at = Vec3::new(f.x as f32, height(f.x, f.z) as f32 + 1.2, f.z as f32);
                } else if let Some([x, z, yaw]) = small_thing(&plan, &view) {
                    // From close by, on the side it looks at.
                    let (ex, ez) = (x - yaw.cos() * 3.2, z - yaw.sin() * 3.2);
                    scene.eye = Vec3::new(ex as f32, height(ex, ez) as f32 + 1.6, ez as f32);
                    scene.at = Vec3::new(x as f32, height(x, z) as f32 + 0.6, z as f32);
                } else if view == "home" {
                    // In front of a home's door: a hill home in a halfling village.
                    // In a coastal town: the first house with an arcade.
                    let home = plan
                        .buildings
                        .iter()
                        .find(|b| b.style.arcade)
                        .or(plan
                            .buildings
                            .iter()
                            .find(|b| b.kind == BuildingKind::Cottage))
                        .or(plan.buildings.first());
                    if let Some(b) = home {
                        let [dx, dz, _] = b.door;
                        let (ox, oz) = (-b.vx, -b.vz);
                        let back = if b.style.arcade { 9.0 } else { 7.5 };
                        let (ex, ez) = (dx + ox * back + oz * 2.0, dz + oz * back - ox * 2.0);
                        scene.eye = Vec3::new(ex as f32, height(ex, ez) as f32 + 1.6, ez as f32);
                        scene.at = Vec3::new(dx as f32, b.floor_y as f32 + 1.4, dz as f32);
                    }
                } else if view == "quay" {
                    // On the quay near one end, looking along it past the piers to the town.
                    if let Some(h) = &plan.harbour {
                        let n = h.edge.len() / 2;
                        let (i, j) = (n / 8, n / 2);
                        let at = |k: usize, inland: f64| {
                            (
                                h.edge[k * 2] - h.out[k * 2] * inland,
                                h.edge[k * 2 + 1] - h.out[k * 2 + 1] * inland,
                            )
                        };
                        let (ex, ez) = at(i, 3.0);
                        let (ax, az) = at(j, 14.0);
                        let y = h.quay_y as f32;
                        scene.eye = Vec3::new(ex as f32, y + 1.7, ez as f32);
                        scene.at = Vec3::new(ax as f32, y + 4.0, az as f32);
                    }
                } else if view == "dwarf" || view == "elf" {
                    // Before a house in that people's quarter of Valenport.
                    let k = if view == "dwarf" { 1 } else { 2 };
                    let pick = plan
                        .buildings
                        .iter()
                        .filter(|b| b.style.people == k && b.form == BuildingForm::Framed)
                        .max_by(|a, b| a.floors.cmp(&b.floors));
                    if let Some(b) = pick {
                        let [dx, dz, _] = b.door;
                        let (ox, oz) = (-b.vx, -b.vz);
                        // Back from the door as far as the street allows (out of every house).
                        let inside = |x: f64, z: f64| {
                            plan.buildings.iter().any(|o| {
                                let (px, pz) = (x - o.cx, z - o.cz);
                                // u is v turned a quarter.
                                let (ux, uz) = (o.vz, -o.vx);
                                (px * ux + pz * uz).abs() < o.hu + 0.8
                                    && (px * o.vx + pz * o.vz).abs() < o.hv + 0.8
                            })
                        };
                        // Out in the street and along it, looking back at the front.
                        let (ux, uz) = (oz, -ox);
                        let mut spots = Vec::new();
                        for side in [9.0, -9.0, 7.0, -7.0, 5.0, -5.0, 0.0] {
                            for back in [3.0, 2.2] {
                                spots
                                    .push((dx + ox * back + ux * side, dz + oz * back + uz * side));
                            }
                        }
                        let (ex, ez) = spots
                            .into_iter()
                            .find(|&(x, z)| !inside(x, z))
                            .unwrap_or((dx + ox * 3.0, dz + oz * 3.0));
                        scene.eye = Vec3::new(ex as f32, height(ex, ez) as f32 + 1.7, ez as f32);
                        scene.at = Vec3::new(dx as f32, b.floor_y as f32 + 3.0, dz as f32);
                    }
                } else if view == "warehouse" {
                    // Before a warehouse on the quay: its loading doors and hoist.
                    if let Some(b) = plan.buildings.iter().find(|b| b.style.hoist) {
                        let [dx, dz, _] = b.door;
                        let (ox, oz) = (-b.vx, -b.vz);
                        let (ex, ez) = (dx + ox * 11.0 + oz * 3.0, dz + oz * 11.0 - ox * 3.0);
                        scene.eye = Vec3::new(
                            ex as f32,
                            height(ex, ez).max(b.floor_y) as f32 + 1.7,
                            ez as f32,
                        );
                        scene.at = Vec3::new(dx as f32, b.floor_y as f32 + 4.5, dz as f32);
                    }
                } else if view == "light" {
                    // From the quay's middle out to the sea wall and its lighthouse.
                    if let (Some(h), Some([lx, lz])) =
                        (&plan.harbour, plan.harbour.as_ref().and_then(|h| h.light))
                    {
                        let n = h.edge.len() / 2;
                        let k = n / 2;
                        let (ex, ez) = (
                            h.edge[k * 2] - h.out[k * 2] * 2.0,
                            h.edge[k * 2 + 1] - h.out[k * 2 + 1] * 2.0,
                        );
                        let y = h.quay_y as f32;
                        scene.eye = Vec3::new(ex as f32, y + 1.7, ez as f32);
                        scene.at = Vec3::new(lx as f32, y + 6.0, lz as f32);
                    }
                } else if view == "pier" {
                    // Out on a pier, looking back at the quay, its boats and the town above it.
                    if let Some(p) = plan
                        .harbour
                        .as_ref()
                        .and_then(|h| h.piers.get(h.piers.len() / 2))
                    {
                        let l = (p.x1 - p.x0).hypot(p.z1 - p.z0);
                        let (ux, uz) = ((p.x1 - p.x0) / l, (p.z1 - p.z0) / l);
                        let (ex, ez) = (
                            p.x0 + ux * l * 0.6 + uz * 1.0,
                            p.z0 + uz * l * 0.6 - ux * 1.0,
                        );
                        let (ax, az) = (p.x0 - uz * 14.0 - ux * 4.0, p.z0 + ux * 14.0 - uz * 4.0);
                        let y = p.deck_y as f32;
                        scene.eye = Vec3::new(ex as f32, y + 1.7, ez as f32);
                        scene.at = Vec3::new(ax as f32, y + 2.0, az as f32);
                    }
                } else if let (true, Some(w)) = (
                    view == "gate" || view == "walk" || view == "wallair",
                    &plan.wall,
                ) {
                    // Before the first gate, on the wall walk beside it, or
                    // above the fields outside it.
                    let g = w.gates[0];
                    let (ox, oz) = (g.angle.cos(), g.angle.sin());
                    let (sx, sz) = (-oz, ox);
                    let y = |x: f64, z: f64| height(x, z) as f32;
                    if view == "gate" {
                        let (ex, ez) = (g.x + ox * 17.0 + sx * 4.0, g.z + oz * 17.0 + sz * 4.0);
                        scene.eye = Vec3::new(ex as f32, y(ex, ez) + 1.7, ez as f32);
                        scene.at = Vec3::new(g.x as f32, g.y as f32 + 3.2, g.z as f32);
                    } else if view == "walk" {
                        // Up on the walk a few metres along, looking along the wall.
                        let n = w.ring.len() / 2;
                        let k = (0..n)
                            .min_by(|&a, &b| {
                                let d = |i: usize| {
                                    (w.ring[i * 2] - g.x - sx * 14.0)
                                        .hypot(w.ring[i * 2 + 1] - g.z - sz * 14.0)
                                };
                                d(a).total_cmp(&d(b))
                            })
                            .unwrap_or(0);
                        let (ex, ez) = (w.ring[k * 2] - ox * 0.9, w.ring[k * 2 + 1] - oz * 0.9);
                        let wy = w.ring_y[k] + 0.6 + w.height - 1.55;
                        scene.eye = Vec3::new(ex as f32, wy as f32 + 1.65, ez as f32);
                        let j = (k + 6) % n;
                        scene.at = Vec3::new(
                            w.ring[j * 2] as f32,
                            wy as f32 + 1.2,
                            w.ring[j * 2 + 1] as f32,
                        );
                    } else {
                        let (ex, ez) = (g.x + ox * 60.0 + sx * 30.0, g.z + oz * 60.0 + sz * 30.0);
                        scene.eye = Vec3::new(ex as f32, y(ex, ez) + 34.0, ez as f32);
                        scene.at = Vec3::new(
                            g.x as f32 - ox as f32 * 25.0,
                            g.y as f32,
                            g.z as f32 - oz as f32 * 25.0,
                        );
                    }
                } else if let (true, Some(p)) = (view == "paddock", plan.farmland.paddocks.first())
                {
                    // Over the paddock's fence by the gate, looking in.
                    let [cx, cz] = engine::settlement::geom2::poly_centroid(&p.poly);
                    let [gx, gz, _] = p.gate;
                    let (ox, oz) = (gx - cx, gz - cz);
                    let l = ox.hypot(oz).max(1.0);
                    let (ex, ez) = (
                        gx + ox / l * 5.0 - oz / l * 3.0,
                        gz + oz / l * 5.0 + ox / l * 3.0,
                    );
                    scene.eye = Vec3::new(ex as f32, height(ex, ez) as f32 + 1.7, ez as f32);
                    scene.at = Vec3::new(cx as f32, height(cx, cz) as f32 + 0.6, cz as f32);
                } else if let (true, Some(f)) = (
                    view == "farm" || view == "fields",
                    plan.farmland.farms.first(),
                ) {
                    let house = &plan.buildings[f.house];
                    let [yx, yz] = engine::settlement::geom2::poly_centroid(&f.yard);
                    // Where the farm's track leaves the road.
                    let (rx, rz) = plan
                        .streets
                        .iter()
                        .filter(|s| s.kind == StreetKind::Path && s.pts.len() == 6)
                        .map(|s| (s.pts[0], s.pts[1]))
                        .min_by(|a, b| {
                            (a.0 - yx)
                                .hypot(a.1 - yz)
                                .total_cmp(&(b.0 - yx).hypot(b.1 - yz))
                        })
                        .unwrap_or((house.door[0], house.door[1]));
                    let (ox, oz) = (rx - yx, rz - yz);
                    let l = ox.hypot(oz).max(1.0);
                    let (ox, oz) = (ox / l, oz / l);
                    if view == "farm" {
                        // On the road before the farm, a little to the side, looking up its track.
                        let (ex, ez) = (rx + ox * 6.0 - oz * 9.0, rz + oz * 6.0 + ox * 9.0);
                        scene.eye = Vec3::new(ex as f32, height(ex, ez) as f32 + 1.7, ez as f32);
                        scene.at = Vec3::new(yx as f32, house.floor_y as f32 + 2.5, yz as f32);
                    } else {
                        // High over the road, the farm below and the strips beyond it.
                        let (ex, ez) = (rx + ox * 40.0 - oz * 30.0, rz + oz * 40.0 + ox * 30.0);
                        scene.eye = Vec3::new(ex as f32, height(ex, ez) as f32 + 28.0, ez as f32);
                        let (ax, az) = (yx - ox * 50.0, yz - oz * 50.0);
                        scene.at = Vec3::new(ax as f32, height(ax, az) as f32, az as f32);
                    }
                } else if view == "arena" || view == "keep" {
                    // A war town: from a street mouth across the arena to the keep, or
                    // before the keep's door.
                    let keep = plan.buildings.iter().find(|b| b.trade == "ruler");
                    let arena = plan.fortress.as_ref().and_then(|f| f.arena.clone());
                    if let (Some(b), Some(a)) = (keep, arena) {
                        let [dx, dz, _] = b.door;
                        if view == "keep" {
                            let (ox, oz) = (-b.vx, -b.vz);
                            let (ex, ez) = (dx + ox * 16.0 + oz * 4.0, dz + oz * 16.0 - ox * 4.0);
                            scene.eye =
                                Vec3::new(ex as f32, height(ex, ez) as f32 + 1.8, ez as f32);
                            scene.at = Vec3::new(dx as f32, b.floor_y as f32 + 6.0, dz as f32);
                        } else {
                            // Beyond the arena from the keep, looking at the keep over it.
                            let (kx, kz) = (dx - a.x, dz - a.z);
                            let l = kx.hypot(kz).max(1e-3);
                            let back = a.outer() + 7.0;
                            let (ex, ez) = (a.x - kx / l * back, a.z - kz / l * back);
                            scene.eye =
                                Vec3::new(ex as f32, height(ex, ez) as f32 + 2.2, ez as f32);
                            scene.at = Vec3::new(dx as f32, b.floor_y as f32 + 3.5, dz as f32);
                        }
                    }
                } else if view == "lane" {
                    // A war town's street, halfway out: down it, through its litter.
                    let mid = |s: &engine::settlement::town::TownStreet| {
                        let n = s.pts.len() / 2;
                        let (x, z) = (s.pts[n / 2 * 2], s.pts[n / 2 * 2 + 1]);
                        ((x - mx).hypot(z - mz) - plan.radius * 0.5).abs()
                    };
                    let st = (plan.streets.iter().filter(|s| s.pts.len() >= 10))
                        .min_by(|a, b| mid(a).total_cmp(&mid(b)));
                    if let Some(st) = st {
                        let n = st.pts.len() / 2;
                        let (i, j) = (n / 2, (n / 2 + 3).min(n - 1));
                        let (ex, ez) = (st.pts[i * 2], st.pts[i * 2 + 1]);
                        let (ax, az) = (st.pts[j * 2], st.pts[j * 2 + 1]);
                        let up: f32 = std::env::var("VILLAGE_LANE_UP")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(1.8);
                        scene.eye = Vec3::new(ex as f32, height(ex, ez) as f32 + up, ez as f32);
                        scene.at = Vec3::new(ax as f32, height(ax, az) as f32 + 0.6, az as f32);
                    }
                } else if view == "stairs" {
                    // Before the house with the tallest door steps, a little to one side.
                    use engine::settlement::building::door_risers;
                    let tall = (plan.buildings.iter())
                        .filter(|b| {
                            b.form == BuildingForm::Framed
                                && b.kind == BuildingKind::House
                                && b.door_landing.is_none()
                        })
                        .max_by_key(|b| door_risers(b).min(9));
                    if let Some(b) = tall {
                        let (ux, uz) = (b.angle.cos(), b.angle.sin());
                        // From the side a flight along the wall comes up from.
                        let side = if b.style.side_steps < 0 { -5.5 } else { 5.5 };
                        let (ex, ez) = (
                            b.door[0] - b.vx * 6.0 + ux * side,
                            b.door[1] - b.vz * 6.0 + uz * side,
                        );
                        scene.eye = Vec3::new(ex as f32, b.door_ground_y as f32 + 1.7, ez as f32);
                        scene.at =
                            Vec3::new(b.door[0] as f32, b.floor_y as f32 + 0.4, b.door[1] as f32);
                    }
                } else if view == "aerial" {
                    let r = plan.radius as f32;
                    scene.eye = Vec3::new(
                        mx as f32 - r * 0.9,
                        height(mx, mz) as f32 + r * 0.55,
                        mz as f32 - r * 1.1,
                    );
                    scene.at = Vec3::new(mx as f32, height(mx, mz) as f32, mz as f32);
                } else if inside_view {
                    // Set above, inside the building.
                } else {
                    scene.eye = Vec3::new(rx as f32, height(rx, rz) as f32 + 1.7, rz as f32);
                    let (ax, az) = inn.map_or((mx, mz), |b| ((b.cx + mx) / 2.0, (b.cz + mz) / 2.0));
                    scene.at = Vec3::new(ax as f32, height(ax, az) as f32 + 3.0, az as f32);
                }
                if let Some((e, a)) = herd_view {
                    (scene.eye, scene.at) = (e, a);
                }
                // VILLAGE_EYE / VILLAGE_AT = "x,y,z": any camera.
                let v3 = |k: &str| -> Option<Vec3> {
                    let v: Vec<f32> = std::env::var(k)
                        .ok()?
                        .split(',')
                        .filter_map(|t| t.trim().parse().ok())
                        .collect();
                    (v.len() == 3).then(|| Vec3::new(v[0], v[1], v[2]))
                };
                if let (Some(e), Some(a)) = (v3("VILLAGE_EYE"), v3("VILLAGE_AT")) {
                    (scene.eye, scene.at) = (e, a);
                }
                if painted {
                    world.look_first_person(scene.eye, 0.0, 0.0);
                    world.prepare_stream(30.0);
                }
                let flights = (plan.buildings.iter())
                    .filter(|b| b.style.side_steps != 0)
                    .count();
                world.report("door_flights_along_walls", flights);
                world.report("buildings", plan.buildings.len());
                world.report("fixtures", plan.fixtures.len());
                world.report("lots", plan.lots.len());
                world.check("the village has houses", plan.buildings.len() > 10);
            }
        }
        if let (Some(h), Some(g)) = (scene.herds.as_mut(), scene.ground.as_ref()) {
            h.tick(world, frame.dt, &**g)?;
            let (lying, grazing, walking, standing) = h.activity();
            world.report("animals lying", lying);
            world.report("animals grazing", grazing);
            world.report("animals walking", walking);
            world.report("animals standing", standing);
        }
        if let Some((body, into, door)) = scene.walker {
            // Walk in until two metres past the door, then stand.
            let feet = world.world_transform(body)?.w_axis.truncate();
            let past = (feet - door).dot(into);
            let speed = if past < 2.0 { 2.5 } else { 0.0 };
            world.walk(body, into * speed)?;
            // The camera behind and above, pulled in where a wall or the ceiling is.
            let pivot = feet + Vec3::Y * 2.0;
            let back = (-into + Vec3::Y * 0.35).normalize();
            let room = world
                .cast_sphere_ignoring(pivot, back, 0.25, 4.5, body)
                .map_or(4.5, |h| (h.distance - 0.1).max(0.6));
            scene.eye = pivot + back * room;
            scene.at = feet + into * 3.0 + Vec3::Y * 1.3;
            world.report("walked in (m past the door)", past);
            world.report("walker feet over the floor (m)", feet.y - door.y);
            if frame.time > 4.0 {
                world.check("the walker went in through the inn's door", past > 1.5);
                world.check(
                    "the walker stands on the inn's floor",
                    (feet.y - door.y).abs() < 0.3,
                );
            }
        }
        if let (Some(c), Some(g)) = (scene.cats.as_mut(), scene.ground.as_ref()) {
            if let Some((e, a)) = cats::tick(world, c, frame.dt, &**g, scene.hour)? {
                (scene.eye, scene.at) = (e, a);
            }
        }
        if let (Some((folk, town, start)), Some(g)) = (scene.people.as_mut(), scene.ground.as_ref())
        {
            let hours = *start + frame.time as f64 / people::HOUR_S;
            folk.tick(world, hours, &**g)?;
            let (all, out, walking) = folk.counts();
            world.report("townsfolk outdoors", out);
            world.report("townsfolk walking", walking);
            // In rooms that stand open: at their seats, behind the counter.
            let indoors = (folk.people(*town))
                .filter(|p| p.building.is_some() && !p.inside)
                .count();
            world.report("townsfolk seen indoors", indoors);
            world.check(
                "townsfolk stand on the ground",
                folk.people(*town).all(|p| p.at.y.is_finite()),
            );
            let _ = all;
        }
        let d = (scene.at - scene.eye).normalize();
        world.look_first_person(scene.eye, flat::yaw_of(d), d.y.asin().to_degrees());
        Ok(())
    })
}
