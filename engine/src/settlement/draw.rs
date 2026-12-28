//! A planned town as Engine meshes: its buildings and fixtures cut into
//! cells, one mesh per material per cell, each textured with the material's
//! texgen layer and tinted per vertex, a near and a far version as a LOD set.

use glam::Vec3;
use rayon::prelude::*;

use super::building::{
    building_mesh_on, chimney_stack, ends::Ends, far_mesh_on, house_shape, house_shape_in,
    BuildingMat, BuildingMesh, WallSide, BUILDING_MAT_COUNT,
};
use super::dress::yard_fences;
use super::fixtures::fixture_mesh_with;
use super::interior::{InteriorStair, STRING_T};
use super::solids::SolidBox;
use super::town::{BuildingForm, BuildingKind, Fixture, FixtureKind, TownPlan};
use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use crate::lod::LodId;
use crate::mesh::{Growth, Mesh, PreparedMesh, SurfaceMaterial, WaitingMesh};
use crate::parallel::Job;
use crate::place::Place;
use crate::rooms::{Opening, OpeningId, Room, RoomId};
use crate::solids::{fit::fit, gaps::Gaps, Solid, SolidsId};
use crate::texgen::{layer, FacadeLayer, Layer, MedievalLayer, NaturalLayer, RoofLayer};
use crate::vegetation::{Ivy, IvyGrowth};
use crate::world::World;
use crate::world::{ColliderBox, EntityId};
use engine_shelf::{Damaged, In, Keep, Out};
use std::collections::VecDeque;
use std::sync::Arc;

/// The texgen layer a building material is drawn with.
pub fn material_layer(mat: BuildingMat) -> Layer {
    match mat {
        BuildingMat::Plaster => FacadeLayer::Plaster.into(),
        BuildingMat::Rubble => MedievalLayer::Rubble.into(),
        BuildingMat::Ashlar => FacadeLayer::Limestone.into(),
        BuildingMat::Oak => MedievalLayer::Oak.into(),
        BuildingMat::Thatch => MedievalLayer::Thatch.into(),
        BuildingMat::Tile => RoofLayer::ClayTile.into(),
        BuildingMat::Slate => RoofLayer::Slate.into(),
        BuildingMat::Shingle => MedievalLayer::Shingle.into(),
        BuildingMat::Glass => MedievalLayer::Leaded.into(),
        BuildingMat::Turf => NaturalLayer::WildGrass.into(),
        BuildingMat::Brick => MedievalLayer::Brick.into(),
        BuildingMat::Hide => MedievalLayer::Hide.into(),
        BuildingMat::Iron => MedievalLayer::Iron.into(),
        BuildingMat::Rock => NaturalLayer::RockFace.into(),
        BuildingMat::Flags => MedievalLayer::Flagstone.into(),
        BuildingMat::Basalt => FacadeLayer::Granite.into(),
        BuildingMat::Blockwork => MedievalLayer::Blockwork.into(),
        // (Drawn with a cut-out sheet of its own, see `engine_mesh_grown`.)
        BuildingMat::Leaf => NaturalLayer::WildGrass.into(),
        BuildingMat::Cloth => MedievalLayer::Canvas.into(),
        BuildingMat::Wicker => MedievalLayer::Wicker.into(),
    }
}

/// How a town is drawn: how old it looks and whether it is dressed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TownLook {
    /// 0 new-built .. 1 old: moss on the thatch and tiles, lichen on stone,
    /// rain stains down the plaster ([`material_growth`]).
    pub age: f32,
    /// Rolled thatch edges, ridge tiles, produce on the stalls (near meshes).
    pub dress: bool,
    /// Inns, shops, temples and halls ([`enterable`](super::interior::enterable))
    /// are drawn open, their insides furnished
    /// ([`interior_mesh`](super::interior::interior_mesh)): one walks in
    /// through the open door.
    pub interiors: bool,
    /// The hens pecking round each hen house, drawn as part of the dressing;
    /// off when a game keeps live hens there instead
    /// ([`super::livestock`], [`crate::herd`]).
    pub hens: bool,
    /// Windows with someone home behind them glow warm at night, from close
    /// by and across the land: their panes are on
    /// [`NIGHT_WINDOW_GLOW_CHANNEL`], which the game turns up as the day
    /// goes (`world.set_glow_channel(NIGHT_WINDOW_GLOW_CHANNEL, 1.0 - daylight,
    /// None)`). Off by default: a channel glows as authored until it is set.
    pub lit_windows: bool,
}

impl Default for TownLook {
    /// A lived-in village: a few generations old, dressed.
    fn default() -> Self {
        Self {
            age: 0.7,
            dress: true,
            interiors: false,
            hens: true,
            lit_windows: false,
        }
    }
}

/// The moss, lichen and stains a material gathers at `age` (0..1).
pub fn material_growth(mat: BuildingMat, age: f32) -> Growth {
    let (moss, lichen, stains) = match mat {
        BuildingMat::Plaster => (0.0, 0.0, 0.32),
        BuildingMat::Rubble => (0.5, 0.35, 0.35),
        BuildingMat::Ashlar => (0.3, 0.55, 0.45),
        BuildingMat::Oak => (0.0, 0.0, 0.35),
        BuildingMat::Thatch => (0.28, 0.0, 0.3),
        BuildingMat::Tile => (0.4, 0.6, 0.2),
        BuildingMat::Slate => (0.25, 0.6, 0.2),
        BuildingMat::Shingle => (0.3, 0.3, 0.25),
        BuildingMat::Glass => (0.0, 0.0, 0.0),
        // Moss lies on grass as flat olive patches: turf wears its own green.
        BuildingMat::Turf => (0.0, 0.0, 0.0),
        BuildingMat::Brick => (0.3, 0.3, 0.4),
        BuildingMat::Hide => (0.0, 0.0, 0.3),
        BuildingMat::Iron => (0.0, 0.0, 0.2),
        BuildingMat::Rock => (0.0, 0.08, 0.3),
        // Walked on: no moss, a little lichen, salt and wet stains.
        BuildingMat::Flags => (0.0, 0.05, 0.35),
        BuildingMat::Basalt => (0.12, 0.06, 0.4),
        // Dry red-crag country: dust in the joints, hardly any moss.
        BuildingMat::Blockwork => (0.0, 0.0, 0.25),
        BuildingMat::Leaf => (0.0, 0.0, 0.0),
        // Taken in and washed: a little grime on what hangs out for years.
        BuildingMat::Cloth => (0.0, 0.0, 0.12),
        BuildingMat::Wicker => (0.0, 0.0, 0.0),
    };
    let a = age.clamp(0.0, 1.0);
    Growth {
        moss: moss * a,
        lichen: lichen * a,
        stains: stains * a,
    }
}

/// What a town wall gathers at `age` (0..1), `weather` of the way (0..1)
/// from a house's [`material_growth`] to centuries-old stone and timber:
/// moss deep on its tops and ledges, lichen crusts, grime streaked down
/// from every merlon and slit; timber silvered and lichened.
pub fn wall_growth(mat: BuildingMat, age: f32, weather: f32) -> Growth {
    let house = material_growth(mat, age);
    let (moss, lichen, stains) = match mat {
        BuildingMat::Ashlar => (0.6, 0.5, 0.85),
        BuildingMat::Rubble => (0.75, 0.45, 0.7),
        BuildingMat::Oak => (0.12, 0.06, 0.8),
        BuildingMat::Shingle => (0.55, 0.5, 0.45),
        BuildingMat::Flags => (0.3, 0.2, 0.55),
        BuildingMat::Plaster => (0.0, 0.0, 0.5),
        _ => return house,
    };
    let a = (age * 1.25).clamp(0.0, 1.0);
    let w = weather.clamp(0.0, 1.0);
    let mix = |h: f32, old: f32| h + (old * a - h).max(0.0) * w;
    Growth {
        moss: mix(house.moss, moss),
        lichen: mix(house.lichen, lichen),
        stains: mix(house.stains, stains),
    }
}

/// Where the town's chimneys end (world metres): for smoke.
pub fn chimney_tops(plan: &TownPlan) -> Vec<[f64; 3]> {
    plan.buildings
        .iter()
        .filter_map(|b| {
            let s = house_shape(b);
            let k = chimney_stack(b, &s)?;
            let (c, sn) = (b.angle.cos(), b.angle.sin());
            Some([
                b.cx + c * k.a + b.vx * b.crescent().map(k.a, k.b),
                b.floor_y + k.y1 + 0.1,
                b.cz + sn * k.a + b.vz * b.crescent().map(k.a, k.b),
            ])
        })
        .collect()
}

/// Where a building's ivy is placed: its middle, on its ground (the ivy
/// picks its detail by the camera's distance to this point).
fn ivy_place(b: &super::town::TownBuilding) -> Place {
    Place::new(b.cx as f32, b.ground_y as f32, b.cz as f32)
}

/// Ivy up the walls of some of the town's buildings (more the older it is,
/// `age` 0..1): on the widest stretch of a wall between its windows and
/// doors, from the ground to the eaves. One LOD set per building.
pub fn spawn_town_ivy(world: &mut World, plan: &TownPlan, age: f32) -> EngineResult<Vec<LodId>> {
    town_ivy(plan, age)
        .into_iter()
        .map(|(ivy, place)| world.spawn_lod_at(ivy.build()?.lod_levels(), &[place]))
        .collect()
}

/// The town's ivy ([`spawn_town_ivy`]): how each building's climbs and where it
/// is placed. Build one model at a time: a town's all at once are a gigabyte.
fn town_ivy(plan: &TownPlan, age: f32) -> Vec<(IvyGrowth, Place)> {
    let mut ids = Vec::new();
    // Nothing climbs the walls of a war town in the dry crags.
    if plan.culture.fortress {
        return ids;
    }
    for b in &plan.buildings {
        // (A temple's buttresses would stand in it.)
        if b.style.bow_m > 0. || b.kind == BuildingKind::Temple {
            continue;
        }
        let chance = 0.55 * age.clamp(0.0, 1.0) as f64;
        if super::building::wobble(1, b.seed) * 0.5 + 0.5 > chance {
            continue;
        }
        if b.form == BuildingForm::Burrow {
            // Ivy up the front's bare ends, out beyond the windows.
            let mut ivy = IvyGrowth::new(
                Ivy {
                    vines_per_m: 5.0,
                    reach: 1.0,
                    density: 24.0,
                    ..Ivy::default()
                },
                b.seed,
            );
            let (ux, uz) = (b.angle.cos() as f32, b.angle.sin() as f32);
            let along = Vec3::new(ux, 0.0, uz);
            let out = Vec3::new(-b.vx as f32, 0.0, -b.vz as f32);
            let spots = super::burrow::burrow_ivy(b);
            for &(a, w, h) in &spots {
                // (Round the building's own middle, where the set is placed.)
                let at = |a: f64, bb: f64| {
                    Vec3::new(
                        (ux as f64 * a + b.vx * bb) as f32,
                        0.0,
                        (uz as f64 * a + b.vz * bb) as f32,
                    )
                };
                ivy.climb(at(a, -b.hv - 0.03), along, out, w as f32, h as f32);
            }
            if !spots.is_empty() {
                ids.push((ivy, ivy_place(b)));
            }
            continue;
        }
        let s = house_shape_in(plan, b);
        // The arches on the free end of an elven row stay clear.
        let arches =
            |id| b.attached && b.style.pointed && matches!(id, WallSide::Left | WallSide::Right);
        let Some(ground) = s.storeys.first() else {
            continue;
        };
        // Old village ivy: thick, up to the eaves.
        let look = Ivy {
            vines_per_m: 4.5,
            reach: 0.95,
            density: 22.0,
            ..Ivy::default()
        };
        let mut ivy = IvyGrowth::new(look, b.seed);
        let mut any = false;
        let (ux, uz) = (b.angle.cos(), b.angle.sin());
        // One wall, sometimes two, that has no door.
        let mut walls: Vec<_> = ground
            .walls
            .iter()
            .filter(|w| !w.opens.iter().any(|o| o.door) && !arches(w.id))
            .collect();
        walls.sort_by_key(|w| (super::building::wobble(w.id as u32 + 3, b.seed) * 1000.0) as i64);
        let n = if super::building::wobble(9, b.seed) > 0.3 {
            2
        } else {
            1
        };
        for w in walls.into_iter().take(n) {
            let (da, db) = (w.a1 - w.a0, w.b1 - w.b0);
            let len = da.hypot(db);
            if len < 1.0 {
                continue;
            }
            // The openings on this side over every storey, then the widest gap.
            let mut cuts: Vec<(f64, f64)> = s
                .storeys
                .iter()
                .flat_map(|st| st.walls.iter().filter(|x| x.id == w.id))
                .flat_map(|x| x.opens.iter().map(|o| (o.s0 - 0.15, o.s1 + 0.15)))
                .collect();
            cuts.sort_by(|p, q| p.0.total_cmp(&q.0));
            let (mut best, mut at, mut from) = (0.0, 0.0, 0.0);
            for (c0, c1) in cuts.iter().copied().chain([(len, len)]) {
                if c0 - from > best {
                    best = c0 - from;
                    at = (from + c0) / 2.0;
                }
                from = from.max(c1);
            }
            if best < 0.8 {
                continue;
            }
            let (fa, fb) = (w.a0 + da / len * at, w.b0 + db / len * at);
            let (mut na, mut nb) = (db / len, -da / len);
            if na * fa + nb * fb < 0.0 {
                (na, nb) = (-na, -nb);
            }
            let world_dir = |a: f64, bb: f64| {
                Vec3::new(
                    (ux * a + b.vx * bb) as f32,
                    0.0,
                    (uz * a + b.vz * bb) as f32,
                )
            };
            // (Round the building's own middle, where the set is placed.)
            let foot = world_dir(fa + na * 0.03, fb + nb * 0.03);
            // (Between two windows it stays a bush: up to the eaves it reads as a green ribbon.)
            let height = (b.floor_y - b.ground_y + s.top).min(best * 1.6) as f32;
            ivy.climb(
                foot,
                world_dir(da / len, db / len),
                world_dir(na, nb),
                (best * 0.9) as f32,
                height,
            );
            any = true;
        }
        if any {
            ids.push((ivy, ivy_place(b)));
        }
    }
    ids
}

/// One cell of a town in one material: near and far meshes, positions
/// relative to `origin`.
#[derive(Clone, Debug)]
pub struct TownPiece {
    /// Where the piece's meshes are placed (world metres).
    pub origin: [f64; 3],
    /// Its material.
    pub mat: BuildingMat,
    /// Every frame, beam and shutter.
    pub near: BuildingMesh,
    /// The same shapes without the small things.
    pub far: BuildingMesh,
    /// Older than the houses round it (0..1): a town wall stands for
    /// centuries while houses are rebuilt, and gathers more moss, lichen
    /// and grime ([`wall_growth`]).
    pub weather: f32,
    /// A building's inside: no moss or rain stains, drawn only near.
    pub inside: bool,
    /// Index into TownPlan::buildings for one independently culled interior.
    pub house: Option<usize>,
}

/// The town's buildings and fixtures cut into square cells `cell` metres
/// across (each building in the cell of its middle), split by material.
pub fn town_pieces(
    plan: &TownPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    cell: f64,
    dress: bool,
) -> Vec<TownPiece> {
    town_pieces_with(plan, height, cell, dress, dress, false)
}

/// [`town_pieces`], with the dressing's hens drawn only when `hens`.
pub fn town_pieces_hens(
    plan: &TownPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    cell: f64,
    dress: bool,
    hens: bool,
) -> Vec<TownPiece> {
    town_pieces_with(plan, height, cell, dress, hens, false)
}

/// [`town_pieces`]; `hens`: the dressing's hens; `interiors`: the
/// [`enterable`](super::interior::enterable) buildings drawn open with their
/// insides (pieces marked `inside`).
pub fn town_pieces_with(
    plan: &TownPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    cell: f64,
    dress: bool,
    hens: bool,
    interiors: bool,
) -> Vec<TownPiece> {
    let key = |x: f64, z: f64| ((x / cell).floor() as i64, (z / cell).floor() as i64);
    let mut cells: Vec<(i64, i64)> = plan
        .buildings
        .iter()
        .map(|b| key(b.cx, b.cz))
        .chain(plan.fixtures.iter().map(|f| key(f.x, f.z)))
        .chain(
            plan.yards
                .iter()
                .flat_map(|y| y.outer.chunks_exact(2).map(|p| key(p[0], p[1]))),
        )
        .chain(plan.farmland.props.iter().map(|p| {
            let [x, z] = p.at();
            key(x, z)
        }))
        .collect();
    cells.sort_unstable();
    cells.dedup();
    let per_cell: Vec<Vec<TownPiece>> = crate::parallel::shared_out(|| {
        cells
            .par_iter()
            .map(|&(i, j)| {
                // (At the ground's height: a piece picks its near or far mesh by
                // the camera's distance to this point, on a hill as on a plain.)
                let (ox, oz) = ((i as f64 + 0.5) * cell, (j as f64 + 0.5) * cell);
                let origin = [ox, height(ox, oz), oz];
                // What stands on the quay stands on the paving, not on the seabed.
                let stands_at = |x, z| {
                    plan.harbour
                        .as_ref()
                        .and_then(|h| h.floor(x, z))
                        .unwrap_or_else(|| height(x, z))
                };
                let mut near = BuildingMesh::default();
                let mut far = BuildingMesh::default();
                let mut inner = Vec::new();
                for (index, b) in plan
                    .buildings
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| key(b.cx, b.cz) == (i, j))
                {
                    let ends = Ends::of(plan, b);
                    if interiors && b.form == BuildingForm::Framed && super::interior::enterable(b)
                    {
                        near.append(&building_mesh_on(b, origin, dress, true, &stands_at, &ends));
                        let inside =
                            super::interior::plan_interior(b, super::interior::InteriorUse::Own);
                        let centre = [b.cx, height(b.cx, b.cz), b.cz];
                        let mesh = super::interior::interior_mesh(&inside, b, centre, dress);
                        for (k, near) in split_by_mat(&mesh)
                            .into_iter()
                            .enumerate()
                            .filter(|(_, n)| !n.index.is_empty())
                        {
                            inner.push(TownPiece {
                                origin: centre,
                                mat: BuildingMat::ALL[k],
                                near,
                                far: BuildingMesh::default(),
                                weather: 0.,
                                inside: true,
                                house: Some(index),
                            });
                        }
                    } else {
                        near.append(&building_mesh_on(
                            b, origin, dress, false, &stands_at, &ends,
                        ));
                    }
                    far.append(&far_mesh_on(b, origin, &ends));
                }
                let take = |x: f64, z: f64| key(x, z) == (i, j);
                if dress {
                    near.append(&yard_fences(plan, height, origin, &take));
                }
                // Paddock fences and haystacks (a fence in the cell of its first post).
                for p in &plan.farmland.props {
                    let [x, z] = p.at();
                    if take(x, z) {
                        near.append(&super::farmland::prop_mesh(p, origin, true));
                        far.append(&super::farmland::prop_mesh(p, origin, false));
                    }
                }
                let (coops, rest): (Vec<Fixture>, Vec<Fixture>) =
                    (plan.fixtures.iter().copied()).partition(|x| x.kind == FixtureKind::Chickens);
                near.append(&fixture_mesh_with(
                    &rest, &stands_at, origin, true, dress, &take,
                ));
                near.append(&fixture_mesh_with(
                    &coops,
                    &stands_at,
                    origin,
                    true,
                    dress && hens,
                    &take,
                ));
                far.append(&fixture_mesh_with(
                    &plan.fixtures,
                    &stands_at,
                    origin,
                    false,
                    false,
                    &take,
                ));
                let (near, far) = (split_by_mat(&near), split_by_mat(&far));
                near.into_iter()
                    .zip(far)
                    .enumerate()
                    .filter(|(_, (n, f))| !n.index.is_empty() || !f.index.is_empty())
                    .map(|(k, (near, far))| TownPiece {
                        origin,
                        mat: BuildingMat::ALL[k],
                        near,
                        far,
                        weather: 0.0,
                        inside: false,
                        house: None,
                    })
                    .chain(inner)
                    .collect()
            })
            .collect()
    });
    let mut pieces: Vec<TownPiece> = per_cell.into_iter().flatten().collect();
    // The wall: its stretches, towers and gates cut into the same cells, the
    // gates' leaves standing open.
    if let Some(w) = &plan.wall {
        // The cells of the very spots wall_mesh picks by (a stretch by its
        // middle, which can lie in a cell holding none of the ring's corners).
        let mut wcells: Vec<(i64, i64)> = super::town_wall::wall_spots(w)
            .iter()
            .map(|p| key(p[0], p[1]))
            .collect();
        wcells.sort_unstable();
        wcells.dedup();
        let leaves: Vec<_> = w
            .gates
            .iter()
            .map(|g| (key(g.x, g.z), super::town_wall::gate_leaves(w, g)))
            .collect();
        let per_cell: Vec<Vec<TownPiece>> = crate::parallel::shared_out(|| {
            wcells
                .par_iter()
                .map(|&(i, j)| {
                    let (ox, oz) = ((i as f64 + 0.5) * cell, (j as f64 + 0.5) * cell);
                    let origin = [ox, height(ox, oz), oz];
                    let take = |x: f64, z: f64| key(x, z) == (i, j);
                    let mut near = super::town_wall::wall_mesh(w, height, origin, true, &take);
                    let mut far = super::town_wall::wall_mesh(w, height, origin, false, &take);
                    for (_, ls) in leaves.iter().filter(|(k, _)| *k == (i, j)) {
                        for l in ls {
                            let m = l.turned(0.92, origin);
                            near.append(&m);
                            far.append(&m);
                        }
                    }
                    let (near, far) = (split_by_mat(&near), split_by_mat(&far));
                    near.into_iter()
                        .zip(far)
                        .enumerate()
                        .filter(|(_, (n, f))| !n.index.is_empty() || !f.index.is_empty())
                        .map(|(k, (near, far))| TownPiece {
                            origin,
                            mat: BuildingMat::ALL[k],
                            near,
                            far,
                            weather: 1.0,
                            inside: false,
                            house: None,
                        })
                        .collect()
                })
                .collect()
        });
        pieces.extend(per_cell.into_iter().flatten());
    }
    // A war town's arena and dressing, cut into the same cells.
    if let Some(fp) = &plan.fortress {
        let mut fcells: Vec<(i64, i64)> = fp
            .pieces
            .iter()
            .map(|p| key(p.x, p.z))
            .chain(fp.arena.iter().map(|a| key(a.x, a.z)))
            .chain(fp.litter.iter().map(|l| key(l.x, l.z)))
            .collect();
        fcells.sort_unstable();
        fcells.dedup();
        let per_cell: Vec<Vec<TownPiece>> = crate::parallel::shared_out(|| {
            fcells
                .par_iter()
                .map(|&(i, j)| {
                    let (ox, oz) = ((i as f64 + 0.5) * cell, (j as f64 + 0.5) * cell);
                    let origin = [ox, height(ox, oz), oz];
                    let take = |x: f64, z: f64| key(x, z) == (i, j);
                    let near =
                        super::fortress::fortress_mesh(plan, fp, height, origin, true, &take);
                    let far =
                        super::fortress::fortress_mesh(plan, fp, height, origin, false, &take);
                    let (near, far) = (split_by_mat(&near), split_by_mat(&far));
                    near.into_iter()
                        .zip(far)
                        .enumerate()
                        .filter(|(_, (n, f))| !n.index.is_empty() || !f.index.is_empty())
                        .map(|(k, (near, far))| TownPiece {
                            origin,
                            mat: BuildingMat::ALL[k],
                            near,
                            far,
                            weather: 0.6,
                            inside: false,
                            house: None,
                        })
                        .collect()
                })
                .collect()
        });
        pieces.extend(per_cell.into_iter().flatten());
    }
    if let Some(h) = &plan.harbour {
        let [qx, qz] = super::geom2::poly_centroid(&h.quay);
        let origin = [qx, height(qx, qz), qz];
        let mut tiles = std::collections::BTreeMap::new();
        for (lod, detail) in [true, false].into_iter().enumerate() {
            let mesh = super::harbour::harbour_mesh(h, height, origin, detail);
            // The same source index can belong to multiple cells and levels.
            let mut remap = crate::fast_map::HashMap::default();
            for tri in mesh.index.chunks_exact(3) {
                let centre = tri
                    .iter()
                    .map(|&v| Vec3::from_array(mesh.position[v as usize]))
                    .sum::<Vec3>()
                    / 3.;
                let (i, j) = key(qx + centre.x as f64, qz + centre.z as f64);
                let k = mesh.mat[tri[0] as usize] as usize;
                let entry = tiles.entry((i, j, k)).or_insert_with(|| {
                    let x = (i as f64 + 0.5) * cell;
                    let z = (j as f64 + 0.5) * cell;
                    (
                        [x, height(x, z), z],
                        [BuildingMesh::default(), BuildingMesh::default()],
                    )
                });
                let (at, levels) = entry;
                let dst = &mut levels[lod];
                for &v in tri {
                    let v = v as usize;
                    let index = remap.entry((i, j, k, v)).or_insert_with(|| {
                        let index = dst.position.len() as u32;
                        dst.position.push(std::array::from_fn(|axis| {
                            (mesh.position[v][axis] as f64 + origin[axis] - at[axis]) as f32
                        }));
                        dst.normal.push(mesh.normal[v]);
                        dst.uv.push(mesh.uv[v]);
                        dst.mat.push(mesh.mat[v]);
                        dst.tint.push(mesh.tint[v]);
                        #[cfg(test)]
                        dst.drawn_at.extend(mesh.drawn_at.get(v));
                        index
                    });
                    dst.index.push(*index);
                }
            }
        }
        pieces.extend(
            tiles
                .into_iter()
                .map(|((_, _, k), (origin, [near, far]))| TownPiece {
                    origin,
                    mat: BuildingMat::ALL[k],
                    near,
                    far,
                    weather: 0.,
                    inside: false,
                    house: None,
                }),
        );
    }
    pieces
}

/// One mesh per material, in [`BuildingMat::ALL`] order.
pub fn split_by_mat(m: &BuildingMesh) -> Vec<BuildingMesh> {
    let mut out: Vec<BuildingMesh> = (0..BUILDING_MAT_COUNT)
        .map(|_| BuildingMesh::default())
        .collect();
    // (A vertex belongs to one material: every triangle's corners share theirs.)
    let mut remap = vec![u32::MAX; m.position.len()];
    for tri in m.index.chunks_exact(3) {
        let k = m.mat[tri[0] as usize] as usize;
        let o = &mut out[k];
        for &v in tri {
            let v = v as usize;
            if remap[v] == u32::MAX {
                remap[v] = o.position.len() as u32;
                o.position.push(m.position[v]);
                o.normal.push(m.normal[v]);
                o.uv.push(m.uv[v]);
                o.mat.push(m.mat[v]);
                o.tint.push(m.tint[v]);
                #[cfg(test)]
                o.drawn_at.extend(m.drawn_at.get(v));
            }
            o.index.push(remap[v]);
        }
    }
    out
}

/// A tint lifted onto the oak layer's own colour (the layer is already dark
/// oak: the timbers' tints would take it near black). The layer brings the
/// wood's brown; the tint mostly says how light the wood is.
pub(crate) fn oak_tint(c: [u8; 3]) -> [u8; 3] {
    let grey = c.iter().map(|&v| v as f64).sum::<f64>() / 3.0;
    c.map(|v| {
        let v = grey + (v as f64 - grey) * 0.4;
        (255.0 * (v / 150.0).min(1.0).sqrt()).round() as u8
    })
}

/// The same for iron, whose layer is as dark as the metal.
fn iron_tint(c: [u8; 3]) -> [u8; 3] {
    c.map(|v| (255.0 * (v as f64 / 130.0).min(1.0).sqrt()).round() as u8)
}

/// An Engine mesh of one material's triangles, textured with its layer
/// through its uvs (metres over the layer's tile) and tinted per vertex.
pub fn engine_mesh(m: &BuildingMesh, mat: BuildingMat, age: f32) -> EngineResult<Mesh> {
    engine_mesh_grown(m, mat, material_growth(mat, age))
}

/// [`engine_mesh`] with a chosen growth.
pub fn engine_mesh_grown(m: &BuildingMesh, mat: BuildingMat, growth: Growth) -> EngineResult<Mesh> {
    let leaves = mat == BuildingMat::Leaf;
    let tex = (!leaves).then(|| layer(material_layer(mat)));
    let tile = tex.as_ref().map_or(1.0, |t| t.tile_metres);
    let mut mesh = Mesh::new();
    let mut ids = Vec::with_capacity(m.position.len());
    for i in 0..m.position.len() {
        let id = mesh.add_point(m.position[i])?;
        mesh.set_point_normal(id, m.normal[i])?;
        mesh.set_point_uv(id, [m.uv[i][0] / tile, m.uv[i][1] / tile])?;
        let t = if mat == BuildingMat::Oak {
            oak_tint(m.tint[i])
        } else if mat == BuildingMat::Iron {
            iron_tint(m.tint[i])
        } else {
            m.tint[i]
        };
        mesh.set_point_color(id, Color::rgb(t[0], t[1], t[2]))?;
        ids.push(id);
    }
    for t in m.index.chunks_exact(3) {
        mesh.add_triangle(ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize])?;
    }
    let Some(tex) = tex else {
        super::building::greenery::dress_leaves(&mut mesh, m)?;
        return Ok(mesh);
    };
    tex.apply_uv(&mut mesh)?;
    if !growth.is_none() {
        mesh.set_growth(growth)?;
    }
    Ok(mesh)
}

/// How far (m) a town's near meshes are drawn before the far ones take over,
/// and how far the far ones reach.
pub const TOWN_NEAR: f32 = 140.0;
/// How far the far meshes reach (m).
pub const TOWN_FAR: f32 = 3000.0;
/// How far a building's inside is drawn (m).
pub const INSIDE_NEAR: f32 = 70.0;
/// How bright a window's pane glows seen from inside, by day.
pub const INSIDE_PANE_GLOW: f32 = 2.5;
/// The glow channel of the panes seen from inside: dim it with the day
/// ([`World::set_glow_channel`]) so the windows go dark at night.
pub const DAYLIGHT_GLOW_CHANNEL: u8 = 14;
/// The glow channel of the lit windows seen from outside
/// ([`TownLook::lit_windows`]): 0 by day, 1 at night.
pub const NIGHT_WINDOW_GLOW_CHANNEL: u8 = 13;
/// How bright a lit window glows at night (its colour is the lamp light).
pub const NIGHT_WINDOW_GLOW: f32 = 1.1;

/// Gives a mesh's lit panes (tinted [`LIT_PANE`](super::building::LIT_PANE))
/// their night glow. `m` is the [`BuildingMesh`] the mesh was made from.
fn light_windows(mesh: &mut Mesh, m: &BuildingMesh) {
    if !m.tint.contains(&super::building::LIT_PANE) {
        return;
    }
    let lit = SurfaceMaterial {
        emission: NIGHT_WINDOW_GLOW,
        ..SurfaceMaterial::DEFAULT
    }
    .on_glow_channel(NIGHT_WINDOW_GLOW_CHANNEL);
    let base = mesh.surface_material();
    let overrides = (m.tint.iter())
        .map(|t| {
            if *t == super::building::LIT_PANE {
                lit
            } else {
                base
            }
        })
        .collect();
    mesh.set_surface_overrides(overrides);
}

/// Spawns a planned town's buildings and fixtures: one LOD set per cell and
/// material, with the [`TownLook::default`] look. Returns the sets.
pub fn spawn_town(
    world: &mut World,
    plan: &TownPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
) -> EngineResult<Vec<LodId>> {
    spawn_town_with(world, plan, height, TownLook::default())
}

/// Makes a town solid: a fixed collider box for each of
/// [`town_solids`](super::solids::town_solids) (houses, open buildings'
/// walls, floors, stairs and furniture, fixtures, the town wall, the farms'
/// paddock fences and haystacks). Pass the same `interiors` as the
/// [`TownLook`] the town is drawn with. The yard fences need the ground:
/// [`spawn_town_solids_on`].
pub fn spawn_town_solids(
    world: &mut World,
    plan: &TownPlan,
    interiors: bool,
) -> EngineResult<Vec<crate::world::ColliderBox>> {
    spawn_solid_boxes(world, super::solids::town_solids(plan, interiors))
}

/// [`spawn_town_solids`] on the ground `height` gives
/// ([`town_solids_on`](super::solids::town_solids_on)), which adds what the
/// plan alone cannot place: the fences or hedges round the back yards, as a
/// dressed town draws them. Use this one when you have the ground function.
pub fn spawn_town_solids_on(
    world: &mut World,
    plan: &TownPlan,
    interiors: bool,
    height: &dyn Fn(f64, f64) -> f64,
) -> EngineResult<Vec<crate::world::ColliderBox>> {
    spawn_solid_boxes(
        world,
        super::solids::town_solids_on(plan, interiors, height),
    )
}

/// A collider box for each of `boxes`.
pub fn spawn_solid_boxes(
    world: &mut World,
    boxes: Vec<super::solids::SolidBox>,
) -> EngineResult<Vec<crate::world::ColliderBox>> {
    boxes.iter().map(|s| add_solid(world, s)).collect()
}

/// A camp one cannot walk through: every post of [`CampPlan::solids`]
/// (palisade, tent poles, fires, totems, logs, standing stones) as a
/// collider box. The camp's life spots lie clear of them.
///
/// [`CampPlan::solids`]: super::camp::CampPlan::solids
pub fn spawn_camp_solids(
    world: &mut World,
    plan: &super::camp::CampPlan,
) -> EngineResult<Vec<crate::world::ColliderBox>> {
    plan.solids()
        .iter()
        .map(|s| {
            let (at, half) = camp_box(s);
            world.add_collider_box(at, half)
        })
        .collect()
}

/// A post of a camp as [`World::add_collider_box`] takes it.
fn camp_box(s: &super::camp::CampSolid) -> (Place, Vec3) {
    let (r, half) = (s.radius as f32, s.height as f32 * 0.5);
    let at = Place::new(s.foot[0] as f32, s.foot[1] as f32 + half, s.foot[2] as f32);
    (at, Vec3::new(r, half, r))
}

/// [`spawn_town`] with a chosen look.
pub fn spawn_town_with(
    world: &mut World,
    plan: &TownPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    look: TownLook,
) -> EngineResult<Vec<LodId>> {
    let mut spawned = SpawnedTown::default();
    for mut set in prepared_sets(plan, height, look, None)? {
        // This convenience API returns only LOD handles. The streamed
        // API owns rooms and their portals through SpawnedTown.
        set.house = None;
        set.fetch().spawn(world, &mut spawned)?;
    }
    Ok(spawned.sets)
}

/// A town's pieces, insides and ivy, each made ready to spawn. A piece is
/// turned into its meshes and dropped one at a time per worker: a town is
/// some nine million vertices, and holding every stage of all of it at
/// once took gigabytes.
fn prepared_sets(
    plan: &TownPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    look: TownLook,
    gaps: Option<&Gaps>,
) -> EngineResult<Vec<PreparedSet>> {
    let place = |o: [f64; 3]| Place::new(o[0] as f32, o[1] as f32, o[2] as f32);
    let pieces = town_pieces_with(
        plan,
        height,
        48.0,
        look.dress,
        look.dress && look.hens,
        look.interiors,
    );
    let rooms: Vec<_> = plan
        .buildings
        .iter()
        .map(|b| {
            (look.interiors && b.form == BuildingForm::Framed && super::interior::enterable(b))
                .then(|| Arc::new(HouseRoom::new(b)))
        })
        .collect();
    let doorways: Vec<Doorway> = (rooms.iter().flatten())
        .flat_map(|r| r.openings.iter().filter(|o| o.1))
        .map(|(corners, _)| Doorway::new(corners))
        .collect();
    let flights: Vec<StairWay> = (plan.buildings.iter().zip(&rooms))
        .filter(|(_, r)| r.is_some())
        .flat_map(|(b, _)| StairWay::all(b))
        .collect();
    let mut sets: Vec<PreparedSet> = crate::parallel::shared_out(|| {
        pieces
            .into_par_iter()
            .map(|p| {
                let g = if p.inside {
                    Growth::default()
                } else {
                    wall_growth(p.mat, look.age, p.weather)
                };
                let mut near = engine_mesh_grown(&p.near, p.mat, g)?;
                // Panes seen from inside glow with the day outside.
                let pane = p.inside && p.mat == BuildingMat::Glass;
                let at = place(p.origin);
                if pane {
                    near.set_surface_material(
                        SurfaceMaterial {
                            emission: INSIDE_PANE_GLOW,
                            ..SurfaceMaterial::DEFAULT
                        }
                        .on_glow_channel(DAYLIGHT_GLOW_CHANNEL),
                    );
                }
                // Lit windows outside glow at night.
                let lit = look.lit_windows && !p.inside && p.mat == BuildingMat::Glass;
                if lit {
                    light_windows(&mut near, &p.near);
                }
                let near = near.prepare();
                let bodies = match gaps {
                    Some(gaps) if stops(p.mat) => gaps
                        .close(&fit(near.built(), BODY_CELL_M), &at)
                        .into_iter()
                        .filter(|s| !doorways.iter().any(|d| d.meets(s)))
                        .filter(|s| !flights.iter().any(|f| f.meets(s)))
                        .collect(),
                    _ => Vec::new(),
                };
                let levels = if p.inside {
                    // Insides: only near (seen through the door and the windows).
                    vec![(near, INSIDE_NEAR)]
                } else {
                    let mut far = engine_mesh_grown(&p.far, p.mat, g)?;
                    if lit {
                        light_windows(&mut far, &p.far);
                    }
                    let far = far.prepare();
                    vec![(near, TOWN_NEAR), (far, TOWN_FAR)]
                };
                let side = if p.inside { "inside" } else { "town" };
                let mut set = PreparedSet::new(levels, at, pane);
                set.name = format!("{side} {:?}", p.mat);
                set.passable = !stops(p.mat);
                set.bodies = bodies;
                set.house = p.house.and_then(|i| rooms[i].clone().map(|r| (i, r)));
                Ok(set)
            })
            .collect::<EngineResult<_>>()
    })?;
    if look.dress {
        let ivy = crate::parallel::shared_out(|| {
            town_ivy(plan, look.age).into_par_iter().map(|(ivy, at)| {
                let levels = ivy
                    .build()?
                    .lod_levels()
                    .into_iter()
                    .map(|l| (l.mesh.prepare(), l.max_distance))
                    .collect();
                let mut set = PreparedSet::new(levels, at, false);
                set.name = "ivy".into();
                set.passable = true;
                Ok(set)
            })
        });
        sets.extend(ivy.collect::<EngineResult<Vec<_>>>()?);
    }
    Ok(sets)
}

/// About how long the bodies read off a town's pieces are (m).
const BODY_CELL_M: f32 = 0.35;

/// Whether one bumps into what is made of `mat`: leaves and cloth give way.
fn stops(mat: BuildingMat) -> bool {
    !matches!(mat, BuildingMat::Leaf | BuildingMat::Cloth)
}

/// The way through a door: what stands out of its frame must not narrow it.
struct Doorway {
    middle: Vec3,
    half: Vec3,
    yaw: glam::Quat,
}

impl Doorway {
    /// How far the way is kept clear before and behind the door (m).
    const DEEP_M: f32 = 0.9;

    /// `corners`: sill, sill, lintel, lintel.
    fn new(corners: &[Vec3; 4]) -> Self {
        let across = (corners[1] - corners[0]).with_y(0.0);
        let tall = corners[2].y - corners[0].y;
        Self {
            middle: (corners[0] + corners[2]) * 0.5,
            half: Vec3::new(across.length() * 0.5, tall * 0.5, Self::DEEP_M),
            yaw: glam::Quat::from_rotation_y(-across.z.atan2(across.x)),
        }
    }

    /// Whether the round of `s` reaches into the way.
    fn meets(&self, s: &Solid) -> bool {
        let Solid::Box { center, half, .. } = *s else {
            return false;
        };
        let d = (self.yaw.inverse() * (center - self.middle)).abs();
        let wide = half.x.hypot(half.z);
        // (A long wall beside the door is no obstacle: its own box is there.)
        d.x < self.half.x + wide.min(0.3)
            && d.z < self.half.z + wide.min(0.3)
            && d.y < self.half.y + half.y
    }
}

/// The way up a flight inside. Its slope, its rails and the walls beside it
/// are laid by hand ([`super::solids::append_open_building_solids`]): a body
/// read off the drawn joinery would only stand in it.
struct StairWay {
    /// The middle of the first riser's foot.
    foot: Vec3,
    /// Level, one metre up the flight and one across it.
    along: Vec3,
    across: Vec3,
    run: f32,
    rise: f32,
    /// A step's rise and depth.
    riser: f32,
    tread: f32,
    /// Half the way's width, between the strings.
    half: f32,
}

impl StairWay {
    /// How far the way is kept clear before and behind the flight (m).
    const ENDS_M: f32 = 0.8;
    /// How high over the slope (m).
    const HEAD_M: f32 = 2.2;

    /// Every flight of an open building.
    fn all(b: &super::town::TownBuilding) -> Vec<Self> {
        let inside = super::interior::plan_interior(b, super::interior::InteriorUse::Own);
        let flights = inside.stairs.iter();
        flights
            .map(|s| Self::new(b, s, inside.storeys[s.storey].y))
            .collect()
    }

    fn new(b: &super::town::TownBuilding, s: &InteriorStair, y: f64) -> Self {
        let at = |x: f64, side: f64| {
            let [a, bb] = s.at(x, side);
            let bb = b.crescent().map(a, bb);
            Vec3::new(
                (b.cx + b.angle.cos() * a + b.vx * bb) as f32,
                (b.floor_y + y) as f32,
                (b.cz + b.angle.sin() * a + b.vz * bb) as f32,
            )
        };
        let foot = at(0.0, 0.0);
        let along = (at(s.run(), 0.0) - foot).normalize_or_zero();
        Self {
            foot,
            along,
            across: Vec3::Y.cross(along),
            run: s.run() as f32,
            rise: s.rise() as f32,
            riser: s.riser as f32,
            tread: s.tread as f32,
            half: (s.w / 2.0 - STRING_T) as f32,
        }
    }

    /// Whether `s` stands in the way (or nearly: it is taken by its bounds
    /// along the flight).
    fn meets(&self, s: &Solid) -> bool {
        let Solid::Box {
            center,
            half,
            yaw_deg,
        } = *s
        else {
            return false;
        };
        let turn = glam::Quat::from_rotation_y(yaw_deg.to_radians());
        let d = center - self.foot;
        let span = |v: Vec3| {
            let (m, r) = (
                d.dot(v),
                (turn * Vec3::X).dot(v).abs() * half.x + (turn * Vec3::Z).dot(v).abs() * half.z,
            );
            (m - r, m + r)
        };
        let ((x0, x1), (s0, s1)) = (span(self.along), span(self.across));
        // What only fills the stair under its slope may stay.
        let slope = |x: f32| (self.riser * (x / self.tread + 1.0)).clamp(0.0, self.rise);
        s0 < self.half
            && s1 > -self.half
            && x0 < self.run + Self::ENDS_M
            && x1 > -Self::ENDS_M
            && d.y + half.y > slope(x0) + 0.02
            && d.y - half.y < slope(x1) + Self::HEAD_M
    }
}

/// The same for a camp's tents, which are small and low (m).
const CAMP_CELL_M: f32 = 0.3;

/// Vertices fetched from the file at a time, ahead of their turn (some ten
/// frames of [`HandOver::default`], 40 MB).
const FETCH_VERTICES: usize = 600_000;

/// One hand-over of a [`PreparedTown`]: a LOD set, or a pane seen from inside.
/// `M` is [`WaitingMesh`] until its turn comes near, then [`PreparedMesh`].
#[derive(engine_shelf::Keep)]
struct PreparedSet<M = WaitingMesh> {
    levels: Vec<(M, f32)>,
    place: Place,
    house: Option<(usize, Arc<HouseRoom>)>,
    /// Glass casts no shadow (the sun comes in through it).
    pane: bool,
    vertices: usize,
    /// What a finder calls it (a side and a material).
    name: String,
    /// Leaves and cloth: one walks through them on purpose.
    passable: bool,
    /// What stops a walker where the town's own boxes leave it open.
    bodies: Vec<Solid>,
}

/// A town built and made ready to spawn, away from the main thread
/// ([`prepare_town`]). [`Self::spawn_some`] hands it to the world a little
/// each frame, so a town that comes into view costs no frame.
///
/// The pieces wait in a temporary file ([`crate::spill`]; a big town is a
/// gigabyte of them) and are fetched on a background thread a little ahead
/// of their turn.
pub struct PreparedTown {
    sets: VecDeque<PreparedSet>,
    /// On their way out of the file: how many, and the job.
    coming: Option<(usize, Job<Vec<PreparedSet<PreparedMesh>>>)>,
    /// Next in turn, before those coming.
    here: VecDeque<PreparedSet<PreparedMesh>>,
    solids: std::collections::VecDeque<SolidBox>,
}

/// Before any of it is handed over.
impl Keep for PreparedTown {
    fn put(&self, out: &mut Out) {
        debug_assert!(
            self.coming.is_none() && self.here.is_empty(),
            "a town is kept before it is handed over"
        );
        self.sets.put(out);
        self.solids.put(out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        Ok(Self {
            sets: Keep::take(from)?,
            coming: None,
            here: VecDeque::new(),
            solids: Keep::take(from)?,
        })
    }
}

/// What a [`PreparedTown`] has put into the world so far: keep it to take
/// the town out again ([`Self::despawn`]).
#[derive(Debug, Default)]
pub struct SpawnedTown {
    /// The LOD sets (pieces, insides, ivy).
    pub sets: Vec<LodId>,
    /// Interior rooms by building index, released with the town.
    pub rooms: std::collections::BTreeMap<usize, RoomId>,
    /// Sill centres and door portals, open until a moving door takes over.
    pub doors: Vec<(Vec3, OpeningId)>,
    /// Additional plain entities owned by the application.
    pub panes: Vec<EntityId>,
    /// The collider boxes.
    pub solids: Vec<ColliderBox>,
    /// What stops a walker where those leave it open, set by set.
    pub bodies: Vec<SolidsId>,
}

impl SpawnedTown {
    /// Takes everything out of the world again.
    pub fn despawn(&mut self, world: &mut World) {
        for id in self.sets.drain(..) {
            world.despawn_lod(id);
        }
        for (_, room) in std::mem::take(&mut self.rooms) {
            world.remove_room(room);
        }
        self.doors.clear();
        for e in self.panes.drain(..) {
            world.despawn(e);
        }
        for c in self.solids.drain(..) {
            world.remove_collider_box(c);
        }
        for b in self.bodies.drain(..) {
            world.remove_solids(b);
        }
    }
}

/// How much of a [`PreparedTown`] one frame takes in
/// ([`PreparedTown::spawn_some`]). Every call hands over at least one thing,
/// but for a frame in which the next pieces are still being fetched, and
/// during play at most one picture that is new to the graphics card
/// ([`World::picture_budget_spent`]). [`Self::spare`] is the one for play.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandOver {
    /// Stop once the hand-over itself has taken this long (seconds).
    pub seconds: f32,
    /// Stop once this many vertices are handed over: what the renderer has
    /// to upload in the same frame.
    pub vertices: usize,
    /// Collider boxes per call, at most.
    pub solids: usize,
}

impl HandOver {
    /// What this frame can take in beside the game: the default, for no
    /// longer than the frame has time to spare ([`World::spare_ms`]).
    /// `None` in a frame that has none: ask again in the next one.
    pub fn spare(world: &mut World) -> Option<Self> {
        let seconds = world.spare_ms("houses") / 1000.0;
        let most = Self::default();
        (seconds > 0.0).then(|| Self {
            seconds: most.seconds.min(seconds),
            ..most
        })
    }
}

impl Default for HandOver {
    /// For a running game: 2 ms, 60 000 vertices, 64 boxes a frame.
    fn default() -> Self {
        Self {
            seconds: 0.002,
            vertices: 60_000,
            solids: 64,
        }
    }
}

/// Builds a town ready to spawn: everything [`spawn_town_with`] makes (and
/// with `solids` everything [`spawn_town_solids_on`] adds), with the slow work
/// done here. Needs no [`World`], so call it on a thread of your own
/// (mark it with [`crate::parallel::background_thread`]); its loops run on
/// the engine's background workers, which give way to the frame.
///
/// ```no_run
/// # use engine::prelude::*;
/// # use engine::settlement::draw::{prepare_town, HandOver, PreparedTown, SpawnedTown, TownLook};
/// # use engine::settlement::town::TownPlan;
/// # fn demo(world: &mut World, plan: std::sync::Arc<TownPlan>) -> EngineResult<()> {
/// // When the town comes within reach: start building it.
/// let build = engine::parallel::Job::start("town", move || {
///     prepare_town(&plan, &|_, _| 0.0, TownLook::default(), true)
/// })?;
/// // Later, once `build.poll()` has it: a little every frame.
/// let mut town: PreparedTown = build.wait().map_err(EngineError::InvalidValue)??;
/// let mut spawned = SpawnedTown::default();
/// if let Some(some) = HandOver::spare(world) {
///     let done = town.spawn_some(world, &mut spawned, some)?;
///     # let _ = done;
/// }
/// # Ok(()) }
/// ```
pub fn prepare_town(
    plan: &TownPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    look: TownLook,
    solids: bool,
) -> EngineResult<PreparedTown> {
    let town = crate::parallel::background_pool().install(|| {
        let laid = if solids {
            // With the yard fences and hedges, which need the ground.
            super::solids::town_solids_on(plan, look.interiors, height)
        } else {
            Vec::new()
        };
        let land = |x: f32, z: f32| height(x as f64, z as f64) as f32;
        let gaps = Gaps::on_land(laid.iter().map(collider_box), &land);
        let sets = prepared_sets(plan, height, look, solids.then_some(&gaps))?;
        Ok(PreparedTown {
            sets: sets.into(),
            coming: None,
            here: VecDeque::new(),
            solids: laid.into(),
        })
    });
    // What the build used and freed goes back to the system now (glibc
    // would keep the gigabytes for later).
    #[cfg(target_os = "linux")]
    // SAFETY: malloc_trim only releases free heap pages; no pointers change.
    unsafe {
        libc::malloc_trim(0);
    }
    town
}

/// One room for all connected storeys. The facade and roof stay outside
/// the culling group. Openings use the same local axes as the house mesh.
#[derive(engine_shelf::Keep)]
struct HouseRoom {
    room: Room,
    openings: Vec<([Vec3; 4], bool)>,
}

impl HouseRoom {
    fn new(b: &super::town::TownBuilding) -> Self {
        let shape = house_shape(b);
        let point = |a: f64, y: f64, v: f64| {
            let v = b.crescent().map(a, v);
            Vec3::new(
                (b.cx + b.angle.cos() * a + b.vx * v) as f32,
                (b.floor_y + y) as f32,
                (b.cz + b.angle.sin() * a + b.vz * v) as f32,
            )
        };
        let mut openings = Vec::new();
        for level in &shape.storeys {
            for w in &level.walls {
                let (da, dv) = (w.a1 - w.a0, w.b1 - w.b0);
                let len = da.hypot(dv);
                let p =
                    |s: f64, t: f64| point(w.a0 + s * da / len, level.y0 + t, w.b0 + s * dv / len);
                for o in &w.opens {
                    openings.push((
                        [p(o.s0, o.t0), p(o.s1, o.t0), p(o.s1, o.t1), p(o.s0, o.t1)],
                        o.door,
                    ));
                }
            }
        }
        let h = shape.top * 0.5;
        let extra = (-b.hv - b.crescent().map(b.hu, -b.hv)) * 0.5;
        let room = Room::new(
            point(0., h, -extra),
            Vec3::new(b.hu as f32, h as f32, (b.hv + extra) as f32),
        )
        .rotated(glam::Quat::from_rotation_y(-b.angle as f32))
        .walled();
        Self { room, openings }
    }
}

impl PreparedSet {
    fn new(levels: Vec<(PreparedMesh, f32)>, place: Place, pane: bool) -> Self {
        let vertices = levels.iter().map(|l| l.0.vertex_count()).sum();
        Self {
            levels: levels.into_iter().map(|(m, d)| (m.into(), d)).collect(),
            place,
            pane,
            house: None,
            vertices,
            name: String::new(),
            passable: false,
            bodies: Vec::new(),
        }
    }

    /// Back in memory, for its turn.
    fn fetch(self) -> PreparedSet<PreparedMesh> {
        PreparedSet {
            levels: self
                .levels
                .into_iter()
                .map(|(m, d)| (m.into(), d))
                .collect(),
            place: self.place,
            house: self.house,
            pane: self.pane,
            vertices: self.vertices,
            name: self.name,
            passable: self.passable,
            bodies: self.bodies,
        }
    }
}

impl PreparedSet<PreparedMesh> {
    /// Into the world; what it made is added to `into`.
    fn spawn(self, world: &mut World, into: &mut SpawnedTown) -> EngineResult<()> {
        let id = world.spawn_lod_prepared(self.levels)?;
        into.sets.push(id);
        world.set_lod_places(id, &[self.place])?;
        world.set_lod_detail_unload(id, true)?;
        for level in world.lod_levels(id)? {
            world.set_name(level, self.name.as_str());
            world.set_passable(level, self.passable)?;
        }
        if !self.bodies.is_empty() {
            into.bodies.push(world.add_solids(self.bodies)?);
        }
        if self.pane || self.house.is_some() {
            let room = if let Some((index, house)) = self.house {
                Some(if let Some(&r) = into.rooms.get(&index) {
                    r
                } else {
                    let r = world.add_room(house.room)?;
                    into.rooms.insert(index, r);
                    for &(corners, door) in &house.openings {
                        let op = world.add_opening(Opening::door(r, None, corners), true)?;
                        if door {
                            into.doors.push(((corners[0] + corners[1]) * 0.5, op));
                        }
                    }
                    r
                })
            } else {
                None
            };
            for e in world.lod_levels(id)? {
                if self.pane {
                    world.set_casts_shadow(e, false)?;
                }
                if room.is_some() {
                    world.set_room(e, room)?;
                }
            }
        }
        Ok(())
    }
}

impl PreparedTown {
    /// How many hand-overs are left (sets, and boxes).
    pub fn left(&self) -> (usize, usize) {
        let coming = self.coming.as_ref().map_or(0, |c| c.0);
        (
            self.sets.len() + coming + self.here.len(),
            self.solids.len(),
        )
    }

    /// True once everything is in the world.
    pub fn is_done(&self) -> bool {
        self.left() == (0, 0)
    }

    /// The next set to hand over; `None` while it is being fetched (or when
    /// none is left). Keeps [`FETCH_VERTICES`] on their way ahead of need.
    fn next_set(&mut self) -> EngineResult<Option<PreparedSet<PreparedMesh>>> {
        if crate::verify::steady_frames() {
            // The same frames every run: no thread decides what is ready.
            return Ok(self.sets.pop_front().map(PreparedSet::fetch));
        }
        if let Some(done) = self.coming.as_ref().and_then(|(_, job)| job.poll()) {
            self.coming = None;
            self.here.extend(done.map_err(EngineError::InvalidValue)?);
        }
        let ahead: usize = self.here.iter().map(|s| s.vertices).sum();
        if self.coming.is_none() && ahead < FETCH_VERTICES && !self.sets.is_empty() {
            let (mut next, mut vertices) = (Vec::new(), 0);
            while vertices < FETCH_VERTICES {
                let Some(set) = self.sets.pop_front() else {
                    break;
                };
                vertices += set.vertices;
                next.push(set);
            }
            let count = next.len();
            let job = Job::start("engine-town-pieces", move || {
                next.into_iter().map(PreparedSet::fetch).collect()
            });
            let job = job.map_err(|e| EngineError::InvalidValue(e.to_string()))?;
            self.coming = Some((count, job));
        }
        Ok(self.here.pop_front())
    }

    /// Hands over what is nearest to (x, z) first: call it once before the
    /// first [`Self::spawn_some`], with where the player is.
    pub fn nearest_first(&mut self, x: f64, z: f64) {
        let d = |px: f64, pz: f64| (px - x).hypot(pz - z);
        self.sets.make_contiguous().sort_by(|p, q| {
            let (p, q) = (p.place.position, q.place.position);
            d(p.x as f64, p.z as f64).total_cmp(&d(q.x as f64, q.z as f64))
        });
        self.solids
            .make_contiguous()
            .sort_by(|p, q| d(p.center[0], p.center[2]).total_cmp(&d(q.center[0], q.center[2])));
    }

    /// Puts the next part of the town into the world: its solid boxes
    /// first (so nobody walks into a house that is drawn already), then
    /// its pieces, until `budget` is spent. What it spawned is added to
    /// `into`. True once the whole town is in.
    pub fn spawn_some(
        &mut self,
        world: &mut World,
        into: &mut SpawnedTown,
        budget: HandOver,
    ) -> EngineResult<bool> {
        let start = crate::platform::time::Instant::now();
        let done = self.spawn_since(start, world, into, budget);
        world.spend_spare(start);
        done
    }

    fn spawn_since(
        &mut self,
        start: crate::platform::time::Instant,
        world: &mut World,
        into: &mut SpawnedTown,
        budget: HandOver,
    ) -> EngineResult<bool> {
        let spent =
            |start: crate::platform::time::Instant| start.elapsed().as_secs_f32() >= budget.seconds;
        let mut boxes = 0;
        while let Some(s) = self.solids.pop_front() {
            into.solids.push(add_solid(world, &s)?);
            boxes += 1;
            if boxes >= budget.solids.max(1) || spent(start) {
                return Ok(self.is_done());
            }
        }
        if boxes > 0 {
            return Ok(self.is_done());
        }
        let mut vertices = 0;
        while let Some(set) = self.next_set()? {
            vertices += set.vertices;
            set.spawn(world, into)?;
            if vertices >= budget.vertices || spent(start) || world.picture_budget_spent() {
                break;
            }
        }
        Ok(self.is_done())
    }
}

/// One of a town's solid boxes as [`World::add_collider_box`] takes it.
fn collider_box(s: &SolidBox) -> (Place, Vec3) {
    let at = Place::new(s.center[0] as f32, s.center[1] as f32, s.center[2] as f32)
        .with_yaw_deg(s.yaw_deg as f32)
        // Place's pitch lowers +Z; a SolidBox's lifts it.
        .with_pitch_deg(-s.pitch_deg as f32);
    (at, Vec3::from_array(s.half.map(|v| v as f32)))
}

/// One of a town's solid boxes as a collider.
fn add_solid(world: &mut World, s: &SolidBox) -> EngineResult<ColliderBox> {
    let (at, half) = collider_box(s);
    world.add_collider_box(at, half)
}

/// A camp's near and far meshes, in material order, with their common origin.
/// Mutate only via [`prepare_camp`] and [`PreparedCamp::spawn`].
pub struct PreparedCamp {
    place: Place,
    /// Each with its material and both its levels.
    sets: Vec<(BuildingMat, [(PreparedMesh, f32); 2])>,
    bodies: Vec<Solid>,
}

/// Build a planned camp on a worker, without a [`World`]. Ground sampling,
/// material assignment and vertex preparation all finish here.
pub fn prepare_camp(
    plan: &super::camp::CampPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    age: f32,
) -> EngineResult<PreparedCamp> {
    let [cx, cz] = plan.centre;
    let origin = [cx, height(cx, cz), cz];
    let near = split_by_mat(&super::camp::camp_mesh(plan, height, origin, true));
    let far = split_by_mat(&super::camp::camp_mesh(plan, height, origin, false));
    let place = Place::new(cx as f32, origin[1] as f32, cz as f32);
    let land = |x: f32, z: f32| height(x as f64, z as f64) as f32;
    let gaps = Gaps::on_land(plan.solids().iter().map(camp_box), &land);
    let (mut sets, mut bodies) = (Vec::new(), Vec::new());
    for (k, (n, f)) in near.into_iter().zip(far).enumerate() {
        if n.index.is_empty() && f.index.is_empty() {
            continue;
        }
        let mat = BuildingMat::ALL[k];
        let near = engine_mesh(&n, mat, age)?.prepare();
        if stops(mat) {
            bodies.extend(gaps.close(&fit(near.built(), CAMP_CELL_M), &place));
        }
        let far = engine_mesh(&f, mat, age)?.prepare();
        sets.push((mat, [(near, TOWN_NEAR), (far, TOWN_FAR)]));
    }
    // Whoever sits before a tent or lies in it keeps their place.
    let taken = |s: &Solid| {
        plan.spots.iter().any(|spot| {
            let at = Vec3::new(spot.x as f32, spot.y as f32 + 0.8, spot.z as f32);
            s.distance(at) < 0.5
        })
    };
    bodies.retain(|s| !taken(s));
    Ok(PreparedCamp {
        place,
        sets,
        bodies,
    })
}

impl PreparedCamp {
    /// What stops a walker where the posts of
    /// [`CampPlan::solids`](super::camp::CampPlan::solids) leave the camp open
    /// (tent sides, low walls), clear of the spots where its people sit and
    /// sleep: for [`World::add_solids`].
    pub fn take_bodies(&mut self) -> Vec<Solid> {
        std::mem::take(&mut self.bodies)
    }

    /// Place the prepared meshes. As with [`spawn_camp`], add colliders
    /// separately with [`spawn_camp_solids`] and [`Self::take_bodies`] if the
    /// camp blocks walkers.
    pub fn spawn(self, world: &mut World) -> EngineResult<Vec<LodId>> {
        let mut ids = Vec::with_capacity(self.sets.len());
        for (mat, levels) in self.sets {
            let id = world.spawn_lod_prepared(levels.into())?;
            for level in world.lod_levels(id)? {
                world.set_name(level, format!("camp {mat:?}"));
                world.set_passable(level, !stops(mat))?;
            }
            world.set_lod_places(id, &[self.place])?;
            ids.push(id);
        }
        Ok(ids)
    }
}

/// Spawns a planned war-camp: one LOD set per material (near and far
/// meshes), placed at the camp's middle. Its fires are
/// [`CampPlan::fires`](super::camp::CampPlan::fires): add flames and lamps there.
pub fn spawn_camp(
    world: &mut World,
    plan: &super::camp::CampPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    age: f32,
) -> EngineResult<Vec<LodId>> {
    prepare_camp(plan, height, age)?.spawn(world)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{plan_town, TownSite};

    #[test]
    #[ignore = "full"]
    fn prepared_camp_keeps_both_levels_at_the_surveyed_origin() {
        use crate::settlement::camp::{plan_bivouac, BivouacSite};

        // seam-ok: a test's own thread
        let camp = crate::platform::thread::spawn(|| {
            crate::parallel::background_thread();
            let high = |x: f64, z: f64| 300.0 + 0.02 * x + 0.01 * z;
            let plan = plan_bivouac(&BivouacSite::new(1, 100., -50., 1, &high));
            prepare_camp(&plan, &high, 0.45).unwrap()
        })
        .join()
        .unwrap();
        let mut world = World::new();
        let sets = camp.spawn(&mut world).unwrap();
        assert!(!sets.is_empty());
        for set in sets {
            let levels = world.lod_levels(set).unwrap();
            assert_eq!(levels.len(), 2);
            for level in levels {
                let places = world.lod_places_of(level).unwrap();
                assert_eq!(places.len(), 1);
                assert_eq!(
                    places[0].transform.w_axis.truncate(),
                    Vec3::new(100., 301.5, -50.)
                );
            }
        }
    }

    /// A town on high ground: each piece is placed at the ground's height,
    /// so the camera's distance to it (which picks the near or the far
    /// mesh, and shows the insides) is the distance along the ground. Placed
    /// at height 0, a town 300 m up showed only its far meshes.
    #[test]
    #[ignore = "full"]
    fn a_town_on_high_ground_is_placed_at_its_ground() {
        let high = |x: f64, z: f64| 300.0 + 0.02 * x + 0.01 * z;
        let plan = plan_town(&TownSite::new(2, 0.0, 0.0, 2.0, &high));
        let pieces = town_pieces_with(&plan, &high, 48.0, true, true, true);
        assert!(pieces.iter().any(|p| p.inside), "no insides");
        for p in &pieces {
            let ground = high(p.origin[0], p.origin[2]);
            assert!(
                (p.origin[1] - ground).abs() < 1e-6,
                "a piece at height {} where the ground is at {ground}",
                p.origin[1]
            );
            // Its meshes stay round it (not 300 m above).
            for q in &p.near.position {
                assert!(
                    q[1].abs() < 40.0,
                    "a {:?} point {} m over its piece",
                    p.mat,
                    q[1]
                );
            }
        }
    }

    /// A town prepared on another thread and handed over in slices ends up
    /// as the same sets, panes and boxes as one spawned in one go, and
    /// despawns whole.
    #[test]
    #[ignore = "full"]
    fn a_prepared_town_is_the_same_town() {
        let flat = |_: f64, _: f64| 0.0;
        let plan = plan_town(&TownSite::new(2, 0.0, 0.0, 2.0, &flat));
        let look = TownLook {
            interiors: true,
            ..TownLook::default()
        };
        let mut one_go = World::new();
        let before = one_go.entity_count();
        let sets = spawn_town_with(&mut one_go, &plan, &flat, look).unwrap();
        let boxes = spawn_town_solids_on(&mut one_go, &plan, true, &flat).unwrap();
        let entities = one_go.entity_count() - before;

        let plan2 = plan.clone();
        // seam-ok: a test's own thread
        let mut town = crate::platform::thread::spawn(move || {
            crate::parallel::background_thread();
            prepare_town(&plan2, &|_, _| 0.0, look, true)
        })
        .join()
        .unwrap()
        .unwrap();
        town.nearest_first(0.0, 0.0);
        let mut world = World::new();
        let start = world.entity_count();
        let mut spawned = SpawnedTown::default();
        let budget = HandOver {
            seconds: 0.0,
            vertices: 1,
            solids: 50,
        };
        let mut calls = 0;
        while !town.spawn_some(&mut world, &mut spawned, budget).unwrap() {
            calls += 1;
            crate::platform::thread::yield_now();
            assert!(calls < 10_000_000, "the hand-over never ends");
        }
        assert!(calls > 20, "handed over in {calls} calls: no slices");
        // All panes are owned by the LOD sets.
        assert_eq!(spawned.sets.len(), sets.len());
        assert!(
            spawned.panes.is_empty(),
            "panes must use distance-limited LODs"
        );
        assert!(!spawned.rooms.is_empty() && !spawned.doors.is_empty());
        assert_eq!(spawned.solids.len(), boxes.len());
        assert_eq!(world.entity_count() - start, entities);
        spawned.despawn(&mut world);
        assert_eq!(world.room_count(), (0, 0, 0));
        assert_eq!(world.entity_count(), start, "the town left entities behind");
    }

    /// What stands out of a town's walls stops a walker, its doors do not.
    #[test]
    #[ignore = "full"]
    fn a_town_is_as_solid_as_it_looks_and_its_doors_stay_open() {
        use crate::world::{WalkThroughScan, WorldScan};
        let flat = |_: f64, _: f64| 0.0;
        let plan = plan_town(&TownSite::new(2, 0.0, 0.0, 2.0, &flat));
        let look = TownLook {
            interiors: true,
            ..TownLook::default()
        };
        let (mut world, mut spawned) = (World::new(), SpawnedTown::default());
        let mut town = prepare_town(&plan, &flat, look, true).unwrap();
        let all = HandOver {
            seconds: f32::INFINITY,
            vertices: usize::MAX,
            solids: usize::MAX,
        };
        while !town.spawn_some(&mut world, &mut spawned, all).unwrap() {
            crate::platform::thread::yield_now();
        }
        let earth = |p: Vec3| p.y <= 0.0;
        let scan = WalkThroughScan {
            world: WorldScan {
                max_triangles: 60_000_000,
                ..Default::default()
            },
            ground: Some(&earth),
            ..Default::default()
        };
        let found = world.find_walk_through_with(&scan);
        println!("{}", found.summary(60));
        let mut bare = World::new();
        spawn_town_solids_on(&mut bare, &plan, true, &flat).unwrap();
        assert!(!spawned.doors.is_empty());
        for (sill, _) in &spawned.doors {
            // (What is over a head or under a step is in nobody's way.)
            let chest = *sill + Vec3::Y;
            let near = |w: &World| {
                let here = w.solids_near(chest, 0.3);
                here.iter().filter(|s| s.distance(chest) < 0.5).count()
            };
            assert_eq!(near(&world), near(&bare), "the door at {sill} is narrowed");
        }
        assert!(found.spots.len() < 20, "{} spots", found.spots.len());
        spawned.despawn(&mut world);
        assert!(world.solids_near(Vec3::ZERO, 500.0).is_empty());
    }

    #[test]
    #[ignore = "full"]
    fn dressing_adds_outward_faces() {
        let flat = |_: f64, _: f64| 0.0;
        let plan = plan_town(&TownSite::new(3, 0.0, 0.0, 2.0, &flat));
        let tris = |dress: bool| -> usize {
            town_pieces(&plan, &flat, 48.0, dress)
                .iter()
                .map(|p| p.near.triangle_count())
                .sum()
        };
        assert!(
            tris(true) > tris(false) * 11 / 10,
            "the dressing adds little"
        );
        for p in town_pieces(&plan, &flat, 48.0, true) {
            // (A leaf card is drawn from both sides and lit as one bush.)
            if p.mat == BuildingMat::Leaf {
                continue;
            }
            let m = &p.near;
            for t in m.index.chunks_exact(3) {
                let v = [0, 1, 2].map(|k| m.position[t[k] as usize]);
                let e1 = [v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]];
                let e2 = [v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]];
                let g = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let area = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                if area < 1e-5 {
                    continue;
                }
                let n: [f32; 3] = (0..3)
                    .map(|k| t.iter().map(|&i| m.normal[i as usize][k]).sum::<f32>())
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap();
                let d = g[0] * n[0] + g[1] * n[1] + g[2] * n[2];
                assert!(
                    // (A sliver edge-on to its own normals may be off by a rounding.)
                    d >= -1e-3 * area,
                    "a {:?} triangle faces inward ({d} of {area}): {v:?} in {:?}",
                    p.mat,
                    m.tint[t[0] as usize]
                );
            }
            assert!(m.normal.iter().flatten().all(|x| x.is_finite()));
        }
    }
}

#[cfg(test)]
mod walk_in_tests {
    use super::*;
    use crate::physics::{PhysicsGround, PhysicsSettings};
    use crate::settlement::interior::{enterable, plan_interior, InteriorUse};
    use crate::settlement::town::{plan_town, BuildingForm, BuildingKind, TownBuilding, TownSite};
    use crate::world::World;
    use crate::Character;
    use glam::Vec3;

    #[test]
    #[ignore = "full"]
    fn someone_walks_up_the_steps_and_into_the_inn() {
        let flat = |_: f64, _: f64| 0.0;
        walk_in(&plan_town(&TownSite::new(7, 0.0, 0.0, 3.0, &flat)));
    }

    #[test]
    #[ignore = "full"]
    fn someone_walks_up_a_long_flight_into_an_inn_on_a_slope() {
        // The village example's rolling ground: its inn stands on a tall plinth.
        let rolling = |x: f64, z: f64| {
            2.5 * (x / 45.0).sin() + 1.8 * (z / 60.0).cos() + 0.6 * ((x + z) / 17.0).sin()
        };
        walk_in(&plan_town(&TownSite::new(3, 0.0, 0.0, 3.0, &rolling)));
    }

    /// Bodies read off the drawn rails and joists stood in the flight, and a
    /// walker hung on its steps (Cinderwick's inn, 2026-12-28).
    #[test]
    #[ignore = "full"]
    fn every_stair_of_a_drawn_town_is_walked_up_and_down() {
        let flat = |_: f64, _: f64| 0.0;
        let (mut inns, mut walks, mut bad) = (0, 0, Vec::new());
        for seed in [7, 11, 3] {
            let plan = plan_town(&TownSite::new(seed, 0.0, 0.0, 2.0, &flat));
            let look = TownLook {
                interiors: true,
                ..TownLook::default()
            };
            let (mut world, mut spawned) = (World::default(), SpawnedTown::default());
            let mut town = prepare_town(&plan, &flat, look, true).unwrap();
            let all = HandOver {
                seconds: f32::INFINITY,
                vertices: usize::MAX,
                solids: usize::MAX,
            };
            while !town.spawn_some(&mut world, &mut spawned, all).unwrap() {
                crate::platform::thread::yield_now();
            }
            let open = |b: &&TownBuilding| b.form == BuildingForm::Framed && enterable(b);
            for b in plan.buildings.iter().filter(open) {
                let inside = plan_interior(b, InteriorUse::Own);
                for s in &inside.stairs {
                    let y = inside.storeys[s.storey].y;
                    let at = |x: f64, side: f64, y: f64| {
                        let [a, bb] = s.at(x, side);
                        Vec3::new(
                            (b.cx + b.angle.cos() * a + b.vx * bb) as f32,
                            (b.floor_y + y) as f32,
                            (b.cz + b.angle.sin() * a + b.vz * bb) as f32,
                        )
                    };
                    println!("seed {seed}, {:?} {}: {s:?}", b.kind, b.id);
                    inns += (b.kind == BuildingKind::Inn) as usize;
                    // Along the middle, along either side, and slanting.
                    let off = s.w / 2.0 - 0.45;
                    for (from, to) in [(0.0, 0.0), (off, off), (-off, -off), (off, -off)] {
                        let foot = at(-0.4, from, y);
                        let head = at(s.run() + 0.4, to, y + s.rise());
                        for (a, z) in [(foot, head), (head, foot)] {
                            for speed in [1.8, 5.0] {
                                walks += 1;
                                let (end, took) = walk(&mut world, a, z, speed);
                                // (Uphill a walker loses the share a slope takes.)
                                let steep = if z.y > a.y { s.riser / s.tread } else { 0.0 };
                                let slow = 1.05 + (steep * steep) as f32;
                                if end.distance(z) > 0.35 || took > slow {
                                    bad.push(format!("{a} to {z}, {speed} m/s: at {end}, {took}"));
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(inns > 0, "no inn with a stair");
        assert!(
            bad.is_empty(),
            "{} of {walks}:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    /// Someone who climbs what they can walks straight from `a` toward `z`:
    /// where they are once they came as far (or should have, long ago), and
    /// how many times as long they took as over level ground.
    fn walk(world: &mut World, a: Vec3, z: Vec3, speed: f32) -> (Vec3, f32) {
        let body = Mesh::box_at((0.0, 0.9, 0.0), (0.6, 1.8, 0.6), crate::color::rgb(1, 1, 1));
        let id = world.spawn(body.unwrap());
        world
            .set_place(id, Place::new(a.x, a.y + 0.02, a.z))
            .unwrap();
        world
            .add_character(id, Character::default().climbs())
            .unwrap();
        let way = (z - a).with_y(0.0);
        let level_s = way.length() / speed;
        let (mut feet, mut t) = (a, 0.0);
        while (feet - a).dot(way.normalize()) < way.length() && t < level_s * 2.0 {
            world.walk(id, way.normalize() * speed).unwrap();
            world.tick_physics(1.0 / 60.0);
            t += 1.0 / 60.0;
            feet = world.world_transform(id).unwrap().w_axis.truncate();
        }
        world.despawn(id);
        (feet, t / level_s)
    }

    fn walk_in(plan: &crate::settlement::town::TownPlan) {
        let inn = plan
            .buildings
            .iter()
            .find(|b| b.form == BuildingForm::Framed && b.kind == BuildingKind::Inn && enterable(b))
            .expect("an inn");
        let g = plan_interior(inn, InteriorUse::Own).storeys[0];
        let at = |a: f64, y: f64, bb: f64| {
            Vec3::new(
                (inn.cx + inn.angle.cos() * a + inn.vx * bb) as f32,
                (inn.floor_y + y) as f32,
                (inn.cz + inn.angle.sin() * a + inn.vz * bb) as f32,
            )
        };
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(inn.door_ground_y as f32),
                ..Default::default()
            })
            .unwrap();
        spawn_town_solids(&mut world, plan, true).unwrap();
        let start = at(0.0, inn.door_ground_y - inn.floor_y + 0.05, g.b0 - 4.0);
        eprintln!(
            "floor {:.2} over the door's ground, walls {:.2} from the front",
            inn.floor_y - inn.door_ground_y,
            g.b0 + inn.hv
        );
        let id = world.spawn(
            Mesh::box_at((0.0, 0.9, 0.0), (0.6, 1.8, 0.6), crate::color::rgb(1, 1, 1)).unwrap(),
        );
        world
            .set_place(id, Place::new(start.x, start.y, start.z))
            .unwrap();
        world.add_character(id, Character::default()).unwrap();
        let into = Vec3::new(inn.vx as f32, 0.0, inn.vz as f32).normalize();
        let door = at(0.0, g.y, g.b0);
        let mut feet = start;
        for i in 0..300 {
            world.walk(id, into * 2.5).unwrap();
            world.tick_physics(1.0 / 60.0);
            feet = world.world_transform(id).unwrap().w_axis.truncate();
            if i % 20 == 0 {
                eprintln!(
                    "{i}: past {:.2} up {:.2}",
                    (feet - door).dot(into),
                    feet.y - door.y
                );
            }
        }
        let past = (feet - door).dot(into);
        if past < 2.0 {
            for q in crate::settlement::solids::town_solids(plan, true) {
                let c = Vec3::new(q.center[0] as f32, q.center[1] as f32, q.center[2] as f32);
                let d = c - feet;
                let r = (q.half[0].max(q.half[2])) as f32 + 0.6;
                if d.x.abs() < r
                    && d.z.abs() < r
                    && (c.y - q.half[1] as f32) < feet.y + 1.8
                    && (c.y + q.half[1] as f32) > feet.y
                {
                    let along = d.dot(into);
                    eprintln!(
                        "near: along {along:.2} top {:.2} half {:?} yaw {:.0}",
                        c.y + q.half[1] as f32 - feet.y,
                        q.half,
                        q.yaw_deg
                    );
                }
            }
        }
        assert!(past > 2.0, "went in: {past} m past the door");
        assert!(
            (feet.y - door.y).abs() < 0.1,
            "on the floor: {}",
            feet.y - door.y
        );
    }
}
