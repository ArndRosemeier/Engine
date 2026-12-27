//! What the finders look at ([`crate::zfight`], [`crate::floating`]): the
//! meshes of the scene as they stand, and the watcher that looks again when
//! the scene changes.

use super::{Entity, EntityId, SurfaceMaterialRef, World, WorldScan};
use crate::color::Color;
use crate::fast_map::{HashMap, HashSet};
use crate::mesh::{BuiltMesh, Mesh, SurfaceMaterial};
use crate::platform::time::Duration;
use crate::portal::SpaceId;
use glam::{Mat4, Vec3, Vec4};
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

/// One mesh of the scene at one place.
pub(super) struct Standing<'a> {
    pub mesh: &'a BuiltMesh,
    pub transform: Mat4,
    pub tint: Vec4,
    entity: &'a Entity,
    /// One of many copies (an instanced mesh or a LOD set).
    pub copy: bool,
    /// Held or worn by an animated body, which holds it up.
    pub worn: bool,
    /// In the air on purpose (`World::set_airborne`).
    pub airborne: bool,
    /// Walked through on purpose (`World::set_passable`).
    pub passable: bool,
    /// Raw id of the space it is in.
    pub space: u32,
    /// Its name: an index into that space's [`Found::sources`].
    pub source: u32,
    /// Metres from the scan's centre to its nearest side.
    away: f32,
}

impl Standing<'_> {
    /// Whether its picture is cut out (leaves on a card, a net).
    pub fn cut_out(&self, world: &World) -> bool {
        let picture = self.entity.albedo.and_then(|id| world.textures.get(&id));
        picture.is_some_and(|map| map.rgba.texel_alpha().cutout)
    }

    /// The material it is drawn with, if not the plain one.
    pub fn material(&self) -> Option<SurfaceMaterialRef> {
        self.entity.material
    }

    /// What besides vertex colour sets the look: texture, material, surface.
    pub fn look(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let e = self.entity;
        format!("{:?}|{:?}|{:?}", e.albedo, e.material, self.mesh.surface).hash(&mut h);
        h.finish()
    }
}

/// The meshes a scan takes in, and what it left out.
pub(super) struct Found<'a> {
    pub standing: Vec<Standing<'a>>,
    /// Names, by space.
    pub sources: BTreeMap<u32, Vec<String>>,
    pub notes: Vec<String>,
    pub centre: Vec3,
}

/// Leaves the nearest of them that have `most` triangles together, in the
/// order they came. Some when that was not all: up to how many metres
/// nothing is missing, and how many were left out. (They were once taken as
/// the world lists them, and in a wood what stood at one's feet was not.)
fn keep_nearest(standing: &mut Vec<Standing>, most: usize) -> Option<(f32, usize)> {
    let mut near: Vec<usize> = (0..standing.len()).collect();
    near.sort_by(|a, b| standing[*a].away.total_cmp(&standing[*b].away));
    let mut triangles = 0;
    let kept = near.iter().take_while(|k| {
        triangles += standing[**k].mesh.indices.len() / 3;
        triangles <= most
    });
    let kept = kept.count();
    let reach = standing[*near.get(kept)?].away;
    let mut keep = vec![false; standing.len()];
    for k in &near[..kept] {
        keep[*k] = true;
    }
    let mut keep = keep.into_iter();
    standing.retain(|_| keep.next().unwrap_or(false));
    Some((reach, near.len() - kept))
}

impl World {
    /// The entities a finder reads: with their copies, and of LOD sets the
    /// detailed level only. Water, terrain, skinned characters and the
    /// finders' own posts are left out.
    pub(super) fn scan_meshes(&self, scan: &WorldScan) -> Found<'_> {
        let centre = scan.centre.unwrap_or_else(|| self.camera.eye());
        // LOD sets: the detailed level at every place, never the coarser
        // levels (they stand in the same spot on purpose).
        let mut lod_place: HashMap<EntityId, (crate::lod::LodId, usize)> = HashMap::default();
        for (id, set) in &self.lods {
            for (k, (e, _)) in set.levels.iter().enumerate() {
                lod_place.insert(*e, (*id, k));
            }
        }
        let mut prefab_of: HashMap<EntityId, &str> = HashMap::default();
        for (root, made) in &self.prefab_instances {
            prefab_of.insert(*root, made.prefab.as_str());
            for part in &made.parts {
                prefab_of.insert(*part, made.prefab.as_str());
            }
        }

        let mut standing: Vec<Standing> = Vec::new();
        let mut per_space: BTreeMap<u32, Vec<String>> = BTreeMap::new();
        let mut notes = Vec::new();
        let mut released = 0usize;
        for id in &self.order {
            let marks = [
                self.zfight.marks,
                self.floating.marks,
                self.walk_through.marks,
            ];
            let mark = marks.contains(&Some(*id));
            if mark || self.is_unseen(*id) {
                continue;
            }
            let Some(e) = self.entities.get(id) else {
                continue;
            };
            if matches!(e.material, Some(SurfaceMaterialRef::Water(_))) {
                continue;
            }
            let mesh: &BuiltMesh = match e.instance_of {
                Some(proto) => match self.entities.get(&proto) {
                    Some(p) => &p.mesh,
                    None => continue,
                },
                None => &e.mesh,
            };
            if mesh.indices.is_empty() {
                let owner = e.instance_of.and_then(|p| self.entities.get(&p));
                released += usize::from(!owner.unwrap_or(e).has_cpu_mesh());
                continue;
            }
            let lod = lod_place.get(id).copied();
            let copy = e.instanced || lod.is_some();
            if copy && !scan.instanced {
                continue;
            }
            let (instances, label): (Vec<(Mat4, Vec4)>, String) = match lod {
                Some((_, level)) if level > 0 => continue,
                Some((lod_id, _)) => (
                    self.lods[&lod_id]
                        .places
                        .iter()
                        .map(|i| (i.transform, tint(i.tint)))
                        .collect(),
                    format!("LOD set {} (entity {id})", lod_id.0),
                ),
                None if e.instanced => (
                    e.instances
                        .iter()
                        .map(|i| (i.transform, tint(i.tint)))
                        .collect(),
                    format!("entity {id} (instanced)"),
                ),
                None => (vec![(e.transform, Vec4::ONE)], format!("entity {id}")),
            };
            let (local_centre, local_radius) = bounds(mesh);
            // (What a stream's tile puts down is a copy of a model: what was
            // said of the model holds for it.)
            let model = e.instance_of;
            let named = |id: &EntityId| self.entity_names.get(id);
            let said = |of: &HashSet<EntityId>| {
                of.contains(id) || model.is_some_and(|model| of.contains(&model))
            };
            let name = named(id).or_else(|| model.as_ref().and_then(named));
            let (airborne, passable) = (
                said(&self.floating.airborne),
                said(&self.walk_through.passable),
            );
            let label = match (name, prefab_of.get(id)) {
                (Some(name), _) => name.clone(),
                (None, Some(p)) => format!("{label}, prefab {p:?}"),
                (None, None) if instances.len() == 1 => {
                    let c = instances[0].0.transform_point3(local_centre);
                    format!("{label} around ({:.1}, {:.1}, {:.1})", c.x, c.y, c.z)
                }
                (None, None) => label,
            };
            let space = e.space.raw();
            let worn = self.worn(*id);
            let sources = per_space.entry(space).or_default();
            let source = sources.len() as u32;
            let mut used = false;
            for (m, tint) in &instances {
                let c = m.transform_point3(local_centre);
                let scale = m
                    .x_axis
                    .truncate()
                    .length()
                    .max(m.y_axis.truncate().length())
                    .max(m.z_axis.truncate().length());
                let away = (c.distance(centre) - local_radius * scale).max(0.0);
                if scan.radius.is_some_and(|r| away > r) {
                    continue;
                }
                standing.push(Standing {
                    mesh,
                    transform: *m,
                    tint: *tint,
                    entity: e,
                    copy,
                    worn,
                    airborne,
                    passable,
                    space,
                    source,
                    away,
                });
                used = true;
            }
            if used {
                sources.push(label);
            }
        }
        if let Some((reach, left_out)) = keep_nearest(&mut standing, scan.max_triangles) {
            notes.push(format!(
                "stopped at {} triangles: all within {reach:.0} m is checked, {left_out} meshes or instances farther off are not: scan a radius or raise max_triangles",
                scan.max_triangles
            ));
        }
        if released > 0 {
            notes.push(format!(
                "{released} meshes not checked: their CPU copies were released (CpuMeshes::Keep holds them)"
            ));
        }
        Found {
            standing,
            sources: per_space,
            notes,
            centre,
        }
    }

    /// Whether a thing hangs on an animated body, directly or through others.
    fn worn(&self, id: EntityId) -> bool {
        std::iter::successors(self.parent(id), |p| self.parent(*p))
            .any(|p| self.animated.contains_key(&p))
    }

    /// Glowing posts at `spots` (position and the way the surface there
    /// faces), as one mesh in the default space.
    pub(super) fn spawn_marks(
        &mut self,
        spots: impl Iterator<Item = (Vec3, Vec3)>,
        color: Color,
    ) -> EntityId {
        let mut mesh = Mesh::new();
        for (p, n) in spots.take(super::MAX_Z_FIGHTING_MARKS) {
            // A post standing up from the spot, and a knob sitting on the
            // surface so it shows on walls and ceilings too.
            let _ = mesh.add_box(p + Vec3::Y * 1.5, (0.12, 3.0, 0.12), color);
            let _ = mesh.add_box(p + n * 0.1, (0.35, 0.35, 0.35), color);
        }
        mesh.set_surface_material(SurfaceMaterial {
            emission: 2.0,
            ..SurfaceMaterial::DEFAULT
        });
        let space = self.spawn_space;
        self.spawn_space = SpaceId::DEFAULT;
        let id = self.spawn(mesh);
        self.spawn_space = space;
        let _ = self.set_casts_shadow(id, false);
        id
    }

    /// Whether a finder's watcher runs (it reads every mesh, so CPU copies
    /// are kept meanwhile).
    pub(crate) fn scan_watching(&self) -> bool {
        self.zfight_watching() || self.float_watching() || self.walk_through_watching()
    }
}

/// How long a watcher waits before its first scan, so an app can put
/// things where they belong first (s).
const FIRST_SCAN_DELAY: f32 = 0.5;

/// A finder kept running: when to look again, and what it said last.
#[derive(Debug)]
pub(super) struct Watch {
    scan: WorldScan,
    /// Scene epoch after the finder's own posts went in.
    seen_epoch: Option<u64>,
    seen_eye: Vec3,
    cooldown: f32,
    last: Option<(usize, usize)>,
}

impl Watch {
    /// Watches with `scan`, whose radius follows the camera.
    pub fn new(scan: WorldScan) -> Self {
        Self {
            scan: WorldScan {
                centre: None,
                ..scan
            },
            seen_epoch: None,
            seen_eye: Vec3::ZERO,
            cooldown: FIRST_SCAN_DELAY,
            last: None,
        }
    }

    /// The scan to run now, if the scene changed or the camera moved a
    /// quarter of the radius since the last one.
    pub fn due(&mut self, dt: f32, eye: Vec3, epoch: u64) -> Option<WorldScan> {
        self.cooldown -= dt;
        if self.cooldown > 0.0 {
            return None;
        }
        let moved = self
            .scan
            .radius
            .is_some_and(|r| eye.distance(self.seen_eye) > r * 0.25);
        (moved || self.seen_epoch != Some(epoch)).then_some(self.scan)
    }

    /// Notes a finished scan; whether it `found` something else than before.
    pub fn done(&mut self, eye: Vec3, epoch: u64, took: Duration, found: (usize, usize)) -> bool {
        self.seen_epoch = Some(epoch);
        self.seen_eye = eye;
        // A big scan costs frames: wait longer after a slow one.
        self.cooldown = (took.as_secs_f32() * 10.0).clamp(1.0, 10.0);
        self.last.replace(found) != Some(found)
    }
}

/// A finder's switch: unset or `0` is `None` (off), `1` `usual` metres round
/// the camera, a number that many metres, `all` the whole world.
pub(super) fn radius_from_env(name: &str, usual: f32) -> Option<Option<f32>> {
    let value = crate::env::text(name)?.trim().to_ascii_lowercase();
    match value.as_str() {
        "" | "0" | "off" | "false" => None,
        "1" | "on" | "true" => Some(Some(usual)),
        "all" => Some(None),
        v => match v.parse::<f32>() {
            Ok(r) if r > 1.0 && r.is_finite() => Some(Some(r)),
            _ => {
                eprintln!("{name}={v:?} not understood: use 1, a radius in metres, or all");
                None
            }
        },
    }
}

/// How far a watcher looks, in words.
pub(super) fn reach(radius: Option<f32>) -> String {
    radius.map_or("whole world".to_string(), |r| {
        format!("{r} m around the camera")
    })
}

fn tint(c: Color) -> Vec4 {
    Vec4::new(c.r, c.g, c.b, c.a)
}

/// Local bounding sphere (centre of the box, half its diagonal).
fn bounds(mesh: &BuiltMesh) -> (Vec3, f32) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for p in &mesh.positions {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    if lo.x > hi.x {
        return (Vec3::ZERO, 0.0);
    }
    ((lo + hi) * 0.5, (hi - lo).length() * 0.5)
}
