//! Materials made of a game's own shader code.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::custom_material::{CustomMaterial, CustomMaterialId};

/// Different WGSL sources in one world: each is a shader of its own to compile.
const MAX_CUSTOM_PROGRAMS: usize = 64;
/// Materials in one world. One that shares its source costs a uniform buffer
/// and a bind group, so a game may name many looks of the same code.
const MAX_CUSTOM_MATERIALS: usize = 512;

// Mutate only via World::add_material and World::set_material_param.
#[derive(Debug, Default)]
pub(super) struct Registry {
    // IDs are local to a World. The renderer retains the token across frames
    // so even a new World at the same address invalidates pending GPU jobs.
    token: std::sync::Arc<()>,
    entries: Vec<Entry>,
}

// Mutate only via World::add_material and World::set_material_param.
#[derive(Debug)]
struct Entry {
    material: CustomMaterial,
    revision: u64,
    program: CustomMaterialId,
}

impl Registry {
    // Entries are append-only and their source is immutable. Resolve once
    // on registration, never hash or compare shader strings during a frame.
    fn program(&self, code: &str) -> Option<CustomMaterialId> {
        self.entries
            .iter()
            .find(|e| e.material.code == code)
            .map(|e| e.program)
    }

    fn programs(&self) -> usize {
        let owns = |(i, e): (usize, &Entry)| e.program.0 as usize == i;
        self.entries.iter().enumerate().filter(|&e| owns(e)).count()
    }
}

impl World {
    /// Whether `material` is blended over what is behind it, without writing
    /// depth.
    pub(super) fn blends(&self, material: Option<SurfaceMaterialRef>) -> bool {
        let Some(SurfaceMaterialRef::Custom(id)) = material else {
            return false;
        };
        (self.custom_materials.entries)
            .get(id.0 as usize)
            .is_some_and(|e| e.material.see_through)
    }

    pub(crate) fn material_registry_token(&self) -> &std::sync::Arc<()> {
        &self.custom_materials.token
    }

    pub(crate) fn registered_materials(
        &self,
    ) -> impl Iterator<Item = (CustomMaterialId, CustomMaterialId, &CustomMaterial, u64)> {
        self.custom_materials
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                (
                    CustomMaterialId(i as u32),
                    e.program,
                    &e.material,
                    e.revision,
                )
            })
    }

    /// The material already added that is this one, or this one added: for
    /// things that come and go and always look the same.
    pub(crate) fn shared_material(&mut self, m: &CustomMaterial) -> EngineResult<CustomMaterialId> {
        let same = |e: &Entry| {
            let has = &e.material;
            has.code == m.code && has.params == m.params && has.see_through == m.see_through
        };
        match self.custom_materials.entries.iter().position(same) {
            Some(i) => Ok(CustomMaterialId(i as u32)),
            None => self.add_material(m.clone()),
        }
    }

    /// Add a material made of WGSL code (see [`CustomMaterial`]). The code
    /// is checked now: a mistake is an error naming the line and the
    /// problem, not a crash later on the GPU.
    pub fn add_material(&mut self, material: CustomMaterial) -> EngineResult<CustomMaterialId> {
        if self.custom_materials.entries.len() >= MAX_CUSTOM_MATERIALS {
            return Err(EngineError::ResourceLimit(format!(
                "at most {MAX_CUSTOM_MATERIALS} custom materials ({:?} is one more): \
                 share one and vary it with set_material_param",
                material.name
            )));
        }
        if material.params.iter().flatten().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidValue(format!(
                "custom material {:?}: params must be finite",
                material.name
            )));
        }
        let id = CustomMaterialId(self.custom_material_count() as u32);
        let log = crate::render::pipeline_cache::log_enabled();
        let program = if let Some(owner) = self.custom_materials.program(&material.code) {
            // The source is shared, but the draw mode belongs to this registration.
            material.check_mode()?;
            if log {
                eprintln!(
                    "[engine] custom reuse {:?} {id:?} via {owner:?}",
                    material.name
                );
            }
            owner
        } else {
            if self.custom_materials.programs() >= MAX_CUSTOM_PROGRAMS {
                return Err(EngineError::ResourceLimit(format!(
                    "at most {MAX_CUSTOM_PROGRAMS} different material shaders ({:?} is one more): \
                     use the same code and vary its params",
                    material.name
                )));
            }
            let started = log.then(crate::platform::time::Instant::now);
            material.check()?;
            if let Some(t) = started {
                eprintln!(
                    "[engine] custom validate {:?} {id:?} {:.3} ms",
                    material.name,
                    t.elapsed().as_secs_f64() * 1000.
                );
            }
            id
        };
        self.custom_materials.entries.push(Entry {
            material,
            revision: 0,
            program,
        });
        Ok(id)
    }

    /// Draw `entity` with custom material `material` (the whole mesh;
    /// shadows as usual). `World::clear_custom_material` takes it off.
    pub fn set_custom_material(
        &mut self,
        entity: EntityId,
        material: CustomMaterialId,
    ) -> EngineResult<()> {
        if self.custom_material(material).is_none() {
            return Err(EngineError::InvalidValue(format!(
                "custom material {material:?} was not made by add_material in this world"
            )));
        }
        self.set_entity_material(entity, Some(SurfaceMaterialRef::Custom(material)))
    }

    /// Back to the mesh's own look.
    pub fn clear_custom_material(&mut self, entity: EntityId) -> EngineResult<()> {
        match self.entity(entity)?.material {
            Some(SurfaceMaterialRef::Custom(_)) => self.set_entity_material(entity, None),
            _ => Ok(()),
        }
    }

    /// Set `m.params[index]` (0 to 3) of a material: every entity using it
    /// changes at once. Cheap; call it every frame if you like.
    pub fn set_material_param(
        &mut self,
        material: CustomMaterialId,
        index: usize,
        value: [f32; 4],
    ) -> EngineResult<()> {
        let entry = self
            .custom_materials
            .entries
            .get_mut(material.0 as usize)
            .ok_or_else(|| {
                EngineError::InvalidValue(format!("unknown custom material {material:?}"))
            })?;
        let m = &mut entry.material;
        if index >= 4 || value.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidValue(format!(
                "custom material {:?}: param index must be 0 to 3 and values finite (got {index}, {value:?})",
                m.name
            )));
        }
        if m.params[index] != value {
            m.params[index] = value;
            entry.revision += 1;
        }
        Ok(())
    }

    pub fn custom_material(&self, material: CustomMaterialId) -> Option<&CustomMaterial> {
        self.custom_materials
            .entries
            .get(material.0 as usize)
            .map(|e| &e.material)
    }

    pub fn custom_material_count(&self) -> usize {
        self.custom_materials.entries.len()
    }

    /// Whether the renderer draws with this material yet. A new material
    /// compiles on a worker thread, and things wearing it are not drawn
    /// until it is done: a scene that must appear whole (a title screen, a
    /// cut) waits for this, behind a fade or a loading screen. True from
    /// the frame after it was compiled; verify and screenshot runs wait for
    /// the compile, so there it is true from the frame after `add_material`.
    pub fn material_ready(&self, material: CustomMaterialId) -> bool {
        self.materials_compiled.contains(&material)
    }

    /// Whether every custom material is ready to draw ([`World::material_ready`]).
    pub fn materials_ready(&self) -> bool {
        self.registered_materials()
            .all(|(id, ..)| self.materials_compiled.contains(&id))
    }

    pub(crate) fn set_materials_compiled(&mut self, ids: impl Iterator<Item = CustomMaterialId>) {
        self.materials_compiled.clear();
        self.materials_compiled.extend(ids);
    }
}

#[test]
fn custom_materials_match_only_exact_source_through_the_registry() {
    // Exercise lookup without compiling a shader in the fast suite.
    let mut registry = Registry::default();
    let owner = CustomMaterialId(0);
    registry.entries.push(Entry {
        material: CustomMaterial::new("first", "source"),
        revision: 1,
        program: owner,
    });
    assert_eq!(registry.program("source"), Some(owner));
    assert_eq!(registry.program("source "), None);
    assert_eq!(registry.program("Source"), None);
    assert_eq!(Registry::default().program("source"), None);

    let sync = include_str!("render/renderer_sync.rs")
        .split_whitespace()
        .collect::<String>();
    assert_eq!(sync.matches("self.gpu_custom.sync(").count(), 1);
    for sibling in [
        include_str!("world_resources.rs"),
        &sync,
        include_str!("render/renderer_space.rs"),
    ] {
        assert!(!sibling.contains("custom_materials.entries"));
        assert!(!sibling.contains("create_custom_material("));
        assert!(!sibling.contains("gpu_custom.pending"));
    }
}
