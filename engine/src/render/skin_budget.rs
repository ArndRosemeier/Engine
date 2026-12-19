//! Compact GPU payloads. The gameplay skeleton, morph definitions, cloth
//! simulation and conservative bounds always come from the original rig.
use super::*;
use crate::memory_budget::Pressure;
use crate::mesh::{AlbedoMap, MaterialMaps};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SkinTier {
    pub level: usize,
    pub cap: u32,
}

impl SkinTier {
    /// Metres per display pixel, in model space. Separate enter and leave
    /// thresholds keep a character near the boundary from uploading repeatedly.
    pub fn choose(
        pixel: f32,
        pressure: Pressure,
        drop: u8,
        current: Option<Self>,
        largest: u32,
        vertices: usize,
    ) -> Self {
        let old = current.unwrap_or_default();
        let beyond = |limit: f32, active: bool| pixel > limit * if active { 0.75 } else { 1.0 };
        let trim =
            pressure >= Pressure::Tight || (pressure == Pressure::Guarded && current.is_none());
        let level = if vertices >= 1024 && !trim && beyond(0.05, old.level >= 2) {
            2
        } else if vertices >= 1024 && !trim && beyond(0.025, old.level >= 1) {
            1
        } else if vertices < 1024 || !trim {
            // Keep a reduced model in the guard band until it is near again.
            if pressure == Pressure::Guarded
                && old.level > 0
                && beyond(SKIN_LOD_ERROR[old.level], true)
            {
                old.level
            } else {
                0
            }
        } else if pressure >= Pressure::Critical && beyond(0.040, old.level >= 3) {
            3
        } else if beyond(0.018, old.level >= 2) {
            2
        } else if beyond(0.008, old.level >= 1) {
            1
        } else {
            0
        };
        // At 100 pixels/metre a human fills only ~200 pixels vertically.
        // Leave closeups untouched even during frame-rate tuning.
        let base: u32 = if beyond(0.05, old.cap > 0 && old.cap <= 256) {
            256
        } else if beyond(0.025, old.cap > 0 && old.cap <= 512) {
            512
        } else if beyond(0.010, old.cap > 0 && old.cap <= 1024) {
            1024
        } else if beyond(0.005, old.cap > 0 && old.cap <= 2048) {
            2048
        } else {
            return Self {
                level,
                cap: largest,
            };
        };
        let steps = drop.max(pressure.texture_drop()).min(2);
        Self {
            level,
            cap: largest.min((base >> steps).max(128)),
        }
    }
}

pub struct SkinSurface {
    pub indices: Vec<u32>,
    pub albedo: Option<AlbedoMap>,
    pub maps: MaterialMaps,
}

/// Forecast a new model before even its worker starts. Texture sharing,
/// compression and repeated morph rows make this a conservative estimate.
pub fn estimate_skin_bytes(model: &AnimatedModel) -> (u64, u32, usize) {
    let mut bytes = 0;
    let mut largest = 0;
    let mut vertices = 0;
    let stride = size_of::<SkinSourceVertex>()
        + size_of::<StaticSkinnedVertex>()
        + 2 * size_of::<DeformedVertex>()
        + if model.cloth.is_some() {
            size_of::<ClothBind>()
        } else {
            0
        };
    for m in &model.meshes {
        vertices += m.positions.len();
        let rows = m
            .morphs
            .iter()
            .map(|t| t.vertices.len())
            .sum::<usize>()
            .min(m.positions.len());
        bytes += (m.positions.len() * stride
            + m.indices.len() * 8
            + rows * model.morph_targets.len() * 16) as u64;
        for map in [&m.albedo, &m.maps.normal, &m.maps.orm, &m.maps.emissive]
            .into_iter()
            .flatten()
        {
            largest = largest.max(map.width.max(map.height));
            bytes += map.rgba.len() as u64 * 4 / 3;
        }
    }
    (bytes, largest, vertices)
}

impl SkinPrep {
    pub(super) fn adapt(&mut self, model: &AnimatedModel, tier: SkinTier) {
        for (i, m) in model.meshes.iter().enumerate() {
            let mut albedo = m.albedo.clone();
            let mut maps = m.maps.clone();
            crate::render::material::limit_maps(&mut albedo, &mut maps, tier.cap);
            let indices = if tier.level > 0 && !self.lods[i].is_empty() {
                let mut levels = std::mem::take(&mut self.lods[i]);
                levels.swap_remove(tier.level.min(levels.len()) - 1)
            } else {
                m.indices.to_vec()
            };
            self.surfaces.push(SkinSurface {
                indices,
                albedo,
                maps,
            });
        }
        if tier.level > 0 {
            self.compact(model.morph_targets.len());
        }
    }

    /// Keep every attribute of the selected vertices together, including
    /// their per-vertex cloth binds and sparse rows of facial morph data.
    fn compact(&mut self, targets: usize) {
        let sources = std::mem::take(&mut self.source_vertices);
        let binds = std::mem::take(&mut self.cloth_binds);
        let table = std::mem::take(&mut self.morph_table);
        for (i, surface) in self.surfaces.iter_mut().enumerate() {
            let offset = self.vertex_offsets[i] as usize;
            self.vertex_offsets[i] = self.source_vertices.len() as u32;
            let old = std::mem::take(&mut self.static_vertices[i]);
            let mut remap = vec![u32::MAX; old.len()];
            for index in &mut surface.indices {
                let v = *index as usize;
                if remap[v] == u32::MAX {
                    remap[v] = self.static_vertices[i].len() as u32;
                    self.static_vertices[i].push(old[v]);
                    let mut source = sources[offset + v];
                    if source.morph != NO_MORPH {
                        let start = source.morph as usize * targets;
                        source.morph = (self.morph_table.len() / targets) as u32;
                        self.morph_table
                            .extend_from_slice(&table[start..start + targets]);
                    }
                    self.source_vertices.push(source);
                    if !binds.is_empty() {
                        self.cloth_binds.push(binds[offset + v]);
                    }
                }
                *index = remap[v];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_rig_keeps_morph_rows_and_offsets_across_hidden_meshes() {
        let mut model = crate::anim::tests::morph_model(
            vec![crate::anim::MeshMorph {
                target: 0,
                vertices: vec![0, 2].into(),
                positions: vec![Vec3::X, Vec3::Y].into(),
                normals: vec![].into(),
            }],
            &["blink"],
        );
        model.meshes.push(model.meshes[0].clone());
        model.meshes[0].indices.clear();
        model.meshes[1].indices = vec![2, 1, 2].into();
        let full = SkinPrep::of(&model, SkinTier { level: 0, cap: 512 });
        let small = SkinPrep::of(&model, SkinTier { level: 1, cap: 512 });
        assert_eq!(small.source_vertices.len(), 2);
        assert_eq!(small.surfaces[1].indices, [0, 1, 0]);
        assert_eq!(small.vertex_offsets, [0, 0]);
        assert_eq!(small.source_vertices[0].morph, 0);
        assert_eq!(small.source_vertices[1].morph, NO_MORPH);
        assert_eq!(small.morph_table, [full.morph_table[3]]);
        assert_eq!(small.static_vertices[1][0].bind_pos, Vec3::Y.to_array());
    }

    #[test]
    fn closeups_recover_and_distant_maps_shrink_even_with_spare_memory() {
        let small = SkinTier::choose(0.06, Pressure::Normal, 0, None, 512, 20000);
        assert_eq!(small.cap, 256);
        assert_eq!(
            SkinTier::choose(0.06, Pressure::Normal, 1, Some(small), 512, 20000).cap,
            128
        );
        let far = SkinTier::choose(0.03, Pressure::Normal, 0, None, 2048, 20000);
        assert_eq!(far, SkinTier { level: 1, cap: 512 });
        assert_eq!(small.level, 2);
        assert_eq!(
            SkinTier::choose(0.020, Pressure::Normal, 0, Some(far), 2048, 20000).level,
            1
        );
        assert_eq!(
            SkinTier::choose(0.010, Pressure::Normal, 0, Some(far), 2048, 20000).level,
            0
        );
        let lean = SkinTier::choose(0.03, Pressure::Critical, 1, Some(far), 2048, 20000);
        assert_eq!(lean, SkinTier { level: 2, cap: 256 });
        let close = SkinTier::choose(0.001, Pressure::Over, 2, Some(lean), 2048, 20000);
        assert_eq!(
            close,
            SkinTier {
                level: 0,
                cap: 2048
            }
        );
    }

    #[test]
    fn limits_filter_material_maps_without_mutating_the_shared_original() {
        let mut mesh = crate::anim::tests::morph_model(Vec::new(), &[])
            .meshes
            .remove(0);
        let map = AlbedoMap {
            width: 2,
            height: 1,
            rgba: vec![0, 0, 0, 255, 255, 255, 255, 255].into(),
        };
        mesh.albedo = Some(map.clone());
        mesh.maps.orm = Some(map.clone());
        mesh.maps.normal = Some(map.clone());
        mesh.maps.emissive = Some(map.clone());
        mesh.limit_texture_size(1);
        assert_eq!(map.width, 2);
        assert_eq!(mesh.albedo.as_ref().unwrap().rgba[0], 188);
        assert_eq!(mesh.maps.orm.as_ref().unwrap().rgba[0], 128);
        assert_eq!(mesh.maps.normal.as_ref().unwrap().rgba[2], 255);
        assert_eq!(mesh.maps.emissive.as_ref().unwrap().width, 1);
    }
}
