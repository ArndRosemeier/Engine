//! Texture arrays: every mesh material in one bind group, so meshes with
//! different textures can share one multi-draw call.
//!
//! The table holds each material's four maps in binding arrays and its
//! factors in a storage buffer. Each instance carries its mesh's slot
//! (`InstanceRaw::material`), and the bindless scene shader variant reads
//! its textures through that slot. Whether a material repeats past its edge
//! is part of its row: clamped for plain baked albedos, repeating and
//! anisotropic for imported material sets, exactly as the per-texture groups
//! have them. So there is one bind group for all of them: wgpu walks every
//! texture of it each time it is bound.

use super::material::{GpuMaterial, MaterialParams, NeutralMaps};
use crate::fast_map::HashMap;
use crate::render::gpu_kit as kit;
use crate::texture::TextureId;
use std::num::NonZeroU32;

/// Materials the table holds; ones past it keep their own bind group.
pub const MATERIAL_TABLE_SLOTS: u32 = 4096;

/// Binding-array elements the table needs per shader stage.
pub const MATERIAL_TABLE_ELEMENTS: u32 = MATERIAL_TABLE_SLOTS * 4 + MATERIAL_TABLE_SAMPLERS;

/// The GPU features texture arrays need.
pub const MATERIAL_TABLE_FEATURES: wgpu::Features = wgpu::Features::TEXTURE_BINDING_ARRAY
    .union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);

/// Whether binding only the used slots is switched off
/// (`ENGINE_PARTIAL_TABLE=0`: every slot bound, unused ones to fallbacks).
pub fn partial_disabled_by_env() -> bool {
    !crate::env::flag("ENGINE_PARTIAL_TABLE", true)
}

/// Whether texture arrays are switched off (`ENGINE_TEXTURE_ARRAYS=0`).
pub fn disabled_by_env() -> bool {
    !crate::env::flag("ENGINE_TEXTURE_ARRAYS", true)
}

/// Whether texture arrays (dynamic `binding_array` indexing) are trusted on
/// this adapter. Not on Mesa's software driver (lavapipe, the verify runs'
/// and CI's GPU): indexing a `binding_array` by a runtime `in.material` slot
/// breaks texture sampling on partial 2x2 pixel quads (thin bark strips and
/// dithered LOD cross-fades), even when every active fragment carries the same
/// slot. Real GPUs use texture arrays normally.
pub fn trusted(info: &wgpu::AdapterInfo) -> bool {
    !(info.backend == wgpu::Backend::Vulkan && info.driver.eq_ignore_ascii_case("llvmpipe"))
}

/// The table's samplers: clamped, repeating. A row's `repeats` picks one.
pub const MATERIAL_TABLE_SAMPLERS: u32 = 2;

/// A material's row in the storage buffer.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TableRow {
    params: MaterialParams,
    /// Which of the samplers: 1 repeats past the texture's edge, 0 stops there.
    repeats: u32,
    _pad: [u32; 3],
}

const ROW_BYTES: u64 = std::mem::size_of::<TableRow>() as u64;

pub struct MaterialTable {
    pub layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    slots: HashMap<Option<TextureId>, u32>,
    /// Each slot's albedo, normal, ORM and emissive map.
    entries: Vec<Option<[wgpu::TextureView; 4]>>,
    free: Vec<u32>,
    /// Every material, rebuilt on change.
    bind: Option<wgpu::BindGroup>,
    /// Goes up whenever the bind group is made anew.
    version: u64,
    /// Bind only the slots up to the highest one in use
    /// (`PARTIALLY_BOUND_BINDING_ARRAY`); shaders read only those.
    partial: bool,
}

pub fn table_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let array = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: NonZeroU32::new(MATERIAL_TABLE_SLOTS),
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("material-table-layout"),
        entries: &[
            array(0),
            wgpu::BindGroupLayoutEntry {
                count: NonZeroU32::new(MATERIAL_TABLE_SAMPLERS),
                ..kit::sampler(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::SamplerBindingType::Filtering,
                )
            },
            array(2),
            array(3),
            array(4),
            kit::storage(5, wgpu::ShaderStages::FRAGMENT, true),
        ],
    })
}

impl MaterialTable {
    pub fn new(device: &wgpu::Device, partial: bool) -> Self {
        Self {
            layout: table_layout(device),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("material-table-params"),
                size: MATERIAL_TABLE_SLOTS as u64 * ROW_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            slots: HashMap::default(),
            entries: Vec::new(),
            free: Vec::new(),
            bind: None,
            version: 0,
            partial,
        }
    }

    /// Add a material under `key` (`None`: the white fallback). `repeats`:
    /// past its edge the texture starts again (imported materials). False when the table is full.
    pub fn insert(
        &mut self,
        queue: &wgpu::Queue,
        key: Option<TextureId>,
        material: &GpuMaterial,
        repeats: bool,
    ) -> bool {
        self.remove(key);
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None if (self.entries.len() as u32) < MATERIAL_TABLE_SLOTS => {
                self.entries.push(None);
                self.entries.len() as u32 - 1
            }
            None => return false,
        };
        queue.write_buffer(
            &self.params,
            slot as u64 * ROW_BYTES,
            bytemuck::bytes_of(&TableRow {
                params: material.params,
                repeats: u32::from(repeats),
                _pad: [0; 3],
            }),
        );
        self.entries[slot as usize] = Some(material.views.clone());
        self.slots.insert(key, slot);
        self.bind = None;
        true
    }

    pub fn remove(&mut self, key: Option<TextureId>) {
        if let Some(slot) = self.slots.remove(&key) {
            self.entries[slot as usize] = None;
            self.free.push(slot);
            self.bind = None;
        }
    }

    /// Keep only the textured materials `keep` says yes to.
    pub fn retain(&mut self, mut keep: impl FnMut(TextureId) -> bool) {
        let gone: Vec<TextureId> = self
            .slots
            .keys()
            .flatten()
            .copied()
            .filter(|&t| !keep(t))
            .collect();
        for t in gone {
            self.remove(Some(t));
        }
    }

    /// Materials in the table.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn slot(&self, key: Option<TextureId>) -> Option<u32> {
        self.slots.get(&key).copied()
    }

    /// Rebuild the bind group if a material came or went. `samplers`:
    /// clamped, repeating.
    pub fn flush(
        &mut self,
        device: &wgpu::Device,
        neutral: &NeutralMaps,
        samplers: [&wgpu::Sampler; MATERIAL_TABLE_SAMPLERS as usize],
    ) {
        if self.bind.is_some() {
            return;
        }
        let fallback = [
            &neutral.white_srgb,
            &neutral.flat_normal,
            &neutral.white_linear,
            &neutral.white_srgb,
        ];
        let bound = if self.partial {
            let used = self
                .entries
                .iter()
                .rposition(Option::is_some)
                .map_or(0, |i| i + 1);
            used.max(1)
        } else {
            MATERIAL_TABLE_SLOTS as usize
        };
        let maps: [Vec<&wgpu::TextureView>; 4] = std::array::from_fn(|map| {
            (0..bound)
                .map(|slot| match self.entries.get(slot) {
                    Some(Some(views)) => &views[map],
                    _ => fallback[map],
                })
                .collect()
        });
        self.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material-table"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureViewArray(&maps[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::SamplerArray(&samplers),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureViewArray(&maps[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureViewArray(&maps[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureViewArray(&maps[3]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.params.as_entire_binding(),
                },
            ],
        }));
        self.version += 1;
    }

    /// Changes whenever the group [`Self::bind`] gives changes.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The group that holds every material (after [`Self::flush`]).
    pub fn bind(&self) -> Option<&wgpu::BindGroup> {
        self.bind.as_ref()
    }
}

/// The scene shader reading its material through the table: the per-mesh
/// texture and factor bindings become arrays indexed by the instance's slot.
pub fn bindless_scene_source(source: &str) -> String {
    let n = MATERIAL_TABLE_SLOTS;
    let mut s = source.to_string();
    let mut swap = |from: &str, to: &str| {
        assert!(
            s.contains(from),
            "bindless scene shader: `{from}` not found"
        );
        s = s.replace(from, to);
    };
    swap(
        "@group(1) @binding(0) var albedo_tex: texture_2d<f32>;",
        &format!(
            "@group(1) @binding(0) var albedo_texs: binding_array<texture_2d<f32>, {n}>;\n\
             var<private> mat_id: u32;"
        ),
    );
    for (one, many) in [
        ("normal_tex", "normal_texs"),
        ("orm_tex", "orm_texs"),
        ("emissive_tex", "emissive_texs"),
    ] {
        swap(
            &format!("var {one}: texture_2d<f32>;"),
            &format!("var {many}: binding_array<texture_2d<f32>, {n}>;"),
        );
        swap(&format!("({one},"), &format!("({many}[mat_id],"));
    }
    swap("(albedo_tex,", "(albedo_texs[mat_id],");
    swap(
        "@group(1) @binding(1) var albedo_sampler: sampler;",
        &format!(
            "@group(1) @binding(1) var samplers: binding_array<sampler, {MATERIAL_TABLE_SAMPLERS}>;"
        ),
    );
    swap(" albedo_sampler,", " samplers[mats[mat_id].repeats],");
    swap(
        "@group(1) @binding(5) var<uniform> mat: MaterialParams;",
        "struct TableRow { params: MaterialParams, repeats: u32 };\n\
         @group(1) @binding(5) var<storage, read> mats: array<TableRow>;",
    );
    swap(
        "    @location(5) vary: vec4<f32>,\n",
        "    @location(5) vary: vec4<f32>,\n    @location(15) material: u32,\n",
    );
    swap(
        "    let material = 0u;\n",
        "    let material = v.material;\n",
    );
    swap(
        "    @location(15) @interpolate(flat) glow: vec4<f32>,\n};",
        "    @location(15) @interpolate(flat) glow: vec4<f32>,\n    @location(9) @interpolate(flat) material: u32,\n};",
    );
    swap(
        "    out.uv = v.uv;\n",
        "    out.uv = v.uv;\n    out.material = v.material;\n",
    );
    swap(
        "fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n",
        "fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n    mat_id = in.material;\n",
    );
    swap(
        "fn fs_depth(in: VsOut) {\n",
        "fn fs_depth(in: VsOut) {\n    mat_id = in.material;\n",
    );
    let s = replace_word(&s, "mat.", "mats[mat_id].params.");
    assert!(
        !s.contains("(albedo_tex,") && !s.contains("(normal_tex,") && !s.contains("albedo_sampler"),
        "bindless scene shader: a texture read was missed"
    );
    s
}

/// Replace `from` where it is not the tail of a longer name.
fn replace_word(s: &str, from: &str, to: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find(from) {
        let before = rest[..at].chars().next_back();
        let part_of_name = before.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.');
        out.push_str(&rest[..at]);
        out.push_str(if part_of_name { from } else { to });
        rest = &rest[at + from.len()..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Over budget: 50 to 80 ms; when this shader does not build no game draws anything, and that reached main once (0.573): two changes merged without a conflict.
    #[test]
    fn the_scene_shader_validates_with_and_without_the_material_table() {
        let plain = crate::render::pipeline::lit_shader_source(None);
        crate::render::assert_valid_wgsl(&plain);
        crate::render::assert_valid_wgsl(&bindless_scene_source(&plain));
        crate::render::assert_valid_wgsl(&crate::render::pipeline::air_sky_source());
    }

    #[test]
    fn replace_word_skips_longer_names() {
        assert_eq!(
            replace_word("mat.x + format.y + a.mat.z + (mat.w)", "mat.", "M."),
            "M.x + format.y + a.mat.z + (M.w)"
        );
    }

    #[test]
    fn trusted_rejects_llvmpipe_and_accepts_hardware_gpus() {
        let info = |backend, driver: &str| wgpu::AdapterInfo {
            name: driver.into(),
            vendor: 0,
            device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: driver.into(),
            driver_info: String::new(),
            backend,
        };
        assert!(!trusted(&info(wgpu::Backend::Vulkan, "llvmpipe")));
        assert!(!trusted(&info(wgpu::Backend::Vulkan, "LLVMPIPE")));
        assert!(trusted(&info(wgpu::Backend::Vulkan, "NVIDIA")));
        assert!(trusted(&info(wgpu::Backend::Dx12, "llvmpipe")));
    }
}
