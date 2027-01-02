#[cfg(all(test, target_os = "linux"))]
mod adaptive_gpu;
mod audit;
mod carried;
pub(crate) use audit::Diagnostics;
pub(crate) use sky_pipeline::f32_to_f16;
pub(crate) mod clipmap;
mod cloud_shadow;
mod crowd;
mod custom;
mod decals;
mod fog_half;
pub(crate) mod frustum;
mod fx_lines_gpu;
mod fx_volumes_gpu;
pub(crate) mod geometry;
pub(crate) mod gi;
#[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
mod gpu_checkpoints;
pub(crate) mod gpu_kit;
pub(crate) mod gpu_mesh;
mod gpu_profile;
mod gpu_scene;
mod grass;
pub(crate) mod ground_paint;
mod ground_store;
mod instance_cull;
mod instance_tally;
mod land_wgsl;
mod late_draws;
mod lens_gpu;
pub(crate) mod lights;
mod lost;
pub(crate) mod material;
mod material_table;
mod mega_instance;
mod mipgen;
mod occlusion;
mod particle_sort;
mod particles_gpu;
mod pipeline;
pub(crate) use particles_gpu::PARTICLE_SPACE_LIMIT;
pub(crate) use pipeline::{lit_shader_source, CUSTOM_CODE_MARK};
mod gas_giant_gpu;
mod gas_sky;
mod globe_clouds;
mod globe_gpu;
mod motion;
mod nebula_gpu;
pub(crate) mod pipeline_cache;
mod planet_pictures;
mod portal;
mod portal_sight;
mod postprocess;
pub(crate) mod read_back;
mod reflect;
mod ribbons_gpu;
mod rings_gpu;
mod scatter;
mod shadow;
mod shadow_scene;
mod skinned;
mod sky_pipeline;
mod snow_wgsl;
mod space_sky_gpu;
mod ssao;
mod stencil;
pub(crate) mod stored_mesh;
pub(crate) mod surface_rows;
pub(crate) mod taa;
mod terrain_pipeline;
mod terrain_shadow;
pub(crate) mod texcomp;
mod uploads;
mod voxel_terrain;

/// How full the geometry pages are, for the memory report: per kind of group
/// the used and held MiB.
pub(crate) fn room_report(rooms: &[geometry::PageRoom; 3]) -> String {
    let mib = |b: u64| b >> 20;
    ["shared", "by place", "close-ups"]
        .iter()
        .zip(rooms)
        .map(|(name, r)| {
            format!(
                "{name} {}/{} in {} pages of {} groups",
                mib(r.used),
                mib(r.held),
                r.pages,
                r.groups
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The `top` largest groups of live buffers and textures by label, for the
/// `gpu memory` log line: "tex shadow-map 256 MiB (1), buf mesh-arena ...".
pub(crate) fn live_by_name(top: usize) -> String {
    let groups = wgpu_core::live_report::live_resources();
    let (mut tex, mut buf) = (0u64, 0u64);
    for g in &groups {
        if g.texture {
            tex += g.bytes;
        } else {
            buf += g.bytes;
        }
    }
    let mut out = format!("textures {} MiB, buffers {} MiB;", tex >> 20, buf >> 20);
    for g in groups.iter().take(top) {
        let label = if g.label.is_empty() {
            "(no name)"
        } else {
            g.label.as_str()
        };
        out.push_str(&format!(
            " {} {label} {} MiB ({}),",
            if g.texture { "tex" } else { "buf" },
            g.bytes >> 20,
            g.count
        ));
    }
    out.pop();
    out
}
pub(crate) mod vram;
mod water_gpu;
mod water_pipeline;
// `impl Renderer`, by topic.
mod feed_smooth;
#[path = "renderer_lands.rs"]
mod lands;
mod renderer_feed;
mod renderer_frame;
mod renderer_globe;
mod renderer_gpu_sync;
mod renderer_opaque;
mod renderer_portals;
mod renderer_reset;
mod renderer_screen_view;
mod renderer_setup;
mod renderer_shadows;
mod renderer_space;
mod renderer_sync;

use crate::camera::Camera;
use crate::error::{EngineError, EngineResult};
use crate::fast_map::{HashMap, HashSet};
use crate::mesh::InstanceRaw;
use crate::portal::{
    oblique_view_projection, portal_destination_clip, portal_render_camera, portal_view_camera,
    SpaceId,
};
use crate::scene::Scene;
use crate::texture::{MaterialId, TextureId, WaterMaterialId};
use crate::view::View;
use crate::world::{Entity, EntityId, ShadowSettings, SurfaceMaterialRef, World};
use audit::audit_note;
use clipmap::ClipmapRenderer;
use frustum::{Aabb, Bounds, Frustum, Visibility};
use gpu_mesh::GpuMesh;
use gpu_profile::{GpuProfiler, Mark, SceneMark, ShadowViewKind, Timed};
use instance_cull::{
    ActiveInstanceRange, CullDraws, CullJob, DrawIndexedArgs, InstanceCull, OPAQUE_INDIRECT_OFFSET,
    TRANSLUCENT_INDIRECT_OFFSET, WORKGROUP,
};
use lands::{LandDraws, LandGpu};
use particles_gpu::ParticleGpu;
use pipeline::{create_pipelines, Pipelines, Uniforms};
use portal::PortalGpu;
use postprocess::{Postprocess, HDR_FORMAT};
use ribbons_gpu::RibbonGpu;
use shadow::{material_casts_shadow, ShadowGpu};
use skinned::{
    create_skinned_pipelines, GpuSkinnedEntity, GpuSkinnedMesh, GpuSkinnedModel, SkinnedPipelines,
};
use sky_pipeline::{create_sky_pipelines, SkyPipelines, SkyUniforms};
use space_sky_gpu::SpaceSkyGpu;
use std::sync::Arc;
use terrain_pipeline::{
    build_terrain_material, create_terrain_pipelines, shrink_live, upload_texture,
    GpuTerrainMaterial, GpuTexture, TerrainPipelines,
};
use water_pipeline::{
    build_water_material, create_water_pipelines, GpuWaterMaterial, WaterPipelines,
};
use winit::dpi::PhysicalSize;

/// Depth is reversed: near is 1, far is 0, so a horizon-scale far plane keeps
/// its precision (see [`crate::camera::Camera::projection_matrix`]). Every
/// pipeline compares this way and the pass clears to [`DEPTH_CLEAR`]; the
/// three must agree or the world draws inside out.
/// GPU work counted during sync + draw, for the hitch log.
#[derive(Clone, Debug, Default)]
pub struct GpuFrameStats {
    pub mesh_new: u32,
    pub mesh_rebuild: u32,
    /// Textures and mesh materials that went up this frame.
    pub materials_new: u32,
    pub instance_rewrites: u32,
    pub instance_batches: u32,
    pub batch_rewrites: u32,
    pub batch_partial_writes: u32,
    pub skinned_new: u32,
    pub skinned_model_uploads: u32,
    /// Characters not drawn yet: their model is being prepared on a
    /// background thread.
    pub skinned_waiting: u32,
    pub skinned_pose_writes: u32,
    /// Maps of animated bodies that went up this frame, and their video
    /// memory in kB.
    pub skinned_maps: u32,
    pub skinned_map_kb: u32,
    pub shadow_atlas: bool,
    /// Terrain horizon-map rebuilds this frame (0 or 1).
    pub terrain_horizon_rebuilds: u32,
    pub entities: u32,
    pub animated: u32,
    pub compute_culls: u32,
    /// Instance-cull compute dispatches (one per active range per view).
    pub cull_dispatches: u32,
    /// Views whose instances were culled (main, cascades, lamp faces).
    pub cull_views: u32,
    pub indirect_draws: u32,
    pub direct_inside_batches: u32,
    pub boundary_batches: u32,
    pub cull_instances: u64,
    pub cull_workgroups: u64,
    /// Meshes the occlusion pass tested, and how many it found hidden
    /// (from the newest answer read back, a frame or two old).
    pub occlusion_tested: u32,
    pub occlusion_hidden: u32,
    /// Opaque instance triangles (thousands) the view test kept, and of
    /// those the depth pyramid hid (newest answer read back).
    pub occlusion_inst_ktris: u64,
    pub occlusion_inst_hidden_ktris: u64,
    /// The render scale this frame drew at, in percent.
    pub render_scale_pct: u32,
    /// Doorways in the main view, and how many of them did not draw their
    /// far side because something hid them (see `portal_sight`).
    pub portal_views: u32,
    pub portal_views_hidden: u32,
    /// Doorways (at any depth) whose far side was not drawn because the
    /// frame's scene uniform slots ran out (too many doorways in view).
    pub portal_views_over_budget: u32,
    /// Doorways (at any depth) that showed their own colour over some or
    /// all of the opening instead of the far side (too far away, see
    /// `World::set_portal_view_distance`, or past a budget).
    pub portal_stand_ins: u32,
    /// Portal views into another space that drew that space's particles.
    pub portal_particle_views: u32,
    /// Sun cascades drawn anew this frame (0 to 3).
    pub shadow_cascades_drawn: u32,
    /// Of those, how many reused their cached static casters.
    pub shadow_cache_hits: u32,
    /// Of those hits, how many skipped both the depth copy and the dynamic
    /// pass (zero dynamic casters and live layer already clean).
    pub shadow_cache_skips: u32,
    /// Of those, how many drew their static casters into the cache.
    pub shadow_cache_fills: u32,
    /// Of those, how many skipped the cache: their key changed since
    /// their last draw or caching would not save work.
    pub shadow_cache_plain: u32,
    /// Lamp shadow layers due this frame, and how many of them still held
    /// what drawing them would give.
    pub lamp_layers: u32,
    pub lamp_layers_kept: u32,
    /// Of those drawn anew: how many see something that moves or sways, how
    /// many see land, and how many see things that do not ride with the lamp.
    pub lamp_layers_moving: u32,
    pub lamp_layers_land: u32,
    pub lamp_layers_things: u32,
    /// Multi-draw calls the world pass sent its opaque meshes in (0 when
    /// it drew them one by one).
    pub multi_draws: u32,
    /// Active opaque instanced batches collapsed into the unified GPU mega-buffer.
    pub mega_batches: u32,
    /// World-pass `multi_draw_indexed_indirect` calls emitted for mega-buffered
    /// instanced batches.
    pub mega_draws: u32,
    /// Depth-prepass `multi_draw_indexed_indirect` calls emitted for
    /// mega-buffered instanced batches.
    pub mega_prepass_draws: u32,
    /// What changed in the drawn scene this frame (the change meter).
    pub changes: crate::scene_changes::SceneChanges,
    /// Which tables were made anew this frame (the rebuild meter).
    pub rebuilds: crate::rebuilds::Rebuilds,
}

impl GpuFrameStats {
    pub fn sync_line(&self) -> String {
        format!(
            "mesh_new={} rebuild={} inst={} batches={} batch_rewrites={} batch_partial={} skinned_new={} skinned_model={} skinned_waiting={} pose={} entities={} animated={} materials_new={} skinned_maps={} skinned_map_kb={}",
            self.mesh_new,
            self.mesh_rebuild,
            self.instance_rewrites,
            self.instance_batches,
            self.batch_rewrites,
            self.batch_partial_writes,
            self.skinned_new,
            self.skinned_model_uploads,
            self.skinned_waiting,
            self.skinned_pose_writes,
            self.entities,
            self.animated,
            self.materials_new,
            self.skinned_maps,
            self.skinned_map_kb
        )
    }

    pub fn draw_line(&self) -> String {
        format!(
            "shadow_atlas={} cascades={} cache_hits={} cache_skips={} cache_fills={} cache_plain={} lamp_layers={} lamp_layers_kept={} lamp_layers_moving={} lamp_layers_land={} lamp_layers_things={} horizon={} inside={} boundary={} tested={} groups={} indirect={} occlusion_tested={} occlusion_hidden={} inst_ktris={} inst_hidden_ktris={} render_scale={}% portal_views={} portal_views_hidden={} portal_stand_ins={} multi_draws={} mega_batches={} mega_draws={} mega_prepass_draws={}",
            self.shadow_atlas,
            self.shadow_cascades_drawn,
            self.shadow_cache_hits,
            self.shadow_cache_skips,
            self.shadow_cache_fills,
            self.shadow_cache_plain,
            self.lamp_layers,
            self.lamp_layers_kept,
            self.lamp_layers_moving,
            self.lamp_layers_land,
            self.lamp_layers_things,
            self.terrain_horizon_rebuilds,
            self.direct_inside_batches,
            self.boundary_batches,
            self.cull_instances,
            self.cull_workgroups,
            self.indirect_draws,
            self.occlusion_tested,
            self.occlusion_hidden,
            self.occlusion_inst_ktris,
            self.occlusion_inst_hidden_ktris,
            self.render_scale_pct,
            self.portal_views,
            self.portal_views_hidden,
            self.portal_stand_ins,
            self.multi_draws,
            self.mega_batches,
            self.mega_draws,
            self.mega_prepass_draws,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MeshSubmit {
    Direct,
    Compacted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CullView {
    Main,
    Shadow,
    /// The far sun cascade: batches with a coarser shadow cut draw that.
    ShadowFar,
}

/// Below this many opaque draws they are recorded straight into the pass.
const OPAQUE_BUNDLE_MIN_DRAWS: usize = 256;
/// Opaque draws per bundle recorded on one thread.
const OPAQUE_BUNDLE_CHUNK: usize = 128;

/// How one opaque draw is submitted.
#[derive(Clone, Copy)]
enum OpaqueSubmit<'r> {
    /// Straight or GPU-compacted instances (`submit_mesh_draw`).
    Mesh(MeshSubmit),
    /// Through its occlusion draw (`submit_occluded_draw`): args, slot.
    Occluded(&'r wgpu::Buffer, u32),
}

/// One opaque mesh draw, with everything it binds already looked up.
struct OpaqueDraw<'r> {
    albedo: &'r wgpu::BindGroup,
    /// Lightweight integer key for `albedo` (0 for `white_albedo`, `tid.0 + 1`
    /// for a mesh texture), avoiding `BindGroup` cloning in map keys.
    albedo_key: u64,
    /// Its material-table slot, when its instances carry the current one:
    /// multi-draws then read the texture arrays instead of `albedo`.
    material: Option<u32>,
    /// True when guaranteed never to discard in `fs_depth` (solid depth prepass).
    solid_depth: bool,
    gpu: &'r GpuMesh,
    submit: OpaqueSubmit<'r>,
    /// Its row in the main view's packed cull args, for a compacted batch.
    packed: Option<u32>,
}

impl<'r> OpaqueDraw<'r> {
    /// The buffers the draw reads: instances, and indirect args with their
    /// byte offset when the GPU decides the count.
    fn sources(&self) -> ((&'r wgpu::Buffer, u64), Option<(&'r wgpu::Buffer, u64)>) {
        let g = self.gpu;
        match self.submit {
            OpaqueSubmit::Mesh(MeshSubmit::Compacted) => {
                let target = cull_target(g);
                (
                    target.compact_at(),
                    Some(target.args(OPAQUE_INDIRECT_OFFSET)),
                )
            }
            OpaqueSubmit::Mesh(MeshSubmit::Direct) => ((&g.instance_buf, 0), None),
            OpaqueSubmit::Occluded(args, slot) => (
                (&g.instance_buf, 0),
                Some((
                    args,
                    occlusion::OcclusionFrame::offset(slot, OPAQUE_INDIRECT_OFFSET),
                )),
            ),
        }
    }

    /// Record the draw: the same commands `submit_mesh_draw` and
    /// `submit_occluded_draw` give a pass.
    fn record(&self, bundle: &mut wgpu::RenderBundleEncoder<'r>) {
        let g = self.gpu;
        let (_, indirect) = self.sources();
        bundle.set_bind_group(1, self.albedo, &[]);
        bundle.set_vertex_buffer(0, g.vertex_buf.slice(..));
        bundle.set_vertex_buffer(2, g.extras_buf.slice(..));
        match self.submit {
            OpaqueSubmit::Mesh(MeshSubmit::Compacted) => {
                bundle.set_vertex_buffer(1, cull_target(g).compact_slice())
            }
            _ => bundle.set_vertex_buffer(1, g.instance_slice()),
        }
        bundle.set_index_buffer(g.index_buf.slice(..), g.index_format);
        match indirect {
            Some((args, offset)) => bundle.draw_indexed_indirect(args, offset),
            None => bundle.draw_indexed(
                g.opaque_indices(),
                g.base_vertex,
                0..g.instance_count as u32,
            ),
        }
    }
}

/// Everything one recorded opaque draw baked into its bundle. Equal keys
/// mean the bundle would be recorded the same, so it is used again.
#[derive(PartialEq)]
struct OpaqueKey {
    albedo: wgpu::BindGroup,
    vertex: wgpu::Buffer,
    extras: wgpu::Buffer,
    index: wgpu::Buffer,
    index_format: wgpu::IndexFormat,
    /// Where the mesh starts in the arena pages: first index, base vertex,
    /// first instance and instance room.
    offsets: (u32, i32, u32, usize),
    /// The instance buffer and where the draw's instances start in it.
    instances: (wgpu::Buffer, u64),
    /// Indirect args and offset, or the direct index and instance counts.
    indirect: Option<(wgpu::Buffer, u64)>,
    counts: (u32, u32),
}

impl OpaqueKey {
    fn matches(&self, d: &OpaqueDraw<'_>) -> bool {
        let g = d.gpu;
        let (instances, indirect) = d.sources();
        self.albedo == *d.albedo
            && self.vertex == g.vertex_buf
            && self.index == g.index_buf
            && self.index_format == g.index_format
            && self.offsets
                == (
                    g.first_index,
                    g.base_vertex,
                    g.first_instance,
                    g.instance_capacity,
                )
            && self.instances.0 == *instances.0
            && self.instances.1 == instances.1
            && match (&self.indirect, indirect) {
                (Some((a, o)), Some((b, p))) => a == b && *o == p,
                (None, None) => {
                    self.counts == (g.opaque_index_count as u32, g.instance_count as u32)
                }
                _ => false,
            }
    }

    fn of(d: &OpaqueDraw<'_>) -> Self {
        let g = d.gpu;
        let (instances, indirect) = d.sources();
        Self {
            albedo: d.albedo.clone(),
            vertex: g.vertex_buf.clone(),
            extras: g.extras_buf.clone(),
            index: g.index_buf.clone(),
            index_format: g.index_format,
            offsets: (
                g.first_index,
                g.base_vertex,
                g.first_instance,
                g.instance_capacity,
            ),
            instances: (instances.0.clone(), instances.1),
            indirect: indirect.map(|(b, o)| (b.clone(), o)),
            counts: if indirect.is_some() {
                (0, 0)
            } else {
                (g.opaque_index_count as u32, g.instance_count as u32)
            },
        }
    }
}

/// Below this many opaque draws a pass draws them one by one, not with
/// multi-draws.
const OPAQUE_MULTI_MIN_DRAWS: usize = 64;

/// Which pipeline a multi-draw group uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum MultiPipe {
    /// Fragment-less depth prepass (`depth_prepass_solid`, group 0 only).
    SolidPrepass,
    /// Per-material albedo bind group (`opaque`, `opaque_nowrite`, `depth_prepass`).
    Plain,
    /// Texture-array material table (`bindless`).
    Bindless,
}

/// What the passes need to know of an entity besides its GPU mesh: the
/// renderer's own copy, written by sync, so drawing reads no entity record
/// of the world.
///
/// The world asks for a full sync when one of these changes on an entity
/// that was drawn before (`World::redraw`, `World::set_space`), so the
/// record is written where the mesh is: at spawn, when the entity is
/// touched, and for everything on a full sync. `ENGINE_SCENE_CHECK=1`
/// compares every record with the world after each sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrawRecord {
    pub albedo: Option<TextureId>,
    pub material: Option<SurfaceMaterialRef>,
    pub space: SpaceId,
    /// It stands outside the land's curve.
    pub outside_curve: bool,
    /// See [`World::coarser_level`].
    pub coarser: Option<EntityId>,
}

impl DrawRecord {
    pub(crate) fn of(world: &World, id: EntityId, entity: &Entity) -> Self {
        Self {
            coarser: world.coarser_level(id),
            albedo: entity.albedo,
            material: entity.material,
            space: entity.space(),
            outside_curve: entity.outside_curve,
        }
    }
}

/// `ENGINE_SCENE_CHECK=1`: the renderer's and the scene's self-checks run.
/// Whether a verify run spreads first uploads over frames as play does
/// (`ENGINE_UPLOAD_BUDGET=1`).
pub(crate) fn uploads_kept_in_verify() -> bool {
    uploads::kept_in_verify()
}

pub(crate) fn scene_check() -> bool {
    renderer_gpu_sync::scene_check()
}

impl Renderer {
    /// The record of an entity in a draw list (every one has been synced).
    fn record(&self, id: EntityId) -> DrawRecord {
        *self
            .draw_records
            .get(&id)
            .unwrap_or_else(|| panic!("draw list entity {id} has no draw record"))
    }
}

/// Draws that share a texture and buffers, sent as one
/// `multi_draw_indexed_indirect`.
#[derive(Clone)]
struct MultiGroup {
    /// Group 1 bind group (`None` for [`MultiPipe::SolidPrepass`]).
    albedo: Option<wgpu::BindGroup>,
    pipe: MultiPipe,
    vertex: wgpu::Buffer,
    extras: wgpu::Buffer,
    index: wgpu::Buffer,
    index_format: wgpu::IndexFormat,
    instances: wgpu::Buffer,
    /// Where its arguments are.
    source: GroupArgs,
    offset: u64,
    /// At most this many draws; the GPU says how many (GPU scene).
    count: u32,
    /// Where in `MultiDraw::draw_counts` the GPU wrote the draw count.
    draw_count: Option<u64>,
}

/// Where a multi-draw group's arguments are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupArgs {
    /// The pass's own, written by the CPU (`MultiDraw::args`).
    Own,
    /// The occlusion pass's packed rows.
    Occlusion,
    /// The GPU instance cull's packed rows for the main view.
    Culled,
    /// The unified GPU instance mega-buffer's indirect draw args.
    Mega,
}

/// A pass's opaque meshes as a few multi-draws, as professional engines
/// draw them: meshes and their instances live in shared buffers (see
/// `geometry.rs`), so every mesh with the same texture in the same pages
/// goes out in one call whose per-mesh arguments sit in a buffer. Meshes
/// the occlusion test decides take theirs from its packed rows; GPU-culled
/// instanced props go through [`GroupArgs::Mega`] (or `rest` on fallback).
#[derive(Default)]
struct MultiDraw {
    pipeline: Option<wgpu::RenderPipeline>,
    /// For the groups that read the material table.
    bindless_pipeline: Option<wgpu::RenderPipeline>,
    /// Fragment-less depth prepass for solid opaque meshes (group 0 only).
    solid_prepass_pipeline: Option<wgpu::RenderPipeline>,
    groups: Vec<MultiGroup>,
    /// The direct draws' arguments, as last written.
    args: Option<wgpu::Buffer>,
    written: Vec<DrawIndexedArgs>,
    occlusion_args: Option<wgpu::Buffer>,
    /// The instance cull's packed rows.
    culled_args: Option<wgpu::Buffer>,
    /// The unified mega-buffer's indirect draw args.
    mega_args: Option<wgpu::Buffer>,
    /// The GPU scene's draw counts.
    draw_counts: Option<wgpu::Buffer>,
    rest: Option<wgpu::RenderBundle>,
}

impl MultiDraw {
    /// Draw it: the pipeline, then each group, then the rest; leaves the
    /// scene bind group bound.
    fn encode(&self, pass: &mut wgpu::RenderPass<'_>, scene_bind: &wgpu::BindGroup) -> u32 {
        let Some(pipeline) = self.pipeline.as_ref() else {
            return 0;
        };
        pass.set_bind_group(0, scene_bind, &[]);
        let mut bound_pipe: Option<MultiPipe> = None;
        let mut bound_albedo: Option<&wgpu::BindGroup> = None;
        let mut bound_vertex: Option<&wgpu::Buffer> = None;
        let mut bound_instances: Option<&wgpu::Buffer> = None;
        let mut bound_index: Option<(&wgpu::Buffer, wgpu::IndexFormat)> = None;
        for g in &self.groups {
            let args = match g.source {
                GroupArgs::Own => self.args.as_ref(),
                GroupArgs::Occlusion => self.occlusion_args.as_ref(),
                GroupArgs::Culled => self.culled_args.as_ref(),
                GroupArgs::Mega => self.mega_args.as_ref(),
            };
            let Some(args) = args else {
                continue;
            };
            let target_pipe = match g.pipe {
                MultiPipe::SolidPrepass => match self.solid_prepass_pipeline.as_ref() {
                    Some(p) => (MultiPipe::SolidPrepass, p),
                    None => (MultiPipe::Plain, pipeline),
                },
                MultiPipe::Bindless => match self.bindless_pipeline.as_ref() {
                    Some(p) => (MultiPipe::Bindless, p),
                    None => continue,
                },
                MultiPipe::Plain => (MultiPipe::Plain, pipeline),
            };
            if bound_pipe != Some(target_pipe.0) {
                pass.set_pipeline(target_pipe.1);
                // Switching between SolidPrepass, Plain and Bindless changes
                // the group-1 bind group layout.
                bound_albedo = None;
                bound_pipe = Some(target_pipe.0);
            }
            if target_pipe.0 != MultiPipe::SolidPrepass {
                if let Some(albedo) = g.albedo.as_ref() {
                    if bound_albedo != Some(albedo) {
                        pass.set_bind_group(1, albedo, &[]);
                        bound_albedo = Some(albedo);
                    }
                }
            }
            if bound_vertex != Some(&g.vertex) {
                pass.set_vertex_buffer(0, g.vertex.slice(..));
                pass.set_vertex_buffer(2, g.extras.slice(..));
                bound_vertex = Some(&g.vertex);
            }
            if bound_instances != Some(&g.instances) {
                pass.set_vertex_buffer(1, g.instances.slice(..));
                bound_instances = Some(&g.instances);
            }
            if bound_index != Some((&g.index, g.index_format)) {
                pass.set_index_buffer(g.index.slice(..), g.index_format);
                bound_index = Some((&g.index, g.index_format));
            }
            match (g.draw_count, self.draw_counts.as_ref()) {
                (Some(at), Some(counts)) => {
                    pass.multi_draw_indexed_indirect_count(args, g.offset, counts, at, g.count);
                }
                _ => pass.multi_draw_indexed_indirect(args, g.offset, g.count),
            }
        }
        if let Some(rest) = self.rest.as_ref() {
            pass.execute_bundles(std::iter::once(rest));
            pass.set_bind_group(0, scene_bind, &[]);
        } else if bound_pipe.is_some_and(|p| p != MultiPipe::Plain) {
            pass.set_pipeline(pipeline);
        }
        self.groups.len() as u32
    }
}

/// What `plan_multi_draw` worked out for a pass.
struct MultiPlan {
    groups: Vec<MultiGroup>,
    args: Vec<DrawIndexedArgs>,
    occlusion_args: Option<wgpu::Buffer>,
    culled_args: Option<wgpu::Buffer>,
    mega_args: Option<wgpu::Buffer>,
    draw_counts: Option<wgpu::Buffer>,
    rest: Option<wgpu::RenderBundle>,
    indirect_draws: u32,
}

/// One chunk of recorded opaque draws: its keys and its bundle.
struct OpaqueChunk {
    keys: Vec<OpaqueKey>,
    bundle: wgpu::RenderBundle,
}

/// Which opaque pass a set of bundles is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OpaqueTarget {
    /// The depth prepass (phase `All` or `Seen`).
    Prepass(PrepassPhase),
    /// The top-level world pass.
    World,
    /// A camera feed's picture, without a prepass.
    Feed,
}

/// The top-level view's opaque mesh draws for one pass as bundles, kept
/// from frame to frame: a chunk whose draws bake in the same buffers and
/// bind groups is used again, the others are recorded anew on the frame's
/// threads.
#[derive(Default)]
struct OpaqueBundles {
    /// What every chunk shares (scene bind group, pipeline, samples); when
    /// it changes every chunk is recorded anew.
    shared: Option<(wgpu::BindGroup, wgpu::RenderPipeline, u32)>,
    chunks: Vec<OpaqueChunk>,
    /// The same draws as multi-draws, where the GPU can.
    multi: MultiDraw,
    /// This frame's use: what the chunks were checked for, and how many.
    frame: Option<OpaqueFrame>,
}

struct OpaqueFrame {
    target: OpaqueTarget,
    space: SpaceId,
    uniform_slot: usize,
    chunks: usize,
    indirect_draws: u32,
    /// Drawn with `multi` instead of the chunks.
    multi: bool,
}

struct MainCullSelection {
    ids: Vec<EntityId>,
    compacted: HashSet<EntityId>,
    /// This frame's occlusion draws, when occlusion culling is on.
    occlusion: Option<occlusion::OcclusionFrame>,
    /// Where the cull packs the opaque batches' args for multi-draws.
    pack: Option<MainPack>,
}

/// The main view's packed batch args: a row per opaque batch, in the
/// order multi-draws group them (texture, then buffers), so a run of rows
/// is one call.
struct MainPack {
    args: wgpu::Buffer,
    rows: HashMap<EntityId, u32>,
}

impl MainCullSelection {
    fn none() -> Self {
        Self {
            ids: Vec::new(),
            compacted: HashSet::default(),
            occlusion: None,
            pack: None,
        }
    }

    /// The occlusion slot `id` draws through in the main view, if any.
    fn occlusion_slot(&self, id: EntityId) -> Option<(&wgpu::Buffer, u32)> {
        let frame = self.occlusion.as_ref()?;
        frame.slots.get(&id).map(|&slot| (&frame.args, slot))
    }
}

/// Which part of the depth prepass to draw (see `occlusion.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrepassPhase {
    /// Everything (occlusion culling off).
    All,
    /// Everything but the occlusion candidates not seen lately.
    Seen,
    /// Only the candidates seen lately: without AO nothing else needs the
    /// prepass, and the world pass then keeps writing depth.
    SeenOccluders,
    /// Only those candidates, through the occlusion draws.
    Unseen,
}

/// Which space a portal level draws, how deep it recurses, and how the scene
/// is viewed from there.
struct PortalLevel {
    space: SpaceId,
    /// Portal recursion depth.
    depth: u8,
    view: PortalLevelView,
    /// The opening this view came out of (centre, outward normal): an
    /// opening at or behind its plane is not looked through (the other
    /// face of a doorway that works from both sides). `None` for the
    /// camera's own view.
    entry: Option<(glam::Vec3, glam::Vec3)>,
}

/// How a portal level's scene is viewed: clip plane, environment, culling.
#[derive(Clone, Copy)]
struct PortalLevelView {
    clip_plane: Option<(glam::Vec3, glam::Vec3)>,
    draw_environment: bool,
    use_cull: bool,
    /// A camera feed: culled for itself, without what is made for the main
    /// view alone (its prepass, recorded bundles, occlusion, blades).
    feed: bool,
}

impl PortalLevelView {
    /// Whether the GPU profile times its parts.
    fn timed(&self, portal_mask: bool) -> Timed {
        match (portal_mask || !self.use_cull, self.feed) {
            (true, _) => Timed::No,
            (false, true) => Timed::Feed,
            (false, false) => Timed::Main,
        }
    }
}

/// Which pass of the scene is being drawn and with which uniform slot.
#[derive(Clone, Copy)]
struct ScenePass {
    /// Drawing seen through a stencil-marked portal opening.
    portal_mask: bool,
    /// Immutable scene/sky uniform slot for this encoded view.
    uniform_slot: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShadowDraw {
    id: EntityId,
    /// Which group of shadow sources it is in (its source index /
    /// [`SHADOW_GROUP`]); a view's mesh bundles are recorded per group.
    group: u32,
    submit: MeshSubmit,
    /// Textured casters go through the alpha-tested shadow pipeline.
    albedo: Option<TextureId>,
}

#[derive(Clone)]
struct ShadowCullSelection {
    draws: Vec<ShadowDraw>,
    batch_draws: Vec<ShadowDraw>,
    compact_batches: Vec<EntityId>,
}

/// Shadow mesh sources per bundle group: one changed caster re-records
/// only its group's bundle, not the whole view's.
const SHADOW_GROUP: usize = 128;

/// Bundle slots of the sun cascades' static casters (cascade `c` at
/// `STATIC_SHADOW_SLOT + c`), after the live views' slots.
const STATIC_SHADOW_SLOT: usize = shadow::CASCADE_COUNT + lights::SHADOW_LAYERS;
/// A caster counts as static once it has not changed for this many frames.
const STATIC_SHADOW_SETTLE: u64 = 30;
/// Most `settling` entries kept before the shadow scene is built again instead.
const SETTLING_LIMIT: usize = 1 << 17;

/// The bundle slot's light view: its cascade or lamp layer.
fn shadow_view_of(slot: usize) -> usize {
    if slot >= STATIC_SHADOW_SLOT {
        slot - STATIC_SHADOW_SLOT
    } else {
        slot
    }
}

/// The lamp shadow layer a shadow view draws into; None for a sun cascade.
/// Sun cascades come first, then lamp layers.
fn lamp_layer_of(view: usize) -> Option<usize> {
    view.checked_sub(shadow::CASCADE_COUNT)
}

use shadow::CacheAction as ShadowCacheUse;

/// One shadow view's recorded casters: mesh bundles per source group, and
/// one bundle of instance batches (which change more often).
#[derive(Default)]
struct ShadowViewBundles {
    groups: Vec<ShadowGroupBundle>,
    batch_draws: Vec<ShadowDraw>,
    batches: Option<wgpu::RenderBundle>,
    /// The mesh casters as multi-draws instead of `groups`, where the GPU
    /// can.
    multi: Option<ShadowMulti>,
}

/// Fewer mesh casters than this in a shadow view: bundles, not multi-draws.
const SHADOW_MULTI_MIN_DRAWS: usize = 32;

/// Casters that share a pipeline, texture and buffers: one multi-draw.
struct ShadowMultiGroup {
    /// Through the alpha-tested pipeline (textured casters).
    cutout: bool,
    albedo: Option<wgpu::BindGroup>,
    vertex: wgpu::Buffer,
    extras: wgpu::Buffer,
    index: wgpu::Buffer,
    index_format: wgpu::IndexFormat,
    instances: wgpu::Buffer,
    offset: u64,
    count: u32,
}

/// A shadow view's mesh casters as a few multi-draws (see `MultiDraw`).
/// Kept while its casters are the same; GPU-culled ones stay in `rest`.
struct ShadowMulti {
    draws: Vec<ShadowDraw>,
    groups: Vec<ShadowMultiGroup>,
    args: wgpu::Buffer,
    rest: Option<wgpu::RenderBundle>,
}

impl ShadowMulti {
    /// Draw the casters; leaves `view_bind` bound at group 0.
    fn encode(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        shadow: &ShadowGpu,
        view_bind: &wgpu::BindGroup,
    ) {
        pass.set_bind_group(0, view_bind, &[]);
        let mut bound: Option<&ShadowMultiGroup> = None;
        for g in &self.groups {
            if bound.is_none_or(|b| b.cutout != g.cutout) {
                pass.set_pipeline(match (g.cutout, shadow.cutout_pipeline.as_ref()) {
                    (true, Some(p)) => p,
                    _ => &shadow.mesh_pipeline,
                });
            }
            if let Some(albedo) = g.albedo.as_ref() {
                if bound.is_none_or(|b| b.albedo.as_ref() != Some(albedo)) {
                    pass.set_bind_group(1, albedo, &[]);
                }
            }
            if bound.is_none_or(|b| b.vertex != g.vertex) {
                pass.set_vertex_buffer(0, g.vertex.slice(..));
                pass.set_vertex_buffer(2, g.extras.slice(..));
            }
            if bound.is_none_or(|b| b.instances != g.instances) {
                pass.set_vertex_buffer(1, g.instances.slice(..));
            }
            if bound.is_none_or(|b| b.index != g.index || b.index_format != g.index_format) {
                pass.set_index_buffer(g.index.slice(..), g.index_format);
            }
            pass.multi_draw_indexed_indirect(&self.args, g.offset, g.count);
            bound = Some(g);
        }
        if let Some(rest) = self.rest.as_ref() {
            pass.execute_bundles(std::iter::once(rest));
            pass.set_bind_group(0, view_bind, &[]);
        }
    }
}

struct ShadowGroupBundle {
    group: u32,
    draws: Vec<ShadowDraw>,
    bundle: wgpu::RenderBundle,
}

struct GpuInstanceBatch {
    gpu: GpuMesh,
    slots: Vec<BatchSlot>,
    /// Unused instance ranges (filled with [`DEAD_INSTANCE`]), sorted.
    free: Vec<std::ops::Range<usize>>,
    /// End of the highest slot; everything after it is free.
    used_end: usize,
    active_ranges: Vec<ActiveInstanceRange>,
}

/// Fills unused instance entries: zero scale, far below the world, so the
/// GPU cull drops it and a direct draw makes no pixels.
const DEAD_INSTANCE: glam::Mat4 = glam::Mat4::from_cols(
    glam::Vec4::ZERO,
    glam::Vec4::ZERO,
    glam::Vec4::ZERO,
    glam::Vec4::new(0.0, -1.0e9, 0.0, 1.0),
);

impl GpuInstanceBatch {
    fn rebuild_active_ranges(&mut self) {
        self.active_ranges = active_instance_ranges(&self.slots);
    }
}

/// Take `len` entries from a sorted free list (first fit).
fn take_free(free: &mut Vec<std::ops::Range<usize>>, len: usize) -> Option<usize> {
    let i = free.iter().position(|r| r.end - r.start >= len)?;
    let start = free[i].start;
    free[i].start += len;
    if free[i].is_empty() {
        free.remove(i);
    }
    Some(start)
}

/// Return a range to a sorted free list, merging neighbours.
fn give_free(free: &mut Vec<std::ops::Range<usize>>, r: std::ops::Range<usize>) {
    if r.is_empty() {
        return;
    }
    let i = free.partition_point(|f| f.start < r.start);
    free.insert(i, r);
    if i + 1 < free.len() && free[i].end == free[i + 1].start {
        free[i].end = free[i + 1].end;
        free.remove(i + 1);
    }
    if i > 0 && free[i - 1].end == free[i].start {
        free[i - 1].end = free[i].end;
        free.remove(i);
    }
}

impl GpuInstanceBatch {
    fn has_holes(&self) -> bool {
        !self.free.is_empty()
            || self
                .slots
                .iter()
                .any(|slot| slot.active_count < slot.capacity)
    }
}

struct BatchSlot {
    id: EntityId,
    xform_rev: u64,
    start: usize,
    capacity: usize,
    active_count: usize,
    bounds: Option<Bounds>,
    /// Boxes by height where its models stand over a cliff (empty: `bounds`
    /// says enough).
    parts: Vec<Aabb>,
    solid_depth: bool,
}

impl BatchSlot {
    /// Whether any of its models may cast into `view`.
    fn may_cast_into(&self, view: &Frustum) -> bool {
        self.active_count != 0
            && (self.bounds).is_none_or(|b| {
                view.intersects_fine(b, |lamp| {
                    self.parts.is_empty() || self.parts.iter().any(|p| p.meets(lamp))
                })
            })
    }
}

/// Instance ranges to cull or draw. Unused entries hold [`DEAD_INSTANCE`]
/// (dropped by the cull, invisible when drawn), so slots are merged into
/// one range unless that would add mostly dead entries: one dispatch per
/// batch instead of one per streamed tile.
fn active_instance_ranges(slots: &[BatchSlot]) -> Vec<ActiveInstanceRange> {
    let mut live: Vec<(usize, usize)> = slots
        .iter()
        .filter(|slot| slot.active_count > 0)
        .map(|slot| (slot.start, slot.start + slot.active_count))
        .collect();
    live.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in live {
        match merged.last_mut() {
            // Bridge gaps of dead entries up to the size of what is joined.
            Some(last) if a <= last.1 + (last.1 - last.0).max(b - a).max(256) => {
                last.1 = last.1.max(b)
            }
            _ => merged.push((a, b)),
        }
    }
    merged
        .into_iter()
        .map(|(a, b)| ActiveInstanceRange {
            start: u32::try_from(a).expect("instance batch start exceeds GPU u32 range"),
            count: u32::try_from(b - a).expect("instance batch active count exceeds GPU u32 range"),
        })
        .collect()
}

#[derive(Default)]
struct BatchBuild {
    sources: Vec<BatchBuildSource>,
}

#[derive(Clone, Copy)]
struct BatchBuildSource {
    id: EntityId,
    xform_rev: u64,
    instance_count: usize,
    instance_reserve: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchSourceState {
    id: EntityId,
    prototype: EntityId,
    xform_rev: u64,
    instance_count: usize,
    instance_reserve: usize,
    material: Option<SurfaceMaterialRef>,
    albedo: Option<TextureId>,
    casts_shadow: bool,
    prototype_material: Option<SurfaceMaterialRef>,
    prototype_albedo: Option<TextureId>,
    prototype_casts_shadow: bool,
}

/// Reversed-Z. `GreaterEqual` so the world pass accepts the depth the prepass
/// laid for the same surface.
pub(crate) const DEPTH_COMPARE: wgpu::CompareFunction = wgpu::CompareFunction::GreaterEqual;
pub(crate) const DEPTH_CLEAR: f32 = 0.0;
pub(crate) use shadow::ELEMENT_STATE_WORDS;

pub(crate) use stencil::depth_format;

#[derive(Clone, Copy, PartialEq)]
enum SceneUniformTarget {
    /// The live camera's view: the one the depth prepass and SSAO see.
    Main,
    /// Views through portals, where the occlusion texture does not apply.
    Portal,
    /// A doorway's opening (its stencil and its stand-in): a portal view's
    /// slot that also says how much of the far side is drawn, 0..1.
    Doorway(f32),
    /// Reflection probe faces: no occlusion texture, but the GI probes hold.
    Probe,
    /// A camera feed's picture, this many pixels high: no occlusion
    /// texture, but the GI probes hold.
    Feed(u32),
}

/// A window surface that two threads take turns with.
pub(crate) type SharedSurface = std::sync::Arc<std::sync::Mutex<wgpu::Surface<'static>>>;

/// The surface, also after a thread panicked while holding it.
pub(crate) fn lock_surface(s: &SharedSurface) -> std::sync::MutexGuard<'_, wgpu::Surface<'static>> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}

/// Per-character loose cloth runtime state and smooth `[0, 1]` blend factor.
pub(super) struct ClothEntry {
    pub model_key: usize,
    pub cloth: crate::cloth::Cloth,
    pub active: bool,
    pub blend: f32,
}

pub struct Renderer {
    /// The marks of NVIDIA's or AMD's driver, when it has them: where the
    /// GPU was when its device was lost (see gpu_checkpoints.rs).
    #[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
    checkpoints: Option<std::sync::Arc<gpu_checkpoints::Checkpoints>>,
    /// Frames encoded, for the checkpoint markers.
    frames_encoded: u64,
    /// The main camera's eye and the size of one scene pixel per metre of
    /// distance, for characters' detail levels.
    skin_view: (glam::Vec3, f32),
    /// The window's surface. Shared with a loading screen's thread
    /// (`crate::loading_screen`), which presents to it while the world
    /// loads; whoever acquires an image holds the lock until it is shown.
    surface: SharedSurface,
    /// False while a loading screen owns the window: the world is still
    /// drawn (pipelines compile, uploads land) but never shown.
    presenting: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: wgpu::Adapter,
    config: wgpu::SurfaceConfiguration,
    /// `ENGINE_PRESENT_MODE` pins presentation for stress tests; when set it
    /// overrides the world's vsync preference.
    env_present_mode: Option<wgpu::PresentMode>,
    /// Last vsync preference applied to the surface, so capability queries
    /// and reconfiguration only run when the preference changes.
    synced_vsync: Option<bool>,
    /// When the last swapchain image was acquired, and the time since the
    /// one before (the display's frame rhythm).
    last_acquire: Option<crate::platform::time::Instant>,
    acquire_interval: Option<f32>,
    /// How long the last frame waited for the graphics card to give it an
    /// image to draw into.
    acquire_wait_ms: f32,
    pipelines: Pipelines,
    terrain: TerrainPipelines,
    water: WaterPipelines,
    skinned: SkinnedPipelines,
    /// Motion vectors for TAA (see `motion`).
    motion: motion::MotionGpu,
    crowd: crowd::CrowdGpu,
    sky: SkyPipelines,
    shadow: ShadowGpu,
    /// Draws the clouds' shadow map the lit shaders read (`cloud_shadow`).
    cloud_shadow: cloud_shadow::CloudShadowPass,
    shadow_vp: [glam::Mat4; shadow::CASCADE_COUNT],
    /// Which sun cascades are drawn anew this frame (the others keep their
    /// maps; see `World::set_shadow_cascade_refresh`).
    shadow_draw: [bool; shadow::CASCADE_COUNT],
    /// Frames synced so far.
    frame_no: u64,
    /// When each mesh entity or batch prototype last changed on the GPU
    /// (`frame_no`); casters changed lately are not cached as static.
    moved_at: HashMap<EntityId, u64>,
    /// Which casters stand still on something that moves, for lamps there.
    carried: carried::Carried,
    /// Single meshes that moved in this frame's sync: (last frame's
    /// transform, this frame's), drawn into the motion vectors.
    rigid_moves: HashMap<EntityId, (glam::Mat4, glam::Mat4, bool)>,
    /// Pictures the game rewrote before this frame, and which parts changed:
    /// there the motion pass says that the surface is new.
    new_pictures: HashMap<TextureId, crate::changed_texels::Cells>,
    /// `moved_at` entries in the order they were made, while the GPU
    /// shadow scene is on: when one settles, its caster may count as
    /// static again (only those rows are rechecked, not every caster).
    settling: std::collections::VecDeque<(u64, EntityId)>,
    /// Looks for meshes the world has and no list draws.
    lost: lost::LostWatch,
    /// Bumped by changes to static shadow content not tied to one caster
    /// (building elements, rebuilt bundles).
    static_shadow_epoch: u64,
    /// The same for the lamps' maps, which follow batches by themselves.
    lamp_shadow_epoch: u64,
    clipmap: Option<ClipmapRenderer>,
    /// Grass seen through a portal (`ClipmapRenderer::for_portal`) and what
    /// it grows from this frame; aimed when the first view through a portal
    /// into the main space is drawn.
    portal_grass: Option<ClipmapRenderer>,
    portal_grass_input: Option<(crate::proc_terrain::Grass, clipmap::GrassFrame)>,
    /// The portal grass is aimed at the view being drawn now.
    portal_grass_live: bool,
    /// The portal grass was aimed this frame (one view a frame has grass).
    portal_grass_used: bool,
    /// The scene view-projection written last (`write_scene_uniforms`).
    scene_view_proj: glam::Mat4,
    /// Texture sets and paint maps of a painted streamed ground.
    ground_paint: ground_paint::GroundPaintGpu,
    /// Ground pipelines, built on a worker thread at startup.
    clipmap_pipelines: pipeline_cache::Prewarm<std::sync::Arc<clipmap::ClipmapPipelines>>,
    /// Compiled pipelines saved to disk (Vulkan); `None` where unsupported.
    pipeline_cache: Option<pipeline_cache::DiskCache>,
    /// Set once every startup worker finished and the cache was saved.
    pipeline_cache_settled: bool,
    portal: PortalGpu,
    depth_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    water_gpu: water_gpu::WaterGpu,
    /// An empty water for frames with still water and no simulation.
    still_only_water: Option<Box<crate::water::Water>>,
    /// Scene uniform slot of the main view this frame.
    main_uniform_slot: usize,
    /// Ambient occlusion from the depth prepass.
    ssao: ssao::Ssao,
    reflect: reflect::Reflect,
    /// Aspect for views other than the window's (reflection probe faces).
    view_aspect: Option<f32>,
    /// This frame ran the depth prepass and SSAO.
    ao_active: bool,
    /// Voxel scene and light probes for global illumination.
    gi: gi::GiVolume,
    voxel: voxel_terrain::VoxelTerrainGpu,
    /// The encoder of the frame about to be drawn, begun by
    /// `sync_land_and_water` with the land's and the water's updates:
    /// `render_with` goes on in it, so they run on the GPU at the head of
    /// the frame's own commands.
    frame_encoder: Option<wgpu::CommandEncoder>,
    gpu_meshes: HashMap<EntityId, GpuMesh>,
    /// What the passes need to know of an entity besides its GPU mesh, for
    /// every entity `sync_entity_mesh` saw (see [`DrawRecord`]).
    draw_records: HashMap<EntityId, DrawRecord>,
    /// Meshes coming back onto the card this sync, packed on the frame's
    /// threads ahead of their upload (see `forget_remeshed`).
    prepacked: HashMap<EntityId, gpu_mesh::PackedMesh>,
    /// Every mesh's vertices and indices, in shared pages.
    arenas: geometry::MeshArenas,
    /// The GPU draws many meshes per call (`MultiDraw`).
    multi_draw: bool,
    /// Opaque meshes kept on the GPU as rows the GPU culls and draws from
    /// (see `gpu_scene.rs`); with multi-draws unless `ENGINE_GPU_SCENE=0`.
    gpu_scene: Option<gpu_scene::GpuScene>,
    /// Shadow-casting meshes kept on the GPU, culled per shadow view there
    /// (see `shadow_scene.rs`); with GPU draw counts unless
    /// `ENGINE_GPU_SHADOWS=0`.
    shadow_scene: Option<shadow_scene::ShadowScene>,
    /// Per sun cascade: goes up when a static caster in its view changes
    /// (the GPU shadow scene's part of the static cache key).
    static_caster_gen: [u64; shadow::CASCADE_COUNT],
    /// Per-cascade static shadow cache policy (streak tracking & thrash guard).
    shadow_cache_policy: shadow::CascadeCachePolicy,
    /// Goes up whenever textures and materials are synced (their bind
    /// groups may be new).
    materials_synced: u64,
    /// Texture arrays: the material table and the opaque pipelines that
    /// read it, so multi-draws need not split by texture.
    bindless: Option<Bindless>,
    /// GPU-mode instance buffers, one per prototype instead of one per spatial bin.
    gpu_instance_batches: HashMap<EntityId, GpuInstanceBatch>,
    gpu_batch_sources: Vec<BatchSourceState>,
    /// `gpu_batch_sources` no longer describes the batches (a touch updated
    /// some in place): the next full sync must compare nothing and rebuild.
    gpu_batch_sources_stale: bool,
    gpu_batch_source_scratch: Vec<BatchSourceState>,
    gpu_skinned: HashMap<EntityId, GpuSkinnedEntity>,
    /// Each dressed character's loose cloth state (`ClothEntry`), keyed by
    /// entity id; stepped only for the top nearest visible characters.
    cloths: HashMap<EntityId, ClothEntry>,
    /// Scratch: one character's cloth `(pos, normal)` pairs for the GPU.
    cloth_places: Vec<[f32; 4]>,
    /// Shared static/source buffers and morph table keyed by `Arc::as_ptr` of
    /// the [`AnimatedModel`].
    gpu_skinned_meshes: HashMap<usize, GpuSkinnedModel>,
    /// Per model (same key): how far its skin reaches from its joints.
    skinned_reach: HashMap<usize, Arc<skinned::SkinReach>>,
    /// Models met for the first time, prepared on a background thread.
    skin_prep: crate::parallel::Beside<(usize, skinned::SkinTier), skinned::SkinPrep>,
    /// Maps of models that wait for their first drawing, brought up a few
    /// per frame ahead of them (see [`uploads`]).
    skin_warm: HashMap<(usize, skinned::SkinTier), uploads::MapWarmUp>,
    /// This frame's budget for first uploads (see [`uploads`]).
    uploads: uploads::UploadBudget,
    /// Characters' maps, one GPU copy per content (see [`material::MapCache`]).
    skinned_maps: material::MapCache,
    /// The maps of the materials of still things, each once however many
    /// materials show it.
    material_maps: material::MapCache,
    /// What keeps them on the card: the maps of each material in
    /// `gpu_mesh_albedo`.
    held_maps: HashMap<TextureId, Vec<std::sync::Arc<material::SharedMap>>>,
    /// Keeps the GPU mip generator registered for this device.
    _mipgen: mipgen::Registration,
    gpu_textures: HashMap<TextureId, GpuTexture>,
    gpu_mesh_albedo: HashMap<TextureId, wgpu::BindGroup>,
    /// The mesh albedos with see-through texels (alpha below one half):
    /// only those cast shadows through the alpha test. Casters with an
    /// opaque texture take the plain depth pipeline, no texture bound.
    cutout_albedo: HashMap<TextureId, wgpu::BindGroup>,
    /// The mesh albedos with any non-opaque texel (alpha < 255): those must
    /// keep `fs_depth` in the depth prepass instead of `depth_prepass_solid`.
    non_opaque_albedo: HashSet<TextureId>,
    audit_frame: u64,
    /// The world's re-upload requests already carried out.
    reupload_seen: (u64, u64),
    /// The world's generation last synced (see `World::reset`).
    world_generation: u64,
    gpu_check_seen: u64,
    rebuild_seen: (u64, u64),
    gpu_materials: HashMap<MaterialId, GpuTerrainMaterial>,
    gpu_water_materials: HashMap<WaterMaterialId, GpuWaterMaterial>,
    synced_render_epoch: u64,
    synced_instance_epoch: u64,
    /// Entities the world touched (moved, new instance list) that a sync
    /// brought up to date without a full resync, whose rows the GPU scene
    /// and the GPU shadow scene still have to patch (each drains its own
    /// list when it syncs; a rebuild of that scene covers them too).
    scene_touched: Vec<EntityId>,
    shadow_touched: Vec<EntityId>,
    /// Plain meshes a sync added or removed one by one (see
    /// `World::take_members`), whose rows the GPU scene and the GPU shadow
    /// scene still have to add or drop (like `scene_touched`).
    scene_added: Vec<EntityId>,
    scene_removed: Vec<EntityId>,
    shadow_added: Vec<EntityId>,
    shadow_removed: Vec<EntityId>,
    /// Full syncs so far: the draw and shadow source lists and the GPU
    /// scenes are built again when it moves.
    full_syncs: u64,
    /// Moves with every full sync and every mesh added or removed (GI
    /// voxelises the scene again).
    scene_gen: u64,
    /// `ENGINE_CPU_TRACE`: where in the world the full syncs came from.
    /// `ENGINE_CPU_TRACE`: instance-cull views, jobs, dispatches and
    /// instances summed over frames, printed every 120 frames.
    cull_trace: [u64; 5],
    full_sync_sites: HashMap<Option<&'static std::panic::Location<'static>>, u32>,
    synced_resource_epoch: u64,
    /// Origin the terrain material phases were last written for.
    terrain_origin: crate::space::RenderOrigin,
    /// This frame's view volume, for skipping draws outside it.
    frustum: Frustum,
    /// Where that view looks from, for drawing see-through things far to near.
    view_eye: glam::Vec3,
    size: PhysicalSize<u32>,
    /// Reused while packing instance rows for a dirty entity.
    instance_scratch: Vec<InstanceRaw>,
    draw_source_epoch: u64,
    source_opaque: Vec<EntityId>,
    /// Subset of `source_opaque` not owned by `gpu_scene`, so main-view
    /// `collect_draws` only CPU-culls direct entities when `gpu_scene` is active.
    source_opaque_direct: Vec<EntityId>,
    source_terrain: Vec<EntityId>,
    source_transparent: Vec<EntityId>,
    source_water: Vec<EntityId>,
    batch_source_opaque: Vec<EntityId>,
    batch_source_terrain: Vec<EntityId>,
    batch_source_transparent: Vec<EntityId>,
    batch_source_water: Vec<EntityId>,
    terrain_bundle_ids: Vec<EntityId>,
    terrain_bundle: [Option<wgpu::RenderBundle>; 2],
    shadow_source_epoch: u64,
    shadow_mesh_sources: Vec<EntityId>,
    shadow_batch_sources: Vec<EntityId>,
    /// Sun cascades first, then lamp shadow layers.
    shadow_bundles: Vec<ShadowViewBundles>,
    /// The top-level view's opaque draws as bundles, kept from frame to
    /// frame: depth prepass, world pass.
    opaque_prepass: OpaqueBundles,
    opaque_world: OpaqueBundles,
    opaque_feed: OpaqueBundles,
    /// Cached main-view voxel chunk visibility shared between depth prepass
    /// and world pass.
    main_land_draws: LandDraws,
    /// The lands set down in the world ([`crate::lands`]), each with its
    /// ground, its paint and its grass.
    lands: Vec<LandGpu>,
    draw_opaque: Vec<EntityId>,
    draw_terrain: Vec<EntityId>,
    draw_transparent: Vec<EntityId>,
    draw_water: Vec<EntityId>,
    batch_opaque: Vec<EntityId>,
    batch_terrain: Vec<EntityId>,
    batch_transparent: Vec<EntityId>,
    /// Solid meshes and batches drawn with a game's custom material.
    source_custom: Vec<TransparentDraw>,
    draw_custom: Vec<TransparentDraw>,
    /// Mutate only via custom::Materials::sync.
    gpu_custom: custom::Materials,
    /// Fixed-step runs wait for worker results (see `set_wait_for_workers`).
    wait_for_workers: bool,
    /// Glass, instanced transparency and animated fringes, farthest first.
    transparent_order: Vec<TransparentDraw>,
    batch_water: Vec<EntityId>,
    gpu_stats: GpuFrameStats,
    /// Characters the last sync could not draw yet: their models are still
    /// being prepared or uploaded.
    pub(crate) bodies_behind: Vec<EntityId>,
    next_scene_uniform_slot: usize,
    /// Open space behind the scene, made when a world first asks for it.
    globe: Option<globe_gpu::GlobeGpu>,
    space_sky: Option<SpaceSkyGpu>,
    /// What `write_scene_uniforms` wrote last.
    scene_uniforms_written: pipeline::Uniforms,
    /// Scene uniform slots promised to views still to draw this frame (the
    /// way back out of portal views, sibling doorways): see
    /// `render_portal_level`.
    scene_slots_reserved: usize,
    gpu_profiler: Option<GpuProfiler>,
    instance_cull: InstanceCull,
    /// Unified GPU mega-buffer & multi-draw manager for opaque instanced prop
    /// batches (with `MULTI_DRAW_INDIRECT`, unless `ENGINE_MEGA_INSTANCES=0`).
    mega_instances: Option<mega_instance::MegaInstances>,
    /// True during this frame's main view when `mega_instances` owns opaque
    /// instanced batches (`batch_source_opaque`).
    mega_active: bool,
    /// What the main view's per-instance occlusion test hides.
    instance_tally: instance_tally::InstanceTally,
    /// What the mega-buffer per-instance occlusion test hides.
    mega_tally: instance_tally::InstanceTally,
    instance_tris: instance_tally::InstanceTris,
    /// Skips meshes hidden behind others (see `occlusion.rs`).
    occlusion: occlusion::Occlusion,
    late_draws: late_draws::LateDraws,
    /// Which doorways the main view can see (occlusion queries).
    portal_sight: portal_sight::PortalSight,
    /// Picks the frames `OcclusionMode::Auto` culls in.
    occlusion_auto: occlusion::OcclusionAuto,
    /// Whether this frame culls by occlusion (decided as it starts).
    occlusion_active: bool,
    /// The main view's (jittered) view-projection this frame.
    occlusion_view_proj: glam::Mat4,
    /// This frame filled depth before the world pass (for AO or occlusion).
    prepass_done: bool,
    /// Last frame after overlay passes (egui). For capture_png.
    last_color: Option<wgpu::Texture>,
    /// Last frame before the overlay passes: the world alone, no UI.
    last_bare: Option<wgpu::Texture>,
    /// Keep a copy of the next presented frame for `capture_png`. Copying the
    /// whole swapchain image every frame costs bandwidth nobody uses.
    capture_next_frame: bool,
    /// The same, before the UI is painted on it.
    capture_bare_next: bool,
    particles: ParticleGpu,
    fx_volumes: fx_volumes_gpu::FxVolumeGpu,
    /// Animated entities a body veil hides this frame (`BodyFxs::veils`):
    /// skinned, but drawn in no pass but their body looks.
    veiled: HashSet<EntityId>,
    fx_lines: fx_lines_gpu::FxLinesGpu,
    /// The screen view's own volumes and lines (`renderer_screen_view.rs`).
    screen_view_fx: Option<renderer_screen_view::ScreenViewFx>,
    /// The camera and clip plane the screen view's far side was drawn with
    /// this frame: its effects must meet that depth exactly.
    /// What the camera feed draws into.
    feed_targets: Option<renderer_feed::FeedTargets>,
    screen_view_drawn: Option<(Camera, Option<(glam::Vec3, glam::Vec3)>)>,
    pub(crate) cpu_spans: crate::cpu_trace::Spans,
    ribbons: RibbonGpu,
    postprocess: Postprocess,
    taa: taa::Taa,
    lens: lens_gpu::LensGpu,
    /// Frames rendered with TAA on (drives jitter and dither).
    taa_frame: u32,
    /// This frame's camera jitter in NDC (zero with TAA off).
    taa_jitter: glam::Vec2,
    /// Share of the window's width and height the scene is drawn at
    /// (`World::set_render_scale`); below 1 the TAA pass upscales.
    render_scale: f32,
}

fn batch_slot_capacity(instance_count: usize) -> usize {
    instance_count
        .max(1)
        .checked_next_power_of_two()
        .expect("instance batch slot capacity overflow")
        .max(8)
}

/// One shadow view to record on a frame thread: its own encoder (holding
/// its instance cull already) and what it draws besides its bundles.
struct ShadowViewWork<'r> {
    /// Its place among the frame's shadow views (profiler stamps).
    index: usize,
    slot: usize,
    cache: ShadowCacheUse,
    /// Whether this view has any dynamic casters to draw on top of a cached
    /// static layer (when false on `Hit`/`Miss`, the live depth pass is skipped).
    has_dynamic: bool,
    encoder: wgpu::CommandEncoder,
    skinned: Vec<&'r GpuSkinnedEntity>,
    voxel: Option<LandDraws>,
}

/// What recording a shadow bundle reads: shared and unchanged while the
/// bundles are recorded, so several threads can read it at once.
struct ShadowBundleCtx<'r> {
    device: &'r wgpu::Device,
    shadow: &'r ShadowGpu,
    gpu_meshes: &'r HashMap<EntityId, GpuMesh>,
    cutout_albedo: &'r HashMap<TextureId, wgpu::BindGroup>,
    gpu_instance_batches: &'r HashMap<EntityId, GpuInstanceBatch>,
}

impl ShadowBundleCtx<'_> {
    /// One view's casters: `draws` are plain meshes, or instance batches
    /// when `batches`.
    fn record(&self, cascade: usize, draws: &[ShadowDraw], batches: bool) -> wgpu::RenderBundle {
        let mut bundle =
            self.device
                .create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                    label: Some("visible-shadow-casters"),
                    color_formats: &[],
                    depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                        format: shadow::SHADOW_DEPTH_FORMAT,
                        depth_read_only: false,
                        stencil_read_only: true,
                    }),
                    sample_count: 1,
                    multiview: None,
                });
        let view = shadow_view_of(cascade);
        let view_bind = match lamp_layer_of(view) {
            None => &self.shadow.cascade_binds[view],
            Some(layer) => &self.shadow.lamps.layer_binds[layer],
        };
        bundle.set_bind_group(0, view_bind, &[]);
        // Untextured casters first on the cheap depth-only pipeline, then the
        // textured ones through the alpha test.
        for cutout in [false, true] {
            let pipeline = if cutout {
                match self.shadow.cutout_pipeline.as_ref() {
                    Some(p) => p,
                    None => &self.shadow.mesh_pipeline,
                }
            } else {
                &self.shadow.mesh_pipeline
            };
            bundle.set_pipeline(pipeline);
            let albedo_of =
                |draw: &ShadowDraw| draw.albedo.and_then(|tid| self.cutout_albedo.get(&tid));
            for draw in draws {
                let albedo = albedo_of(draw);
                if albedo.is_some() != cutout {
                    continue;
                }
                if let Some(bind) = albedo {
                    bundle.set_bind_group(1, bind, &[]);
                }
                let gpu = if batches {
                    &self
                        .gpu_instance_batches
                        .get(&draw.id)
                        .expect("shadow bundle batch is synced")
                        .gpu
                } else {
                    self.gpu_meshes
                        .get(&draw.id)
                        .expect("shadow bundle caster is synced")
                };
                encode_shadow_bundle_draw(
                    &mut bundle,
                    gpu,
                    draw.submit,
                    view == shadow::FAR_CASCADE,
                );
            }
        }
        bundle.finish(&wgpu::RenderBundleDescriptor {
            label: Some("visible-shadow-casters"),
        })
    }
}

fn encode_shadow_bundle_draw<'a>(
    bundle: &mut wgpu::RenderBundleEncoder<'a>,
    gpu: &'a GpuMesh,
    submit: MeshSubmit,
    far: bool,
) {
    bundle.set_vertex_buffer(0, gpu.vertex_buf.slice(..));
    bundle.set_vertex_buffer(2, gpu.extras_buf.slice(..));
    bundle.set_index_buffer(gpu.index_buf.slice(..), gpu.index_format);
    match submit {
        MeshSubmit::Compacted => {
            let target = cull_target(gpu);
            let (args, offset) = target.args(OPAQUE_INDIRECT_OFFSET);
            bundle.set_vertex_buffer(1, target.compact_slice());
            bundle.draw_indexed_indirect(args, offset);
        }
        MeshSubmit::Direct => {
            let instance_count =
                u32::try_from(gpu.instance_count).expect("shadow instance count exceeds u32");
            bundle.set_vertex_buffer(1, gpu.instance_slice());
            bundle.draw_indexed(gpu.shadow_indices(far), gpu.base_vertex, 0..instance_count);
        }
    }
}

/// Where a batch drawn with [`MeshSubmit::Compacted`] finds its culled
/// instances and draw args (placed at the start of the frame's culls).
fn cull_target(gpu: &GpuMesh) -> &instance_cull::CullTarget {
    gpu.cull_target
        .as_ref()
        .expect("a compacted draw's batch was placed for the GPU cull")
}

fn submit_batch_draw(
    pass: &mut wgpu::RenderPass<'_>,
    batch: &GpuInstanceBatch,
    submit: Option<MeshSubmit>,
    indices: std::ops::Range<u32>,
    indirect_offset: u64,
    indirect_draws: &mut u32,
) {
    let gpu = &batch.gpu;
    if let Some(submit) = submit {
        submit_mesh_draw(pass, gpu, submit, indices, indirect_offset, indirect_draws);
        return;
    }
    pass.set_vertex_buffer(0, gpu.vertex_buf.slice(..));
    pass.set_vertex_buffer(2, gpu.extras_buf.slice(..));
    pass.set_index_buffer(gpu.index_buf.slice(..), gpu.index_format);
    for range in &batch.active_ranges {
        pass.set_vertex_buffer(1, gpu.instance_slice_from(range.start as usize));
        pass.draw_indexed(
            gpu.indices(indices.clone()),
            gpu.base_vertex,
            0..range.count,
        );
    }
}
fn submit_mesh_draw(
    pass: &mut wgpu::RenderPass<'_>,
    gpu: &GpuMesh,
    submit: MeshSubmit,
    indices: std::ops::Range<u32>,
    indirect_offset: u64,
    indirect_draws: &mut u32,
) {
    pass.set_vertex_buffer(0, gpu.vertex_buf.slice(..));
    pass.set_vertex_buffer(2, gpu.extras_buf.slice(..));
    pass.set_index_buffer(gpu.index_buf.slice(..), gpu.index_format);
    match submit {
        MeshSubmit::Compacted => {
            let target = cull_target(gpu);
            let (args, offset) = target.args(indirect_offset);
            pass.set_vertex_buffer(1, target.compact_slice());
            pass.draw_indexed_indirect(args, offset);
            *indirect_draws += 1;
        }
        MeshSubmit::Direct => {
            pass.set_vertex_buffer(1, gpu.instance_slice());
            pass.draw_indexed(
                gpu.indices(indices),
                gpu.base_vertex,
                0..gpu.instance_count as u32,
            );
        }
    }
}

/// One mesh drawn through its occlusion draw (see `occlusion.rs`).
fn submit_occluded_draw(
    pass: &mut wgpu::RenderPass<'_>,
    gpu: &GpuMesh,
    args: &wgpu::Buffer,
    slot: u32,
    range_offset: u64,
) {
    pass.set_vertex_buffer(0, gpu.vertex_buf.slice(..));
    pass.set_vertex_buffer(2, gpu.extras_buf.slice(..));
    pass.set_vertex_buffer(1, gpu.instance_slice());
    pass.set_index_buffer(gpu.index_buf.slice(..), gpu.index_format);
    pass.draw_indexed_indirect(args, occlusion::OcclusionFrame::offset(slot, range_offset));
}

fn parallel_draw_list(len: usize) -> bool {
    len >= 2048 && crate::parallel::frame_pool().threads() > 1
}

/// Whether an entity of a draw list is drawn in `space` in this scene.
fn entity_in_space(
    records: &HashMap<EntityId, DrawRecord>,
    sc: Scene<'_>,
    id: EntityId,
    space: SpaceId,
) -> bool {
    draw_membership(records, sc, space)(id)
}

/// [`entity_in_space`] for many entities, and for the frame's workers.
fn draw_membership<'a>(
    records: &'a HashMap<EntityId, DrawRecord>,
    sc: Scene<'a>,
    space: SpaceId,
) -> impl Fn(EntityId) -> bool + Sync + 'a {
    let sight = sc.sight();
    move |id| {
        records
            .get(&id)
            .expect("a draw list entity has a draw record")
            .space
            == space
            && !sight.not_drawn(id)
    }
}

/// The GPU scene's groups as multi-draws over one of `frame`'s packed
/// regions (solid prepass groups first when `solid_prepass` is true).
fn scene_groups<'a>(
    scene: &'a gpu_scene::GpuScene,
    frame: &'a occlusion::OcclusionFrame,
    region: occlusion::ArgsRegion,
    solid_prepass: bool,
) -> impl Iterator<Item = MultiGroup> + 'a {
    scene.groups.iter().zip(0u32..).map(move |(g, i)| {
        let (pipe, albedo) = if solid_prepass && g.key.solid_depth {
            (MultiPipe::SolidPrepass, None)
        } else if g.key.bindless {
            (MultiPipe::Bindless, Some(g.key.bind.clone()))
        } else {
            (MultiPipe::Plain, Some(g.key.bind.clone()))
        };
        MultiGroup {
            albedo,
            pipe,
            vertex: g.key.vertex.clone(),
            extras: g.key.extras.clone(),
            index: g.key.index.clone(),
            index_format: g.key.index_format,
            instances: g.key.instances.clone(),
            source: GroupArgs::Occlusion,
            offset: frame.region_offset(region, g.start),
            count: g.len,
            draw_count: frame
                .draw_counts
                .is_some()
                .then(|| frame.count_offset(region, i)),
        }
    })
}

fn mesh_submit(compacted: &HashSet<EntityId>, id: EntityId) -> MeshSubmit {
    if compacted.contains(&id) {
        MeshSubmit::Compacted
    } else {
        MeshSubmit::Direct
    }
}

/// `ENGINE_TAA=0` switches temporal anti-aliasing off for comparisons.
/// `ENGINE_TONEMAP=agx|aces` overrides the world's choice (for comparisons).
/// Finish a startup worker, passing its panic on unchanged.
pub(super) fn join_worker<T>(handle: crate::parallel::gpu::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

fn tone_map_env() -> Option<crate::world::ToneMap> {
    static MODE: std::sync::OnceLock<Option<crate::world::ToneMap>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        crate::env::text("ENGINE_TONEMAP").and_then(|v| crate::world::ToneMap::from_name(&v))
    })
}

/// `ENGINE_RENDER_SCALE=0.75` draws the scene at that share of the window,
/// whatever the game set.
fn render_scale_env() -> Option<f32> {
    static SCALE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *SCALE
        .get_or_init(|| crate::env::number::<f32>("ENGINE_RENDER_SCALE").filter(|v| v.is_finite()))
}

/// `ENGINE_SHADOW_CACHE=0` draws every shadow caster every frame.
/// `ENGINE_MULTI_DRAW=0` draws every opaque mesh on its own.
fn multi_draw_env() -> Option<bool> {
    crate::env::optional_flag("ENGINE_MULTI_DRAW").unwrap_or_else(|e| panic!("{e}"))
}

/// `ENGINE_SHADOW_CACHE=0|1`: overrides `World::set_shadow_cache`.
fn shadow_cache_env() -> Option<bool> {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::env::optional_flag("ENGINE_SHADOW_CACHE").unwrap_or_else(|e| panic!("{e}"))
    })
}

/// Which static casters a cache layer holds, and how they are drawn.
/// A view's casters from the GPU shadow scene: its groups as draw-count
/// multi-draws. Leaves `view_bind` bound at group 0.
fn draw_shadow_scene(
    pass: &mut wgpu::RenderPass<'_>,
    scene: &shadow_scene::ShadowScene,
    view: usize,
    shadow: &ShadowGpu,
    view_bind: &wgpu::BindGroup,
) {
    pass.set_bind_group(0, view_bind, &[]);
    let mut bound: Option<&shadow_scene::ShadowKey> = None;
    for (i, g) in scene.groups.iter().enumerate() {
        if !scene.draws(view, g) {
            continue;
        }
        let k = &g.key;
        if bound.is_none_or(|b| b.cutout != k.cutout) {
            pass.set_pipeline(match (k.cutout, shadow.cutout_pipeline.as_ref()) {
                (true, Some(p)) => p,
                _ => &shadow.mesh_pipeline,
            });
        }
        if let Some(albedo) = k.albedo.as_ref() {
            if bound.is_none_or(|b| b.albedo.as_ref() != Some(albedo)) {
                pass.set_bind_group(1, albedo, &[]);
            }
        }
        if bound.is_none_or(|b| b.vertex != k.vertex) {
            pass.set_vertex_buffer(0, k.vertex.slice(..));
            pass.set_vertex_buffer(2, k.extras.slice(..));
        }
        if bound.is_none_or(|b| b.instances != k.instances) {
            pass.set_vertex_buffer(1, k.instances.slice(..));
        }
        if bound.is_none_or(|b| b.index != k.index || b.index_format != k.index_format) {
            pass.set_index_buffer(k.index.slice(..), k.index_format);
        }
        let (args, count) = scene.offsets(view, g, i);
        pass.multi_draw_indexed_indirect_count(&scene.args, args, &scene.counts, count, g.len);
        bound = Some(k);
    }
}

fn hash_of(what: &impl std::hash::Hash) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    what.hash(&mut h);
    h.finish()
}

fn caster_hash(selection: &ShadowCullSelection, space: SpaceId) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    space.hash(&mut h);
    for d in selection.draws.iter().chain(&selection.batch_draws) {
        d.id.hash(&mut h);
        (d.submit == MeshSubmit::Compacted).hash(&mut h);
        d.albedo.hash(&mut h);
    }
    selection.draws.len().hash(&mut h);
    h.finish()
}

fn taa_env_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::flag("ENGINE_TAA", true))
}

/// DirectX 12 compiles shaders with FXC unless told otherwise, and FXC
/// cannot build every Engine shader. `ENGINE_DXC_DIR=<folder>` (holding
/// `dxcompiler.dll` and `dxil.dll`, e.g. the Windows SDK's bin\x64) or
/// `WGPU_DX12_COMPILER=dxc` selects the newer DXC.
fn dx12_options() -> wgpu::BackendOptions {
    let mut options = wgpu::BackendOptions::from_env_or_default();
    if let Some(dir) = crate::env::path("ENGINE_DXC_DIR") {
        options.dx12.shader_compiler = wgpu::Dx12Compiler::DynamicDxc {
            dxc_path: dir.join("dxcompiler.dll").to_string_lossy().into_owned(),
            dxil_path: dir.join("dxil.dll").to_string_lossy().into_owned(),
            max_shader_model: wgpu::DxcShaderModel::V6_5,
        };
    }
    options
}

fn create_depth(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: stencil::scene_samples(),
        dimension: wgpu::TextureDimension::D2,
        format: depth_format(),
        // Sampled by the SSAO pass after the depth prepass.
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

#[cfg(test)]
mod shadow_view_tests {
    use super::*;

    /// Every sun cascade, the far one included, draws into the sun maps;
    /// lamp layers start right after them (0.118 drew lamp shadows one
    /// layer off when the far cascade came).
    #[test]
    fn lamp_shadow_layers_start_after_every_sun_cascade() {
        for c in 0..shadow::CASCADE_COUNT {
            assert_eq!(lamp_layer_of(c), None);
            assert_eq!(lamp_layer_of(shadow_view_of(STATIC_SHADOW_SLOT + c)), None);
        }
        assert_eq!(lamp_layer_of(shadow::CASCADE_COUNT), Some(0));
        assert_eq!(
            lamp_layer_of(shadow::CASCADE_COUNT + lights::SHADOW_LAYERS - 1),
            Some(lights::SHADOW_LAYERS - 1)
        );
    }
}

#[cfg(test)]
mod active_instance_range_tests {
    use super::*;

    fn slot(start: usize, capacity: usize, active_count: usize) -> BatchSlot {
        BatchSlot {
            id: EntityId::test(1),
            xform_rev: 1,
            start,
            capacity,
            active_count,
            bounds: None,
            parts: Vec::new(),
            solid_depth: true,
        }
    }

    #[test]
    fn reserved_holes_are_not_part_of_gpu_cull_ranges() {
        let slots = [slot(0, 1024, 3), slot(1024, 1024, 0), slot(2048, 1024, 7)];
        assert_eq!(
            active_instance_ranges(&slots),
            vec![
                ActiveInstanceRange { start: 0, count: 3 },
                ActiveInstanceRange {
                    start: 2048,
                    count: 7
                },
            ]
        );
    }

    #[test]
    fn non_opaque_texel_check_catches_translucent_alpha_below_255() {
        let opaque = [255, 255, 255, 255, 10, 20, 30, 255];
        assert!(!crate::mesh::TexelAlpha::of(&opaque).cutout);
        assert!(!crate::mesh::TexelAlpha::of(&opaque).non_opaque);

        // Alpha 200 is not a shadow cutout (< 128) but DOES discard in fs_depth (< 0.999).
        let semi = [255, 255, 255, 255, 10, 20, 30, 200];
        assert!(!crate::mesh::TexelAlpha::of(&semi).cutout);
        assert!(crate::mesh::TexelAlpha::of(&semi).non_opaque);

        let cutout = [255, 255, 255, 0];
        assert!(crate::mesh::TexelAlpha::of(&cutout).cutout);
        assert!(crate::mesh::TexelAlpha::of(&cutout).non_opaque);
    }
}

/// Map the vsync preference to a present mode. FIFO synchronizes presentation;
/// Immediate is the explicit uncapped, tearing-allowed mode.
///
/// `supported` must come from `Surface::get_capabilities`. Vsync off on a
/// surface without Immediate support is a loud error rather than a refresh-
/// paced Mailbox/FIFO substitution that lies about the setting.
/// Sky-dome tints for ambient light, scaled so the sky's average is 1 and the
/// world's `ambient` alone sets how bright the sky light is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SkyLight {
    pub up: [f32; 3],
    pub horizon: [f32; 3],
    pub down: [f32; 3],
    /// Extra light on the sun's side (the atmosphere's; zero otherwise).
    pub side: [f32; 3],
}

fn sky_luma(c: glam::Vec3) -> f32 {
    c.dot(glam::Vec3::new(0.2126, 0.7152, 0.0722))
}

/// A sky's colours overhead, at the horizon and below it as [`SkyLight`]'s
/// tints.
pub(crate) fn dome_tints(
    zenith: glam::Vec3,
    horizon: glam::Vec3,
    ground: glam::Vec3,
) -> [glam::Vec3; 3] {
    let level = sky_luma((zenith + horizon) * 0.5).max(1e-3);
    // Bounce light: tinted by the ground but never darker than a third
    // of the sky, so undersides do not drop to black.
    let mut down = ground / level;
    let down_luma = sky_luma(down);
    if down_luma < 0.35 {
        down = if down_luma > 1e-4 {
            down * (0.35 / down_luma)
        } else {
            glam::Vec3::splat(0.35)
        };
    }
    [
        zenith / level,
        horizon / level,
        down.min(glam::Vec3::splat(1.0)),
    ]
}

impl SkyLight {
    pub(crate) fn from_view(vw: &View) -> Self {
        let own = Self::from_sky(vw);
        // Out of the air the light in the shadows is what planets throw.
        let Some(([up, horizon, down], share)) = vw.space_dome() else {
            return own;
        };
        let mix = |a: [f32; 3], b: glam::Vec3| glam::Vec3::from(a).lerp(b, share).into();
        Self {
            up: mix(own.up, up),
            horizon: mix(own.horizon, horizon),
            down: mix(own.down, down),
            side: mix(own.side, glam::Vec3::ZERO),
        }
    }

    fn from_sky(vw: &View) -> Self {
        let (zenith, horizon, ground) = match vw.sky() {
            Some(sky) => (
                sky.zenith.to_vec3(),
                sky.horizon.to_vec3(),
                sky.ground.to_vec3(),
            ),
            None => {
                // Without a sky, lean the dome toward the clear colour when it
                // reads as sky; a black or dark backdrop leaves neutral light.
                let clear = vw.clear_color().to_vec3();
                let luma = sky_luma;
                let tint = if luma(clear) > 0.05 {
                    (clear / luma(clear)).lerp(glam::Vec3::ONE, 0.6)
                } else {
                    glam::Vec3::ONE
                };
                (tint, glam::Vec3::ONE, glam::Vec3::new(0.62, 0.58, 0.52))
            }
        };
        let [up, horizon, down] = dome_tints(zenith, horizon, ground);
        // A physically based atmosphere gives the sky light itself, blended
        // in by day over the dome's tints.
        if let Some(([a_up, a_hz, a_down, a_side], day)) = vw.atmosphere_sky_light() {
            return Self {
                up: up.lerp(a_up, day).into(),
                horizon: horizon.lerp(a_hz, day).into(),
                down: down.lerp(a_down, day).into(),
                side: (a_side * day).into(),
            };
        }
        Self {
            up: up.into(),
            horizon: horizon.into(),
            down: down.into(),
            side: [0.0; 3],
        }
    }
}

/// World-pass MSAA: the game's setting, or `ENGINE_MSAA=1` or `4` over it.
/// WebGPU guarantees 4x for both scene formats; other counts would need
/// adapter-specific features.
///
/// Default 1 while TAA is on: TAA already smooths edges, and leaf cut-outs
/// dither their coverage for it, which looks the same as 4x MSAA in stills at
/// 10-15% more frame rate at 4K (RTX 5070). With TAA off (`ENGINE_TAA=0` or
/// `Settings::taa(false)`) the default is 4x so edges stay smooth.
fn choose_scene_samples(adapter: &wgpu::Adapter, setting: Option<u32>) -> u32 {
    let requested = match crate::env::text("ENGINE_MSAA") {
        Some(raw) => match raw.parse::<u32>() {
            Ok(n @ (1 | 4)) => n,
            _ => {
                eprintln!("[engine] ENGINE_MSAA must be 1 or 4, got {raw:?}; ignoring it");
                setting.unwrap_or(if taa_env_enabled() { 1 } else { 4 })
            }
        },
        None => setting.unwrap_or(if taa_env_enabled() { 1 } else { 4 }),
    };
    let color = adapter.get_texture_format_features(HDR_FORMAT).flags;
    let depth = adapter.get_texture_format_features(depth_format()).flags;
    if requested == 4 && color.sample_count_supported(4) && depth.sample_count_supported(4) {
        4
    } else {
        1
    }
}

/// What a page needs to know of its graphics card's progress, since it can't
/// wait for it.
#[cfg(target_arch = "wasm32")]
mod page {
    use std::sync::atomic::{AtomicU32, Ordering};

    static AHEAD: AtomicU32 = AtomicU32::new(0);

    impl super::Renderer {
        /// Frames handed to the graphics card that it has not finished.
        pub(crate) fn frames_ahead(&self) -> u32 {
            AHEAD.load(Ordering::Acquire)
        }

        /// Counts the frame just submitted until the card is done with it.
        pub(crate) fn count_frame(&self) {
            AHEAD.fetch_add(1, Ordering::AcqRel);
            self.queue.on_submitted_work_done(|| {
                AHEAD.fetch_sub(1, Ordering::AcqRel);
            });
        }

        /// Resolves once the browser has worked through every pipeline asked
        /// for so far.
        pub(crate) async fn pipelines_made(&self) {
            self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            if let Some(e) = self.device.pop_error_scope().await {
                eprintln!("[engine] {e}");
            }
        }
    }
}

fn resolve_present_mode(vsync: bool, supported: &[wgpu::PresentMode]) -> wgpu::PresentMode {
    // A page always shows frames at the screen's rate.
    let requested = if vsync || crate::platform::WEB {
        wgpu::PresentMode::Fifo
    } else {
        wgpu::PresentMode::Immediate
    };
    if !supported.contains(&requested) {
        panic!(
            "vsync {} requires {requested:?}, but the surface supports only {supported:?}",
            if vsync { "on" } else { "off" }
        );
    }
    requested
}

#[cfg(test)]
mod vsync_tests {
    use super::*;

    #[test]
    fn vsync_on_is_fifo_and_off_is_immediate() {
        let supported = [wgpu::PresentMode::Fifo, wgpu::PresentMode::Immediate];
        assert_eq!(
            resolve_present_mode(true, &supported),
            wgpu::PresentMode::Fifo
        );
        assert_eq!(
            resolve_present_mode(false, &supported),
            wgpu::PresentMode::Immediate
        );
    }

    #[test]
    fn only_see_through_texels_need_the_shadow_alpha_test() {
        assert!(!crate::mesh::TexelAlpha::of(&[10, 20, 30, 255, 0, 0, 0, 128]).cutout);
        assert!(crate::mesh::TexelAlpha::of(&[10, 20, 30, 255, 0, 0, 0, 127]).cutout);
    }

    #[test]
    #[should_panic(expected = "vsync off requires Immediate")]
    fn vsync_off_without_immediate_support_is_loud() {
        let refresh_paced_only = [wgpu::PresentMode::Fifo, wgpu::PresentMode::Mailbox];
        resolve_present_mode(false, &refresh_paced_only);
    }
}

/// Texture arrays (see `material_table.rs`).
struct Bindless {
    table: material_table::MaterialTable,
    pipes: pipeline::BindlessPipelines,
}

/// One see-through draw, sorted with the other surfaces in this view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransparentDraw {
    Strands(EntityId),
    Mesh(EntityId),
    Batch(EntityId),
}

/// Sort see-through draws far to near from `eye`, so nearer glass blends
/// over farther glass. Ties keep a fixed order (by entity) so frames repeat.
pub(crate) fn back_to_front(eye: glam::Vec3, draws: &mut [(glam::Vec3, TransparentDraw)]) {
    let key = |d: &TransparentDraw| match *d {
        TransparentDraw::Mesh(id) => (id.raw(), 0),
        TransparentDraw::Batch(id) => (id.raw(), 1),
        TransparentDraw::Strands(id) => (id.raw(), 2),
    };
    draws.sort_by(|a, b| {
        b.0.distance_squared(eye)
            .total_cmp(&a.0.distance_squared(eye))
            .then_with(|| key(&a.1).cmp(&key(&b.1)))
    });
}

/// Parse and validate a whole WGSL source, as the GPU's shader check would.
#[cfg(test)]
pub(crate) fn assert_valid_wgsl(source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("WGSL does not parse: {}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("WGSL does not validate: {e:?}"));
    // Written out as the Vulkan driver gets it: naga panics on some valid
    // code only there, which then stops every game as it starts.
    let constants = naga::back::PipelineConstants::default();
    let (module, info) =
        naga::back::pipeline_constants::process_overrides(&module, &info, &constants)
            .unwrap_or_else(|e| panic!("WGSL overrides: {e}"));
    let options = naga::back::spv::Options::default();
    naga::back::spv::write_vec(&module, &info, &options, None)
        .unwrap_or_else(|e| panic!("WGSL cannot be written as SPIR-V: {e}"));
    if let Some(name) = hidden_function(source) {
        panic!("WGSL calls {name}() where a variable has that name: a browser refuses it");
    }
}

/// A function that is called where a `let` or `var` of the same name hides
/// it. Native drivers never see it (naga looks among the functions alone),
/// but in a browser the whole shader is refused.
#[cfg(test)]
fn hidden_function(source: &str) -> Option<&str> {
    let code = source.lines().map(|l| l.split("//").next().unwrap_or(l));
    // What the blocks around this place have named, and how deep.
    let (mut named, mut depth) = (Vec::<(&str, usize)>::new(), 0);
    for line in code {
        let mut coming = None;
        let mut before = "";
        for word in line.split_inclusive(|c: char| !c.is_alphanumeric() && c != '_') {
            let name = word.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '_');
            let after = &word[name.len()..];
            if ["let ", "var "].contains(&before) && !name.is_empty() {
                // (Named from the next line on: `let a = a(1);` is fine.)
                coming = Some((name, depth));
            } else if after == "(" && !before.ends_with('.') {
                if let Some((hidden, _)) = named.iter().find(|(n, _)| *n == name) {
                    return Some(hidden);
                }
            }
            match after {
                "{" => depth += 1,
                "}" => {
                    depth -= 1;
                    named.retain(|(_, d)| *d <= depth);
                }
                _ => {}
            }
            before = word;
        }
        named.extend(coming);
    }
    None
}

#[test]
fn a_function_hidden_by_a_variable_is_found() {
    let hidden = "fn f(x: f32) -> f32 {\n let round = x;\n return round(x) + round;\n}";
    assert_eq!(hidden_function(hidden), Some("round"));
    let fine = "fn f(x: f32) -> f32 {\n if x > 1.0 {\n  let floor = floor(x);\n  return floor;\n }\n return floor(x);\n}";
    assert_eq!(hidden_function(fine), None);
}
