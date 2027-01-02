//! Motion vectors: how far each pixel's surface moved on screen since the
//! last frame, for TAA (and its upscale) to fetch the right history.
//!
//! Without them TAA can only follow the camera: a running character, a
//! swung weapon or a turning head lands on history from the wrong spot,
//! and only the colour clamp keeps it from smearing (it then blurs and
//! shimmers instead). So after the world pass, things that move on their
//! own draw once more into a small two-channel target: each covered pixel
//! gets its screen motion (this frame minus last, unjittered, in texture
//! units). Everything else keeps the "no motion here" value the pass clears
//! to, and TAA reprojects those pixels by the camera as before.
//!
//! The pass tests against the depth the world pass left (no depth writes),
//! with the same vertex maths as the shaded pass, so only the visible
//! surface of a moving thing writes its motion. Animated characters draw
//! into it (their last pose is kept per character, see
//! `GpuSkinnedEntity::update`), and so do single meshes that moved since
//! the last frame: a sword in a hand, a thrown crate, a door, a cart (their
//! last transform is kept on the GPU mesh, see `rigid_moves`), and the far
//! agents of crowds (their last instance is kept per agent slot, see
//! `CrowdGpu::prepare`). A mesh whose picture the game has just rewritten
//! (`World::update_texture_rgba`: a display) says [`NEW_HERE`] instead: its
//! old pixels show other digits, so none of them are taken. Under MSAA the depth is multisampled and the pass
//! only clears.

use crate::render::gpu_kit as kit;
use glam::Mat4;

use super::Renderer;
use crate::scene::Scene;
use crate::view::View;
use crate::world::EntityId;

/// Two half floats: screen motion in texture units (x right, y down).
pub const MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// What the target holds where nothing drew its own motion; TAA then
/// reprojects by the camera. Any real motion is far below it (a whole
/// screen is 1.0).
pub const NO_MOTION: f64 = 1000.0;

/// The motion of a surface that shows something new: from so far outside the
/// screen that TAA finds no history there, and lens blur takes it for still.
pub const NEW_HERE: f32 = 100.0;

/// `ENGINE_MOTION_VECTORS=0` leaves the target empty (TAA follows the
/// camera only, as before motion vectors), to compare.
fn motion_env_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::flag("ENGINE_MOTION_VECTORS", true))
}

/// Depth state of motion pipelines: test against the finished scene depth,
/// never write it. A small bias toward the eye keeps a surface's own
/// fragments passing where the two passes round alike but not bit for bit.
pub fn depth_test_state() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: super::stencil::depth_format(),
        depth_write_enabled: false,
        depth_compare: super::DEPTH_COMPARE,
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState {
            // Reversed Z: a larger depth is nearer.
            constant: 4,
            slope_scale: 1.0,
            clamp: 0.0,
        },
    }
}

/// This frame's and last frame's unjittered view-projection, as the motion
/// shaders read them (group 3).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MotionUniform {
    cur_vp: [[f32; 4]; 4],
    prev_vp: [[f32; 4]; 4],
}

/// One moving single mesh in the rigid motion draw: this frame's and last
/// frame's transform.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RigidMotionRaw {
    cur: [[f32; 4]; 4],
    /// `prev[0][3]`: 1 for a mesh that did not move, drawn only for its cells.
    prev: [[f32; 4]; 4],
    /// The parts of its picture that are new (see [`NEW_HERE`]).
    cells: crate::changed_texels::Cells,
}

/// Motion of single meshes that moved as a whole: the position worked out
/// as the scene's `vs_main` does it (so the depth test matches), and where
/// the same point was a frame ago.
const RIGID_MOTION_WGSL: &str = r#"
struct Motion {
    cur_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
};
@group(1) @binding(0) var<uniform> motion: Motion;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
    @location(10) p0: vec4<f32>,
    @location(11) p1: vec4<f32>,
    @location(12) p2: vec4<f32>,
    @location(13) p3: vec4<f32>,
    @location(14) cells0: vec4<u32>,
    @location(15) cells1: vec4<u32>,
};

struct VelOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) cur: vec4<f32>,
    @location(1) prev: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) still: f32,
    @location(4) @interpolate(flat) cells0: vec4<u32>,
    @location(5) @interpolate(flat) cells1: vec4<u32>,
};

@vertex
fn vs_rigid(v: VsIn) -> VelOut {
    // m0.w is no part of a placement: 1 outside the land's curve.
    let outside = v.m0.w > 0.5;
    let world = mat4x4<f32>(vec4<f32>(v.m0.xyz, 0.0), v.m1, v.m2, v.m3) * vec4<f32>(v.position, 1.0);
    let prev_world = mat4x4<f32>(vec4<f32>(v.p0.xyz, 0.0), v.p1, v.p2, v.p3) * vec4<f32>(v.position, 1.0);
    var out: VelOut;
    let at = select(bent(world), world, outside);
    out.clip = u.view_proj * at;
    out.cur = motion.cur_vp * at;
    out.prev = motion.prev_vp * select(bent(prev_world), prev_world, outside);
    out.still = v.p0.w;
    out.uv = v.uv;
    out.cells0 = v.cells0;
    out.cells1 = v.cells1;
    return out;
}

@fragment
fn fs_rigid(in: VelOut) -> @location(0) vec4<f32> {
    let cell = min(vec2<u32>(fract(in.uv) * f32(CELLS)), vec2<u32>(CELLS - 1u));
    let bit = cell.y * CELLS + cell.x;
    let four = select(in.cells0, in.cells1, bit >= 128u);
    if ((four[(bit / 32u) % 4u] >> (bit % 32u)) & 1u) == 1u {
        return vec4<f32>(NEW_HERE, NEW_HERE, 0.0, 1.0);
    }
    if in.still > 0.5 {
        discard;
    }
    let cur = in.cur.xy / in.cur.w;
    let prev = in.prev.xy / in.prev.w;
    return vec4<f32>((cur - prev) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}
"#;

fn rigid_source() -> String {
    format!(
        "{}const NEW_HERE: f32 = {NEW_HERE:?};\nconst CELLS: u32 = {}u;\n{RIGID_MOTION_WGSL}",
        super::pipeline::SCENE_UNIFORMS_WGSL,
        crate::changed_texels::SIDE
    )
}

pub struct MotionGpu {
    pub layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// Draws moving single meshes (none under MSAA).
    rigid: Option<wgpu::RenderPipeline>,
    /// This frame's [`RigidMotionRaw`] rows, grown as needed.
    rigid_rows: Option<(wgpu::Buffer, usize)>,
    rigid_scratch: Vec<RigidMotionRaw>,
}

impl MotionGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("motion-layout"),
            entries: &[kit::uniform(0, wgpu::ShaderStages::VERTEX)],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motion-uniform"),
            size: std::mem::size_of::<MotionUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("motion-bind"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        Self {
            layout,
            uniform,
            bind,
            rigid: None,
            rigid_rows: None,
            rigid_scratch: Vec::new(),
        }
    }

    /// Build the pipeline that draws moving single meshes, against the
    /// scene's uniforms (group 0). Not under MSAA (see the module notes).
    pub fn build_rigid(&mut self, device: &wgpu::Device, scene_layout: &wgpu::BindGroupLayout) {
        if super::stencil::scene_samples() != 1 {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rigid-motion"),
            source: wgpu::ShaderSource::Wgsl(rigid_source().into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rigid-motion-layout"),
            bind_group_layouts: &[scene_layout, &self.layout],
            push_constant_ranges: &[],
        });
        let mesh = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<crate::mesh::CardVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: std::mem::offset_of!(crate::mesh::CardVertex, position) as u64,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: std::mem::offset_of!(crate::mesh::CardVertex, uv) as u64,
                    shader_location: 3,
                },
            ],
        };
        let rows = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<RigidMotionRaw>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                6 => Float32x4,
                7 => Float32x4,
                8 => Float32x4,
                9 => Float32x4,
                10 => Float32x4,
                11 => Float32x4,
                12 => Float32x4,
                13 => Float32x4,
                14 => Uint32x4,
                15 => Uint32x4,
            ],
        };
        self.rigid = Some(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("rigid-motion"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_rigid"),
                    buffers: &[mesh, rows],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_rigid"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: MOTION_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    // Two-sided parts (banners, blades) too; a closed mesh's
                    // back faces fail the depth test anyway.
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(depth_test_state()),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            }),
        );
    }
}

impl Renderer {
    /// Which parts of the picture on `id` the game has just rewritten.
    fn new_cells(&self, id: &EntityId) -> Option<crate::changed_texels::Cells> {
        let picture = self.draw_records.get(id)?.albedo?;
        let cells = self.new_pictures.get(&picture).copied();
        cells.filter(|c| c.iter().any(|w| *w != 0))
    }

    /// Clear the motion target and draw the moving things' motion into it.
    /// `vp` and `prev_vp` are this and last frame's unjittered
    /// view-projections of the main view (what TAA reprojects with).
    pub(super) fn encode_motion(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        sc: Scene<'_>,
        vw: &View,
        vp: Mat4,
        prev_vp: Mat4,
    ) {
        let params = MotionUniform {
            cur_vp: vp.to_cols_array_2d(),
            prev_vp: prev_vp.to_cols_array_2d(),
        };
        self.queue
            .write_buffer(&self.motion.uniform, 0, bytemuck::bytes_of(&params));
        let on = motion_env_enabled();
        let pipeline = self.skinned.velocity.as_ref().filter(|_| on);
        let jittered = super::taa::jittered(vp, self.taa_jitter);
        let frustum = super::frustum::Frustum::from_view_projection(jittered)
            .over(vw.land_curve(), vw.scene_camera().eye());
        let space = vw.living_in();
        // Moving single meshes: their rows, written before the pass.
        let mut rigid_draws: Vec<(EntityId, u32, u32)> = Vec::new();
        if on && self.motion.rigid.is_some() {
            self.motion.rigid_scratch.clear();
            let mut moves: Vec<_> = (self.rigid_moves.iter())
                .map(|(id, m)| (*id, *m, false))
                .collect();
            if !self.new_pictures.is_empty() {
                // Meshes that stand still, but show a new picture.
                for id in self.draw_opaque.iter().chain(&self.draw_transparent) {
                    let model = (self.gpu_meshes.get(id)).and_then(|g| g.last_model);
                    if let (Some(at), false, Some(_)) =
                        (model, self.rigid_moves.contains_key(id), self.new_cells(id))
                    {
                        moves.push((*id, (at, at, self.record(*id).outside_curve), true));
                    }
                }
            }
            moves.sort_unstable_by_key(|(id, ..)| *id);
            moves.dedup_by_key(|(id, ..)| *id);
            for (id, (prev, cur, outside), still) in &moves {
                let Some(gpu) = self.gpu_meshes.get(id) else {
                    continue;
                };
                let cells = self.new_cells(id);
                let drawn = self
                    .draw_records
                    .get(id)
                    .is_some_and(|e| e.space == space && !sc.not_drawn(*id));
                if !drawn
                    || gpu.sways
                    || (gpu.opaque_index_count == 0 && cells.is_none())
                    || gpu.instance_count != 1
                    || gpu.bounds.is_none_or(|b| !frustum.intersects(b))
                {
                    continue;
                }
                let count = match cells {
                    Some(_) => gpu.index_count,
                    None => gpu.opaque_index_count,
                };
                rigid_draws.push((*id, self.motion.rigid_scratch.len() as u32, count as u32));
                let mut cur = cur.to_cols_array_2d();
                cur[0][3] = f32::from(*outside);
                let mut prev = prev.to_cols_array_2d();
                prev[0][3] = f32::from(*still);
                self.motion.rigid_scratch.push(RigidMotionRaw {
                    cur,
                    prev,
                    cells: cells.unwrap_or_default(),
                });
            }
            let need = self.motion.rigid_scratch.len();
            if need > 0 {
                if self
                    .motion
                    .rigid_rows
                    .as_ref()
                    .is_none_or(|(_, cap)| *cap < need)
                {
                    let cap = need.next_power_of_two().max(16);
                    let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("rigid-motion-rows"),
                        size: (cap * std::mem::size_of::<RigidMotionRaw>()) as u64,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    self.motion.rigid_rows = Some((buffer, cap));
                }
                if let Some((buffer, _)) = &self.motion.rigid_rows {
                    self.queue.write_buffer(
                        buffer,
                        0,
                        bytemuck::cast_slice(&self.motion.rigid_scratch),
                    );
                }
            }
        }
        let rigid = self
            .motion
            .rigid
            .as_ref()
            .filter(|_| !rigid_draws.is_empty());
        let crowds = on && self.crowd.has_motion();
        let clear = wgpu::Color {
            r: NO_MOTION,
            g: NO_MOTION,
            b: 0.0,
            a: 0.0,
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("motion-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: self.taa.motion_view(),
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            // Read-only: depth and stencil are only tested.
            depth_stencil_attachment: (pipeline.is_some() || rigid.is_some() || crowds).then_some(
                wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: None,
                    stencil_ops: None,
                },
            ),
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        if let (Some(rigid), Some((rows, _))) = (rigid, &self.motion.rigid_rows) {
            pass.set_pipeline(rigid);
            pass.set_bind_group(
                0,
                self.pipelines.scene_bind_group(self.main_uniform_slot),
                &[],
            );
            pass.set_bind_group(1, &self.motion.bind, &[]);
            pass.set_vertex_buffer(1, rows.slice(..));
            for (id, row, count) in &rigid_draws {
                let gpu = &self.gpu_meshes[id];
                pass.set_vertex_buffer(0, gpu.vertex_buf.slice(..));
                pass.set_index_buffer(gpu.index_buf.slice(..), gpu.index_format);
                let first = gpu.first_index;
                pass.draw_indexed(first..first + count, gpu.base_vertex, *row..*row + 1);
            }
        }
        if crowds {
            self.crowd.draw_motion(
                &mut pass,
                self.pipelines.scene_bind_group(self.main_uniform_slot),
                &self.motion.bind,
            );
        }
        let Some(cutout_pipeline) = pipeline else {
            return;
        };
        let solid_pipeline = self.skinned.velocity_solid.as_ref().filter(|_| on);
        let scene_bind = self.pipelines.scene_bind_group(self.main_uniform_slot);
        let mut visible = Vec::new();
        for anim in sc.animated() {
            let id = &anim.id;
            if anim.space() != space || sc.not_drawn(*id) || self.veiled.contains(id) {
                continue;
            }
            let Some(gpu) = self.posed_skin(id) else {
                continue;
            };
            if !frustum.intersects(gpu.bounds) {
                continue;
            }
            // The world pass's level, so the depth test matches.
            let level = self.skin_level_of(gpu.bounds);
            visible.push((*id, gpu, level));
        }
        if visible.is_empty() {
            return;
        }
        // Solid submeshes first: no albedo bind, no texture fetch, no discard.
        if let Some(solid_pipeline) = solid_pipeline {
            pass.set_pipeline(solid_pipeline);
            pass.set_bind_group(0, scene_bind, &[]);
            pass.set_bind_group(1, &self.motion.bind, &[]);
            for &(id, gpu, level) in &visible {
                pass.set_vertex_buffer(2, gpu.instance_buf.slice(..));
                for (i, mesh) in gpu.meshes.iter().enumerate() {
                    if !mesh.solid {
                        continue;
                    }
                    pass.set_vertex_buffer(0, gpu.deformed_cur_slice(mesh));
                    pass.set_vertex_buffer(1, gpu.deformed_prev_slice(mesh));
                    pass.set_index_buffer(mesh.index_buf.slice(..), mesh.index_format);
                    self.late_draws
                        .draw_skin(&mut pass, id, i, mesh.level(level));
                }
            }
        }
        // Cutout submeshes (hair cards, eyelashes, translucent hems).
        pass.set_pipeline(cutout_pipeline);
        pass.set_bind_group(0, scene_bind, &[]);
        pass.set_bind_group(2, &self.motion.bind, &[]);
        for &(id, gpu, level) in &visible {
            pass.set_vertex_buffer(3, gpu.instance_buf.slice(..));
            for (i, mesh) in gpu.meshes.iter().enumerate() {
                if mesh.solid && solid_pipeline.is_some() {
                    continue;
                }
                pass.set_bind_group(1, &mesh.albedo_bind, &[]);
                pass.set_vertex_buffer(0, gpu.deformed_cur_slice(mesh));
                pass.set_vertex_buffer(1, gpu.deformed_prev_slice(mesh));
                pass.set_vertex_buffer(2, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), mesh.index_format);
                self.late_draws
                    .draw_skin(&mut pass, id, i, mesh.level(level));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_rigid_motion_shader_is_valid_wgsl() {
        crate::render::assert_valid_wgsl(&super::rigid_source());
    }
}
