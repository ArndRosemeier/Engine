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
//! into it today (their last pose is kept per character, see
//! `GpuSkinnedEntity::update`). Under MSAA the depth is multisampled and
//! the pass only clears.

use glam::Mat4;

use super::Renderer;
use crate::world::World;

/// Two half floats: screen motion in texture units (x right, y down).
pub const MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// What the target holds where nothing drew its own motion; TAA then
/// reprojects by the camera. Any real motion is far below it (a whole
/// screen is 1.0).
pub const NO_MOTION: f64 = 1000.0;

/// `ENGINE_MOTION_VECTORS=0` leaves the target empty (TAA follows the
/// camera only, as before motion vectors), to compare.
fn motion_env_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ENGINE_MOTION_VECTORS").map_or(true, |v| v.trim() != "0"))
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

pub struct MotionGpu {
    pub layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

impl MotionGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("motion-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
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
        }
    }
}

impl Renderer {
    /// Clear the motion target and draw the moving things' motion into it.
    /// `vp` and `prev_vp` are this and last frame's unjittered
    /// view-projections of the main view (what TAA reprojects with).
    pub(super) fn encode_motion(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        vp: Mat4,
        prev_vp: Mat4,
    ) {
        let params = MotionUniform {
            cur_vp: vp.to_cols_array_2d(),
            prev_vp: prev_vp.to_cols_array_2d(),
        };
        self.queue
            .write_buffer(&self.motion.uniform, 0, bytemuck::bytes_of(&params));
        let pipeline = self
            .skinned
            .velocity
            .as_ref()
            .filter(|_| motion_env_enabled());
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
            depth_stencil_attachment: pipeline.map(|_| wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: None,
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        let Some(pipeline) = pipeline else {
            return;
        };
        let jittered = super::taa::jittered(vp, self.taa_jitter);
        let frustum = super::frustum::Frustum::from_view_projection(jittered);
        let space = world.living_in();
        pass.set_pipeline(pipeline);
        pass.set_bind_group(
            0,
            self.pipelines.scene_bind_group(self.main_uniform_slot),
            &[],
        );
        pass.set_bind_group(3, &self.motion.bind, &[]);
        for (id, anim) in world.animated_entities() {
            if anim.space() != space || world.room_hidden(*id) {
                continue;
            }
            let Some(gpu) = self.gpu_skinned.get(id) else {
                continue;
            };
            if !frustum.intersects(gpu.bounds) {
                continue;
            }
            pass.set_bind_group(1, &gpu.joint_bind, &[]);
            pass.set_vertex_buffer(1, gpu.instance_buf.slice(..));
            for mesh in &gpu.meshes {
                pass.set_bind_group(2, &mesh.albedo_bind, &[]);
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }
    }
}
