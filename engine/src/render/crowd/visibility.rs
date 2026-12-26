//! Compact the camera's far agents once for both colour and motion.
//! Shadows and secondary cameras keep the original instance stream.
use super::{CrowdDraw, CrowdGpu};
use crate::render::late_draws;

const SOURCE: &str = r#"
struct Args {
    indices: u32,
    instances: atomic<u32>,
    first: u32,
    base: i32,
    instance: u32,
}
struct Draws {
    count: u32,
    stride: u32,
    centre: vec3<f32>,
    extent: vec3<f32>,
    meshes: array<Args>,
}
struct Pose {
    model: mat4x4<f32>,
    clip: vec4<f32>,
    fade: vec4<f32>,
}
@group(0) @binding(0) var<uniform> occ: Params;
@group(0) @binding(1) var pyramid: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> src: array<Pose>;
@group(0) @binding(3) var<storage, read_write> dst: array<Pose>;
@group(0) @binding(4) var<storage, read_write> draws: Draws;

@compute @workgroup_size(64)
fn test(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= draws.count { return; }
    let i = id.x * draws.stride;
    let pose = src[i];
    let centre = (pose.model * vec4<f32>(draws.centre, 1.0)).xyz;
    let r = abs(pose.model[0].xyz)*draws.extent.x + abs(pose.model[1].xyz)*draws.extent.y
          + abs(pose.model[2].xyz)*draws.extent.z;
    if !may_show(centre - r, centre + r) { return; }
    let slot = atomicAdd(&draws.meshes[0].instances, 1u);
    dst[slot] = pose;
    if draws.stride == 2u {
        dst[draws.count + 2u * slot] = pose;
        dst[draws.count + 2u * slot + 1u] = src[i + 1u];
    }
    for (var m = 1u; m < arrayLength(&draws.meshes); m++) {
        atomicAdd(&draws.meshes[m].instances, 1u);
    }
}
"#;

pub(super) struct Compact {
    source: wgpu::Buffer,
    params: wgpu::Buffer,
    pyramid: wgpu::TextureView,
    bind: wgpu::BindGroup,
    args: wgpu::Buffer,
    poses: wgpu::Buffer,
    words: Vec<u32>,
}

impl CrowdGpu {
    pub(crate) fn cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (params, pyramid): (&wgpu::Buffer, &wgpu::TextureView),
    ) {
        for d in self
            .draws
            .values_mut()
            .filter(|d| d.visible > 0 && !d.meshes.is_empty())
        {
            let (src, stride) = d
                .motion
                .as_ref()
                .map_or((&d.instances, 1), |(buf, _)| (buf, 2));
            let size = d.visible as u64
                * std::mem::size_of::<super::CrowdInstanceRaw>() as u64
                * if stride == 2 { 3 } else { 1 };
            let limit = device.limits().max_storage_buffer_binding_size as u64;
            if src.size() > limit
                || size.next_power_of_two() > limit
                || d.visible.div_ceil(64) > device.limits().max_compute_workgroups_per_dimension
            {
                continue;
            }
            let pipeline = self
                .cull_pipeline
                .get_or_insert_with(|| late_draws::pipeline(device, SOURCE, &[true, false, false]));
            if !crate::render::gpu_kit::made_compute(pipeline) {
                continue;
            }
            if d.compact.as_ref().is_none_or(|c| {
                c.source != *src
                    || c.params != *params
                    || c.pyramid != *pyramid
                    || c.poses.size() < size
            }) {
                // WGSL aligns vec3 to 16, then the scalar draw array to 4.
                let mut words = vec![0, stride, 0, 0];
                words.extend(
                    ((d.bounds.max + d.bounds.min) * 0.5)
                        .to_array()
                        .map(f32::to_bits),
                );
                words.push(0);
                words.extend(
                    ((d.bounds.max - d.bounds.min) * 0.5)
                        .to_array()
                        .map(f32::to_bits),
                );
                for m in &d.meshes {
                    words.extend([m.index_count, 0, 0, 0, 0]);
                }
                let make = |size, usage| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("crowd-visible"),
                        size,
                        usage: wgpu::BufferUsages::STORAGE | usage,
                        mapped_at_creation: false,
                    })
                };
                let poses = make(size.next_power_of_two(), wgpu::BufferUsages::VERTEX);
                let args = make(
                    words.len() as u64 * 4,
                    wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                );
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("crowd-visible"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(pyramid),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: src.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: poses.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: args.as_entire_binding(),
                        },
                    ],
                });
                d.compact = Some(Compact {
                    source: src.clone(),
                    params: params.clone(),
                    pyramid: pyramid.clone(),
                    bind,
                    args,
                    poses,
                    words,
                });
            }
            let c = d.compact.as_mut().unwrap();
            c.words[0] = d.visible;
            queue.write_buffer(&c.args, 0, bytemuck::cast_slice(&c.words));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("crowd-visibility"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &c.bind, &[]);
            pass.dispatch_workgroups(d.visible.div_ceil(64), 1, 1);
            d.culled = true;
        }
    }
}

impl CrowdDraw {
    pub(super) fn draw_visible(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        source: &wgpu::Buffer,
        main: bool,
        motion: bool,
    ) {
        let compact = self.compact.as_ref().filter(|_| main && self.culled);
        pass.set_bind_group(1, &self.anim_bind, &[]);
        let rows = if let Some(c) = compact {
            let start = if motion {
                self.visible as u64 * std::mem::size_of::<super::CrowdInstanceRaw>() as u64
            } else {
                0
            };
            c.poses.slice(start..)
        } else {
            source.slice(..)
        };
        pass.set_vertex_buffer(1, rows);
        for (i, mesh) in self.meshes.iter().enumerate() {
            pass.set_bind_group(2, &mesh.albedo_bind, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), mesh.index_format);
            if let Some(c) = compact {
                pass.draw_indexed_indirect(&c.args, 44 + 20 * i as u64);
            } else {
                pass.draw_indexed(0..mesh.index_count, 0, 0..self.visible);
            }
        }
    }
}

#[test]
fn crowd_compaction_matches_both_vertex_streams() {
    assert_eq!(std::mem::size_of::<super::CrowdInstanceRaw>(), 96);
    assert_eq!(std::mem::size_of::<super::CrowdMotionRaw>(), 192);
    crate::render::assert_valid_wgsl(&format!(
        "{}{SOURCE}",
        crate::render::occlusion::BOX_TEST_WGSL
    ));
}
